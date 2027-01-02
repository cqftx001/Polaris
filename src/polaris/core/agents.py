"""子 Agent 当工具用 (Agent as Tool): 主 Agent 把一件事交给另一个 Agent, 只拿回结论.

子 Agent 是一个普通的 run, 有自己的提示词, 工具和预算, 所以落库, 恢复, 租约都是现成的. 这里只管两个
run 之间的事:

- 启动: 主 run 让位 (WAITING) 和子 run 创建在同一个事务里, 由 ``Journal.start_call`` 调用. 主 run
  不占着 worker 等, 否则所有位置都被等待的主 run 占满后, 子 run 永远排不上.
- 汇合: ``settle`` 是唯一的裁决函数. 子 run 结束时调用一次, 补扫时再调用, 所以进程死在中间,
  通知丢了, 或者两边同时发生, 都只会得出一个结果.

``agent_calls.settled_at`` 为空的就是还没了结的委派: 补扫只看这些.

锁的顺序固定为先主 run 后子 run. 只有聊天里的主 Agent 能委派, 子 Agent 不能再委派, 也不能请求审批.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from datetime import timedelta
from decimal import Decimal
from typing import Annotated, Any
from uuid import UUID, uuid5

from pydantic import JsonValue, StringConstraints
from sqlalchemy import func, insert, or_, select, update
from sqlalchemy.exc import InterfaceError, OperationalError, SQLAlchemyError
from sqlalchemy.ext.asyncio import AsyncConnection, AsyncEngine

from polaris.core._base import DomainModel
from polaris.core.budget import Budget, BudgetLimit, BudgetUsage
from polaris.core.events import (
    InvocationStatus,
    RunStatus,
    RunStatusChanged,
    ToolInvocationUpdated,
)
from polaris.core.ids import INVOCATION_NAMESPACE
from polaris.core.journal import (
    IdempotencyConflict,
    Journal,
    JournalError,
    _call_id,
    _calls_with_response,
    _change_status,
    _invocation_event,
    _lock_run,
    _update_invocation,
    _update_run,
    _update_usage,
    _write_events,
    insert_run,
    run_input_hash,
)
from polaris.core.loop import AgentLoop, StopReason
from polaris.core.messages import MESSAGE_LIST, ToolCall, ToolResult, UserMessage
from polaris.core.profiles import AGENT_PREFIX, CHAT, Profile
from polaris.core.text import json_in, storable
from polaris.db import agent_calls, run_events, runs, tool_invocations
from polaris.ext.hooks import Continue, Stopping
from polaris.rag.citations import Citations, Passage, Shown, cited, with_marks
from polaris.security.untrusted import escaped, untrusted
from polaris.tools.executor import ToolErrorCode
from polaris.tools.registry import SideEffect, Tool, ToolArgs, ToolContext
from polaris.tools.search import passage_block

logger = logging.getLogger(__name__)

MAX_RESULT_CHARS = 6_000
_MAX_CONCLUSION_CHARS = 2_400
_MAX_EVIDENCE = 6
_MIN_EXCERPT_CHARS = 80
_CORRECTIONS = 2  # 格式不对时最多让它改几次

_FORMAT = """\

- You work for another agent, not for the user. You cannot ask anyone anything.
- End with one JSON object and nothing else: {"conclusion": "...", "gaps": ["..."]}
- "conclusion": what you found, at most 2000 characters. Right after each statement that rests on \
a passage, write its chunk number as [c123]. Never write a number that no passage has.
- If you have no tools any more, give your answer with what you have.
- "gaps": what was asked and you did not find, at most 5 short entries. An empty list if nothing \
is missing. Do not fill a gap from your own knowledge."""


@dataclass(frozen=True)
class Agent:
    """一个子 Agent 的定义. 加一个新的只需要多写一份, 不用改循环和调度."""

    name: str  # 也是工具名
    description: str  # 主 Agent 靠它判断什么时候用
    args_model: type[ToolArgs]
    task: Callable[[Any], str]  # 由参数得到交给它的话
    rules: str
    tools: tuple[Tool[Any], ...]  # 只读. 它能查的范围在工具创建时就定死了
    max_tokens: int = 40_000
    min_tokens: int = 16_000  # 剩下的比这还少就不启动
    max_steps: int = 10
    max_tool_calls: int = 16
    timeout_s: float = 180.0  # 从启动算起, 包括排队

    def __post_init__(self) -> None:
        for tool in self.tools:
            if tool.side_effect is not SideEffect.NONE or tool.data_egress or tool.launcher:
                raise ValueError(f"agent {self.name!r} may only read, but has {tool.name!r}")

    @property
    def profile(self) -> str:
        return AGENT_PREFIX + self.name


class Report(DomainModel):
    """子 Agent 的答案."""

    conclusion: Annotated[
        str,
        StringConstraints(strip_whitespace=True, min_length=1, max_length=_MAX_CONCLUSION_CHARS),
    ]
    gaps: tuple[Annotated[str, StringConstraints(strip_whitespace=True, max_length=200)], ...] = ()


@dataclass(frozen=True)
class Settled:
    queue: UUID | None = None  # 可以交给 worker 的 run
    cancel: UUID | None = None  # 没人要它的结果了


@dataclass(frozen=True)
class _Launcher:
    agents: Agents
    agent: Agent

    def objection(self, *, profile: str, parent_ref: str | None) -> str | None:
        if profile != CHAT or parent_ref is not None:
            return "Only a conversation can hand a task to another agent."
        return None

    async def launch(
        self, conn: AsyncConnection, run_id: UUID, call: ToolCall, started: ToolInvocationUpdated
    ) -> str | None:
        return await self.agents._launch(conn, self.agent, run_id, call, started)


class Agents:
    """``agents`` 里要有所有定义, 关掉委派的开关时也一样: 已经启动的还要能做完."""

    def __init__(
        self,
        engine: AsyncEngine,
        journal: Journal,
        agents: Sequence[Agent],
        *,
        max_calls: int = 4,
        reserve: int = 40_000,
    ):
        """``max_calls``: 一次提问最多委派几次. ``reserve``: 留给主 Agent 收尾的 token."""
        self._engine = engine
        self._journal = journal
        self._agents: Mapping[str, Agent] = {agent.name: agent for agent in agents}
        if len(self._agents) < len(agents):
            raise ValueError("two agents have the same name")
        self._citations = Citations(engine)
        self._max_calls = max_calls
        self._reserve = reserve

    @property
    def tools(self) -> list[Tool[Any]]:
        """给主 Agent 的. 它们不会被执行: ``start_call`` 启动子 run, 结果由 ``settle`` 写入."""

        async def never(args: Any, ctx: ToolContext) -> str:
            raise RuntimeError("an agent is launched and not executed")

        return [
            Tool(
                agent.name,
                agent.description,
                agent.args_model,
                never,
                side_effect=SideEffect.NONE,
                data_egress=False,
                untrusted_output=True,
                launcher=_Launcher(self, agent),
            )
            for agent in self._agents.values()
        ]

    def profiles(self, loop: AgentLoop) -> dict[str, Profile]:
        """``loop``: 模型, 价格和限制用它的."""
        hooks = loop.hooks.for_tools()
        hooks.on_stop("report", _check_report)

        def profile(agent: Agent) -> Profile:
            made = loop.for_agent(agent.rules + _FORMAT, agent.tools, hooks)
            return lambda given: made

        return {agent.profile: profile(agent) for agent in self._agents.values()}

    # --- 启动 ---

    async def _launch(
        self,
        conn: AsyncConnection,
        agent: Agent,
        run_id: UUID,
        call: ToolCall,
        started: ToolInvocationUpdated,
    ) -> str | None:
        """调用者持有主 run 的锁, 并且已经检查过权限. 返回不能启动的原因."""
        query = select(runs.c.user_id, runs.c.tainted, runs.c.budget_json)
        parent = (await conn.execute(query.where(runs.c.id == run_id))).one()
        budget = Budget.model_validate(parent.budget_json)
        used = started.run_usage or BudgetUsage()
        taken = await _taken(conn, run_id)
        if taken.calls >= self._max_calls:
            return (
                f"{taken.calls} tasks were handed over for this question already, which is the "
                "limit. Go on with what you have."
            )
        left = budget.max_total_tokens - used.tokens.total - taken.tokens
        money = budget.max_cost_usd - used.cost_usd - taken.cost_usd
        tokens = min(agent.max_tokens, left - self._reserve)
        if tokens < agent.min_tokens or money <= 0:
            return "Too little of the budget is left for another agent. Go on with what you have."
        cost = money * tokens / left
        args = agent.args_model.model_validate(call.arguments)
        messages = [UserMessage(content=storable(agent.task(args)))]
        invocation = started.invocation_id
        child = child_run_id(invocation)
        created = await insert_run(
            conn,
            child,
            storable(MESSAGE_LIST.dump_python(list(messages), mode="json")),
            run_input_hash(parent.user_id, messages),
            user_id=parent.user_id,
            budget=Budget(
                max_steps=agent.max_steps,
                max_total_tokens=tokens,
                max_cost_usd=cost,
                max_wall_seconds=agent.timeout_s,
                max_tool_calls=agent.max_tool_calls,
            ),
            parent_ref=f"{AGENT_PREFIX}{invocation}",
            profile=agent.profile,
            tainted=parent.tainted,
        )
        if not created:
            raise IdempotencyConflict(f"run {child} exists without its call")
        await conn.execute(
            insert(agent_calls).values(
                invocation_id=invocation,
                run_id=run_id,
                agent=agent.name,
                child_run_id=child,
                tokens=tokens,
                cost_usd=cost,
                deadline_at=func.clock_timestamp() + timedelta(seconds=agent.timeout_s),
            )
        )
        waiting = started.model_copy(update={"status": InvocationStatus.WAITING})
        await _update_invocation(conn, run_id, waiting)
        change = RunStatusChanged(
            from_status=RunStatus.RUNNING,
            to_status=RunStatus.WAITING,
            reason=f"{StopReason.AGENT_WORKING}:{agent.name}",
            run_usage=started.run_usage,
        )
        await _change_status(conn, run_id, RunStatus.RUNNING, change)
        await _update_usage(conn, run_id, waiting)
        await _write_events(conn, run_id, [waiting, change])
        return None

    # --- 汇合 ---

    async def open_calls(self, run_id: UUID) -> list[UUID]:
        """和这个 run 有关, 还没了结的委派: 它发起的, 或者它就是子 run."""
        call = agent_calls.c
        query = select(call.invocation_id).where(
            call.settled_at.is_(None), or_(call.run_id == run_id, call.child_run_id == run_id)
        )
        async with self._engine.connect() as conn:
            return list((await conn.execute(query)).scalars())

    async def due(self) -> list[UUID]:
        """补扫: 子 run 已结束, 卡住或过期, 或者已经没人等它."""
        call, asked = agent_calls.c, tool_invocations.c
        query = (
            select(call.invocation_id)
            .join_from(agent_calls, runs, runs.c.id == call.child_run_id)
            .join(tool_invocations, asked.id == call.invocation_id)
            .where(
                call.settled_at.is_(None),
                or_(
                    runs.c.status.not_in([RunStatus.QUEUED, RunStatus.RUNNING]),
                    asked.status != InvocationStatus.WAITING,
                    call.deadline_at <= func.clock_timestamp(),
                ),
            )
            .order_by(call.deadline_at)
        )
        async with self._engine.connect() as conn:
            return list((await conn.execute(query)).scalars())

    async def unwanted(self, child: UUID) -> bool:
        """这个子 run 的结果是不是已经没人要了. 在它第一次请求模型之前问, 免得白花钱."""
        call, asked = agent_calls.c, tool_invocations.c
        query = (
            select(call.invocation_id)
            .join_from(agent_calls, tool_invocations, asked.id == call.invocation_id)
            .where(
                call.child_run_id == child,
                asked.status == InvocationStatus.WAITING,
                call.deadline_at > func.clock_timestamp(),
            )
        )
        async with self._engine.connect() as conn:
            return (await conn.execute(query)).first() is None

    async def settle(self, invocation: UUID) -> Settled:
        """看一次委派走到哪了, 该记的记下. 随时可以调用, 多个进程同时调用也可以."""
        while True:
            # 证据要另外查, 不能在占着连接的事务里做. 子 run 结束后内容不会再变.
            async with self._engine.connect() as conn:
                query = (
                    select(agent_calls, runs.c.status)
                    .join_from(agent_calls, runs, runs.c.id == agent_calls.c.child_run_id)
                    .where(agent_calls.c.invocation_id == invocation)
                )
                row = (await conn.execute(query)).one_or_none()
            if row is None:
                return Settled()
            report = None
            if row.status == RunStatus.SUCCEEDED and row.settled_at is None:
                report = await self._report(row.child_run_id)
            try:
                settled = await self._settle(invocation, row.run_id, report)
            except (OperationalError, InterfaceError):
                raise
            except SQLAlchemyError as error:
                if report is None:
                    raise
                # 连接没问题, 是这份内容存不进去, 再试也一样. 主 run 要能继续.
                logger.error("could not store an answer: %s", type(error).__name__)
                report = _failed("its answer could not be stored")
                settled = await self._settle(invocation, row.run_id, report)
            if settled is not None:
                return settled
            # 它恰好在两次查询之间成功了: 再来一次, 这次带上结果.

    async def _settle(
        self, invocation: UUID, run_id: UUID, report: _Result | None
    ) -> Settled | None:
        async with self._journal.writing(run_id) as conn:
            current = await _lock_run(conn, run_id)
            query = select(agent_calls).where(agent_calls.c.invocation_id == invocation)
            call = (await conn.execute(query)).one()
            child = (
                await conn.execute(
                    select(
                        runs.c.status,
                        runs.c.status_reason,
                        runs.c.usage_json,
                        runs.c.cancel_requested,
                    )
                    .where(runs.c.id == call.child_run_id)
                    .with_for_update()
                )
            ).one()
            status = RunStatus(child.status)
            if status is RunStatus.SUCCEEDED and call.settled_at is None and report is None:
                return None
            if status.terminal and call.settled_at is None:
                usage = BudgetUsage.model_validate(child.usage_json)
                await conn.execute(
                    update(agent_calls)
                    .where(agent_calls.c.invocation_id == invocation)
                    .values(
                        tokens=usage.tokens.total,
                        cost_usd=usage.cost_usd,
                        settled_at=func.clock_timestamp(),
                    )
                )
            unneeded = None if status.terminal or child.cancel_requested else call.child_run_id
            asked = (
                (
                    await conn.execute(
                        _calls_with_response().where(tool_invocations.c.id == invocation)
                    )
                )
                .mappings()
                .one()
            )
            if current is not RunStatus.WAITING or asked["status"] != InvocationStatus.WAITING:
                return Settled(cancel=unneeded)  # 只对账, 结果不再改, 主 run 也不会复活
            over = await _is_over(conn, call, status)
            found = _outcome(call.agent, status, child.status_reason, over, report)
            if found is None:
                queued = status is RunStatus.QUEUED
                return Settled(queue=call.child_run_id if queued else None)
            result = found.result(_call_id(asked), asked["tool_name"])
            ok = result.status == "ok"
            event = _invocation_event(
                asked, InvocationStatus.SUCCEEDED if ok else InvocationStatus.FAILED, result
            )
            await _update_invocation(conn, run_id, event)
            # 失败也算: 子 Agent 读过的东西可能影响了它怎么失败.
            await _update_run(conn, run_id, tainted=True, resume_count=0)
            change = RunStatusChanged(from_status=current, to_status=RunStatus.QUEUED)
            await _change_status(conn, run_id, current, change)
            await _write_events(conn, run_id, [event, change])
        return Settled(queue=run_id, cancel=unneeded)

    async def _report(self, child: UUID) -> _Result:
        """子 Agent 的答案, 加上程序核对过的原文."""
        try:
            responses = await self._journal.responses(child, user_id=None)
            answer = parse_report(responses[-1].content if responses else "")
            if isinstance(answer, str):
                return _failed("its answer could not be used")
            passages = await self._citations.of_run(child, cited(answer.conclusion))
        except (ValueError, JournalError) as error:
            # 存下来的内容读不了, 再试也一样. 不能让主 run 一直等下去.
            logger.error("could not read the answer of run %s: %s", child, type(error).__name__)
            return _failed("its answer could not be read")
        return _compose(child, answer, {id_: p for id_, p in passages.items() if p})


def child_run_id(invocation: UUID) -> UUID:
    return uuid5(INVOCATION_NAMESPACE, f"agent:{invocation}")


@dataclass(frozen=True)
class _Taken:
    calls: int
    tokens: int
    cost_usd: Decimal


async def _taken(conn: AsyncConnection, run_id: UUID) -> _Taken:
    """主 run 已经委派出去的: 没了结的按预留算, 了结的按实际用量算."""
    call = agent_calls.c
    query = select(
        func.count(),
        func.coalesce(func.sum(call.tokens), 0),
        func.coalesce(func.sum(call.cost_usd), 0),
    ).where(call.run_id == run_id)
    calls, tokens, cost = (await conn.execute(query)).one()
    return _Taken(calls, int(tokens), Decimal(cost))


async def _is_over(conn: AsyncConnection, call: Any, status: RunStatus) -> bool:
    """看子 run 真正结束的时间, 不看什么时候发现它. 按时做完但通知晚到的, 仍然算按时."""
    at: Any = func.clock_timestamp()
    if status.terminal:
        event = run_events.c
        at = (
            select(event.created_at)
            .where(event.run_id == call.child_run_id, event.type == "run_status_changed")
            .order_by(event.seq.desc())
            .limit(1)
            .scalar_subquery()
        )
    return bool((await conn.execute(select(at > call.deadline_at))).scalar_one())


# --- 结果 ---


@dataclass(frozen=True)
class _Result:
    content: str
    data: JsonValue = None
    error: ToolErrorCode | None = None

    def result(self, call_id: str, name: str) -> ToolResult:
        return ToolResult(
            call_id=call_id,
            name=name,
            status="error" if self.error else "ok",
            content=self.content,
            data=self.data,
            error_code=self.error,
        )


def _failed(why: str, error: ToolErrorCode = ToolErrorCode.TOOL_FAILED) -> _Result:
    """``why`` 只能是程序自己的话."""
    return _Result(
        f"The other agent gave no result: {why}. Go on without it: use what you have, or look it "
        "up yourself, and tell the user what is missing.",
        error=error,
    )


def _outcome(
    agent: str, status: RunStatus, reason: str | None, over: bool, report: _Result | None
) -> _Result | None:
    """None: 还要等."""
    if over:
        return _failed("it took too long", ToolErrorCode.TIMEOUT)
    match status:
        case RunStatus.QUEUED | RunStatus.RUNNING:
            return None
        case RunStatus.SUCCEEDED:
            return report
        case RunStatus.CANCELLED:
            return _failed("it was cancelled")
        case RunStatus.FAILED:
            return _failed(_why(reason))
        case _:  # 它在等人, 而它不许等. 正常不会出现
            return _failed("it could not go on by itself")


def _why(reason: str | None) -> str:
    """原因的后半段可能是模型服务的原话, 所以只认得出的才说."""
    kind, _, detail = (reason or "").partition(":")
    if kind == StopReason.BUDGET and detail == BudgetLimit.DAILY_TOKENS:
        return "the tokens for today are used up"
    if kind == StopReason.BUDGET:
        return "it has used up what it was given"
    if kind in (StopReason.MODEL_ERROR, StopReason.RECOVERY_FAILED):
        return "the model or the server failed"
    return "it stopped without an answer"


def parse_report(text: str) -> Report | str:
    """或者哪里不对, 用程序自己的话."""
    try:
        found = Report.model_validate_json(json_in(text))
        # JSON 里的 \u0000 到这里才变成真正的 NUL, 数据库存不了.
        return Report(
            conclusion=storable(found.conclusion), gaps=tuple(storable(gap) for gap in found.gaps)
        )
    except ValueError:
        return (
            'It must be one JSON object with "conclusion", a text of at most '
            f'{_MAX_CONCLUSION_CHARS} characters that is not empty, and "gaps", a list of texts '
            "of at most 200 characters each."
        )


async def _check_report(stopping: Stopping) -> Continue | None:
    if stopping.continuations >= _CORRECTIONS:
        return None
    found = parse_report(stopping.answer)
    if isinstance(found, str):
        return Continue(f"This answer cannot be used. {found} Answer again with only that object.")
    return None


def _compose(child: UUID, report: Report, passages: Mapping[int, Passage]) -> _Result:
    """总长有上限. 放不下的证据整条去掉, 结论里对应的编号也一起去掉, 所以主 Agent 引用的都打得开."""
    gaps = [gap for gap in report.gaps if gap][:5]
    wanted = [id_ for id_ in cited(report.conclusion) if id_ in passages][:_MAX_EVIDENCE]
    own = 600  # 我们自己的话
    conclusion = with_marks(report.conclusion, set(wanted))  # 重写编号可能会变长, 所以先做
    gaps = [with_marks(gap, set(wanted)) for gap in gaps]
    given = sum(len(escaped(part)) for part in (conclusion, *gaps))
    room = MAX_RESULT_CHARS - own - given
    blocks: list[tuple[int, str, int, int]] = []
    for place, id_ in enumerate(wanted):
        passage = passages[id_]
        empty, _, _ = passage_block(id_, replace(passage, text=""))
        fits = room // (len(wanted) - place) - len(empty) - 2
        if fits < min(_MIN_EXCERPT_CHARS, len(passage.text)):
            continue
        text = passage.text[:fits]
        text = text[: fits - (len(escaped(text)) - len(text))]  # 转义会变长
        block, before, size = passage_block(id_, replace(passage, text=text))
        room -= len(block) + 2
        blocks.append((id_, block, before, size))
    kept = {id_ for id_, *_ in blocks}
    lines = [with_marks(conclusion, kept)]
    if gaps:
        lines += ["", "Not found:", *(f"- {with_marks(gap, kept)}" for gap in gaps)]
    head = (
        f"The other agent is done. {len(blocks)} passages back its conclusion and follow below."
        if blocks
        else "The other agent is done. No passage backs its conclusion, so say so to the user."
    )
    if blocks:
        head += f' Cite them like this: [c{blocks[0][0]}] for chunk="{blocks[0][0]}".'
    head += (
        " Do not search for the same things again: only look for what it did not find, if you need "
        "it."
    )
    content = f"{head}\n\n{untrusted(chr(10).join(lines), 'agent')}"
    chunks: list[JsonValue] = []
    for id_, block, before, size in blocks:
        start = len(content) + 2 + before
        content += f"\n\n{block}"
        passage = passages[id_]
        place_ = Shown(
            chunk_id=id_,
            document_id=passage.document_id,
            title=passage.title,
            headings=passage.headings,
            page=passage.page,
            start=start,
            end=start + size,
        )
        chunks.append(place_.model_dump(mode="json"))
    return _Result(content, {"run_id": str(child), "gaps": list(gaps), "chunks": chunks})


__all__ = ["Agent", "Agents", "JournalError", "Report", "Settled", "child_run_id", "parse_report"]
