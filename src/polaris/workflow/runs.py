"""How a node of a workflow gets work done: by runs of the harness (Plan.md §4.4, §14.1).

LangGraph runs a node again from its first line after a crash and after every interrupt. So
a node does nothing itself. It names a run by its place in the workflow, and the same place
always is the same run: what has been done is only read again.
"""

from __future__ import annotations

import asyncio
import itertools
import json
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from enum import StrEnum
from typing import Any
from uuid import UUID, uuid5

from langgraph.types import interrupt

from polaris.core.broadcast import Broadcaster
from polaris.core.budget import Budget, BudgetUsage
from polaris.core.events import InvocationStatus, RunStatus
from polaris.core.journal import InvocationRecord, Journal, RunRecord
from polaris.core.loop import OUT_OF_DAILY_TOKENS, StopReason
from polaris.core.messages import Message, ToolResult
from polaris.core.profiles import PROGRAM
from polaris.tools.executor import ToolErrorCode
from polaris.tools.registry import SideEffect
from polaris.workflow.program import BUDGET, ProgramCall
from polaris.workflow.state import WorkflowState, share
from polaris.workflow.status import WorkflowEnded, WorkflowStatus

# Fixed forever: with another one, workflows that go on would do their work again.
POLARIS_NS = UUID("0d6a1f4e-6c0b-4f5e-8a53-2f3a7c1b9e64")

RETRY_DELAYS_S = (10.0, 60.0)  # so at most 3 calls. Enough for a server to restart
_WAITING = {RunStatus.QUEUED, RunStatus.RUNNING}
_FOR_THE_USER = {RunStatus.PAUSED: "approve", RunStatus.NEEDS_ATTENTION: "decide"}
_TRANSIENT = {
    ToolErrorCode.TIMEOUT.value,
    ToolErrorCode.INTERNAL_ERROR.value,
    ToolErrorCode.UNAVAILABLE.value,
    ToolErrorCode.INTERRUPTED.value,  # its process died too often. Another run may do better
}


def run_id_for(thread: str, node: str, item: str, attempt: int, call: int | None = None) -> UUID:
    """``attempt`` counts what the workflow does anew on purpose, ``call`` the calls of a tool.

    As JSON and not joined by colons: "a:b" and "c" must not be the same as "a" and "b:c".
    """
    return uuid5(POLARIS_NS, json.dumps([thread, node, item, attempt, call]))


@dataclass(frozen=True)
class Subtask:
    """A place in a workflow. ``attempt`` has to come from the state of the workflow, so that
    it is the same when the node runs again."""

    thread: str
    node: str
    item: str
    user_id: str
    tainted: bool  # whether the workflow is, see WorkflowState
    attempt: int = 1
    session_id: UUID | None = None

    def run_id(self, call: int | None = None) -> UUID:
        return run_id_for(self.thread, self.node, self.item, self.attempt, call)


class StillRunning(TimeoutError):
    """The run goes on. The node can run again and wait for the same one."""


@dataclass(frozen=True)
class RunResult:
    run_id: UUID
    status: RunStatus  # SUCCEEDED, FAILED or CANCELLED
    reason: str | None
    text: str  # empty unless it succeeded
    tainted: bool
    used: dict[str, BudgetUsage]  # by run

    @property
    def state(self) -> WorkflowState:
        """For the node to return."""
        return {"tainted": self.tainted, "used": self.used}


class ToolOutcome(StrEnum):
    OK = "ok"
    FAILED = "failed"
    CANCELLED = "cancelled"  # by the user: the workflow should end


@dataclass(frozen=True)
class ToolCallResult:
    outcome: ToolOutcome
    reason: str  # an error code, or why the run ended. Empty if all is well
    transient: bool  # it failed even after all calls, but may work later
    result: ToolResult | None
    tainted: bool
    used: dict[str, BudgetUsage]  # by run. Not checked against the budget: the graph decides

    @property
    def state(self) -> WorkflowState:
        """For the node to return."""
        return {"tainted": self.tainted, "used": self.used}


# How the questions begin that are answered by a decision about a run, and not to the graph.
BY_RUN = "run:"
# And of those that ask whether to go on once there are tokens again. Every workflow can get them.
BY_QUOTA = "quota:"
GO_ON, STOP = "retry", "stop"


def ask(about: str, **details: Any) -> Any:
    """Stop the workflow until there is an answer to this question. See ``graph.resume``.

    LangGraph gives a node that runs again the earlier answers by their order, and not by their
    question. But a node may ask less than the last time, as a run has ended by now. So
    every answer says what it is about, and others are skipped. ``about`` must be another one for
    each question of the thread: with the item, and with the attempt if it can come up again.
    """
    if about.startswith((BY_RUN, BY_QUOTA)):
        raise ValueError(f"{BY_RUN!r} and {BY_QUOTA!r} are for the questions of runs")
    return _ask(about, **details)


def _ask(about: str, **details: Any) -> Any:
    while True:
        answer = interrupt({"about": about, **details})
        if isinstance(answer, dict) and answer.get("about") == about:
            return answer.get("answer")


class Runs:
    """``submit``: how the worker learns of a run. ``broadcaster`` has to be the one that the
    journal of that worker notifies."""

    def __init__(
        self,
        journal: Journal,
        broadcaster: Broadcaster,
        submit: Callable[[UUID], None],
        *,
        timeout_s: float = 1800.0,
        poll_s: float = 5.0,
        interval_s: float = 0.05,
        retry_delays_s: Sequence[float] = RETRY_DELAYS_S,
    ):
        self._journal = journal
        self._broadcaster = broadcaster
        self._submit = submit
        self._timeout_s = timeout_s
        self._poll_s = poll_s
        self._interval_s = interval_s
        self._retry_delays_s = tuple(retry_delays_s)

    async def get_or_start_run(
        self,
        run_id: UUID,
        messages: Sequence[Message],
        *,
        user_id: str,
        profile: str,
        budget: Budget,
        parent_ref: str,
        tainted: bool,
        session_id: UUID | None = None,
    ) -> RunRecord:
        """The run once it needs nobody to work on it: it has ended, or waits for the user.

        Starts it only if there is none with this id. An ended one is never started again.
        Raises IdempotencyConflict if that one had another input or profile, and StillRunning
        if it takes too long.
        """
        run, _ = await self._journal.create_run(
            run_id,
            messages,
            user_id=user_id,
            budget=budget,
            session_id=session_id,
            parent_ref=parent_ref,
            profile=profile,
            tainted=tainted,
        )
        if run.status is RunStatus.QUEUED:
            self._submit(run_id)  # also an old one: the process may have died before this
        return await self._settled(run_id)

    async def run(
        self, task: Subtask, messages: Sequence[Message], *, profile: str, budget: Budget
    ) -> RunResult:
        """Have a model work on it. If the run needs the user, the workflow waits as well.

        Also if the user has used up the tokens of the day: the work so far is worth keeping. When
        they want to go on, another run does it from the beginning, with what the earlier ones
        have left of ``budget``. If that is too little, nobody is asked.
        """
        place, left, used = task, budget, dict[str, BudgetUsage]()
        for number in itertools.count(1):
            run = await self._finished(place, None, messages, profile=profile, budget=left)
            used[str(run.id)] = run.usage
            if run.status_reason != OUT_OF_DAILY_TOKENS or run.cancel_requested:
                break
            rest = share(budget, used, 1, part=1)
            if rest is None:
                reason = StopReason.BUDGET  # its own. Tomorrow would not help
                return RunResult(run.id, run.status, reason, "", run.tainted, used)
            left = rest
            about = f"{BY_QUOTA}{task.node}:{task.item}:{task.attempt}:{number}"
            problem, options = OUT_OF_DAILY_TOKENS, [GO_ON, STOP]
            if _ask(about, kind="trouble", problem=problem, options=options) != GO_ON:
                raise WorkflowEnded(WorkflowStatus.ABORTED, "stopped")
            tainted = place.tainted or run.tainted
            place = replace(task, item=f"{task.item}#{number + 1}", tainted=tainted)
        if run.cancel_requested:
            # Also if it had its last answer at that moment. The user was told that it ends.
            reason = StopReason.CANCELLED
            return RunResult(run.id, RunStatus.CANCELLED, reason, "", run.tainted, used)
        text = ""
        if run.status is RunStatus.SUCCEEDED:
            text = (await self._journal.responses(run.id, user_id=None))[-1].content
        return RunResult(run.id, run.status, run.status_reason, text, run.tainted, used)

    async def call_tool(
        self, task: Subtask, tool: str, arguments: dict[str, Any], *, has_key: bool = False
    ) -> ToolCallResult:
        """One tool call, by a program run. Calls it again if it failed for a while only and
        that can do no harm.

        ``has_key``: the arguments have a key by which the tool knows a repeated write. Without it
        a write is called only once, also if it is ``retry_safe``: that is about the same
        invocation, and another run makes another one.

        Each call is a run of its own. As the runs are stored, the number of the call needs no
        place in the state: a node that runs again reads the first results and goes on.
        """
        message = ProgramCall(tool=tool, arguments=arguments).message()
        calls = len(self._retry_delays_s) + 1
        used: dict[str, BudgetUsage] = {}
        for number in range(1, calls + 1):
            run = await self._finished(task, number, [message], profile=PROGRAM, budget=BUDGET)
            used[str(run.id)] = run.usage
            # An error can quote what the tool has read, so the next call is tainted too.
            task = replace(task, tainted=task.tainted or run.tainted)
            invocations = await self._journal.invocations(run.id, user_id=None)
            call = invocations[0] if invocations else None
            outcome, reason, transient = _read(run, call, has_key=has_key)
            if not transient or number == calls:
                break
            assert call
            await _wait_since(call.finished_at, self._retry_delays_s[number - 1])
        return ToolCallResult(
            outcome, reason, transient, call.result if call else None, task.tainted, used
        )

    async def decided(self, stopped: Mapping[str, Any]) -> dict[str, None]:
        """The answers for ``graph.resume`` to those questions of a stopped graph that came from
        a run and are settled, even if the run waits for something else by now.

        Whoever runs a graph has to ask this each time it stops, and at the start of the server:
        the user may have decided just before the graph had stored its question, and nothing
        would wake it any more.
        """
        found: dict[str, None] = {}
        for question in stopped.get("__interrupt__", ()):
            about = question.value["about"]
            if about.startswith(BY_RUN):
                run = await self._journal.get_run(UUID(question.value["run_id"]), user_id=None)
                if run.status not in _FOR_THE_USER or await self._waits_for(run) != about:
                    found[about] = None
        return found

    async def _waits_for(self, run: RunRecord) -> str:
        """Another text for each thing that a run waits for."""
        calls = [
            f"{call.id}:{call.status}:{call.attempts}"
            for call in await self._journal.invocations(run.id, user_id=None)
            if call.status in {InvocationStatus.AWAITING_APPROVAL, InvocationStatus.UNKNOWN}
        ]
        return ":".join([f"{BY_RUN}{run.id}", *calls])

    async def _finished(
        self,
        task: Subtask,
        call: int | None,
        messages: Sequence[Message],
        *,
        profile: str,
        budget: Budget,
    ) -> RunRecord:
        """The run after it has ended. Interrupts the workflow as long as it needs the user."""
        run_id = task.run_id(call)
        while True:
            run = await self.get_or_start_run(
                run_id,
                messages,
                user_id=task.user_id,
                profile=profile,
                budget=budget,
                parent_ref=f"{task.thread}:{task.node}:{task.item}",
                tainted=task.tainted,
                session_id=task.session_id,
            )
            if run.status.terminal:
                return run
            # The answer goes to the run, by the usual ways. Here only its status counts.
            about = await self._waits_for(run)
            _ask(about, action=_FOR_THE_USER[run.status], run_id=str(run_id))

    async def _settled(self, run_id: UUID) -> RunRecord:
        clock = asyncio.get_running_loop().time
        deadline = clock() + self._timeout_s
        with self._broadcaster.reading(run_id) as wake:
            while True:
                wake.clear()  # before reading, so a write after it wakes us again
                run = await self._journal.get_run(run_id, user_id=None)
                if run.status not in _WAITING:
                    return run
                left = deadline - clock()
                if left <= 0:
                    raise StillRunning(f"run {run_id} is still {run.status}")
                try:
                    async with asyncio.timeout(min(left, self._poll_s)):
                        await wake.wait()
                        await asyncio.sleep(self._interval_s)  # a run writes many times a second
                except TimeoutError:
                    pass


def _read(
    run: RunRecord, call: InvocationRecord | None, *, has_key: bool
) -> tuple[ToolOutcome, str, bool]:
    """What became of the call (§14.8). The status of the run does not say it: a run in which
    the tool failed has succeeded, and one that ended early may have done its work."""
    if run.status is RunStatus.CANCELLED or run.cancel_requested:  # see ``Runs.run``
        return ToolOutcome.CANCELLED, run.status_reason or "", False
    if call is None or call.result is None:
        return ToolOutcome.FAILED, run.status_reason or "", False
    if call.result.status == "ok":
        return ToolOutcome.OK, "", False
    reason = call.result.error_code or call.result.status
    repeatable = call.side_effect is SideEffect.NONE or bool(call.retry_safe and has_key)
    return ToolOutcome.FAILED, reason, repeatable and reason in _TRANSIENT


async def _wait_since(finished_at: datetime | None, delay_s: float) -> None:
    """Not from now on: the node may have waited already before it was interrupted."""
    passed = (datetime.now(UTC) - finished_at).total_seconds() if finished_at else 0.0
    await asyncio.sleep(min(delay_s, max(0.0, delay_s - passed)))
