"""The execution journal: runs, steps, tool invocations and events.

``run_events`` is append-only and feeds SSE. The other tables hold the current state
that recovery (T1.6) reads. One ``append`` call is one transaction that writes both,
so they never disagree, and a model response is stored together with the tool calls
it asked for.

Every append locks the run's row first. That makes event numbers gapless and visible
in order: a reader that has seen event n never misses a later-committed smaller one.
"""

from __future__ import annotations

import hashlib
import json
import logging
from collections.abc import AsyncIterator, Awaitable, Callable, Mapping, Sequence
from contextlib import asynccontextmanager
from dataclasses import dataclass
from datetime import timedelta
from decimal import Decimal
from typing import Any
from uuid import UUID

from pydantic import AwareDatetime, BaseModel, JsonValue
from sqlalchemy import (
    ColumnElement,
    RowMapping,
    Select,
    and_,
    exists,
    func,
    insert,
    literal,
    null,
    or_,
    select,
    update,
)
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.ext.asyncio import AsyncConnection, AsyncEngine

from polaris.context.builder import Compacted, RunInput
from polaris.core._base import DomainModel
from polaris.core.budget import Budget, BudgetUsage
from polaris.core.events import (
    ContextCompacted,
    EventPayload,
    InvocationStatus,
    ModelResponseRecorded,
    RunContinued,
    RunCreated,
    RunEvent,
    RunStatus,
    RunStatusChanged,
    ToolInvocationUpdated,
)
from polaris.core.history import load_input
from polaris.core.loop import (
    EventSink,
    Progress,
    RecordedCall,
    Start,
    Started,
    StopReason,
    continue_message,
    invocation_id,
)
from polaris.core.messages import (
    MESSAGE_LIST,
    AssistantMessage,
    Message,
    ToolCall,
    ToolResult,
)
from polaris.core.profiles import CHAT
from polaris.core.text import storable
from polaris.db import (
    agent_calls,
    approvals,
    compactions,
    messages,
    run_events,
    run_memories,
    runs,
    sessions,
    steps,
    tool_invocations,
    tool_outputs,
    workflows,
)
from polaris.observability import tracing
from polaris.security import permissions
from polaris.security.permissions import ApprovalStatus, AskReason, Permission
from polaris.security.rules import rules_for
from polaris.tools.executor import ToolErrorCode
from polaris.tools.registry import SideEffect, Tool, ToolRegistry

logger = logging.getLogger(__name__)

_RUN_MOVES: Mapping[RunStatus, frozenset[RunStatus]] = {
    RunStatus.QUEUED: frozenset({RunStatus.RUNNING, RunStatus.CANCELLED}),
    RunStatus.RUNNING: frozenset(
        {
            RunStatus.SUCCEEDED,
            RunStatus.FAILED,
            RunStatus.CANCELLED,
            RunStatus.PAUSED,
            RunStatus.NEEDS_ATTENTION,
            RunStatus.WAITING,
        }
    ),
    RunStatus.WAITING: frozenset({RunStatus.QUEUED, RunStatus.CANCELLED}),
    # Both go back through the queue once the user has decided. A trial of a skill can also
    # be PAUSED until there are daily tokens again.
    RunStatus.PAUSED: frozenset({RunStatus.QUEUED, RunStatus.CANCELLED}),
    RunStatus.NEEDS_ATTENTION: frozenset({RunStatus.QUEUED, RunStatus.CANCELLED}),
}

# For each new invocation status, the statuses it may follow.
_INVOCATION_SOURCES: Mapping[InvocationStatus, frozenset[InvocationStatus]] = {
    InvocationStatus.AWAITING_APPROVAL: frozenset({InvocationStatus.PENDING}),
    # RUNNING again: recovery repeats a call that was interrupted.
    # Not from AWAITING_APPROVAL: the user's approval makes it PENDING again first.
    InvocationStatus.RUNNING: frozenset({InvocationStatus.PENDING, InvocationStatus.RUNNING}),
    InvocationStatus.WAITING: frozenset({InvocationStatus.PENDING}),
    InvocationStatus.SUCCEEDED: frozenset({InvocationStatus.RUNNING, InvocationStatus.WAITING}),
    # PENDING: the user chose to run it again, and that did not happen.
    InvocationStatus.UNKNOWN: frozenset({InvocationStatus.RUNNING, InvocationStatus.PENDING}),
    # A call can be refused before it starts, e.g. as a repeat.
    InvocationStatus.FAILED: frozenset(
        {
            InvocationStatus.PENDING,
            InvocationStatus.AWAITING_APPROVAL,
            InvocationStatus.RUNNING,
            InvocationStatus.WAITING,
        }
    ),
    InvocationStatus.DENIED: frozenset(
        {InvocationStatus.PENDING, InvocationStatus.AWAITING_APPROVAL, InvocationStatus.RUNNING}
    ),
}


class JournalError(RuntimeError):
    """The write does not fit the stored state. Nothing of it was stored."""


class RunNotFound(JournalError):
    pass


class StaleWorker(JournalError):
    """The run now belongs to a newer worker, so this one must leave it alone."""


class IdempotencyConflict(JournalError):
    """The run id already exists with a different input."""


class RunRecord(DomainModel):
    id: UUID
    session_id: UUID | None
    user_id: str
    parent_ref: str | None
    profile: str
    input_hash: str
    status: RunStatus
    status_reason: str | None
    version: int  # increases with every change of the run's row
    cancel_requested: bool
    budget: Budget
    usage: BudgetUsage
    tainted: bool
    resume_count: int
    worker_epoch: int
    created_at: AwareDatetime
    updated_at: AwareDatetime


class InvocationRecord(DomainModel):
    id: UUID
    run_id: UUID
    step_no: int
    call_index: int
    tool_name: str
    side_effect: SideEffect | None
    data_egress: bool | None
    retry_safe: bool | None
    arguments: dict[str, JsonValue]
    args_hash: str
    status: InvocationStatus
    attempts: int
    retries: int  # how often the user has decided to run it again
    result: ToolResult | None
    created_at: AwareDatetime  # when the model asked for it
    started_at: AwareDatetime | None
    finished_at: AwareDatetime | None


class PendingApproval(DomainModel):
    """A call the user has to approve before it can run."""

    invocation_id: UUID
    tool_name: str
    arguments: dict[str, JsonValue]
    reason: AskReason
    expires_at: AwareDatetime  # then it counts as denied


@dataclass(frozen=True)
class _Waiting:
    """What a waiting run waits for, and the user's options with their default note."""

    on: InvocationStatus
    options: Mapping[InvocationStatus, str]


_DECISIONS: Mapping[RunStatus, _Waiting] = {
    RunStatus.NEEDS_ATTENTION: _Waiting(
        InvocationStatus.UNKNOWN,
        {
            InvocationStatus.SUCCEEDED: "The user confirmed that the call took effect.",
            InvocationStatus.FAILED: "The user confirmed that the call did not take effect.",
            InvocationStatus.PENDING: "",
        },
    ),
    RunStatus.PAUSED: _Waiting(
        InvocationStatus.AWAITING_APPROVAL,
        {
            InvocationStatus.PENDING: "",
            InvocationStatus.DENIED: "The user did not allow this call.",
        },
    ),
}


def content_hash(value: Any) -> str:
    """SHA-256 of canonical JSON: sorted keys, no extra whitespace, UTF-8."""
    text = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(text.encode()).hexdigest()


def run_input_hash(user_id: str, messages: Sequence[Message]) -> str:
    """Identifies a run's input.

    Fields with their default value are left out, so adding a defaulted field to a
    message model later does not change the hash of the same input.
    """
    content = [
        {"role": message.role, **message.model_dump(mode="json", exclude_defaults=True)}
        for message in messages
    ]
    return content_hash(storable({"user_id": user_id, "messages": content}))


class Journal:
    """``on_write`` is called after each write to a run, e.g. to wake its SSE readers.

    It must not fail or block. It can be called without anything having changed.
    """

    def __init__(
        self,
        engine: AsyncEngine,
        on_write: Callable[[UUID], None] | None = None,
        *,
        approval_ttl: timedelta = timedelta(hours=24),
    ):
        """``approval_ttl``: how long the user can decide, and then how long a yes holds."""
        self._engine = engine
        self._approval_ttl = approval_ttl
        self._on_write = on_write
        # Shares the connections. For single queries, which need no BEGIN and ROLLBACK.
        self._autocommit = engine.execution_options(isolation_level="AUTOCOMMIT")

    @asynccontextmanager
    async def writing(self, run_id: UUID) -> AsyncIterator[AsyncConnection]:
        """A transaction that changes the run."""
        try:
            async with self._engine.begin() as conn:
                yield conn
        finally:  # also if interrupted: the commit may have gone through
            if self._on_write:
                self._on_write(run_id)

    async def create_run(
        self,
        run_id: UUID,
        messages: Sequence[Message],
        *,
        user_id: str,
        budget: Budget,
        session_id: UUID | None = None,
        parent_ref: str | None = None,
        profile: str = CHAT,
        tainted: bool = False,
    ) -> tuple[RunRecord, bool]:
        """Create a QUEUED run, or return the existing one. The flag says which.

        Safe to call concurrently with the same ``run_id``: one call creates the run.
        The budget is not part of the input hash, because a workflow that replays a
        node may compute a different remaining budget for the same subtask.

        Pass ``tainted`` if the parent is tainted. An existing run becomes
        tainted too, even a finished one: the caller will use its result in a tainted
        context. Passing False never clears it.

        A new run of a workflow that is being cancelled is cancelled from the start.
        """
        stored = storable(MESSAGE_LIST.dump_python(list(messages), mode="json"))
        input_hash = run_input_hash(user_id, messages)
        async with self.writing(run_id) as conn:
            cancelled = parent_ref is not None and await _parent_cancelled(conn, parent_ref)
            created = await insert_run(
                conn,
                run_id,
                stored,
                input_hash,
                user_id=user_id,
                budget=budget,
                session_id=session_id,
                parent_ref=parent_ref,
                profile=profile,
                tainted=tainted,
            )
            record = await _load_run(conn, run_id)
            if record.input_hash != input_hash:
                raise IdempotencyConflict(f"run {run_id} already exists with a different input")
            if record.profile != profile:  # it may have other tools
                raise IdempotencyConflict(f"run {run_id} already exists with a different profile")
            if tainted and not record.tainted:
                await _update_run(conn, run_id, tainted=True)
                record = await _load_run(conn, run_id)
            if created and cancelled:
                await _update_run(conn, run_id, cancel_requested=True)
                record = await _load_run(conn, run_id)
        return record, created

    async def set_status(self, run_id: UUID, to: RunStatus, reason: str | None = None) -> None:
        """Move a run to ``to``. Raises if its current status does not allow that.

        Only one of two concurrent callers can move a run from QUEUED to RUNNING.
        """
        async with self.writing(run_id) as conn:
            current = await _lock_run(conn, run_id)
            change = RunStatusChanged(from_status=current, to_status=to, reason=storable(reason))
            await _change_status(conn, run_id, current, change)
            await _write_events(conn, run_id, [change])

    async def claim_run(self, run_id: UUID, *, epoch: int = 0, crashed: bool = True) -> int | None:
        """Take a run for execution, if it is QUEUED or was interrupted while RUNNING.

        From now on only the worker with this ``epoch`` may write to it. ``crashed`` says
        whether a RUNNING run was interrupted by a failure, not by a proper shutdown.
        Returns how many failures there were since the run last got further, or None if
        there is nothing to do.
        """
        async with self.writing(run_id) as conn:
            current = await _lock_run(conn, run_id)
            query = select(runs.c.worker_epoch, runs.c.resume_count).where(runs.c.id == run_id)
            row = (await conn.execute(query)).one()
            if row.worker_epoch > epoch:
                raise StaleWorker(f"run {run_id} was taken over by a newer worker")
            if current is RunStatus.QUEUED:
                change = RunStatusChanged(from_status=current, to_status=RunStatus.RUNNING)
                await _change_status(conn, run_id, current, change)
                await _write_events(conn, run_id, [change])
                count = 0
            elif current is RunStatus.RUNNING:
                count = row.resume_count + crashed
            else:
                return None
            await _update_run(
                conn, run_id, worker_epoch=epoch, resume_count=count, lease_until=None
            )
            return int(count)

    async def abandon_run(self, run_id: UUID, reason: str, *, epoch: int = 0) -> RunStatus:
        """End a RUNNING run without the agent loop, answering its open tool calls.

        For runs that cannot be continued. CANCELLED if the user asked for that, else
        NEEDS_ATTENTION if a call may have had a side effect, else FAILED.
        """
        async with self.writing(run_id) as conn:
            current = await _lock_run(conn, run_id, epoch=epoch)
            events, uncertain = await _close_calls(conn, run_id, "the run could not be continued")
            final = RunStatus.NEEDS_ATTENTION if uncertain else RunStatus.FAILED
            cancelled = select(runs.c.cancel_requested).where(runs.c.id == run_id)
            if (await conn.execute(cancelled)).scalar_one():
                final = RunStatus.CANCELLED
            change = RunStatusChanged(from_status=current, to_status=final, reason=storable(reason))
            await _change_status(conn, run_id, current, change)
            await _write_events(conn, run_id, [*events, change])
        tracing.calls_closed(events)
        return final

    async def decide(
        self,
        run_id: UUID,
        invocation: UUID,
        decision: InvocationStatus,
        *,
        user_id: str,
        note: str = "",
        about: InvocationStatus = InvocationStatus.UNKNOWN,
        retries: int = 0,
    ) -> RunStatus:
        """Store the user's decision about a call the run is waiting for.

        ``about`` says which question the user has answered, so that an answer to the one
        can never count for the other:

        - UNKNOWN, a call with an unknown outcome: SUCCEEDED (it took effect), FAILED (it
          did not), or PENDING (run it again, which approves it too).
        - AWAITING_APPROVAL: PENDING (approved, so it can run) or DENIED.

        ``retries``: how often the user had decided to run an UNKNOWN call again when they saw
        it. It can come back as UNKNOWN, also without having run, and a request that arrives
        twice must not decide about both.

        ``note`` is shown to the model with the result. The run goes back to QUEUED, unless
        another call still needs a decision. The caller then gives it to the worker.
        """
        async with self.writing(run_id) as conn:
            current = await _lock_run(conn, run_id, user_id)
            waiting = _DECISIONS.get(current)
            if waiting is None or waiting.on is not about or decision not in waiting.options:
                raise JournalError(f"run {run_id} is {current} and cannot take {decision}")
            if about is InvocationStatus.AWAITING_APPROVAL:
                await self._answer_approval(conn, run_id, invocation, decision)
            else:
                query = select(tool_invocations.c.retries).where(
                    tool_invocations.c.id == invocation, tool_invocations.c.run_id == run_id
                )
                if (now := (await conn.execute(query)).scalar_one_or_none()) != retries:
                    raise JournalError(
                        f"invocation {invocation} waits for a decision after {now} retries, "
                        f"not {retries}"
                    )
            text = waiting.options[decision]
            if decision is InvocationStatus.DENIED:
                text += f" They said: {storable(note)}" if note else ""
            else:
                text = storable(note) or text
            status = await _settle(conn, run_id, current, about, invocation, decision, text)
            if about is InvocationStatus.UNKNOWN and decision is InvocationStatus.PENDING:
                await conn.execute(
                    update(tool_invocations)
                    .where(tool_invocations.c.id == invocation)
                    .values(retries=tool_invocations.c.retries + 1)
                )
                await self._save_approval(
                    conn, invocation, AskReason.RETRY, ApprovalStatus.APPROVED
                )
        tracing.decided(run_id, invocation, about, decision, status)
        return status

    async def expire_approvals(self) -> list[UUID]:
        """Deny the calls that nobody decided about in time.

        Returns the runs that can go on, for the worker. Safe to call at any time, also
        by several processes: each approval is checked again under the lock of its run.
        """
        overdue = (approvals.c.status == ApprovalStatus.PENDING) & (
            approvals.c.expires_at <= func.clock_timestamp()
        )
        query = (
            select(tool_invocations.c.run_id, approvals.c.invocation_id)
            .join_from(approvals, tool_invocations)
            .where(overdue)
            .order_by(approvals.c.expires_at)
        )
        async with self._engine.connect() as conn:
            found = (await conn.execute(query)).all()
        ready = []
        for run_id, invocation in found:
            try:
                if await self._expire(run_id, invocation, overdue) is RunStatus.QUEUED:
                    ready.append(run_id)
            except (SQLAlchemyError, OSError):
                raise
            except Exception as error:  # one unreadable run must not keep the others waiting
                # Without the text of the error, which can quote messages.
                logger.error(
                    "could not expire the approval of invocation %s: %s",
                    invocation,
                    type(error).__name__,
                )
        return ready

    async def _expire(
        self, run_id: UUID, invocation: UUID, overdue: ColumnElement[bool]
    ) -> RunStatus | None:
        async with self.writing(run_id) as conn:
            current = await _lock_run(conn, run_id)
            expired = await conn.execute(
                update(approvals)
                .where(approvals.c.invocation_id == invocation, overdue)
                .values(status=ApprovalStatus.EXPIRED)
            )
            if expired.rowcount == 0:
                return None  # decided or cancelled in the meantime
            status = await _settle(
                conn,
                run_id,
                current,
                InvocationStatus.AWAITING_APPROVAL,
                invocation,
                InvocationStatus.DENIED,
                "The user did not answer the request for approval in time.",
            )
        tracing.expired(run_id, invocation, status)
        return status

    async def _answer_approval(
        self, conn: AsyncConnection, run_id: UUID, invocation: UUID, decision: InvocationStatus
    ) -> None:
        """Raises if there is nothing to approve, or it is too late."""
        approved = decision is InvocationStatus.PENDING
        now = func.clock_timestamp()
        answered = await conn.execute(
            update(approvals)
            .where(
                approvals.c.invocation_id == invocation,
                approvals.c.status == ApprovalStatus.PENDING,
                approvals.c.expires_at > now,
                exists().where(
                    tool_invocations.c.id == approvals.c.invocation_id,
                    tool_invocations.c.run_id == run_id,
                    # What the user has seen is what the approval was asked for.
                    tool_invocations.c.args_hash == approvals.c.args_hash,
                ),
            )
            .values(
                status=ApprovalStatus.APPROVED if approved else ApprovalStatus.DENIED,
                decided_at=now,
                expires_at=now + self._approval_ttl if approved else approvals.c.expires_at,
            )
        )
        if answered.rowcount != 1:
            raise JournalError(f"invocation {invocation} has no approval to decide, or it expired")

    async def _save_approval(
        self,
        conn: AsyncConnection,
        invocation: UUID,
        reason: AskReason,
        status: ApprovalStatus,
    ) -> None:
        """For the arguments stored with the invocation. Replaces an earlier approval."""
        now = func.clock_timestamp()
        values = {
            "args_hash": select(tool_invocations.c.args_hash)
            .where(tool_invocations.c.id == invocation)
            .scalar_subquery(),
            "reason": reason,
            "status": status,
            "expires_at": now + self._approval_ttl,
            "created_at": now,
            "decided_at": null() if status is ApprovalStatus.PENDING else now,
        }
        await conn.execute(
            pg_insert(approvals)
            .values(invocation_id=invocation, **values)
            .on_conflict_do_update(index_elements=[approvals.c.invocation_id], set_=values)
        )

    def sink(self, run_id: UUID, registry: ToolRegistry, *, epoch: int = 0) -> EventSink:
        """The sink to pass to ``AgentLoop.run``. The run must be RUNNING.

        ``epoch`` is the one the run was claimed with (0 if it never was). Once another
        worker has claimed the run, every write fails, so also the one before a tool runs.

        ``registry`` supplies the declared side effects stored with each invocation.
        """

        return _Sink(self, run_id, registry, epoch)

    async def start_call(
        self,
        run_id: UUID,
        call: ToolCall,
        running: ToolInvocationUpdated,
        waiting: ToolInvocationUpdated | None,
        registry: ToolRegistry,
        epoch: int,
    ) -> Started:
        """See ``EventSink.start_call``.

        Holding the lock of the run, so its taint and its cancellation cannot change until
        the call is recorded as started, refused or waiting.
        """
        tool = registry.get(call.name)
        if tool is None:
            raise JournalError(f"there is no tool {call.name}")
        invocation = running.invocation_id
        async with self.writing(run_id) as conn:
            status = await _lock_run(conn, run_id, epoch=epoch)
            if status is not RunStatus.RUNNING:
                raise JournalError(f"run {run_id} is {status}, so it cannot start a call")
            query = select(
                runs.c.user_id,
                runs.c.tainted,
                runs.c.cancel_requested,
                runs.c.profile,
                runs.c.parent_ref,
            )
            run = (await conn.execute(query.where(runs.c.id == run_id))).one()
            if run.cancel_requested:  # a pause now would last until the user cancels again
                return Started(Start.CANCELLED)
            if tool.launcher and (
                problem := tool.launcher.objection(profile=run.profile, parent_ref=run.parent_ref)
            ):
                return Started(Start.REFUSED, problem)
            rule, prefix = await rules_for(conn, run.user_id, tool)
            verdict = permissions.decide(tool, rule, prefix=prefix, tainted=run.tainted)
            tracing.permission(verdict.permission, verdict.reason)
            if verdict.permission is Permission.DENY:
                return Started(Start.REFUSED, "The user's rules do not allow this tool.")
            if verdict.permission is Permission.ASK:
                assert verdict.reason is not None
                arguments = _stored_arguments(call)
                args_hash = content_hash(arguments)
                approved = await _approval_state(conn, invocation, args_hash)
                tracing.permission(verdict.permission, verdict.reason, approved)
                if approved is ApprovalStatus.EXPIRED:
                    return Started(Start.REFUSED, "The approval expired before the call started.")
                if approved is not ApprovalStatus.APPROVED:
                    if waiting is None:
                        return Started(
                            Start.REFUSED, "It needs an approval, and this run cannot ask for one."
                        )
                    # The user must see what would run now.
                    await conn.execute(
                        update(tool_invocations)
                        .where(tool_invocations.c.id == invocation)
                        .values(args_json=arguments, args_hash=args_hash)
                    )
                    await _update_invocation(conn, run_id, waiting)
                    await self._save_approval(
                        conn, invocation, verdict.reason, ApprovalStatus.PENDING
                    )
                    change = RunStatusChanged(
                        from_status=RunStatus.RUNNING,
                        to_status=RunStatus.PAUSED,
                        reason=f"{StopReason.APPROVAL_NEEDED}:{call.name}",
                        run_usage=waiting.run_usage,
                    )
                    await _change_status(conn, run_id, status, change)
                    await _update_usage(conn, run_id, waiting)
                    await _write_events(conn, run_id, [waiting, change])
                    return Started(Start.PAUSED)
            # When the model asked for it there may have been no such tool, or a harmless one.
            # If it writes now, it must not be repeated as if it did not. Never the other way.
            await conn.execute(
                update(tool_invocations)
                .where(
                    tool_invocations.c.id == invocation,
                    tool_invocations.c.attempts == 0,
                    or_(
                        tool_invocations.c.side_effect.is_(None),
                        literal(tool.side_effect is not SideEffect.NONE),
                    ),
                )
                .values(_declared(tool))
            )
            if tool.launcher:
                if problem := await tool.launcher.launch(conn, run_id, call, running):
                    return Started(Start.REFUSED, problem)
                return Started(Start.HANDED_OVER)
            await _update_invocation(conn, run_id, running)
            await _update_usage(conn, run_id, running)
            await _write_events(conn, run_id, [running])
            return Started(Start.STARTED)

    async def _append(
        self, run_id: UUID, payloads: Sequence[EventPayload], registry: ToolRegistry, epoch: int
    ) -> None:
        if not payloads:
            return
        tainted_by: list[UUID] = []
        async with self.writing(run_id) as conn:
            status = await _lock_run(conn, run_id, epoch=epoch)
            calls: dict[tuple[int, int], ToolCall] = {}
            for payload in payloads:
                if status is not RunStatus.RUNNING:
                    raise JournalError(
                        f"run {run_id} is {status}, so it cannot record {payload.type}"
                    )
                match payload:
                    case ModelResponseRecorded():
                        await conn.execute(
                            insert(steps).values(
                                run_id=run_id,
                                step_no=payload.step_no,
                                model_response_json=_json(payload),
                                usage_json=_json(payload.usage),
                            )
                        )
                        await _update_run(conn, run_id, resume_count=0)  # it got further
                        for index, call in enumerate(payload.tool_calls):
                            calls[payload.step_no, index] = call
                    case ToolInvocationUpdated(status=InvocationStatus.PENDING):
                        call_or_none = calls.pop((payload.step_no, payload.call_index), None)
                        if call_or_none is None:
                            raise JournalError(
                                "a PENDING invocation needs a tool call recorded just before it"
                            )
                        await _insert_invocation(conn, run_id, payload, call_or_none, registry)
                    case ToolInvocationUpdated(
                        status=InvocationStatus.RUNNING
                        | InvocationStatus.AWAITING_APPROVAL
                        | InvocationStatus.WAITING
                    ):
                        raise JournalError("only start_call can start a call or ask about it")
                    case ToolInvocationUpdated():
                        ran = await _update_invocation(conn, run_id, payload)
                        if payload.result is not None:
                            await _update_run(conn, run_id, resume_count=0)
                            # Also if it failed: an error can quote what the tool has read.
                            tool = registry.get(payload.tool_name)
                            if ran and (
                                tool is None or tool.untrusted_output or payload.result.tainted
                            ):
                                await _update_run(conn, run_id, tainted=True)
                                tainted_by.append(payload.invocation_id)
                    case RunContinued():
                        await _store_continuation(conn, run_id, payload)
                    case RunStatusChanged():
                        await _change_status(conn, run_id, status, payload)
                        status = payload.to_status
                    case ContextCompacted():
                        raise JournalError("only ``compacted`` can store a compaction")
                    case RunCreated():
                        raise JournalError("runs are created with create_run")
                    case _:
                        pass  # streamed text lives only in the event log
                await _update_usage(conn, run_id, payload)
            if calls:
                raise JournalError("every tool call needs a PENDING invocation in the same write")
            await _write_events(conn, run_id, payloads)
        for invocation in tainted_by:
            tracing.tainted(invocation)

    async def _compacted(
        self, run_id: UUID, event: ContextCompacted, compacted: Compacted, epoch: int
    ) -> None:
        async with self.writing(run_id) as conn:
            status = await _lock_run(conn, run_id, epoch=epoch)
            if status is not RunStatus.RUNNING:
                raise JournalError(f"run {run_id} is {status}, so it cannot be compacted")
            await conn.execute(
                insert(compactions).values(
                    run_id=run_id, step_no=event.step_no, state_json=storable(_json(compacted))
                )
            )
            await _update_usage(conn, run_id, event)
            await _write_events(conn, run_id, [event])

    async def save_memories(
        self,
        run_id: UUID,
        block: str,
        items: Sequence[BaseModel],
        *,
        tainted: bool,
        epoch: int,
        holds: Callable[[AsyncConnection], Awaitable[bool]] | None = None,
    ) -> bool:
        """What the run is told from the memory, before its first model call (T3.4).

        False, and nothing is stored, if it does not hold any more."""
        async with self.writing(run_id) as conn:
            status = await _lock_run(conn, run_id, epoch=epoch)
            if status is not RunStatus.RUNNING:
                raise JournalError(f"run {run_id} is {status}, so it cannot recall anything")
            if holds and not await holds(conn):
                return False
            stored = storable([_json(item) for item in items])
            values = {"run_id": run_id, "block": storable(block), "items_json": stored}
            await conn.execute(insert(run_memories).values(values))
            if tainted:
                await _update_run(conn, run_id, tainted=True)
        return True

    async def request_cancel(self, run_id: UUID, *, user_id: str | None) -> bool:
        """Ask for the run to be cancelled. False if it has already ended.

        A RUNNING run only gets a flag, which the worker passes on to the loop. Any other
        run has nobody working on it, so it ends here. That includes one that waits for
        a decision of the user: cancelling is one. A call with an unknown outcome stays
        recorded as unknown.
        """
        async with self.writing(run_id) as conn:
            status = await _lock_run(conn, run_id, user_id)
            if status.terminal:
                return False
            await _update_run(conn, run_id, cancel_requested=True)
            events: list[EventPayload] = []
            if status is not RunStatus.RUNNING:
                events, _ = await _close_calls(conn, run_id, "the run was cancelled")
                change = RunStatusChanged(
                    from_status=status,
                    to_status=RunStatus.CANCELLED,
                    reason=StopReason.CANCELLED,
                )
                await _change_status(conn, run_id, status, change)
                await _write_events(conn, run_id, [*events, change])
                status = RunStatus.CANCELLED
        tracing.cancel_requested(run_id, status, events)
        return True

    async def mark_tainted(self, run_id: UUID) -> None:
        """Untrusted content entered the context. There is no way back.

        Raises if the run has ended: the session's next run may have read its history.
        """
        async with self.writing(run_id) as conn:
            if (await _lock_run(conn, run_id)).terminal:
                raise JournalError(f"run {run_id} has ended, so its context cannot change")
            await _update_run(conn, run_id, tainted=True)

    # Reads. ``user_id`` limits them to that user's runs: another user's run looks as
    # if it did not exist. Only internal callers (worker, recovery) may pass None.

    async def get_run(self, run_id: UUID, *, user_id: str | None) -> RunRecord:
        async with self._engine.connect() as conn:
            return await _load_run(conn, run_id, user_id)

    async def run_input(self, run_id: UUID) -> RunInput:
        """What to start or continue the run with. For the worker, not for users."""
        async with self._engine.connect() as conn:
            return await load_input(conn, run_id)

    async def runs_with_status(self, status: RunStatus) -> list[RunRecord]:
        """Runs of all users, oldest first. For the worker, not for users."""
        query = select(runs).where(runs.c.status == status).order_by(runs.c.created_at, runs.c.id)
        async with self._engine.connect() as conn:
            return [_run_record(row) for row in (await conn.execute(query)).mappings()]

    async def unfinished_runs(self) -> list[tuple[UUID, RunStatus, int]]:
        """QUEUED and RUNNING runs of all users, oldest first, for the worker's start.

        Only ids, states and resume counts, so that one unreadable run cannot block the
        others.
        """
        query = (
            select(runs.c.id, runs.c.status, runs.c.resume_count)
            .where(runs.c.status.in_([RunStatus.QUEUED, RunStatus.RUNNING]))
            .order_by(runs.c.created_at, runs.c.id)
        )
        async with self._engine.connect() as conn:
            rows = (await conn.execute(query)).all()
        return [(row.id, RunStatus(row.status), row.resume_count) for row in rows]

    async def queued_runs(self) -> list[UUID]:
        """QUEUED runs of all users, oldest first."""
        query = select(runs.c.id).where(runs.c.status == RunStatus.QUEUED)
        async with self._engine.connect() as conn:
            return list((await conn.execute(query.order_by(runs.c.created_at))).scalars())

    async def pending_approvals(
        self, run_id: UUID, *, user_id: str | None
    ) -> list[PendingApproval]:
        """What the user has to approve before the run can go on. Empty unless it is PAUSED."""
        call = tool_invocations.c
        query = (
            select(
                call.id.label("invocation_id"),
                call.tool_name,
                call.args_json.label("arguments"),
                approvals.c.reason,
                approvals.c.expires_at,
            )
            .join_from(tool_invocations, approvals)
            .where(call.run_id == run_id, approvals.c.status == ApprovalStatus.PENDING)
            .order_by(call.step_no, call.call_index)
        )
        async with self._engine.connect() as conn:
            await _check_visible(conn, run_id, user_id)
            rows = (await conn.execute(query)).mappings().all()
        return [PendingApproval.model_validate(dict(row)) for row in rows]

    async def progress(self, run_id: UUID) -> Progress:
        """What the agent loop needs to continue the run."""
        event = run_events.c
        after_reset = (
            select(func.coalesce(func.max(event.seq), 0))
            .where(event.run_id == run_id, event.type.in_(["model_response", "text_reset"]))
            .scalar_subquery()
        )
        partial_text = select(
            exists().where(
                event.run_id == run_id, event.type == "text_delta", event.seq > after_reset
            )
        )
        async with self._engine.connect() as conn:
            partial = (await conn.execute(partial_text)).scalar_one()
            continued = (
                await conn.execute(
                    select(steps.c.step_no, steps.c.continue_message).where(
                        steps.c.run_id == run_id, steps.c.continue_message.is_not(None)
                    )
                )
            ).all()
            handed = agent_calls.c
            taken = select(handed.invocation_id, handed.tokens, handed.cost_usd)
            agents = (await conn.execute(taken.where(handed.run_id == run_id))).all()
        by_agent = {row.invocation_id for row in agents}
        return Progress(
            responses=tuple(await self.responses(run_id, user_id=None)),
            calls={
                (i.step_no, i.call_index): RecordedCall(
                    status=i.status,
                    attempts=i.attempts,
                    side_effect=i.side_effect,
                    retry_safe=i.retry_safe,
                    result=i.result,
                    handed_over=i.id in by_agent,
                )
                for i in await self.invocations(run_id, user_id=None)
            },
            usage=(await self.get_run(run_id, user_id=None)).usage,
            continued={row.step_no: row.continue_message for row in continued},
            partial_text=partial,
            agent_tokens=sum(row.tokens for row in agents),
            agent_cost_usd=sum((row.cost_usd for row in agents), Decimal(0)),
        )

    async def events_after(
        self, run_id: UUID, seq: int = 0, *, user_id: str | None, limit: int = 1000
    ) -> list[RunEvent]:
        """Events with a number greater than ``seq``, in order (SSE replay)."""
        query = (
            select(run_events)
            .where(run_events.c.run_id == run_id, run_events.c.seq > seq)
            .order_by(run_events.c.seq)
            .limit(limit)
        )
        async with self._engine.connect() as conn:
            await _check_visible(conn, run_id, user_id)
            rows = (await conn.execute(query)).mappings().all()
        return [
            RunEvent(
                run_id=row["run_id"],
                seq=row["seq"],
                created_at=row["created_at"],
                payload=row["payload_json"],
            )
            for row in rows
        ]

    async def events_page(
        self, run_id: UUID, seq: int, *, user_id: str | None, limit: int
    ) -> tuple[RunStatus, list[RunEvent]]:
        """Like ``events_after``, with the run's status.

        One query, so both are from the same moment: unless the limit cut the page off,
        its last event is the newest one, and the status is the one after that event.
        """
        event = run_events.c
        query = (
            select(runs.c.status, event.seq, event.created_at, event.payload_json)
            .outerjoin_from(runs, run_events, and_(event.run_id == runs.c.id, event.seq > seq))
            .where(_visible(run_id, user_id))
            .order_by(event.seq)
            .limit(limit)
        )
        async with self._autocommit.connect() as conn:
            rows = (await conn.execute(query)).all()
        if not rows:
            raise RunNotFound(f"run {run_id} does not exist")
        return RunStatus(rows[0].status), [
            RunEvent(
                run_id=run_id, seq=row.seq, created_at=row.created_at, payload=row.payload_json
            )
            for row in rows
            if row.seq is not None
        ]

    async def last_seq(self, run_id: UUID, *, user_id: str | None) -> int:
        query = select(func.max(run_events.c.seq)).where(run_events.c.run_id == run_id)
        async with self._engine.connect() as conn:
            await _check_visible(conn, run_id, user_id)
            return (await conn.execute(query)).scalar_one() or 0

    async def responses(self, run_id: UUID, *, user_id: str | None) -> list[ModelResponseRecorded]:
        """The stored model responses, in step order."""
        query = (
            select(steps.c.model_response_json)
            .where(steps.c.run_id == run_id)
            .order_by(steps.c.step_no)
        )
        async with self._engine.connect() as conn:
            await _check_visible(conn, run_id, user_id)
            rows = (await conn.execute(query)).scalars().all()
        return [ModelResponseRecorded.model_validate(row) for row in rows]

    async def invocations(self, run_id: UUID, *, user_id: str | None) -> list[InvocationRecord]:
        """All tool invocations of the run, in the order the model asked for them."""
        query = (
            select(tool_invocations)
            .where(tool_invocations.c.run_id == run_id)
            .order_by(tool_invocations.c.step_no, tool_invocations.c.call_index)
        )
        async with self._engine.connect() as conn:
            await _check_visible(conn, run_id, user_id)
            rows = (await conn.execute(query)).mappings().all()
        return [
            InvocationRecord.model_validate(
                _renamed(row, args_json="arguments", result_json="result")
            )
            for row in rows
        ]


class _Sink:
    """What the agent loop of one run writes to."""

    def __init__(self, journal: Journal, run_id: UUID, registry: ToolRegistry, epoch: int):
        self._journal = journal
        self._run_id = run_id
        self._registry = registry
        self._epoch = epoch

    async def __call__(self, *payloads: EventPayload) -> None:
        await self._journal._append(self._run_id, payloads, self._registry, self._epoch)

    async def start_call(
        self,
        call: ToolCall,
        running: ToolInvocationUpdated,
        waiting: ToolInvocationUpdated | None,
    ) -> Started:
        return await self._journal.start_call(
            self._run_id, call, running, waiting, self._registry, self._epoch
        )

    async def compacted(self, event: ContextCompacted, compacted: Compacted) -> None:
        await self._journal._compacted(self._run_id, event, compacted, self._epoch)


async def insert_run(
    conn: AsyncConnection,
    run_id: UUID,
    stored_input: Any | None,
    input_hash: str,
    *,
    user_id: str,
    budget: Budget,
    session_id: UUID | None = None,
    parent_ref: str | None = None,
    profile: str,
    tainted: bool = False,
) -> bool:
    """Insert a QUEUED run with its first events. False if the id is already taken."""
    inserted = await conn.execute(
        pg_insert(runs)
        .values(
            id=run_id,
            session_id=session_id,
            user_id=user_id,
            parent_ref=parent_ref,
            profile=profile,
            input_hash=input_hash,
            input_json=stored_input,
            status=RunStatus.QUEUED,
            budget_json=_json(budget),
            usage_json=_json(BudgetUsage()),
            tainted=tainted,
        )
        .on_conflict_do_nothing(index_elements=[runs.c.id])
        .returning(runs.c.id)
    )
    if inserted.first() is None:
        return False
    created = RunCreated(input_hash=input_hash)
    queued = RunStatusChanged(from_status=None, to_status=RunStatus.QUEUED)
    await _write_events(conn, run_id, [created, queued])
    return True


def _json(model: BaseModel) -> Any:
    """JSON-ready data. Goes through text so NaN and infinity become null, not bad JSON."""
    return json.loads(model.model_dump_json())


def _renamed(row: RowMapping, **names: str) -> dict[str, Any]:
    return {names.get(key, key): value for key, value in row.items()}


def _run_record(row: RowMapping) -> RunRecord:
    # What the run starts with is not part of it: see ``run_input``.
    known = {name: value for name, value in row.items() if not name.startswith("input_")}
    known.pop("lease_until", None)  # scheduler metadata, not part of the API
    known["input_hash"] = row["input_hash"]
    known["budget"] = known.pop("budget_json")
    known["usage"] = known.pop("usage_json")
    return RunRecord.model_validate(known)


def _visible(run_id: UUID, user_id: str | None) -> ColumnElement[bool]:
    return (
        runs.c.id == run_id
        if user_id is None
        else and_(runs.c.id == run_id, runs.c.user_id == user_id)
    )


async def _load_run(conn: AsyncConnection, run_id: UUID, user_id: str | None = None) -> RunRecord:
    row = (await conn.execute(select(runs).where(_visible(run_id, user_id)))).mappings().first()
    if row is None:
        raise RunNotFound(f"run {run_id} does not exist")
    return _run_record(row)


async def _check_visible(conn: AsyncConnection, run_id: UUID, user_id: str | None) -> None:
    query = select(runs.c.id).where(_visible(run_id, user_id))
    if (await conn.execute(query)).first() is None:
        raise RunNotFound(f"run {run_id} does not exist")


async def _lock_run(
    conn: AsyncConnection, run_id: UUID, user_id: str | None = None, *, epoch: int | None = None
) -> RunStatus:
    """``epoch``: also check that the run still belongs to that worker."""
    query = (
        select(runs.c.status, runs.c.worker_epoch, runs.c.lease_until)
        .where(_visible(run_id, user_id))
        .with_for_update()
    )
    row = (await conn.execute(query)).one_or_none()
    if row is None:
        raise RunNotFound(f"run {run_id} does not exist")
    if epoch is not None and row.worker_epoch != epoch:
        raise StaleWorker(f"run {run_id} belongs to worker {row.worker_epoch}, not {epoch}")
    # Check after acquiring the row lock, even if nobody has taken over yet.
    if (
        epoch is not None
        and row.lease_until is not None
        and row.lease_until <= await conn.scalar(select(func.clock_timestamp()))
    ):
        raise StaleWorker(f"run {run_id} lease expired")
    return RunStatus(row.status)


def _calls_with_response() -> Select[Any]:
    return select(tool_invocations, steps.c.model_response_json).join_from(tool_invocations, steps)


def _call_id(row: RowMapping) -> str:
    """The id the model gave the call. Only its response has it."""
    return str(row["model_response_json"]["tool_calls"][row["call_index"]]["id"])


async def _parent_cancelled(conn: AsyncConnection, parent_ref: str) -> bool:
    """Whether the workflow of ``parent_ref`` ("workflow:node:item") should end. A request that
    comes now waits for this transaction, and then finds the run."""
    try:
        workflow_id = UUID(parent_ref.partition(":")[0])
    except ValueError:
        return False
    query = select(workflows.c.cancel_requested).where(workflows.c.id == workflow_id)
    return bool((await conn.execute(query.with_for_update(read=True))).scalar())


async def _write_events(
    conn: AsyncConnection, run_id: UUID, payloads: Sequence[EventPayload]
) -> None:
    """The caller holds the lock on the run's row, so no one else takes these numbers."""
    query = select(func.coalesce(func.max(run_events.c.seq), 0)).where(
        run_events.c.run_id == run_id
    )
    last = (await conn.execute(query)).scalar_one()
    await conn.execute(
        insert(run_events),
        [
            {"run_id": run_id, "seq": seq, "type": payload.type, "payload_json": _json(payload)}
            for seq, payload in enumerate(payloads, start=last + 1)
        ],
    )


async def _change_status(
    conn: AsyncConnection, run_id: UUID, current: RunStatus, change: RunStatusChanged
) -> None:
    allowed = _RUN_MOVES.get(current, frozenset())
    if change.from_status is not current or change.to_status not in allowed:
        raise JournalError(
            f"run {run_id} is {current}, so it cannot go from "
            f"{change.from_status} to {change.to_status}"
        )
    await _update_run(
        conn, run_id, status=change.to_status, status_reason=change.reason, lease_until=None
    )
    if change.to_status.terminal:
        await _add_to_session(conn, run_id, change)


async def _update_run(conn: AsyncConnection, run_id: UUID, **values: Any) -> None:
    await conn.execute(
        update(runs)
        .where(runs.c.id == run_id)
        .values(version=runs.c.version + 1, updated_at=func.now(), **values)
    )


def _stored_arguments(call: ToolCall) -> Any:
    return storable(_json(call)["arguments"])


async def _approval_state(
    conn: AsyncConnection, invocation: UUID, args_hash: str
) -> ApprovalStatus | None:
    """What the approval is worth now, for these arguments. None if it is for others.

    The deadline is for the start of the call. Recovery can still repeat one that was
    interrupted.
    """
    over = (approvals.c.expires_at <= func.clock_timestamp()) & (
        tool_invocations.c.status != InvocationStatus.RUNNING
    )
    query = (
        select(approvals.c.status, over.label("over"))
        .join_from(approvals, tool_invocations)
        .where(approvals.c.invocation_id == invocation, approvals.c.args_hash == args_hash)
    )
    row = (await conn.execute(query)).one_or_none()
    if row is None:
        return None
    if row.status != ApprovalStatus.APPROVED or not row.over:
        return ApprovalStatus(row.status)
    await conn.execute(
        update(approvals)
        .where(approvals.c.invocation_id == invocation)
        .values(status=ApprovalStatus.EXPIRED)
    )
    return ApprovalStatus.EXPIRED


async def _settle(
    conn: AsyncConnection,
    run_id: UUID,
    current: RunStatus,
    about: InvocationStatus,
    invocation: UUID,
    decision: InvocationStatus,
    text: str,
) -> RunStatus:
    """Store what became of a call the run waits for. QUEUED if it was the last one."""
    table = tool_invocations.c
    query = _calls_with_response().where(table.run_id == run_id, table.status == about)
    open_calls = (await conn.execute(query)).mappings().all()
    row = next((row for row in open_calls if row["id"] == invocation), None)
    if row is None:
        raise JournalError(f"invocation {invocation} is not waiting for a decision")
    result = None
    if decision is InvocationStatus.DENIED:
        result = ToolResult(
            call_id=_call_id(row), name=row["tool_name"], status="denied", content=text
        )
    elif decision is not InvocationStatus.PENDING:
        ok = decision is InvocationStatus.SUCCEEDED
        result = ToolResult(
            call_id=_call_id(row),
            name=row["tool_name"],
            status="ok" if ok else "error",
            content=text,
            error_code=None if ok else ToolErrorCode.TOOL_FAILED,
        )
    await conn.execute(
        update(tool_invocations)
        .where(table.id == invocation)
        .values(
            status=decision,
            result_json=_json(result) if result else null(),
            finished_at=func.now() if result else None,
        )
    )
    events: list[EventPayload] = [_invocation_event(row, decision, result)]
    if len(open_calls) == 1:
        change = RunStatusChanged(from_status=current, to_status=RunStatus.QUEUED)
        await _change_status(conn, run_id, current, change)
        await _update_run(conn, run_id, resume_count=0)
        events.append(change)
        current = RunStatus.QUEUED
    await _write_events(conn, run_id, events)
    return current


async def _update_usage(conn: AsyncConnection, run_id: UUID, payload: EventPayload) -> None:
    usage = getattr(payload, "run_usage", None)
    if usage is not None:
        await _update_run(conn, run_id, usage_json=_json(usage))


async def _store_continuation(conn: AsyncConnection, run_id: UUID, payload: RunContinued) -> None:
    stored = await conn.execute(
        update(steps)
        .where(
            steps.c.run_id == run_id,
            steps.c.step_no == payload.step_no,
            steps.c.continue_message.is_(None),
        )
        .values(continue_message=payload.message)
    )
    if stored.rowcount != 1:
        raise JournalError(f"step {payload.step_no} is missing or was continued already")


def _declared(tool: Tool[Any] | None) -> dict[str, Any]:
    names = ("side_effect", "data_egress", "retry_safe")
    return {name: getattr(tool, name, None) for name in names}


async def _insert_invocation(
    conn: AsyncConnection,
    run_id: UUID,
    payload: ToolInvocationUpdated,
    call: ToolCall,
    registry: ToolRegistry,
) -> None:
    expected = invocation_id(run_id, payload.step_no, payload.call_index)
    if payload.invocation_id != expected or payload.tool_name != call.name:
        raise JournalError(f"invocation {payload.invocation_id} does not match its tool call")
    tool = registry.get(call.name)
    arguments = _stored_arguments(call)
    await conn.execute(
        insert(tool_invocations).values(
            id=payload.invocation_id,
            run_id=run_id,
            step_no=payload.step_no,
            call_index=payload.call_index,
            tool_name=payload.tool_name,
            **_declared(tool),
            args_json=arguments,
            args_hash=content_hash(arguments),
            status=payload.status,
        )
    )


async def _close_calls(
    conn: AsyncConnection, run_id: UUID, why: str
) -> tuple[list[EventPayload], bool]:
    """Answer the open tool calls of a run that ends without the agent loop.

    Returns the events, and whether one of the calls may have had a side effect.
    """
    open_calls = await conn.execute(
        _calls_with_response()
        .where(tool_invocations.c.run_id == run_id, tool_invocations.c.finished_at.is_(None))
        .order_by(tool_invocations.c.step_no, tool_invocations.c.call_index)
    )
    events: list[EventPayload] = []
    uncertain = False
    for row in open_calls.mappings().all():
        status, code = InvocationStatus.FAILED, ToolErrorCode.NOT_EXECUTED
        message = f"Not executed: {why}."
        if row["attempts"]:
            code = ToolErrorCode.INTERRUPTED
            message = "The tool was started, but its result is unknown."
            if row["side_effect"] not in {None, SideEffect.NONE}:
                status, code = InvocationStatus.UNKNOWN, ToolErrorCode.OUTCOME_UNKNOWN
                message += " It may already have taken effect."
                uncertain = True
        result = ToolResult(
            call_id=_call_id(row),
            name=row["tool_name"],
            status="error",
            content=message,
            error_code=code,
        )
        event = _invocation_event(row, status, result)
        await _update_invocation(conn, run_id, event)
        events.append(event)
        await conn.execute(
            update(approvals)
            .where(
                approvals.c.invocation_id == row["id"],
                approvals.c.status == ApprovalStatus.PENDING,
            )
            .values(status=ApprovalStatus.CANCELLED)
        )
    return events, uncertain


async def _add_to_session(conn: AsyncConnection, run_id: UUID, change: RunStatusChanged) -> None:
    """Add what a run produced to its session, in the transaction that ends the run.

    A run ends once, so this happens exactly once. The history must stay valid for
    providers, whatever ended the run: every tool call in it has an answer by now, and
    if the model gave no final answer, a note takes its place. Without it two user
    messages would follow each other, which some providers reject, and the model would
    not know why its last question went unanswered.

    Subtasks of a workflow (``parent_ref``) are not part of the conversation.
    """
    query = select(runs.c.session_id, runs.c.parent_ref).where(runs.c.id == run_id)
    run = (await conn.execute(query)).one()
    if run.session_id is None or run.parent_ref is not None:
        return
    try:
        produced = await _produced_messages(conn, run_id)
    except ValueError:  # stored data that cannot be read must not keep the run from ending
        logger.exception("run %s: its messages are not added to the session", run_id)
        produced = []
    last = produced[-1][0] if produced else None
    if not isinstance(last, AssistantMessage) or last.tool_calls:
        reason = change.reason or change.to_status.value
        note = AssistantMessage(content=f"[No answer. The run ended early: {reason}]")
        produced.append((note, None))
    await conn.execute(
        insert(messages),
        [
            {
                "session_id": run.session_id,
                "run_id": run_id,
                "role": message.role,
                "content_json": storable(_json(message)),
                "step_no": step_no,
            }
            for message, step_no in produced
        ],
    )
    await conn.execute(
        update(sessions).where(sessions.c.id == run.session_id).values(last_active_at=func.now())
    )


async def _produced_messages(
    conn: AsyncConnection, run_id: UUID
) -> list[tuple[Message, int | None]]:
    """The messages the run added to its input, as the agent loop had them, with their steps."""
    query = select(steps.c.step_no, steps.c.model_response_json, steps.c.continue_message).where(
        steps.c.run_id == run_id
    )
    responses = (await conn.execute(query.order_by(steps.c.step_no))).all()
    calls = tool_invocations.c
    answers = select(calls.step_no, calls.result_json).where(calls.run_id == run_id)
    results: dict[int, list[ToolResult]] = {}
    for step_no, result in await conn.execute(answers.order_by(calls.step_no, calls.call_index)):
        results.setdefault(step_no, []).append(ToolResult.model_validate(result))
    produced: list[tuple[Message, int | None]] = []
    for step_no, stored, continued in responses:
        response = ModelResponseRecorded.model_validate(stored)
        if response.content or response.tool_calls:
            message = AssistantMessage(content=response.content, tool_calls=response.tool_calls)
            produced.append((message, step_no))
        produced.extend((result.to_message(), step_no) for result in results.get(step_no, []))
        if continued is not None:
            produced.append((continue_message(continued), step_no))
    return produced


def _invocation_event(
    row: RowMapping, status: InvocationStatus, result: ToolResult | None
) -> ToolInvocationUpdated:
    return ToolInvocationUpdated(
        invocation_id=row["id"],
        step_no=row["step_no"],
        call_index=row["call_index"],
        tool_name=row["tool_name"],
        status=status,
        result=result,
    )


async def _update_invocation(
    conn: AsyncConnection, run_id: UUID, payload: ToolInvocationUpdated
) -> bool:
    """Returns whether the tool was ever started."""
    values: dict[str, Any] = {"status": payload.status}
    if payload.status in {InvocationStatus.RUNNING, InvocationStatus.WAITING}:
        values["attempts"] = tool_invocations.c.attempts + 1
        values["started_at"] = func.now()
    elif payload.status is not InvocationStatus.AWAITING_APPROVAL:
        values["finished_at"] = func.now()
    result = payload.result
    if result is not None:
        values["result_json"] = _json(result)
    updated = await conn.execute(
        update(tool_invocations)
        .where(
            tool_invocations.c.id == payload.invocation_id,
            tool_invocations.c.run_id == run_id,
            tool_invocations.c.status.in_(_INVOCATION_SOURCES[payload.status]),
            # Without an attempt, the outcome is known: nothing happened.
            tool_invocations.c.attempts >= int(payload.status is InvocationStatus.UNKNOWN),
        )
        .values(values)
        .returning(tool_invocations.c.attempts)
    )
    attempts = updated.scalar_one_or_none()
    if attempts is None:
        raise JournalError(
            f"invocation {payload.invocation_id} is missing or cannot become {payload.status}"
        )
    if result is not None and result.full_content is not None:
        full = {"invocation_id": payload.invocation_id, "content": result.full_content}
        await conn.execute(insert(tool_outputs).values(full))
    return bool(attempts)
