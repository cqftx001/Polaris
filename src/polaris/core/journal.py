"""The execution journal: runs, steps, tool invocations and events (Plan.md §6.1, T1.5).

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
from collections.abc import Mapping, Sequence
from typing import Any
from uuid import UUID

from pydantic import AwareDatetime, BaseModel, JsonValue
from sqlalchemy import ColumnElement, RowMapping, and_, func, insert, select, update
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.ext.asyncio import AsyncConnection, AsyncEngine

from polaris.core._base import DomainModel
from polaris.core.budget import Budget, BudgetUsage
from polaris.core.events import (
    EventPayload,
    InvocationStatus,
    ModelResponseRecorded,
    RunCreated,
    RunEvent,
    RunStatus,
    RunStatusChanged,
    TextDelta,
    TextReset,
    ToolInvocationUpdated,
)
from polaris.core.loop import EventSink, invocation_id
from polaris.core.messages import MESSAGE_LIST, Message, ToolCall, ToolResult
from polaris.core.text import storable
from polaris.db import run_events, runs, steps, tool_invocations
from polaris.tools.registry import SideEffect, ToolRegistry

_RUN_MOVES: Mapping[RunStatus, frozenset[RunStatus]] = {
    RunStatus.QUEUED: frozenset({RunStatus.RUNNING, RunStatus.CANCELLED}),
    RunStatus.RUNNING: frozenset(
        {
            RunStatus.SUCCEEDED,
            RunStatus.FAILED,
            RunStatus.CANCELLED,
            RunStatus.PAUSED,
            RunStatus.NEEDS_ATTENTION,
        }
    ),
    # Both go back through the queue once the user has decided (§14.2).
    RunStatus.PAUSED: frozenset({RunStatus.QUEUED, RunStatus.CANCELLED}),
    RunStatus.NEEDS_ATTENTION: frozenset({RunStatus.QUEUED, RunStatus.CANCELLED}),
}

# For each new invocation status, the statuses it may follow.
_INVOCATION_SOURCES: Mapping[InvocationStatus, frozenset[InvocationStatus]] = {
    InvocationStatus.AWAITING_APPROVAL: frozenset({InvocationStatus.PENDING}),
    InvocationStatus.RUNNING: frozenset(
        {InvocationStatus.PENDING, InvocationStatus.AWAITING_APPROVAL}
    ),
    InvocationStatus.SUCCEEDED: frozenset({InvocationStatus.RUNNING}),
    InvocationStatus.UNKNOWN: frozenset({InvocationStatus.RUNNING}),
    # A call can be refused before it starts, e.g. as a repeat.
    InvocationStatus.FAILED: frozenset(
        {InvocationStatus.PENDING, InvocationStatus.AWAITING_APPROVAL, InvocationStatus.RUNNING}
    ),
    InvocationStatus.DENIED: frozenset(
        {InvocationStatus.PENDING, InvocationStatus.AWAITING_APPROVAL, InvocationStatus.RUNNING}
    ),
}


class JournalError(RuntimeError):
    """The write does not fit the stored state. Nothing of it was stored."""


class RunNotFound(JournalError):
    pass


class IdempotencyConflict(JournalError):
    """The run id already exists with a different input (§14.1)."""


class RunRecord(DomainModel):
    id: UUID
    session_id: UUID | None
    user_id: str
    parent_ref: str | None
    input_hash: str
    messages: tuple[Message, ...]
    status: RunStatus
    status_reason: str | None
    version: int  # increases with every change of the run's row
    cancel_requested: bool
    budget: Budget
    usage: BudgetUsage
    tainted: bool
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
    arguments: dict[str, JsonValue]
    args_hash: str
    status: InvocationStatus
    attempts: int
    result: ToolResult | None
    started_at: AwareDatetime | None
    finished_at: AwareDatetime | None


def content_hash(value: Any) -> str:
    """SHA-256 of canonical JSON: sorted keys, no extra whitespace, UTF-8 (§14.1)."""
    text = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(text.encode()).hexdigest()


def run_input_hash(user_id: str, messages: Sequence[Message]) -> str:
    """Identifies a run's input (§14.1).

    Fields with their default value are left out, so adding a defaulted field to a
    message model later does not change the hash of the same input.
    """
    content = [
        {"role": message.role, **message.model_dump(mode="json", exclude_defaults=True)}
        for message in messages
    ]
    return content_hash(storable({"user_id": user_id, "messages": content}))


class Journal:
    def __init__(self, engine: AsyncEngine):
        self._engine = engine

    async def create_run(
        self,
        run_id: UUID,
        messages: Sequence[Message],
        *,
        user_id: str,
        budget: Budget,
        session_id: UUID | None = None,
        parent_ref: str | None = None,
        tainted: bool = False,
    ) -> tuple[RunRecord, bool]:
        """Create a QUEUED run, or return the existing one. The flag says which.

        Safe to call concurrently with the same ``run_id``: one call creates the run.
        The budget is not part of the input hash, because a workflow that replays a
        node may compute a different remaining budget for the same subtask.

        Pass ``tainted`` if the parent is tainted (§14.4). An existing run becomes
        tainted too, even a finished one: the caller will use its result in a tainted
        context. Passing False never clears it.
        """
        stored = storable(MESSAGE_LIST.dump_python(list(messages), mode="json"))
        input_hash = run_input_hash(user_id, messages)
        async with self._engine.begin() as conn:
            inserted = await conn.execute(
                pg_insert(runs)
                .values(
                    id=run_id,
                    session_id=session_id,
                    user_id=user_id,
                    parent_ref=parent_ref,
                    input_hash=input_hash,
                    input_json=stored,
                    status=RunStatus.QUEUED,
                    budget_json=_json(budget),
                    usage_json=_json(BudgetUsage()),
                    tainted=tainted,
                )
                .on_conflict_do_nothing(index_elements=[runs.c.id])
                .returning(runs.c.id)
            )
            created = inserted.first() is not None
            if created:
                await _write_events(
                    conn,
                    run_id,
                    [
                        RunCreated(input_hash=input_hash),
                        RunStatusChanged(from_status=None, to_status=RunStatus.QUEUED),
                    ],
                )
            record = await _load_run(conn, run_id)
            if record.input_hash != input_hash:
                raise IdempotencyConflict(f"run {run_id} already exists with a different input")
            if tainted and not record.tainted:
                await _update_run(conn, run_id, tainted=True)
                record = await _load_run(conn, run_id)
        return record, created

    async def set_status(self, run_id: UUID, to: RunStatus, reason: str | None = None) -> None:
        """Move a run to ``to``. Raises if its current status does not allow that.

        Only one of two concurrent callers can move a run from QUEUED to RUNNING.
        """
        async with self._engine.begin() as conn:
            current = await _lock_run(conn, run_id)
            change = RunStatusChanged(from_status=current, to_status=to, reason=storable(reason))
            await _change_status(conn, run_id, current, change)
            await _write_events(conn, run_id, [change])

    def sink(self, run_id: UUID, registry: ToolRegistry) -> EventSink:
        """The sink to pass to ``AgentLoop.run``. The run must be RUNNING.

        ``registry`` supplies the declared side effects stored with each invocation.
        """

        async def emit(*payloads: EventPayload) -> None:
            await self._append(run_id, payloads, registry)

        return emit

    async def _append(
        self, run_id: UUID, payloads: Sequence[EventPayload], registry: ToolRegistry
    ) -> None:
        if not payloads:
            return
        async with self._engine.begin() as conn:
            status = await _lock_run(conn, run_id)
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
                        for index, call in enumerate(payload.tool_calls):
                            calls[payload.step_no, index] = call
                    case ToolInvocationUpdated(status=InvocationStatus.PENDING):
                        call_or_none = calls.pop((payload.step_no, payload.call_index), None)
                        if call_or_none is None:
                            raise JournalError(
                                "a PENDING invocation needs a tool call recorded just before it"
                            )
                        await _insert_invocation(conn, run_id, payload, call_or_none, registry)
                    case ToolInvocationUpdated():
                        await _update_invocation(conn, run_id, payload)
                    case RunStatusChanged():
                        await _change_status(conn, run_id, status, payload)
                        status = payload.to_status
                    case RunCreated():
                        raise JournalError("runs are created with create_run")
                    case _:
                        pass  # streamed text lives only in the event log
                if not isinstance(payload, TextDelta | TextReset) and payload.run_usage:
                    await _update_run(conn, run_id, usage_json=_json(payload.run_usage))
            if calls:
                raise JournalError("every tool call needs a PENDING invocation in the same write")
            await _write_events(conn, run_id, payloads)

    async def request_cancel(self, run_id: UUID, *, user_id: str | None) -> bool:
        """Ask for the run to be cancelled. False if it has already ended.

        This only sets the flag. The worker running the loop passes it on (T1.7).
        """
        async with self._engine.begin() as conn:
            status = await _lock_run(conn, run_id, user_id)
            if status.terminal:
                return False
            await _update_run(conn, run_id, cancel_requested=True)
            return True

    async def mark_tainted(self, run_id: UUID) -> None:
        """Untrusted content entered the context. There is no way back (§14.4)."""
        async with self._engine.begin() as conn:
            await _lock_run(conn, run_id)
            await _update_run(conn, run_id, tainted=True)

    # Reads. ``user_id`` limits them to that user's runs: another user's run looks as
    # if it did not exist. Only internal callers (worker, recovery) may pass None.

    async def get_run(self, run_id: UUID, *, user_id: str | None) -> RunRecord:
        async with self._engine.connect() as conn:
            return await _load_run(conn, run_id, user_id)

    async def runs_with_status(self, status: RunStatus) -> list[RunRecord]:
        """Runs of all users, oldest first. For the worker, not for users (§14.2)."""
        query = select(runs).where(runs.c.status == status).order_by(runs.c.created_at, runs.c.id)
        async with self._engine.connect() as conn:
            return [_run_record(row) for row in (await conn.execute(query)).mappings()]

    async def events_after(
        self, run_id: UUID, seq: int = 0, *, user_id: str | None, limit: int = 1000
    ) -> list[RunEvent]:
        """Events with a number greater than ``seq``, in order (SSE replay, §6.6)."""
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


def _json(model: BaseModel) -> Any:
    """JSON-ready data. Goes through text so NaN and infinity become null, not bad JSON."""
    return json.loads(model.model_dump_json())


def _renamed(row: RowMapping, **names: str) -> dict[str, Any]:
    return {names.get(key, key): value for key, value in row.items()}


def _run_record(row: RowMapping) -> RunRecord:
    return RunRecord.model_validate(
        _renamed(row, input_json="messages", budget_json="budget", usage_json="usage")
    )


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


async def _lock_run(conn: AsyncConnection, run_id: UUID, user_id: str | None = None) -> RunStatus:
    query = select(runs.c.status).where(_visible(run_id, user_id)).with_for_update()
    status = (await conn.execute(query)).scalar_one_or_none()
    if status is None:
        raise RunNotFound(f"run {run_id} does not exist")
    return RunStatus(status)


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
    await _update_run(conn, run_id, status=change.to_status, status_reason=change.reason)


async def _update_run(conn: AsyncConnection, run_id: UUID, **values: Any) -> None:
    await conn.execute(
        update(runs)
        .where(runs.c.id == run_id)
        .values(version=runs.c.version + 1, updated_at=func.now(), **values)
    )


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
    arguments = storable(_json(call)["arguments"])
    await conn.execute(
        insert(tool_invocations).values(
            id=payload.invocation_id,
            run_id=run_id,
            step_no=payload.step_no,
            call_index=payload.call_index,
            tool_name=payload.tool_name,
            side_effect=tool.side_effect if tool else None,
            data_egress=tool.data_egress if tool else None,
            args_json=arguments,
            args_hash=content_hash(arguments),
            status=payload.status,
        )
    )


async def _update_invocation(
    conn: AsyncConnection, run_id: UUID, payload: ToolInvocationUpdated
) -> None:
    values: dict[str, Any] = {"status": payload.status}
    if payload.status is InvocationStatus.RUNNING:
        values["attempts"] = tool_invocations.c.attempts + 1
        values["started_at"] = func.now()
    elif payload.status is not InvocationStatus.AWAITING_APPROVAL:
        values["finished_at"] = func.now()
    if payload.result is not None:
        values["result_json"] = _json(payload.result)
    updated = await conn.execute(
        update(tool_invocations)
        .where(
            tool_invocations.c.id == payload.invocation_id,
            tool_invocations.c.run_id == run_id,
            tool_invocations.c.status.in_(_INVOCATION_SOURCES[payload.status]),
        )
        .values(values)
    )
    if updated.rowcount != 1:
        raise JournalError(
            f"invocation {payload.invocation_id} is missing or cannot become {payload.status}"
        )
