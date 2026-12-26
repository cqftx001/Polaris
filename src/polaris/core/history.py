"""What a run starts with: the session's messages and its latest compaction (T2.3).

Nothing is copied into the run. It refers to its question, and the messages up to that one
never change. So a run that is continued after a crash gets the same input again.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import replace
from itertools import groupby
from typing import Any
from uuid import UUID

from sqlalchemy import ColumnElement, literal, or_, select
from sqlalchemy.ext.asyncio import AsyncConnection

from polaris.context.builder import Compacted, RunInput
from polaris.context.entries import Entry, with_call_indexes
from polaris.core.events import RunStatus
from polaris.core.loop import StopReason
from polaris.core.messages import MESSAGE_LIST, AssistantMessage, ToolMessage, UserMessage
from polaris.db import compactions, messages, run_memories, runs
from polaris.model.types import ModelErrorKind

REJECTED = f"{StopReason.MODEL_ERROR}:{ModelErrorKind.REJECTED}"

_LEFT_OUT = (
    "[Automatic note, not written by the user. A message was left out here, because the model "
    "provider rejected the request with it.{calls}]"
)
_CALLS = (
    " These tools had been called for it: {calls}. Do not call them again for the same purpose "
    "without asking the user."
)
_NO_ANSWER = AssistantMessage(content="[No answer.]")


async def load_input(conn: AsyncConnection, run_id: UUID) -> RunInput:
    memory = select(run_memories.c.block).where(run_memories.c.run_id == run_id)
    found = (await conn.execute(memory)).scalar_one_or_none()
    return replace(await _messages(conn, run_id), memory=found)


async def _messages(conn: AsyncConnection, run_id: UUID) -> RunInput:
    query = select(runs.c.session_id, runs.c.input_msg_id, runs.c.input_json)
    run = (await conn.execute(query.where(runs.c.id == run_id))).one()
    if run.input_msg_id is None:  # without a session, or a subtask, which has its own input
        given = RunInput.of(MESSAGE_LIST.validate_python(run.input_json))
        return RunInput(given.entries, await _latest(conn, runs.c.id == run_id))
    left_out = await rejected_runs(conn, run.session_id, run.input_msg_id)
    done = await _latest(
        conn,
        (runs.c.session_id == run.session_id)
        & (runs.c.input_msg_id <= run.input_msg_id)
        & runs.c.id.not_in(list(left_out)),
    )
    message = messages.c
    covered = done.covered
    rows = await conn.execute(
        select(message.id, message.run_id, message.step_no, message.content_json)
        .where(
            message.session_id == run.session_id,
            message.id <= run.input_msg_id,
            message.id > covered.msg_id,
            or_(
                literal(covered.run_id is None),
                message.run_id != covered.run_id,
                message.step_no.is_(None),
                message.step_no > covered.step_no,
            ),
        )
        .order_by(message.id)
    )
    found = rows.all()
    contents = MESSAGE_LIST.validate_python([row.content_json for row in found])
    entries = [
        Entry(content, row.id, row.run_id, row.step_no)
        for row, content in zip(found, contents, strict=True)
    ]
    return RunInput(tuple(without_rejected(with_call_indexes(entries), left_out)), done)


async def _latest(conn: AsyncConnection, of: ColumnElement[bool]) -> Compacted:
    query = select(compactions.c.state_json).join_from(compactions, runs).where(of)
    query = query.order_by(compactions.c.id.desc()).limit(1)
    stored = (await conn.execute(query)).scalar_one_or_none()
    return Compacted.model_validate(stored) if stored else Compacted()


async def rejected_runs(conn: AsyncConnection, session_id: Any, before: int) -> dict[UUID, bool]:
    """Runs whose messages the provider does not take, which would block the session.

    That is a run that ended because its request was rejected. The reason can also be in the
    unanswered runs right before it: what those added last was never sent until then. True for
    the runs that were rejected themselves.
    """
    query = (
        select(runs.c.id, runs.c.status, runs.c.status_reason)
        .where(runs.c.session_id == session_id, runs.c.input_msg_id < before)
        .order_by(runs.c.input_msg_id.desc())
    )
    found: dict[UUID, bool] = {}
    suspicious = False
    for run_id, status, reason in await conn.execute(query):
        suspicious = reason == REJECTED or (suspicious and status != RunStatus.SUCCEEDED)
        if suspicious:
            found[run_id] = reason == REJECTED
    return found


def without_rejected(entries: Sequence[Entry], left_out: Iterable[UUID]) -> list[Entry]:
    """With a short note in place of each of these runs."""
    rejected = set(left_out)
    kept: list[Entry] = []
    for run_id, group in groupby(entries, key=lambda entry: entry.run_id):
        added = list(group)
        if run_id not in rejected:
            kept += added
            continue
        # Both count as one step, so that they stay together.
        last = added[-1].msg_id
        kept.append(Entry(_note(added), last, run_id, 0))
        kept.append(Entry(_NO_ANSWER, last, run_id, 0))
    return kept


def _note(left_out: Iterable[Entry]) -> UserMessage:
    """Names the tools that were called, or the model might do something a second time. Not
    their arguments: these can be what the provider rejects."""
    done: Counter[str] = Counter()
    failed: Counter[str] = Counter()
    for entry in left_out:
        if isinstance(entry.message, ToolMessage):
            (failed if entry.message.is_error else done)[entry.message.name] += 1
    calls = []
    for name in sorted(done | failed):
        counts = [f"{done[name]} done"] if done[name] else []
        counts += [f"{failed[name]} failed or not confirmed"] if failed[name] else []
        calls.append(f"{name} ({', '.join(counts)})")
    text = _CALLS.format(calls=", ".join(calls)) if calls else ""
    return UserMessage(content=_LEFT_OUT.format(calls=text))
