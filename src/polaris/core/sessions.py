"""Sessions: conversations of a user, made of runs (Plan.md §7, T1.7).

A run gets the session's messages plus the user's new one as its input (see
``core.history``). That message is stored together with the run. What the run adds is stored
in the transaction that ends it (see ``journal._add_to_session``), so the history never holds
half a run.

Every method takes the ``user_id``. Another user's session looks as if it did not exist.
"""

from __future__ import annotations

import json
from contextlib import nullcontext
from typing import Any
from uuid import UUID, uuid4, uuid5

from pydantic import AwareDatetime
from sqlalchemy import RowMapping, exists, func, insert, select, update
from sqlalchemy.ext.asyncio import AsyncConnection, AsyncEngine

from polaris.core._base import DomainModel
from polaris.core.budget import Budget
from polaris.core.events import RunStatus
from polaris.core.journal import IdempotencyConflict, Journal, content_hash, insert_run
from polaris.core.messages import Message, UserMessage
from polaris.core.profiles import CHAT
from polaris.core.text import storable
from polaris.db import messages, runs, sessions

# Fixed forever: changing it would let a repeated request start a second run.
RUN_NAMESPACE = UUID("0f6b1c52-7d0e-4c39-8a55-2f7f0b8f6e10")

_TITLE_CHARS = 60
_TERMINAL = [status for status in RunStatus if status.terminal]


class QueueFull(RuntimeError):
    pass


class SessionNotFound(LookupError):
    pass


class SessionBusy(RuntimeError):
    """The session already has a run that has not ended."""

    def __init__(self, run_id: UUID):
        super().__init__(f"run {run_id} has not ended")
        self.run_id = run_id


class SessionRecord(DomainModel):
    id: UUID
    title: str | None
    active_run_id: UUID | None  # the run that has not ended yet
    closed_at: AwareDatetime | None  # the user ended it; a new message opens it again
    last_active_at: AwareDatetime
    created_at: AwareDatetime


class StoredMessage(DomainModel):
    id: int
    run_id: UUID
    message: Message
    created_at: AwareDatetime


class SessionMessage(StoredMessage):
    """With what became of its run, so that a client can say why there is no answer."""

    run_status: RunStatus
    run_status_reason: str | None


def keyed_run_id(user_id: str, session_id: UUID, key: str) -> UUID:
    """The same idempotency key in the same session always means the same run."""
    return uuid5(RUN_NAMESPACE, json.dumps([user_id, str(session_id), key]))


class Sessions:
    def __init__(self, engine: AsyncEngine, journal: Journal):
        self._engine = engine
        self._journal = journal

    async def create(self, *, user_id: str, title: str | None = None) -> SessionRecord:
        session_id = uuid4()
        async with self._engine.begin() as conn:
            await conn.execute(
                insert(sessions).values(id=session_id, user_id=user_id, title=storable(title))
            )
        return await self.get(session_id, user_id=user_id)

    async def get(self, session_id: UUID, *, user_id: str) -> SessionRecord:
        query = _sessions(user_id).where(sessions.c.id == session_id)
        async with self._engine.connect() as conn:
            row = (await conn.execute(query)).mappings().first()
        if row is None:
            raise SessionNotFound(f"session {session_id} does not exist")
        return _record(row)

    async def list_recent(
        self, *, user_id: str, limit: int, offset: int = 0
    ) -> list[SessionRecord]:
        """Most recently active first."""
        query = _sessions(user_id).order_by(sessions.c.last_active_at.desc(), sessions.c.id)
        async with self._engine.connect() as conn:
            rows = (await conn.execute(query.limit(limit).offset(offset))).mappings().all()
        return [_record(row) for row in rows]

    async def messages(
        self, session_id: UUID, *, user_id: str, after: int = 0, limit: int
    ) -> list[SessionMessage]:
        """Messages with an id greater than ``after``, oldest first."""
        await self.get(session_id, user_id=user_id)
        query = (
            select(messages, runs.c.status, runs.c.status_reason)
            .join_from(messages, runs, runs.c.id == messages.c.run_id)
            .where(messages.c.session_id == session_id, messages.c.id > after)
            .order_by(messages.c.id)
            .limit(limit)
        )
        async with self._engine.connect() as conn:
            rows = (await conn.execute(query)).mappings().all()
        return [
            SessionMessage(
                id=row["id"],
                run_id=row["run_id"],
                message=row["content_json"],
                created_at=row["created_at"],
                run_status=row["status"],
                run_status_reason=row["status_reason"],
            )
            for row in rows
        ]

    async def close(self, session_id: UUID, *, user_id: str) -> SessionRecord:
        """The user is done with it, so it can be archived now. Repeating this is harmless."""
        own = (sessions.c.id == session_id, sessions.c.user_id == user_id)
        async with self._engine.begin() as conn:
            # As in start_run, so that no run can start in between.
            found = await conn.execute(
                select(sessions.c.id).where(*own).with_for_update(key_share=True)
            )
            if found.first() is None:
                raise SessionNotFound(f"session {session_id} does not exist")
            active = select(runs.c.id).where(active_run(session_id))
            if (busy := (await conn.execute(active)).scalar_one_or_none()) is not None:
                raise SessionBusy(busy)
            await conn.execute(
                update(sessions)
                .where(*own)
                .values(closed_at=func.coalesce(sessions.c.closed_at, func.now()))
            )
            # Before the lock ends: a message that comes now opens it again.
            closed = await conn.execute(_sessions(user_id).where(sessions.c.id == session_id))
            return _record(closed.mappings().one())

    async def start_run(
        self,
        session_id: UUID,
        content: str,
        *,
        user_id: str,
        budget: Budget,
        idempotency_key: str | None = None,
        backlog: int | None = None,
        transaction: AsyncConnection | None = None,
    ) -> tuple[UUID, bool]:
        """Create a QUEUED run that answers ``content``. The flag says if it is new.

        With an ``idempotency_key`` a repeated request gets the run of the first one,
        also after that has ended. The caller gives the run to the worker, in both cases:
        the process may have died before the first request did so.
        """
        run_id = keyed_run_id(user_id, session_id, idempotency_key) if idempotency_key else uuid4()
        question = UserMessage(content=storable(content))
        context = (
            nullcontext(transaction) if transaction is not None else self._journal.writing(run_id)
        )
        async with context as conn:
            # One request at a time per session. "No key" lets foreign keys to it through.
            session = await conn.execute(
                select(sessions.c.id)
                .where(sessions.c.id == session_id, sessions.c.user_id == user_id)
                .with_for_update(key_share=True)
            )
            if session.first() is None:
                raise SessionNotFound(f"session {session_id} does not exist")
            existing = (
                select(func.coalesce(messages.c.content_json, runs.c.input_json[-1]))
                .select_from(runs)
                .outerjoin(messages, messages.c.id == runs.c.input_msg_id)
                .where(runs.c.id == run_id)
            )
            stored = (await conn.execute(existing)).scalar_one_or_none()
            if stored is not None:
                # Only the question counts: the history before it has grown since.
                if stored != question.model_dump(mode="json"):
                    raise IdempotencyConflict("the key was used for a different message")
                return run_id, False
            # The unique index on runs enforces this too, for any other way to create one.
            active = select(runs.c.id).where(active_run(session_id))
            if (busy := (await conn.execute(active)).scalar_one_or_none()) is not None:
                raise SessionBusy(busy)

            # Already accepted requests must be replayable even when admission is closed.
            if backlog is not None:
                await conn.execute(select(func.pg_advisory_xact_lock(8402175)))
                pending = (
                    select(func.count()).select_from(runs).where(runs.c.status == RunStatus.QUEUED)
                )
                if (await conn.execute(pending)).scalar_one() >= backlog:
                    raise QueueFull

            # Untrusted content in an earlier run is in this one's context too (§14.4). No
            # earlier run can become tainted later: they have all ended, see the check above.
            tainted = select(
                exists().where(
                    messages.c.session_id == session_id,
                    messages.c.run_id == runs.c.id,
                    runs.c.tainted,
                )
            )
            await insert_run(
                conn,
                run_id,
                None,
                await _input_hash(conn, user_id, session_id, question),
                user_id=user_id,
                budget=budget,
                session_id=session_id,
                profile=CHAT,
                tainted=(await conn.execute(tainted)).scalar_one(),
            )
            added = await conn.execute(
                insert(messages)
                .values(
                    session_id=session_id,
                    run_id=run_id,
                    role=question.role,
                    content_json=question.model_dump(mode="json"),
                )
                .returning(messages.c.id)
            )
            await conn.execute(
                update(runs).where(runs.c.id == run_id).values(input_msg_id=added.scalar_one())
            )
            title = " ".join(question.content.split())[:_TITLE_CHARS] or None
            await conn.execute(
                update(sessions)
                .where(sessions.c.id == session_id)
                .values(
                    last_active_at=func.now(),
                    title=func.coalesce(sessions.c.title, title),
                    closed_at=None,
                )
            )
        return run_id, True


def active_run(session_id: Any) -> Any:
    """The condition for the run of a session that has not ended. There is at most one."""
    return (
        (runs.c.session_id == session_id)
        & runs.c.parent_ref.is_(None)
        & runs.c.status.not_in(_TERMINAL)
    )


def _sessions(user_id: str) -> Any:
    active = select(runs.c.id).where(active_run(sessions.c.id)).scalar_subquery()
    return select(sessions, active.label("active_run_id")).where(sessions.c.user_id == user_id)


def _record(row: RowMapping) -> SessionRecord:
    return SessionRecord(**{name: row[name] for name in SessionRecord.model_fields})


async def _input_hash(
    conn: AsyncConnection, user_id: str, session_id: UUID, question: UserMessage
) -> str:
    """The messages before the question are known by the last one: they never change."""
    last = select(func.max(messages.c.id)).where(messages.c.session_id == session_id)
    return content_hash(
        {
            "user_id": user_id,
            "session_id": str(session_id),
            "after": (await conn.execute(last)).scalar_one(),
            "question": question.content,
        }
    )
