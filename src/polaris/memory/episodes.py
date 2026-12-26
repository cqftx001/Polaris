"""Episodes: what a part of a conversation was about, and a note for each day (Plan.md §5.2).

A session remembers up to which message it is archived. An episode is stored together with
the move of that watermark, so no message is archived twice or left out, also when compaction
and the scan for idle sessions want the same ones (§14.3).
"""

from __future__ import annotations

from collections.abc import Iterable
from datetime import date
from typing import Any
from uuid import UUID, uuid4

from pydantic import AwareDatetime
from sqlalchemy import func, insert, select, update
from sqlalchemy.dialects.postgresql import insert as upsert
from sqlalchemy.ext.asyncio import AsyncConnection, AsyncEngine

from polaris.core._base import DomainModel
from polaris.core.sessions import SessionNotFound
from polaris.db import daily_notes, episodes, sessions
from polaris.memory.rows import Embedding, MemoryRows, clean, search_column

MAX_SUMMARY_CHARS = 20_000
MAX_NOTE_CHARS = 50_000


class EpisodeNotFound(LookupError):
    pass


class Episode(DomainModel):
    id: UUID
    session_id: UUID
    day: date
    summary: str
    first_msg_id: int
    last_msg_id: int
    created_at: AwareDatetime


class DailyNoteSummary(DomainModel):
    day: date
    updated_at: AwareDatetime


class DailyNote(DailyNoteSummary):
    body: str


class Episodes(MemoryRows[Episode]):
    def __init__(self, engine: AsyncEngine):
        super().__init__(engine, episodes, Episode)

    async def archive(
        self,
        session_id: UUID,
        *,
        user_id: str,
        watermark: int | None,
        first_msg_id: int,
        last_msg_id: int,
        day: date,
        summary: str,
        embedding: Embedding | None = None,
    ) -> Episode | None:
        """Store what the messages after ``watermark`` were about, and move the watermark.

        ``watermark`` is the session's ``archived_upto_msg_id`` from before the messages were
        read. None if it has moved since: someone else has archived them.
        """
        if not (watermark or 0) < first_msg_id <= last_msg_id:
            raise ValueError("the messages must come after the watermark, in order")
        summary = clean(summary, MAX_SUMMARY_CHARS)
        tsv = await search_column(summary)
        session = (sessions.c.id == session_id, sessions.c.user_id == user_id)
        async with self._engine.begin() as conn:
            found = await conn.execute(
                select(sessions.c.archived_upto_msg_id)
                .where(*session)
                .with_for_update(key_share=True)
            )
            row = found.one_or_none()
            if row is None:
                raise SessionNotFound(f"session {session_id} does not exist")
            if row.archived_upto_msg_id != watermark:
                return None
            await conn.execute(
                update(sessions).where(*session).values(archived_upto_msg_id=last_msg_id)
            )
            stored = await conn.execute(
                insert(episodes)
                .values(
                    id=uuid4(),
                    user_id=user_id,
                    session_id=session_id,
                    day=day,
                    summary=summary,
                    first_msg_id=first_msg_id,
                    last_msg_id=last_msg_id,
                    tsv=tsv,
                    **(embedding.columns() if embedding else {}),
                )
                .returning(*self._columns())
            )
            return Episode(**stored.mappings().one())

    async def get(self, episode_id: UUID, *, user_id: str) -> Episode:
        found = await self._load(self._select(user_id).where(episodes.c.id == episode_id))
        if not found:
            raise EpisodeNotFound(f"episode {episode_id} does not exist")
        return found[0]

    async def mark_learned(
        self, episode_id: UUID, *, user_id: str, conn: AsyncConnection | None = None
    ) -> None:
        """It is not used to learn facts again. ``conn``: that of the changes to the facts."""
        own = (episodes.c.id == episode_id, episodes.c.user_id == user_id)
        done = update(episodes).where(*own).values(learned_at=func.now())
        if conn:
            await conn.execute(done)
            return
        async with self._engine.begin() as conn:
            await conn.execute(done)

    async def later_than(
        self, episode: Episode, others: Iterable[UUID], *, user_id: str
    ) -> frozenset[UUID]:
        """Which of the others are about later messages."""
        query = select(episodes.c.id).where(
            episodes.c.user_id == user_id,
            episodes.c.id.in_(list(others)),
            episodes.c.last_msg_id > episode.last_msg_id,
        )
        async with self._engine.connect() as conn:
            return frozenset((await conn.execute(query)).scalars())

    async def list_by_day(self, day: date, *, user_id: str) -> list[Episode]:
        """Oldest first."""
        return await self._load(
            self._select(user_id)
            .where(episodes.c.day == day)
            .order_by(episodes.c.created_at, episodes.c.id)
        )

    async def save_daily_note(self, day: date, body: str, *, user_id: str, episodes: int) -> None:
        """Replaces the one of that day. ``episodes``: how many it was made from."""
        statement = upsert(daily_notes).values(
            user_id=user_id, day=day, body=clean(body, MAX_NOTE_CHARS), episodes=episodes
        )
        async with self._engine.begin() as conn:
            await conn.execute(
                statement.on_conflict_do_update(
                    index_elements=["user_id", "day"],
                    set_={
                        "body": statement.excluded.body,
                        "episodes": episodes,
                        "updated_at": func.now(),
                    },
                )
            )

    async def daily_note(self, day: date, *, user_id: str) -> DailyNote | None:
        query = _notes(DailyNote, user_id).where(daily_notes.c.day == day)
        async with self._engine.connect() as conn:
            row = (await conn.execute(query)).mappings().one_or_none()
        return DailyNote(**row) if row else None

    async def list_daily_notes(
        self, *, user_id: str, limit: int, offset: int = 0
    ) -> list[DailyNoteSummary]:
        """The latest day first."""
        query = _notes(DailyNoteSummary, user_id).order_by(daily_notes.c.day.desc())
        async with self._engine.connect() as conn:
            rows = (await conn.execute(query.limit(limit).offset(offset))).mappings().all()
        return [DailyNoteSummary(**row) for row in rows]


def _notes(model: type[DomainModel], user_id: str) -> Any:
    columns = (daily_notes.c[name] for name in model.model_fields)
    return select(*columns).where(daily_notes.c.user_id == user_id)
