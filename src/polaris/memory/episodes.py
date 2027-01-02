"""Episodes: what a part of a conversation was about, and a note for each day (Plan.md §5.2).

A session remembers up to which message it is archived. An episode is stored together with
the move of that watermark, so no message is archived twice or left out, also when compaction
and the scan for idle sessions want the same ones (§14.3).
"""

from __future__ import annotations

from collections.abc import Collection, Iterable
from datetime import date, datetime
from typing import Any
from uuid import UUID, uuid4

from pydantic import AwareDatetime
from sqlalchemy import delete, func, insert, select, true, update
from sqlalchemy.dialects.postgresql import insert as upsert
from sqlalchemy.ext.asyncio import AsyncConnection, AsyncEngine

from polaris.core._base import DomainModel
from polaris.core.sessions import SessionNotFound
from polaris.db import daily_notes, episodes, memory_facts, messages, runs, sessions
from polaris.memory.facts import hide_episodes, lock
from polaris.memory.rows import Embedding, Hit, MemoryRows, clean, search_column

rows = episodes  # where ``episodes`` is a number
MAX_SUMMARY_CHARS = 20_000
MAX_NOTE_CHARS = 50_000


# Those that a run can be told of. Facts were learned from them, which is when forgotten words are
# noticed, and they do not mention any.
USABLE = (rows.c.learned_at.is_not(None), rows.c.hidden_at.is_(None))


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
    tainted: bool  # it may contain what a document or a web page said
    hidden_at: AwareDatetime | None  # it mentions something forgotten, see ``db``


class DailyNoteSummary(DomainModel):
    day: date
    updated_at: AwareDatetime


class DailyNote(DailyNoteSummary):
    body: str


class Episodes(MemoryRows[Episode]):
    def __init__(self, engine: AsyncEngine):
        newest = (episodes.c.day.desc(), episodes.c.last_msg_id.desc())
        super().__init__(engine, episodes, Episode, newest=newest)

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

        If the user asked in one of the runs to remember or forget a fact, the episode becomes
        a source of it. Then forgetting the fact also reaches the episode.
        """
        if not (watermark or 0) < first_msg_id <= last_msg_id:
            raise ValueError("the messages must come after the watermark, in order")
        summary = clean(summary, MAX_SUMMARY_CHARS)
        tsv = await search_column(summary)
        session = (sessions.c.id == session_id, sessions.c.user_id == user_id)
        said = (
            messages.c.session_id == session_id,
            messages.c.id.between(first_msg_id, last_msg_id),
        )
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
                    tainted=func.coalesce(_of_runs(func.bool_or(runs.c.tainted), said), true()),
                    **(embedding.columns() if embedding else {}),
                )
                .returning(*self._columns())
            )
            episode = Episode(**stored.mappings().one())
            await lock(conn, user_id)  # as for every change of a fact
            ran = _of_runs(func.array_agg(runs.c.id), said)
            mentioned = await conn.execute(
                update(memory_facts)
                .where(memory_facts.c.user_id == user_id, memory_facts.c.run_ids.overlap(ran))
                .values(
                    source_episode_ids=func.array_append(
                        memory_facts.c.source_episode_ids, episode.id
                    )
                )
                .returning(memory_facts.c.deleted_at)
            )
            if any(mentioned.scalars()):
                await hide_episodes(conn, user_id, {episode.id})
            return episode

    async def get(self, episode_id: UUID, *, user_id: str) -> Episode:
        found = await self._load(self._select(user_id).where(episodes.c.id == episode_id))
        if not found:
            raise EpisodeNotFound(f"episode {episode_id} does not exist")
        return found[0]

    async def recallable(
        self, words: list[str], embedding: Embedding | None, *, user_id: str, session_id: UUID
    ) -> tuple[list[Hit[Episode]], list[Hit[Episode]]]:
        """``search`` for a run of this session, which has its own messages before it."""
        where = (episodes.c.session_id != session_id, *USABLE)
        return await self.search(words, embedding, *where, user_id=user_id)

    async def usable(self, ids: Collection[UUID], *, user_id: str) -> list[Episode]:
        """Those of them that a run can be told of, the newest first."""
        where = (episodes.c.id.in_(ids), *USABLE)
        return await self.latest(*where, user_id=user_id, limit=len(ids))

    async def days(self, *, user_id: str, session_id: UUID) -> tuple[int, date | None, date | None]:
        """How many a run of this session can be told of, and the first and the last day."""
        query = select(func.count(), func.min(episodes.c.day), func.max(episodes.c.day)).where(
            episodes.c.user_id == user_id, episodes.c.session_id != session_id, *USABLE
        )
        async with self._engine.connect() as conn:
            count, first, last = (await conn.execute(query)).one()
        return count, first, last

    async def began_at(self, episode: Episode, *, user_id: str) -> datetime:
        """When the user wrote the first message of its session. Not of the episode: a session is
        archived in parts, and a later one can repeat what was said in an earlier one."""
        query = (
            select(messages.c.created_at)
            .join(sessions, sessions.c.id == messages.c.session_id)
            .where(
                sessions.c.id == episode.session_id,
                sessions.c.user_id == user_id,
                messages.c.role == "user",
            )
            .order_by(messages.c.id)
            .limit(1)
        )
        async with self._engine.connect() as conn:
            moment: datetime | None = (await conn.execute(query)).scalar_one_or_none()
        return moment or episode.created_at

    async def runs_later_than(
        self, episode: Episode, run_ids: Collection[UUID], *, user_id: str
    ) -> frozenset[UUID]:
        """Those of the runs that the user started after this episode."""
        query = (
            select(messages.c.run_id)
            .join(runs, runs.c.id == messages.c.run_id)
            .where(
                runs.c.user_id == user_id,
                runs.c.id.in_(run_ids),
                messages.c.id > episode.last_msg_id,
            )
        )
        async with self._engine.connect() as conn:
            return frozenset((await conn.execute(query)).scalars())

    async def rewrite(
        self, episode: Episode, summary: str | None, *, user_id: str, tainted: bool = True
    ) -> bool:
        """With this summary it can be recalled again. None: it stays hidden for good.

        False if something else was forgotten since ``episode`` was read: read it again."""
        values: dict[str, Any] = {"rewrite_due": False}
        if summary is not None:
            summary = clean(summary, MAX_SUMMARY_CHARS)
            values |= {"summary": summary, "tsv": await search_column(summary), "hidden_at": None}
            values |= {"embedding": None, "embedding_model": None, "tainted": tainted}
        async with self._engine.begin() as conn:
            done = await conn.execute(
                update(episodes)
                .where(
                    episodes.c.id == episode.id,
                    episodes.c.user_id == user_id,
                    episodes.c.hidden_at == episode.hidden_at,
                )
                .values(values)
            )
        return bool(done.rowcount)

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
        """Oldest first, without the hidden ones."""
        return await self._load(
            self._select(user_id)
            .where(episodes.c.day == day, episodes.c.hidden_at.is_(None))
            .order_by(episodes.c.created_at, episodes.c.id)
        )

    async def save_daily_note(
        self,
        day: date,
        body: str,
        *,
        user_id: str,
        episodes: int,
        made_from: Collection[UUID] = (),
    ) -> bool:
        """Replaces the one of that day. ``episodes``: how many it was made from.

        False, and nothing is stored, if one of them was hidden meanwhile."""
        hidden = select(rows.c.id).where(rows.c.id.in_(made_from), rows.c.hidden_at.is_not(None))
        statement = upsert(daily_notes).values(
            user_id=user_id, day=day, body=clean(body, MAX_NOTE_CHARS), episodes=episodes
        )
        async with self._engine.begin() as conn:
            await lock(conn, user_id)  # as ``forget`` does
            if (await conn.execute(hidden)).first():
                return False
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
        return True

    async def delete_daily_note(self, day: date, *, user_id: str) -> None:
        own = (daily_notes.c.user_id == user_id, daily_notes.c.day == day)
        async with self._engine.begin() as conn:
            await conn.execute(delete(daily_notes).where(*own))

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


def _of_runs(what: Any, said: Any) -> Any:
    """About the runs that the messages are from."""
    return (
        select(what)
        .select_from(messages.join(runs, runs.c.id == messages.c.run_id))
        .where(*said)
        .scalar_subquery()
    )


def _notes(model: type[DomainModel], user_id: str) -> Any:
    columns = (daily_notes.c[name] for name in model.model_fields)
    return select(*columns).where(daily_notes.c.user_id == user_id)
