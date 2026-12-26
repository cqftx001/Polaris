"""Facts about the user, with their versions, and what is to be forgotten (Plan.md §5, §14.3).

Each version is a row, and an old one names its successor. Only the current one can be found;
the others show where it came from.

``forget`` leaves a tombstone for every version. Facts are learned in the background from
episodes that still contain the words, so without it a forgotten fact would come back. Only
the user's explicit wish removes a tombstone. A fact that no longer holds is retired instead:
it cannot be found any more, but its history stays, and it may be learned again.

All changes of a user's facts take one lock first. Otherwise one that has looked for
tombstones just before ``forget`` wrote them would store the fact after all.
"""

from __future__ import annotations

import hashlib
import re
import unicodedata
from collections.abc import AsyncIterator, Collection, Mapping, Sequence
from contextlib import asynccontextmanager
from dataclasses import dataclass
from datetime import datetime
from enum import StrEnum
from typing import Any
from uuid import UUID, uuid4

from pydantic import AwareDatetime, Field
from sqlalchemy import (
    ColumnElement,
    RowMapping,
    Select,
    Uuid,
    cast,
    delete,
    func,
    insert,
    literal,
    select,
    update,
)
from sqlalchemy.dialects.postgresql import ARRAY
from sqlalchemy.ext.asyncio import AsyncConnection, AsyncEngine

from polaris.core._base import DomainModel
from polaris.db import daily_notes, episodes
from polaris.db import memory_facts as facts
from polaris.db import memory_tombstones as tombstones
from polaris.memory.kinds import FactKind
from polaris.memory.rows import Embedding, Hit, MemoryRows, clean, search_column
from polaris.model.embedding import EmbeddingGateway

MAX_CONTENT_CHARS = 1000

# The first of two lock numbers; the worker's lock has a single one, which is another space.
_LOCK = 0x4D656D  # "Mem"

_HAN = "\u3400-\u9fff\uf900-\ufaff"
_SPACE_BESIDE_HAN = re.compile(rf"(?<=[{_HAN}]) | (?=[{_HAN}])")


class FactNotFound(LookupError):
    pass


class Fact(DomainModel):
    id: UUID
    kind: FactKind
    content: str
    version: int
    source_episode_ids: tuple[UUID, ...]
    superseded_by: UUID | None
    retired_at: AwareDatetime | None
    tainted: bool  # it may be what a document or a web page said
    # In which the user asked for it, and which may have no episode yet.
    run_ids: list[UUID] = Field(exclude=True)
    created_at: AwareDatetime
    confirmed_at: AwareDatetime


class Outcome(StrEnum):
    ADDED = "added"
    UPDATED = "updated"  # there is a new version
    CONFIRMED = "confirmed"  # it was there already
    MERGED = "merged"  # the old fact now points to another one that says the same
    FORGOTTEN = "forgotten"  # nothing was stored: the user wanted this to be forgotten
    RETIRED = "retired"  # it no longer holds
    STALE = "stale"  # nothing was stored: the fact is not current any more, read again


@dataclass(frozen=True)
class Change:
    outcome: Outcome
    fact: Fact | None  # the current one that has the content; None if nothing was stored


class Changed(Exception):
    """The facts are not those that someone has read before."""


def content_hash(content: str) -> str:
    """The same for spellings that differ in case, width, spacing or the final full stop.

    Stored. After a change here old tombstones would not match any more.
    """
    text = " ".join(unicodedata.normalize("NFKC", content).casefold().split())
    text = _SPACE_BESIDE_HAN.sub("", text).rstrip(" 。.!;")
    return hashlib.sha256(text.encode()).hexdigest()


class Facts(MemoryRows[Fact]):
    def __init__(self, engine: AsyncEngine, embeddings: EmbeddingGateway | None = None):
        """``embeddings`` only tells how near an episode is that may mention a fact."""
        self._mentions = embeddings.related_mention if embeddings else 1.0
        current = (
            facts.c.superseded_by.is_(None),
            facts.c.deleted_at.is_(None),
            facts.c.retired_at.is_(None),
        )
        super().__init__(engine, facts, Fact, *current)

    # --- changes ---

    async def add(
        self,
        content: str,
        *,
        user_id: str,
        kind: FactKind,
        source_episode_ids: Sequence[UUID] = (),
        embedding: Embedding | None = None,
        explicit: bool = False,
        tainted: bool = True,
        run_id: UUID | None = None,
        asked_at: datetime | None = None,
        conn: AsyncConnection | None = None,
    ) -> Change:
        """ADDED, CONFIRMED (``kind`` stays as it was) or FORGOTTEN.

        ``content`` is a sentence that can be understood alone. ``explicit``: the user asked
        to remember this, which overrides an earlier wish to forget it. ``tainted``: it may be
        what someone else wrote. ``run_id``: the run in which the user asked for it, at
        ``asked_at``. It may be late, and the user may have forgotten it since.
        """
        new = await _values(content, user_id, kind, source_episode_ids, embedding)
        new |= {"tainted": tainted, "run_ids": [run_id] if run_id else []}
        async with self._changing(user_id, conn) as conn:
            allowed = await _allowed(conn, new, explicit, asked_at)
            if same := await self._with_content(conn, new):
                fact = await self._confirm(conn, same, source_episode_ids, new)
                return Change(Outcome.CONFIRMED, fact)
            if not allowed:
                return Change(Outcome.FORGOTTEN, None)
            return Change(Outcome.ADDED, await self._insert(conn, new, version=1))

    async def supersede(
        self,
        fact_id: UUID,
        content: str,
        *,
        user_id: str,
        kind: FactKind,
        source_episode_ids: Sequence[UUID] = (),
        embedding: Embedding | None = None,
        explicit: bool = False,
        tainted: bool = True,
        run_id: UUID | None = None,
        asked_at: datetime | None = None,
        conn: AsyncConnection | None = None,
    ) -> Change:
        """UPDATED, or MERGED, CONFIRMED, FORGOTTEN, STALE.

        The id stands for one version, so there is no need to name the version as well. STALE
        also if there is no such fact.
        """
        new = await _values(content, user_id, kind, source_episode_ids, embedding)
        new |= {"tainted": tainted, "run_ids": [run_id] if run_id else []}
        async with self._changing(user_id, conn) as conn:
            old = await self._current_row(conn, user_id, facts.c.id == fact_id)
            if old is None:
                return Change(Outcome.STALE, None)
            allowed = await _allowed(conn, new, explicit, asked_at)
            same = await self._with_content(conn, new)
            if same and same["id"] != fact_id:
                await _point(conn, fact_id, same["id"])
                sources = [*old["source_episode_ids"], *source_episode_ids]
                return Change(Outcome.MERGED, await self._confirm(conn, same, sources, new))
            if same and same["kind"] == kind:
                fact = await self._confirm(conn, same, source_episode_ids, new)
                return Change(Outcome.CONFIRMED, fact)
            if not same and not allowed:
                return Change(Outcome.FORGOTTEN, None)
            await _point(conn, fact_id, new["id"])
            fact = await self._insert(conn, new, version=old["version"] + 1)
            return Change(Outcome.UPDATED, fact)

    async def confirm(
        self,
        fact_id: UUID,
        *,
        user_id: str,
        source_episode_ids: Sequence[UUID] = (),
        trusted: bool = False,
        conn: AsyncConnection | None = None,
    ) -> Fact:
        """The user said it again. Only for a current fact. ``trusted``: they have read these
        very words, outside of any conversation."""
        async with self._changing(user_id, conn) as conn:
            row = await self._current_row(conn, user_id, facts.c.id == fact_id)
            if row is None:
                raise _not_found(fact_id)
            same = {"tainted": not trusted, "run_ids": []}
            return await self._confirm(conn, row, source_episode_ids, same)

    async def retire(
        self,
        fact_id: UUID,
        *,
        user_id: str,
        source_episode_ids: Sequence[UUID] = (),
        conn: AsyncConnection | None = None,
    ) -> Change:
        """RETIRED or STALE. The fact no longer holds, and nothing takes its place."""
        async with self._changing(user_id, conn) as conn:
            row = await self._current_row(conn, user_id, facts.c.id == fact_id)
            if row is None:
                return Change(Outcome.STALE, None)
            joined = list(dict.fromkeys([*row["source_episode_ids"], *source_episode_ids]))
            await conn.execute(
                update(facts)
                .where(facts.c.id == fact_id)
                .values(retired_at=func.now(), source_episode_ids=joined)
            )
            return Change(Outcome.RETIRED, None)

    async def forget(self, fact_id: UUID, *, user_id: str, run_id: UUID | None = None) -> None:
        """All versions, also newer ones than the one named: it may have been updated since.

        The episodes they are from are not recalled any more, until they are written again.
        ``run_id``: the run in which the user asked for it. Its episode is going to say so.
        """
        async with self._changing(user_id) as conn:
            family = _family(fact_id, user_id)
            ran = cast([run_id] if run_id else [], ARRAY(Uuid))
            rows = (
                await conn.execute(
                    update(facts)
                    .where(facts.c.id.in_(select(family.c.id)))
                    .values(deleted_at=func.now(), run_ids=func.array_cat(facts.c.run_ids, ran))
                    .returning(
                        facts.c.id,
                        facts.c.content_hash,
                        facts.c.embedding,
                        facts.c.embedding_model,
                    )
                )
            ).all()
            if not rows:
                raise _not_found(fact_id)
            await conn.execute(
                insert(tombstones),
                [
                    {
                        "id": uuid4(),
                        "user_id": user_id,
                        "fact_id": row.id,
                        "content_norm_hash": row.content_hash,
                        "embedding": row.embedding,
                        "embedding_model": row.embedding_model,
                    }
                    for row in rows
                ],
            )
            ids = [row.id for row in rows]
            await self._find_mentions(conn, user_id, facts.c.id.in_(ids))
            sources = select(func.unnest(facts.c.source_episode_ids)).where(facts.c.id.in_(ids))
            await hide_episodes(conn, user_id, sources)

    async def screen(self, episode_id: UUID, *, user_id: str) -> None:
        """Hides a new episode if it may mention something that the user has forgotten."""
        async with self._changing(user_id) as conn:
            if await self._find_mentions(conn, user_id, episodes.c.id == episode_id):
                await hide_episodes(conn, user_id, [episode_id])

    async def _find_mentions(
        self, conn: AsyncConnection, user_id: str, where: ColumnElement[bool]
    ) -> bool:
        """Adds episodes to the sources of forgotten facts: those that are about the same or
        have all the words. Most of what is said again is never linked by learning.

        This finds too many rather than too few. One that does not mention the fact after all
        is only hidden until the model has read it."""
        near = episodes.c.embedding_model == facts.c.embedding_model
        near &= episodes.c.embedding.cosine_distance(facts.c.embedding) <= 1 - self._mentions
        words = func.tsvector_to_array(facts.c.tsv)
        spoken = func.tsvector_to_array(episodes.c.tsv).op("@>", is_comparison=True)(words)
        found = (
            select(facts.c.id, func.array_agg(episodes.c.id).label("episodes"))
            .join(episodes, episodes.c.user_id == facts.c.user_id)
            .where(
                where,
                facts.c.user_id == user_id,
                facts.c.id.in_(select(tombstones.c.fact_id)),
                episodes.c.id != func.all(facts.c.source_episode_ids),
                near | (spoken & (func.cardinality(words) > 0)),
            )
            .group_by(facts.c.id)
            .subquery()
        )
        joined = func.array_cat(facts.c.source_episode_ids, found.c.episodes)
        done = await conn.execute(
            update(facts).where(facts.c.id == found.c.id).values(source_episode_ids=joined)
        )
        return done.rowcount > 0

    async def found_forgotten(
        self,
        episode_id: UUID,
        *,
        user_id: str,
        conn: AsyncConnection,
        fact_ids: Sequence[UUID] = (),
        content: str = "",
    ) -> None:
        """An episode mentions forgotten facts: these, or the ones with this content."""
        same: ColumnElement[bool] = facts.c.id.in_(fact_ids)
        if content:
            same |= facts.c.content_hash == content_hash(content)
        found = await conn.execute(
            update(facts)
            .where(facts.c.user_id == user_id, facts.c.deleted_at.is_not(None), same)
            .values(source_episode_ids=func.array_append(facts.c.source_episode_ids, episode_id))
        )
        if found.rowcount:
            await hide_episodes(conn, user_id, {episode_id})

    # --- reading ---

    async def get(self, fact_id: UUID, *, user_id: str) -> Fact:
        """Also an old version, but not a forgotten one."""
        found = await self._load(
            select(*self._columns()).where(
                facts.c.id == fact_id, facts.c.user_id == user_id, facts.c.deleted_at.is_(None)
            )
        )
        if not found:
            raise _not_found(fact_id)
        return found[0]

    async def list_current(
        self, *, user_id: str, limit: int, offset: int = 0, kind: FactKind | None = None
    ) -> list[Fact]:
        """Those confirmed last come first."""
        query = self._select(user_id).order_by(facts.c.confirmed_at.desc(), facts.c.id)
        if kind:
            query = query.where(facts.c.kind == kind)
        return await self._load(query.limit(limit).offset(offset))

    async def standing(
        self, embedding: Embedding | None, *, user_id: str, limit: int
    ) -> list[Hit[Fact]]:
        """Preferences and circumstances, those confirmed last first."""
        query = (
            self._select(user_id)
            .where(facts.c.kind.in_([FactKind.PREFERENCE, FactKind.PROFILE]))
            .order_by(facts.c.confirmed_at.desc(), facts.c.id)
        )
        return await self._hits(query.limit(limit), embedding)

    async def is_forgotten(
        self, *, user_id: str, fact_id: UUID | None = None, content: str = ""
    ) -> bool:
        same = tombstones.c.content_norm_hash == content_hash(content)
        if fact_id:
            same = tombstones.c.fact_id == fact_id
        query = select(tombstones.c.id).where(tombstones.c.user_id == user_id, same).limit(1)
        async with self._engine.connect() as conn:
            return (await conn.execute(query)).first() is not None

    async def forgotten_in(self, episode_id: UUID, *, user_id: str) -> dict[str, bool]:
        """The forgotten facts that the episode may mention: the words, and if tainted."""
        query = (
            select(facts.c.content, func.bool_or(facts.c.tainted))
            .group_by(facts.c.content)
            .order_by(facts.c.content)
            .join(tombstones, tombstones.c.fact_id == facts.c.id)
            .where(facts.c.user_id == user_id, facts.c.source_episode_ids.any(episode_id))
        )
        async with self._engine.connect() as conn:
            return {content: tainted for content, tainted in await conn.execute(query)}

    async def with_content(self, content: str, *, user_id: str) -> Fact | None:
        """The current one with these words, as ``content_hash`` compares them."""
        same = facts.c.content_hash == content_hash(content)
        found = await self._load(self._select(user_id).where(same))
        return found[0] if found else None

    async def snapshot(self, *, user_id: str) -> frozenset[UUID]:
        """Stands for the current facts and the forgotten ones. See ``batch``."""
        async with self._engine.connect() as conn:
            return await self._snapshot(conn, user_id)

    async def uncompared(self, model: str, *, user_id: str) -> list[tuple[UUID, str]]:
        """Tombstones that ``forgotten_like`` cannot find with this model, with their words."""
        query = (
            select(tombstones.c.id, facts.c.content)
            .join(facts, tombstones.c.fact_id == facts.c.id)
            .where(
                tombstones.c.user_id == user_id,
                tombstones.c.embedding_model.is_distinct_from(model),
            )
        )
        async with self._engine.connect() as conn:
            return [(row.id, row.content) for row in await conn.execute(query)]

    async def forgotten_like(
        self, embedding: Embedding, *, user_id: str, similarity: float
    ) -> list[tuple[UUID, str]]:
        """Forgotten facts with their words, only to recognize them. The nearest first."""
        distance = tombstones.c.embedding.cosine_distance(list(embedding.vector))
        query = (
            select(facts.c.id, facts.c.content)
            .join(tombstones, tombstones.c.fact_id == facts.c.id)
            .where(
                tombstones.c.user_id == user_id,
                tombstones.c.embedding_model == embedding.model,
                distance <= 1 - similarity,
            )
            .order_by(distance, tombstones.c.id)
        )
        async with self._engine.connect() as conn:
            return [(row.id, row.content) for row in await conn.execute(query)]

    async def set_tombstone_vector(self, id: UUID, embedding: Embedding, *, user_id: str) -> bool:
        """False if the user wants the fact back meanwhile."""
        own = (tombstones.c.id == id, tombstones.c.user_id == user_id)
        async with self._engine.begin() as conn:
            result = await conn.execute(update(tombstones).where(*own).values(embedding.columns()))
        return bool(result.rowcount)

    async def history(self, fact_id: UUID, *, user_id: str) -> list[Fact]:
        """All versions, the current one first, whichever of them is named."""
        family = _family(fact_id, user_id)
        found = await self._load(
            select(*self._columns())
            .join(family, family.c.id == facts.c.id)
            .order_by(family.c.steps, facts.c.created_at.desc(), facts.c.id)
        )
        if not found:
            raise _not_found(fact_id)
        return found

    # --- within a change ---

    @asynccontextmanager
    async def batch(
        self, snapshot: frozenset[UUID], *, user_id: str
    ) -> AsyncIterator[AsyncConnection]:
        """One transaction for several changes, which get the connection.

        Raises ``Changed`` if a fact was added, replaced, retired or forgotten since the
        snapshot, so that nobody changes facts because of what no longer holds.
        """
        async with self._changing(user_id) as conn:
            if await self._snapshot(conn, user_id) != snapshot:
                raise Changed
            yield conn

    async def _snapshot(self, conn: AsyncConnection, user_id: str) -> frozenset[UUID]:
        current = select(facts.c.id).where(facts.c.user_id == user_id, *self.current)
        forgotten = select(tombstones.c.id).where(tombstones.c.user_id == user_id)
        return frozenset((await conn.execute(current.union_all(forgotten))).scalars())

    @asynccontextmanager
    async def _changing(
        self, user_id: str, conn: AsyncConnection | None = None
    ) -> AsyncIterator[AsyncConnection]:
        if conn:  # within a batch, which has the lock
            yield conn
            return
        async with self._engine.begin() as conn:
            await lock(conn, user_id)
            yield conn

    async def _current_row(
        self, conn: AsyncConnection, user_id: str, condition: Any
    ) -> RowMapping | None:
        found = await conn.execute(self._select(user_id).where(condition))
        return found.mappings().one_or_none()

    async def _with_content(self, conn: AsyncConnection, new: dict[str, Any]) -> RowMapping | None:
        same = facts.c.content_hash == new["content_hash"]
        return await self._current_row(conn, new["user_id"], same)

    async def _confirm(
        self,
        conn: AsyncConnection,
        row: RowMapping,
        sources: Sequence[UUID],
        new: Mapping[str, Any],
    ) -> Fact:
        """``new``: who says it this time. One trustworthy source for the same words is enough."""
        joined = list(dict.fromkeys([*row["source_episode_ids"], *sources]))
        found = await conn.execute(
            update(facts)
            .where(facts.c.id == row["id"])
            .values(
                confirmed_at=func.now(),
                source_episode_ids=joined,
                tainted=row["tainted"] and new["tainted"],
                run_ids=func.array_cat(facts.c.run_ids, cast(new["run_ids"], ARRAY(Uuid))),
            )
            .returning(*self._columns())
        )
        return Fact(**found.mappings().one())

    async def _insert(self, conn: AsyncConnection, new: dict[str, Any], *, version: int) -> Fact:
        found = await conn.execute(
            insert(facts).values({**new, "version": version}).returning(*self._columns())
        )
        return Fact(**found.mappings().one())


async def lock(conn: AsyncConnection, user_id: str) -> None:
    """Until the end of the transaction. Two users may share a number, and then wait."""
    await conn.execute(select(func.pg_advisory_xact_lock(_LOCK, func.hashtext(user_id))))


async def hide_episodes(
    conn: AsyncConnection, user_id: str, ids: Collection[UUID] | Select[Any]
) -> None:
    """They contain words of a forgotten fact. So does the note of their day, which is written
    again as well, once they are."""
    own = (episodes.c.user_id == user_id, episodes.c.id.in_(ids))
    # Not now(), which is the same for the whole transaction, or the start of a long one.
    hidden = {"hidden_at": func.clock_timestamp(), "rewrite_due": True}
    found = await conn.execute(
        update(episodes).where(*own).values(hidden).returning(episodes.c.day)
    )
    days = set(found.scalars())
    await conn.execute(
        delete(daily_notes).where(daily_notes.c.user_id == user_id, daily_notes.c.day.in_(days))
    )


async def _values(
    content: str,
    user_id: str,
    kind: FactKind,
    sources: Sequence[UUID],
    embedding: Embedding | None,
) -> dict[str, Any]:
    content = clean(content, MAX_CONTENT_CHARS)
    return {
        "id": uuid4(),
        "user_id": user_id,
        "kind": kind,
        "content": content,
        "content_hash": content_hash(content),
        "source_episode_ids": list(dict.fromkeys(sources)),
        "tsv": await search_column(content),
        **(embedding.columns() if embedding else {}),
    }


async def _allowed(
    conn: AsyncConnection, new: dict[str, Any], explicit: bool, asked_at: datetime | None
) -> bool:
    """False if the user wanted it to be forgotten, unless they have asked for it after that."""
    same = (
        tombstones.c.user_id == new["user_id"],
        tombstones.c.content_norm_hash == new["content_hash"],
    )
    if explicit:
        before = [tombstones.c.deleted_at <= asked_at] if asked_at else []
        await conn.execute(delete(tombstones).where(*same, *before))
    found = await conn.execute(select(tombstones.c.id).where(*same).limit(1))
    return found.first() is None


async def _point(conn: AsyncConnection, old: UUID, new: UUID) -> None:
    await conn.execute(update(facts).where(facts.c.id == old).values(superseded_by=new))


def _family(fact_id: UUID, user_id: str) -> Any:
    """The ids of all versions of a fact, with the steps from the current one.

    Only the start is filtered by user: ``superseded_by`` cannot lead to another one.
    """
    up = (
        select(facts.c.id, facts.c.superseded_by)
        .where(facts.c.id == fact_id, facts.c.user_id == user_id, facts.c.deleted_at.is_(None))
        .cte("up", recursive=True)
    )
    up = up.union_all(
        select(facts.c.id, facts.c.superseded_by).join(up, facts.c.id == up.c.superseded_by)
    )
    family = (
        select(up.c.id, literal(0).label("steps"))
        .where(up.c.superseded_by.is_(None))
        .cte("family", recursive=True)
    )
    return family.union_all(
        select(facts.c.id, family.c.steps + 1).join(family, facts.c.superseded_by == family.c.id)
    )


def _not_found(fact_id: UUID) -> FactNotFound:
    return FactNotFound(f"fact {fact_id} does not exist")
