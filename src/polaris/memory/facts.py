"""Facts about the user, with their versions, and what is to be forgotten (Plan.md §5, §14.3).

Each version is a row, and an old one names its successor. Only the current one can be found;
the others show where it came from.

``forget`` leaves a tombstone for every version. Facts are learned in the background from
episodes that still contain the words, so without it a forgotten fact would come back. Only
the user's explicit wish removes a tombstone. A fact that no longer holds is retired instead:
it cannot be found any more, but its history stays, and it may be learned again.

What the user writes, confirms or pins themselves, outside of any conversation, is ``reviewed``.
What they had said in a conversation before that does not change it any more (T9.1).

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
from datetime import date, datetime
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
    null,
    select,
    update,
)
from sqlalchemy.dialects.postgresql import ARRAY
from sqlalchemy.ext.asyncio import AsyncConnection, AsyncEngine

from polaris.context.tokens import estimate_tokens
from polaris.core._base import DomainModel
from polaris.db import daily_notes, episodes
from polaris.db import memory_facts as facts
from polaris.db import memory_tombstones as tombstones
from polaris.memory.kinds import FactKind
from polaris.memory.rows import Embedding, Hit, MemoryRows, clean, search_column
from polaris.model.embedding import EmbeddingGateway

MAX_CONTENT_CHARS = 1000
# Every run is told of the pinned ones, so there cannot be many. With these limits they fit into
# less than half of what a run is told from the memory.
MAX_PINNED = 8
PINNED_TOKENS = 650  # of their lines, as the run reads them, see ``line_tokens``

LABELS = {
    FactKind.PREFERENCE: "preference",
    FactKind.PROFILE: "about the user",
    FactKind.WEAK: "has trouble with",
    FactKind.MASTERED: "knows well",
}

# The first of two lock numbers; the worker's lock has a single one, which is another space.
_LOCK = 0x4D656D  # "Mem"

_HAN = "\u3400-\u9fff\uf900-\ufaff"
_SPACE_BESIDE_HAN = re.compile(rf"(?<=[{_HAN}]) | (?=[{_HAN}])")


class FactNotFound(LookupError):
    pass


class TooMuchPinned(Exception):
    """Nothing was changed: the pinned facts would be too many, or too long together."""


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
    pinned_at: AwareDatetime | None  # by the user: every run is told of it
    reviewed_at: AwareDatetime | None = Field(exclude=True)  # by hand, see ``db``


class Outcome(StrEnum):
    ADDED = "added"
    UPDATED = "updated"  # there is a new version
    CONFIRMED = "confirmed"  # it was there already
    MERGED = "merged"  # the old fact now points to another one that says the same
    FORGOTTEN = "forgotten"  # nothing was stored: the user wanted this to be forgotten
    RETIRED = "retired"  # it no longer holds
    STALE = "stale"  # nothing was stored: the fact is not current any more, read again
    OUTDATED = "outdated"  # nothing was stored: this was replaced or ended since it was asked for


@dataclass(frozen=True)
class Change:
    outcome: Outcome
    fact: Fact | None  # the current one that has the content; None if nothing was stored


class Changed(Exception):
    """The facts are not those that someone has read before."""


Snapshot = frozenset[tuple[UUID, datetime | None]]  # what ``Facts.snapshot`` returns

# The user themselves, outside of any conversation. See ``Facts._confirm``.
_BY_HAND: Mapping[str, Any] = {"tainted": False, "run_ids": [], "reviewed_at": func.now()}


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
        super().__init__(engine, facts, Fact, *current, newest=(facts.c.confirmed_at.desc(),))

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
        by_hand: bool = False,
        conn: AsyncConnection | None = None,
    ) -> Change:
        """ADDED, CONFIRMED (``kind`` stays as it was), FORGOTTEN or OUTDATED.

        ``content`` is a sentence that can be understood alone. ``explicit``: the user asked
        to remember this, which overrides an earlier wish to forget it. ``tainted``: it may be
        what someone else wrote. ``run_id``: the run in which the user asked for it, at
        ``asked_at``. It may be late, and the user may have changed or forgotten it since.
        ``by_hand``: the user has written it outside of any conversation.
        """
        new = await _values(content, user_id, kind, source_episode_ids, embedding)
        new |= {"tainted": tainted, "run_ids": [run_id] if run_id else []}
        if by_hand:
            new["reviewed_at"] = func.now()
        async with self._changing(user_id, conn) as conn:
            same = await self._with_content(conn, new)
            if not same and await _outdated(conn, new, asked_at):
                return Change(Outcome.OUTDATED, None)
            allowed = await _allowed(conn, new, explicit, asked_at)
            if same:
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
        """UPDATED, or MERGED, CONFIRMED, FORGOTTEN, STALE, OUTDATED.

        The id stands for one version, so there is no need to name the version as well. STALE
        also if there is no such fact. ``newest`` has the one to replace instead, if any.

        A pin moves on to what takes the place, unless that may be what someone else wrote.
        """
        new = await _values(content, user_id, kind, source_episode_ids, embedding)
        new |= {"tainted": tainted, "run_ids": [run_id] if run_id else []}
        async with self._changing(user_id, conn) as conn:
            same = await self._with_content(conn, new)
            if not same and await _outdated(conn, new, asked_at):
                return Change(Outcome.OUTDATED, None)
            old = await self._current_row(conn, user_id, facts.c.id == fact_id)
            if old is None:
                return Change(Outcome.STALE, None)
            allowed = await _allowed(conn, new, explicit, asked_at)
            if same and same["id"] != fact_id:
                await _point(conn, fact_id, same["id"])
                sources = [*old["source_episode_ids"], *source_episode_ids]
                fact = await self._confirm(conn, same, sources, new, pin=old["pinned_at"])
                return Change(Outcome.MERGED, fact)
            if same and same["kind"] == kind:
                fact = await self._confirm(conn, same, source_episode_ids, new)
                return Change(Outcome.CONFIRMED, fact)
            if not same and not allowed:
                return Change(Outcome.FORGOTTEN, None)
            await _point(conn, fact_id, new["id"])
            if not tainted:
                new["pinned_at"] = old["pinned_at"]
            fact = await self._insert(conn, new, version=old["version"] + 1)
            return Change(Outcome.UPDATED, fact)

    async def edit(
        self,
        fact_id: UUID,
        content: str,
        *,
        user_id: str,
        kind: FactKind,
        embedding: Embedding | None = None,
    ) -> Change:
        """The user has written this in place of the fact, outside of any conversation. UPDATED,
        CONFIRMED if nothing is different, or STALE. Raises TooMuchPinned.

        Always their very words: other than ``supersede`` this makes a new version also if only
        the spelling is new. If another fact says the same, the new version replaces both.
        """
        new = await _values(content, user_id, kind, (), embedding)
        new |= {"tainted": False, "reviewed_at": func.now()}
        async with self._changing(user_id) as conn:
            old = await self._current_row(conn, user_id, facts.c.id == fact_id)
            if old is None:
                return Change(Outcome.STALE, None)
            if (old["content"], old["kind"]) == (new["content"], kind):
                return Change(Outcome.CONFIRMED, await self._confirm(conn, old, (), _BY_HAND))
            await _allowed(conn, new, True, None)  # they want it back, if it was forgotten
            before = await self._pinned_tokens(conn, user_id)
            same = await self._with_content(conn, new)
            replaced = {row["id"]: row for row in (old, same) if row}.values()
            for row in replaced:
                await _point(conn, row["id"], new["id"])
            new["pinned_at"] = old["pinned_at"] or (same and same["pinned_at"])
            version = max(row["version"] for row in replaced) + 1
            fact = await self._insert(conn, new, version=version)
            if fact.pinned_at:
                await self._check_pinned(conn, user_id, before)
            return Change(Outcome.UPDATED, fact)

    async def pin(self, fact_id: UUID, *, user_id: str) -> Change:
        """Every run is told of it from now on. CONFIRMED or STALE. Raises TooMuchPinned.

        The user has read it, so this confirms it as well. That is also why a pinned fact is
        never one that taints every run."""
        async with self._changing(user_id) as conn:
            row = await self._current_row(conn, user_id, facts.c.id == fact_id)
            if row is None:
                return Change(Outcome.STALE, None)
            if row["pinned_at"]:
                return Change(Outcome.CONFIRMED, Fact(**row))
            fact = await self._confirm(conn, row, (), _BY_HAND, pin=func.now())
            await self._check_pinned(conn, user_id, [])
            return Change(Outcome.CONFIRMED, fact)

    async def unpin(self, fact_id: UUID, *, user_id: str) -> Change:
        """The fact stays. CONFIRMED or STALE."""
        async with self._changing(user_id) as conn:
            if await self._current_row(conn, user_id, facts.c.id == fact_id) is None:
                return Change(Outcome.STALE, None)
            found = await conn.execute(
                update(facts)
                .where(facts.c.id == fact_id)
                .values(pinned_at=None)
                .returning(*self._columns())
            )
            return Change(Outcome.CONFIRMED, Fact(**found.mappings().one()))

    async def _pinned_tokens(self, conn: AsyncConnection, user_id: str) -> list[int]:
        query = self._select(user_id).where(facts.c.pinned_at.is_not(None))
        rows = (await conn.execute(query)).mappings()
        # Every day is as long as any other, so it does not matter in which time zone it is.
        return [
            line_tokens(line(pinned_label(row["kind"]), row["confirmed_at"].date(), row["content"]))
            for row in rows
        ]

    async def _check_pinned(
        self, conn: AsyncConnection, user_id: str, before: Sequence[int]
    ) -> None:
        """Only what the user does by hand is refused. That something they say in a conversation
        makes a pinned fact longer is no reason to forget it: ``recall`` cuts it then. ``before``:
        what an edit began with. One that makes too much a little less is welcome."""
        now = await self._pinned_tokens(conn, user_id)
        if len(now) > MAX_PINNED or sum(now) > max(PINNED_TOKENS, sum(before)):
            raise TooMuchPinned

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
            by = _BY_HAND if trusted else {"tainted": True, "run_ids": []}
            return await self._confirm(conn, row, source_episode_ids, by)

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
                .values(retired_at=func.now(), source_episode_ids=joined, pinned_at=None)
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
                    .values(
                        deleted_at=func.now(),
                        run_ids=func.array_cat(facts.c.run_ids, ran),
                        pinned_at=None,
                    )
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
            if found := await self._find_mentions(conn, user_id, episodes.c.id == episode_id):
                await hide_episodes(conn, user_id, found)

    async def _find_mentions(
        self, conn: AsyncConnection, user_id: str, where: ColumnElement[bool]
    ) -> set[UUID]:
        """Adds episodes to the sources of forgotten facts: those that are about the same or
        have all the words. Most of what is said again is never linked by learning. Returns them.

        This finds too many rather than too few. One that does not mention the fact after all
        is only hidden until the model has read it."""
        # The vector of the tombstone. That of the fact is not renewed once it is forgotten.
        near = episodes.c.embedding_model == tombstones.c.embedding_model
        near &= episodes.c.embedding.cosine_distance(tombstones.c.embedding) <= 1 - self._mentions
        words = func.tsvector_to_array(facts.c.tsv)
        spoken = func.tsvector_to_array(episodes.c.tsv).op("@>", is_comparison=True)(words)
        found = await conn.execute(
            select(facts.c.id, func.array_agg(episodes.c.id.distinct()).label("episodes"))
            .join(tombstones, tombstones.c.fact_id == facts.c.id)
            .join(episodes, episodes.c.user_id == facts.c.user_id)
            .where(
                where,
                facts.c.user_id == user_id,
                episodes.c.id != func.all(facts.c.source_episode_ids),
                near | (spoken & (func.cardinality(words) > 0)),
            )
            .group_by(facts.c.id)
        )
        mentions: set[UUID] = set()
        for row in found.all():
            joined = func.array_cat(facts.c.source_episode_ids, cast(row.episodes, ARRAY(Uuid)))
            await conn.execute(
                update(facts).where(facts.c.id == row.id).values(source_episode_ids=joined)
            )
            mentions.update(row.episodes)
        return mentions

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

    async def newest(self, fact_id: UUID, *, user_id: str) -> Fact | None:
        """The version that holds now, whichever is named. None if none does."""
        try:
            fact = (await self.history(fact_id, user_id=user_id))[0]
        except FactNotFound:
            return None
        return None if fact.retired_at else fact

    async def list_current(
        self,
        *,
        user_id: str,
        limit: int,
        offset: int = 0,
        kind: FactKind | None = None,
        pinned: bool = False,
    ) -> list[Fact]:
        """Those confirmed last come first. ``pinned``: only the pinned ones."""
        query = self._select(user_id).order_by(facts.c.confirmed_at.desc(), facts.c.id)
        if kind:
            query = query.where(facts.c.kind == kind)
        if pinned:
            query = query.where(facts.c.pinned_at.is_not(None))
        return await self._load(query.limit(limit).offset(offset))

    async def standing(
        self, embedding: Embedding | None, *, user_id: str, limit: int
    ) -> list[Hit[Fact]]:
        """What the user has pinned. Then, up to ``limit``, their other preferences and
        circumstances, those confirmed last first.

        One query: with two, a fact that is unpinned between them would be in both."""
        newest = (facts.c.confirmed_at.desc(), facts.c.id)
        others = (
            select(facts.c.id)
            .where(
                facts.c.user_id == user_id,
                *self.current,
                facts.c.kind.in_([FactKind.PREFERENCE, FactKind.PROFILE]),
                facts.c.pinned_at.is_(None),
            )
            .order_by(*newest)
            .limit(limit)
        )
        query = self._select(user_id).where(
            facts.c.pinned_at.is_not(None) | facts.c.id.in_(others.scalar_subquery())
        )
        return await self._hits(query.order_by(facts.c.pinned_at.nulls_last(), *newest), embedding)

    async def counts(self, *, user_id: str) -> dict[FactKind, int]:
        """How many current facts there are of each kind, without the kinds that have none."""
        query = (
            select(facts.c.kind, func.count())
            .where(facts.c.user_id == user_id, *self.current)
            .group_by(facts.c.kind)
        )
        async with self._engine.connect() as conn:
            return {FactKind(kind): count for kind, count in await conn.execute(query)}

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

    async def replaced_by_hand(
        self,
        content: str,
        embedding: Embedding | None,
        *,
        user_id: str,
        since: datetime,
        similarity: float,
    ) -> list[tuple[UUID, str]]:
        """Old versions that say the same as ``content``, or may do so, and whose successor the
        user has written or confirmed themselves after ``since``."""
        successor = facts.alias()
        same: ColumnElement[bool] = facts.c.content_hash == content_hash(content)
        if embedding:
            distance = facts.c.embedding.cosine_distance(list(embedding.vector))
            near = (facts.c.embedding_model == embedding.model) & (distance <= 1 - similarity)
            same |= func.coalesce(near, False)
        query = (
            select(facts.c.id, facts.c.content)
            .join(successor, successor.c.id == facts.c.superseded_by)
            .where(
                facts.c.user_id == user_id,
                facts.c.deleted_at.is_(None),
                successor.c.reviewed_at > since,
                same,
            )
            .order_by(facts.c.created_at, facts.c.id)
        )
        async with self._engine.connect() as conn:
            return [(row.id, row.content) for row in await conn.execute(query)]

    async def snapshot(self, *, user_id: str) -> Snapshot:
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

    async def set_episode_vector(self, id: UUID, embedding: Embedding, *, user_id: str) -> bool:
        """False if it is gone or hidden.

        It may have been without one when it was learned from, or when a fact was forgotten. Then
        only its words were compared, so it is screened again: in the same transaction, as nobody
        looks at an episode with a vector any more."""
        own = (episodes.c.id == id, episodes.c.user_id == user_id, episodes.c.hidden_at.is_(None))
        async with self._changing(user_id) as conn:
            result = await conn.execute(update(episodes).where(*own).values(embedding.columns()))
            if found := await self._find_mentions(conn, user_id, episodes.c.id == id):
                await hide_episodes(conn, user_id, found)
        return bool(result.rowcount)

    async def set_tombstone_vector(self, id: UUID, embedding: Embedding, *, user_id: str) -> bool:
        """False if the user wants the fact back meanwhile.

        Only now can episodes be found that say the same in other words, so they are hidden now."""
        own = (tombstones.c.id == id, tombstones.c.user_id == user_id)
        async with self._changing(user_id) as conn:
            result = await conn.execute(update(tombstones).where(*own).values(embedding.columns()))
            if found := await self._find_mentions(conn, user_id, tombstones.c.id == id):
                await hide_episodes(conn, user_id, found)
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
    async def batch(self, snapshot: Snapshot, *, user_id: str) -> AsyncIterator[AsyncConnection]:
        """One transaction for several changes, which get the connection.

        Raises ``Changed`` if a fact was added, replaced, retired, forgotten, or confirmed by
        hand since the snapshot, so that nobody changes facts because of what no longer holds.
        """
        async with self._changing(user_id) as conn:
            if await self._snapshot(conn, user_id) != snapshot:
                raise Changed
            yield conn

    async def _snapshot(self, conn: AsyncConnection, user_id: str) -> Snapshot:
        own = (facts.c.user_id == user_id, *self.current)
        current = select(facts.c.id, facts.c.reviewed_at).where(*own)
        forgotten = select(tombstones.c.id, null()).where(tombstones.c.user_id == user_id)
        found = await conn.execute(current.union_all(forgotten))
        return frozenset((id_, reviewed_at) for id_, reviewed_at in found)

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
        *,
        pin: Any = None,
    ) -> Fact:
        """``new``: who says it this time. One trustworthy source for the same words is enough.
        ``pin``: since when it is pinned, if it is not yet."""
        joined = list(dict.fromkeys([*row["source_episode_ids"], *sources]))
        tainted = row["tainted"] and new["tainted"]
        found = await conn.execute(
            update(facts)
            .where(facts.c.id == row["id"])
            .values(
                confirmed_at=func.now(),
                source_episode_ids=joined,
                tainted=tainted,
                run_ids=func.array_cat(facts.c.run_ids, cast(new["run_ids"], ARRAY(Uuid))),
                pinned_at=row["pinned_at"] or (None if tainted else pin),
                reviewed_at=new.get("reviewed_at", row["reviewed_at"]),
            )
            .returning(*self._columns())
        )
        return Fact(**found.mappings().one())

    async def _insert(self, conn: AsyncConnection, new: dict[str, Any], *, version: int) -> Fact:
        found = await conn.execute(
            insert(facts).values({**new, "version": version}).returning(*self._columns())
        )
        return Fact(**found.mappings().one())


def pinned_label(kind: FactKind) -> str:
    return f"pinned, {LABELS[kind]}"


def line(what: str, day: date, text: str) -> str:
    """How a run is told of a fact or an episode."""
    return f"- [{what}, {day}] {'\n  '.join(without_indent(text).split('\n'))}"


def without_indent(text: str) -> str:
    """All of the text that ``line`` shows."""
    return "\n".join(filter(None, (part.strip() for part in text.split("\n"))))


def line_tokens(line: str) -> int:
    """What may be pinned and what is shown of it are both counted with this."""
    return estimate_tokens(line) + 1  # and the end of the line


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


async def _outdated(conn: AsyncConnection, new: dict[str, Any], asked_at: datetime | None) -> bool:
    """The user has replaced or ended this after they asked for it. A call that is made again after
    a crash comes that late, and what they said last has to win."""
    if asked_at is None:
        return False
    successor = facts.alias()
    # It took the place of this by a call that found it there already. Not if this run itself has
    # said it as well: "I like both".
    merged = (successor.c.confirmed_at > asked_at) & ~successor.c.run_ids.overlap(
        cast(new["run_ids"], ARRAY(Uuid))
    )
    found = await conn.execute(
        select(facts.c.id)
        .outerjoin(successor, successor.c.id == facts.c.superseded_by)
        .where(
            facts.c.user_id == new["user_id"],
            facts.c.content_hash == new["content_hash"],
            facts.c.deleted_at.is_(None),  # see _allowed
            facts.c.superseded_by.is_not(None) | facts.c.retired_at.is_not(None),
            # Said since, by this very call or another one, or gone since.
            (facts.c.confirmed_at > asked_at)
            | (facts.c.retired_at > asked_at)
            | (successor.c.created_at > asked_at)
            | merged,
        )
        .limit(1)
    )
    return found.first() is not None


async def _point(conn: AsyncConnection, old: UUID, new: UUID) -> None:
    """The pin is not for what does not hold any more."""
    values = {"superseded_by": new, "pinned_at": None}
    await conn.execute(update(facts).where(facts.c.id == old).values(values))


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
