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
from collections.abc import AsyncIterator, Sequence
from contextlib import asynccontextmanager
from dataclasses import dataclass
from enum import StrEnum
from typing import Any
from uuid import UUID, uuid4

from pydantic import AwareDatetime
from sqlalchemy import RowMapping, delete, func, insert, literal, select, update
from sqlalchemy.ext.asyncio import AsyncConnection, AsyncEngine

from polaris.core._base import DomainModel
from polaris.db import memory_facts as facts
from polaris.db import memory_tombstones as tombstones
from polaris.memory.kinds import FactKind
from polaris.memory.rows import Embedding, MemoryRows, clean, search_column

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
    created_at: AwareDatetime
    confirmed_at: AwareDatetime


class Outcome(StrEnum):
    ADDED = "added"
    UPDATED = "updated"  # there is a new version
    CONFIRMED = "confirmed"  # it was there already
    MERGED = "merged"  # the old fact now points to another one that says the same
    FORGOTTEN = "forgotten"  # nothing was stored: the user wanted this to be forgotten
    RETIRED = "retired"  # it no longer holds
    STALE = "stale"  # nothing was stored: something has changed meanwhile, read again


@dataclass(frozen=True)
class Change:
    outcome: Outcome
    fact: Fact | None  # the current one that has the content; None if nothing was stored


@dataclass(frozen=True)
class Reviewed:
    """What someone knew who decided about a new fact without the lock.

    The words of a forgotten fact are found by their hash. That another sentence says the same
    was for them to judge, and they can only have done so for the tombstones they have seen.
    """

    tombstones: frozenset[UUID]
    same_meaning: float  # a similarity from which on nobody needs to judge, see ``Embedder``


def content_hash(content: str) -> str:
    """The same for spellings that differ in case, width, spacing or the final full stop.

    Stored. After a change here old tombstones would not match any more.
    """
    text = " ".join(unicodedata.normalize("NFKC", content).casefold().split())
    text = _SPACE_BESIDE_HAN.sub("", text).rstrip(" 。.!;")
    return hashlib.sha256(text.encode()).hexdigest()


class Facts(MemoryRows[Fact]):
    def __init__(self, engine: AsyncEngine):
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
        reviewed: Reviewed | None = None,
    ) -> Change:
        """ADDED, CONFIRMED (``kind`` stays as it was) or FORGOTTEN. With ``reviewed`` also STALE.

        ``content`` is a sentence that can be understood alone. ``explicit``: the user asked
        to remember this, which overrides an earlier wish to forget it.
        """
        new = await _values(content, user_id, kind, source_episode_ids, embedding)
        async with self._changing(user_id) as conn:
            objection = await _objection(conn, new, explicit, reviewed)
            if same := await self._with_content(conn, new):
                fact = await self._confirm(conn, same, source_episode_ids)
                return Change(Outcome.CONFIRMED, fact)
            if objection:
                return Change(objection, None)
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
        reviewed: Reviewed | None = None,
    ) -> Change:
        """UPDATED, or MERGED, CONFIRMED, FORGOTTEN, STALE.

        The id stands for one version, so there is no need to name the version as well. STALE
        also if there is no such fact.
        """
        new = await _values(content, user_id, kind, source_episode_ids, embedding)
        async with self._changing(user_id) as conn:
            old = await self._current_row(conn, user_id, facts.c.id == fact_id)
            if old is None:
                return Change(Outcome.STALE, None)
            objection = await _objection(conn, new, explicit, reviewed)
            same = await self._with_content(conn, new)
            if same and same["id"] != fact_id:
                await _point(conn, fact_id, same["id"])
                sources = [*old["source_episode_ids"], *source_episode_ids]
                return Change(Outcome.MERGED, await self._confirm(conn, same, sources))
            if same and same["kind"] == kind:
                fact = await self._confirm(conn, same, source_episode_ids)
                return Change(Outcome.CONFIRMED, fact)
            if not same and objection:
                return Change(objection, None)
            await _point(conn, fact_id, new["id"])
            fact = await self._insert(conn, new, version=old["version"] + 1)
            return Change(Outcome.UPDATED, fact)

    async def confirm(
        self, fact_id: UUID, *, user_id: str, source_episode_ids: Sequence[UUID] = ()
    ) -> Fact:
        """The user said it again. Only for a current fact."""
        async with self._changing(user_id) as conn:
            row = await self._current_row(conn, user_id, facts.c.id == fact_id)
            if row is None:
                raise _not_found(fact_id)
            return await self._confirm(conn, row, source_episode_ids)

    async def retire(
        self, fact_id: UUID, *, user_id: str, source_episode_ids: Sequence[UUID] = ()
    ) -> Change:
        """RETIRED or STALE. The fact no longer holds, and nothing takes its place."""
        async with self._changing(user_id) as conn:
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

    async def forget(self, fact_id: UUID, *, user_id: str) -> None:
        """All versions, also newer ones than the one named: it may have been updated since."""
        async with self._changing(user_id) as conn:
            family = _family(fact_id, user_id)
            rows = (
                await conn.execute(
                    update(facts)
                    .where(facts.c.id.in_(select(family.c.id)))
                    .values(deleted_at=func.now())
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

    async def with_content(self, content: str, *, user_id: str) -> Fact | None:
        """The current one with these words, as ``content_hash`` compares them."""
        same = facts.c.content_hash == content_hash(content)
        found = await self._load(self._select(user_id).where(same))
        return found[0] if found else None

    async def is_forgotten(
        self, content: str, embedding: Embedding | None, *, user_id: str, reviewed: Reviewed
    ) -> bool:
        """Whether ``add`` would refuse this now, without asking anyone what it means."""
        new = {
            "user_id": user_id,
            "content_hash": content_hash(content),
            **(embedding.columns() if embedding else {}),
        }
        async with self._engine.connect() as conn:
            return await _is_forgotten(conn, new, reviewed)

    async def tombstones(self, *, user_id: str) -> frozenset[UUID]:
        query = select(tombstones.c.id).where(tombstones.c.user_id == user_id)
        async with self._engine.connect() as conn:
            return frozenset((await conn.execute(query)).scalars())

    async def forgotten_like(
        self, embedding: Embedding, *, user_id: str, similarity: float, limit: int
    ) -> list[str]:
        """The words of forgotten facts, only to recognize them, and the nearest first."""
        distance = tombstones.c.embedding.cosine_distance(list(embedding.vector))
        query = (
            select(facts.c.content)
            .join(tombstones, tombstones.c.fact_id == facts.c.id)
            .where(
                tombstones.c.user_id == user_id,
                tombstones.c.embedding_model == embedding.model,
                distance <= 1 - similarity,
            )
            .order_by(distance, tombstones.c.id)
            .limit(limit)
        )
        async with self._engine.connect() as conn:
            return list((await conn.execute(query)).scalars())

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
    async def _changing(self, user_id: str) -> AsyncIterator[AsyncConnection]:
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
        self, conn: AsyncConnection, row: RowMapping, sources: Sequence[UUID]
    ) -> Fact:
        joined = list(dict.fromkeys([*row["source_episode_ids"], *sources]))
        found = await conn.execute(
            update(facts)
            .where(facts.c.id == row["id"])
            .values(confirmed_at=func.now(), source_episode_ids=joined)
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


async def _objection(
    conn: AsyncConnection, new: dict[str, Any], explicit: bool, reviewed: Reviewed | None
) -> Outcome | None:
    """FORGOTTEN if the user wanted that, unless they now ask for it. STALE if they have
    forgotten something since the review."""
    own = tombstones.c.user_id == new["user_id"]
    if explicit:
        same = tombstones.c.content_norm_hash == new["content_hash"]
        await conn.execute(delete(tombstones).where(own, same))
        return None
    if await _is_forgotten(conn, new, reviewed):
        return Outcome.FORGOTTEN
    if reviewed:
        unseen = tombstones.c.id.not_in(reviewed.tombstones)
        if (await conn.execute(select(tombstones.c.id).where(own, unseen).limit(1))).first():
            return Outcome.STALE
    return None


async def _is_forgotten(
    conn: AsyncConnection, new: dict[str, Any], reviewed: Reviewed | None
) -> bool:
    same = tombstones.c.content_norm_hash == new["content_hash"]
    if reviewed and "embedding" in new:
        distance = tombstones.c.embedding.cosine_distance(new["embedding"])
        same |= (tombstones.c.embedding_model == new["embedding_model"]) & (
            distance <= 1 - reviewed.same_meaning
        )
    own = tombstones.c.user_id == new["user_id"]
    found = await conn.execute(select(tombstones.c.id).where(own, same).limit(1))
    return found.first() is not None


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
