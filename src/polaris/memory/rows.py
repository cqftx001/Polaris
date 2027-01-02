"""What episodes and facts have in common: finding them by words and by meaning (Plan.md §5.3).

``recall`` fuses the two lists. All vectors of the user are compared, see ``db``.
"""

from __future__ import annotations

import asyncio
from array import array
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any
from uuid import UUID

from sqlalchemy import ColumnElement, Table, case, cast, func, select, update
from sqlalchemy.dialects.postgresql import TSQUERY
from sqlalchemy.ext.asyncio import AsyncEngine

from polaris.core._base import DomainModel
from polaris.core.text import storable
from polaris.rag.terms import terms, tsquery, tsvector

CANDIDATES = 20  # of each search


@dataclass(frozen=True)
class Embedding:
    """Vectors of different models cannot be compared, so each names its model."""

    model: str
    vector: array[float]

    def columns(self) -> dict[str, Any]:
        return {"embedding": list(self.vector), "embedding_model": self.model}


@dataclass(frozen=True)
class Hit[Record]:
    record: Record
    words: frozenset[str]  # that it has
    vector: list[float] | None  # None if it has none of the same model
    similarity: float | None  # with what was searched for


class MemoryRows[Record: DomainModel]:
    """Every method takes the ``user_id``. Another user's row looks as if it did not exist."""

    def __init__(
        self,
        engine: AsyncEngine,
        table: Table,
        record: type[Record],
        *current: ColumnElement[bool],
        newest: Sequence[ColumnElement[Any]],
    ):
        """``newest``: the order that has the newest first."""
        self._engine = engine
        self._table = table
        self._record = record
        self.current = current  # which rows can be found; the others are only history
        self._newest = newest

    async def by_words(self, words: list[str], *, user_id: str) -> list[Record]:
        """The best first. ``words`` are from ``rag.terms.query_terms``."""
        if not words:
            return []
        query = cast(tsquery(words), TSQUERY)
        # Not ts_rank_cd, for the reason given in rag.retrieve.
        rank = func.ts_rank(self._table.c.tsv, query)
        return await self._load(
            self._select(user_id)
            .where(self._table.c.tsv.op("@@")(query))
            .order_by(rank.desc(), self._table.c.id)
            .limit(CANDIDATES)
        )

    async def nearest(self, embedding: Embedding, *, user_id: str) -> list[Record]:
        """The nearest first, among those with a vector of the same model."""
        distance = self._table.c.embedding.cosine_distance(list(embedding.vector))
        return await self._load(
            self._select(user_id)
            .where(self._table.c.embedding_model == embedding.model)
            .order_by(distance, self._table.c.id)
            .limit(CANDIDATES)
        )

    async def search(
        self,
        words: list[str],
        embedding: Embedding | None,
        *where: ColumnElement[bool],
        user_id: str,
    ) -> tuple[list[Hit[Record]], list[Hit[Record]]]:
        """Those with some of the words, and the nearest ones. In both the best first."""
        by_words: list[Hit[Record]] = []
        nearest: list[Hit[Record]] = []
        found = self._select(user_id).where(*where).limit(CANDIDATES)
        if words:
            query = cast(tsquery(words), TSQUERY)
            rank = func.ts_rank(self._table.c.tsv, query)
            matching = found.where(self._table.c.tsv.op("@@")(query))
            by_words = await self._hits(matching.order_by(rank.desc(), self._table.c.id), embedding)
        if embedding:
            distance = self._table.c.embedding.cosine_distance(list(embedding.vector))
            same = found.where(self._table.c.embedding_model == embedding.model)
            nearest = await self._hits(same.order_by(distance, self._table.c.id), embedding)
        return by_words, nearest

    async def latest(self, *where: ColumnElement[bool], user_id: str, limit: int) -> list[Record]:
        """The newest first."""
        query = self._select(user_id).where(*where).order_by(*self._newest, self._table.c.id)
        return await self._load(query.limit(limit))

    async def _hits(self, query: Any, embedding: Embedding | None) -> list[Hit[Record]]:
        """``query``: of ``_select``. The vectors are only read if they can be compared."""
        columns: Sequence[Any] = [func.tsvector_to_array(self._table.c.tsv).label("_words")]
        if embedding:
            same = self._table.c.embedding_model == embedding.model
            distance = self._table.c.embedding.cosine_distance(list(embedding.vector))
            columns = [
                *columns,
                case((same, self._table.c.embedding)).label("_vector"),
                case((same, 1 - distance)).label("_similarity"),
            ]
        async with self._engine.connect() as conn:
            rows = (await conn.execute(query.add_columns(*columns))).mappings().all()
        hits = []
        for row in rows:
            vector = row.get("_vector")
            hits.append(
                Hit(
                    self._record(**{name: row[name] for name in self._record.model_fields}),
                    frozenset(row["_words"]),
                    None if vector is None else [float(x) for x in vector],
                    row.get("_similarity"),
                )
            )
        return hits

    async def without_vector(self, model: str, *, user_id: str, limit: int) -> list[Record]:
        """Those that ``nearest`` cannot find with this model, oldest first."""
        return await self._load(
            self._select(user_id)
            .where(self._table.c.embedding_model.is_distinct_from(model))
            .order_by(self._table.c.created_at, self._table.c.id)
            .limit(limit)
        )

    async def set_vector(self, id: UUID, embedding: Embedding, *, user_id: str) -> bool:
        """False if the row is gone. Only the curator changes the text of one, and it also adds
        the vectors, one thing after the other. So a vector cannot be outdated."""
        own = (self._table.c.id == id, self._table.c.user_id == user_id, *self.current)
        async with self._engine.begin() as conn:
            result = await conn.execute(update(self._table).where(*own).values(embedding.columns()))
        return bool(result.rowcount)

    def _columns(self) -> list[ColumnElement[Any]]:
        return [self._table.c[name] for name in self._record.model_fields]

    def _select(self, user_id: str) -> Any:
        return select(*self._columns()).where(self._table.c.user_id == user_id, *self.current)

    async def _load(self, query: Any) -> list[Record]:
        async with self._engine.connect() as conn:
            rows = (await conn.execute(query)).mappings().all()
        return [self._record(**row) for row in rows]


def clean(text: str, max_chars: int) -> str:
    text = str(storable(text)).strip()
    if not 0 < len(text) <= max_chars:
        raise ValueError(f"the text must have 1 to {max_chars} characters")
    return text


async def search_column(text: str) -> str:
    found = await asyncio.to_thread(terms, text)
    return tsvector(found)
