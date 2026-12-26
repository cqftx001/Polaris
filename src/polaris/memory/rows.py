"""What episodes and facts have in common: finding them by words and by meaning (Plan.md §5.3).

T3.4 fuses the two lists. All vectors of the user are compared, see ``db``.
"""

from __future__ import annotations

import asyncio
from array import array
from dataclasses import dataclass
from typing import Any
from uuid import UUID

from sqlalchemy import ColumnElement, Table, cast, func, select, update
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


class MemoryRows[Record: DomainModel]:
    """Every method takes the ``user_id``. Another user's row looks as if it did not exist."""

    def __init__(
        self,
        engine: AsyncEngine,
        table: Table,
        record: type[Record],
        *current: ColumnElement[bool],
    ):
        self._engine = engine
        self._table = table
        self._record = record
        self._current = current  # which rows can be found; the others are only history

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

    async def without_vector(self, model: str, *, user_id: str, limit: int) -> list[Record]:
        """Those that ``nearest`` cannot find with this model, oldest first."""
        return await self._load(
            self._select(user_id)
            .where(self._table.c.embedding_model.is_distinct_from(model))
            .order_by(self._table.c.created_at, self._table.c.id)
            .limit(limit)
        )

    async def set_vector(self, id: UUID, embedding: Embedding, *, user_id: str) -> bool:
        """False if the row is gone. Its text never changes, so the vector cannot be outdated."""
        own = (self._table.c.id == id, self._table.c.user_id == user_id, *self._current)
        async with self._engine.begin() as conn:
            result = await conn.execute(update(self._table).where(*own).values(embedding.columns()))
        return bool(result.rowcount)

    def _columns(self) -> list[ColumnElement[Any]]:
        return [self._table.c[name] for name in self._record.model_fields]

    def _select(self, user_id: str) -> Any:
        return select(*self._columns()).where(self._table.c.user_id == user_id, *self._current)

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
