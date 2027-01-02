"""Search in a user's documents by words and by meaning.

Both searches filter by ``user_id`` in SQL, and by the collections of the documents if only some
are asked for. For the words that is all there is to it. An HNSW index, however, first finds the
nearest vectors of all users and filters them afterwards, so a user with few documents beside one
with many would get little or nothing. The same goes for a small collection.
Therefore:

- Up to ``exact_limit`` chunks, all vectors of the user are compared. This is exact, and
  takes some milliseconds.
- Above that, the index is used, and goes on until it has enough (``iterative_scan``). Without
  statistics about the tables, which small ones may never get, the planner would rather sort
  all, so sorting is turned off for this query.
- It gives up after ``hnsw.max_scan_tuples``, and some vectors cannot be reached through the
  index at all. If it found too few, all are compared after all.
"""

from __future__ import annotations

import asyncio
import logging
from array import array
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from enum import StrEnum
from typing import Any
from uuid import UUID

from sqlalchemy import ColumnElement, cast, func, literal, select
from sqlalchemy.dialects.postgresql import TSQUERY
from sqlalchemy.ext.asyncio import AsyncConnection, AsyncEngine

from polaris.core.text import storable
from polaris.db import chunks, documents, messages, runs
from polaris.model.embedding import EmbeddingGateway
from polaris.model.types import ModelProviderError
from polaris.observability import tracing
from polaris.rag.fusion import fuse
from polaris.rag.refine import Refinements, follow_up, rerank, rewrite
from polaris.rag.status import ALL, DocumentStatus, Scope
from polaris.rag.terms import query_terms, tsquery

logger = logging.getLogger(__name__)

MAX_QUERY_CHARS = 1000
MAX_RESULTS = 20
CANDIDATES = 20  # of each search
MAX_CONTEXT_CHARS = 4000
EXACT_LIMIT = 5000
_EF_SEARCH = "100"  # how thoroughly the index searches; pgvector's default is 40


class SearchMode(StrEnum):
    HYBRID = "hybrid"
    KEYWORD = "keyword"
    VECTOR = "vector"


class VectorSearchUnavailable(Exception):
    """There is no embedding service, or it does not answer."""


@dataclass(frozen=True)
class Hit:
    chunk_id: int
    document_id: UUID
    title: str
    headings: tuple[str, ...]
    page: int | None  # of a PDF, or slide of a PPTX, from 1
    text: str
    score: float
    keyword_rank: int | None = None  # from 1; None if that search did not find it
    vector_rank: int | None = None


@dataclass(frozen=True)
class SearchResult:
    hits: list[Hit]
    # False: some or all documents were only searched by their words. Either the query has no
    # vector, or theirs are from another model.
    complete: bool = True
    # True: in every way that this server has, if that is only by words then by some words.
    thorough: bool = True
    context: list[Hit] = field(default_factory=list)


class Retriever:
    def __init__(
        self,
        engine: AsyncEngine,
        embeddings: EmbeddingGateway | None,
        *,
        refinements: Refinements | None = None,
        exact_limit: int = EXACT_LIMIT,
        embedding_timeout_s: float | None = None,
    ):
        self.options = refinements or Refinements()
        self._engine = engine
        self._embeddings = embeddings
        self._exact_limit = exact_limit
        if embedding_timeout_s is None and embeddings:
            embedding_timeout_s = embeddings.query_timeout_s
        self._embedding_timeout_s = embedding_timeout_s

    async def search(
        self,
        query: str,
        *,
        user_id: str,
        scope: Scope,
        limit: int = 5,
        mode: SearchMode = SearchMode.HYBRID,
        run_id: UUID | None = None,
    ) -> SearchResult:
        """The best chunks of this user's documents in the collections of ``scope``.

        ``scope`` has no default: who forgets it must not search everything. ``ALL`` says so.

        A HYBRID search without embeddings falls back to the words. A VECTOR search raises
        VectorSearchUnavailable: who asks for it wants to measure it.
        """
        if not 0 < len(query) <= MAX_QUERY_CHARS or not 0 < limit <= MAX_RESULTS:
            raise ValueError("the query or the limit is out of range")
        if not scope:
            raise ValueError("a search needs at least one collection")
        query = storable(query)
        options = self.options if mode is SearchMode.HYBRID else Refinements()
        if options.rewrite:
            previous = ""
            if run_id and follow_up(query):
                previous = await self._previous(run_id, user_id)
            query = rewrite(query, previous, max_chars=MAX_QUERY_CHARS)
        with tracing.search(mode):
            words: list[str] = []
            if mode is not SearchMode.VECTOR:
                words = await asyncio.to_thread(query_terms, query)
            vector = None
            complete = True
            if mode is not SearchMode.KEYWORD:
                try:
                    vector = await self._embed(query)
                except VectorSearchUnavailable:
                    if mode is SearchMode.VECTOR:
                        raise
                    complete = False
            async with self._engine.connect() as conn:
                # Both searches see the same documents, also if one is deleted meanwhile.
                await conn.execution_options(isolation_level="REPEATABLE READ")
                by_word = await self._by_word(conn, user_id, scope, words) if words else []
                nearest: list[Any] = []
                exact = None
                if vector is not None:
                    nearest, exact = await self._by_vector(conn, user_id, scope, vector)
                    complete = not await self._has_other_vectors(conn, user_id, scope)
            candidates = _merge(by_word, nearest)
            if options.rerank:
                candidates = await rerank(query, words, candidates[:CANDIDATES], options)
            hits = candidates[:limit]
            context = await self._parents(hits, user_id, scope) if options.parents and hits else []
            tracing.searched(
                keyword=len(by_word),
                vector=len(nearest),
                results=len(hits),
                complete=complete,
                exact=exact,
            )
        by_words_only = self._embeddings is None and bool(words)
        return SearchResult(hits, complete, complete or by_words_only, context)

    async def _previous(self, run_id: UUID, user_id: str) -> str:
        # Never consult a later turn, another user, or a workflow's parent session.
        old = runs.alias("old")
        query = (
            select(old.c.status, messages.c.content_json["content"].astext)
            .select_from(
                runs.join(old, old.c.session_id == runs.c.session_id).join(
                    messages, messages.c.id == old.c.input_msg_id
                )
            )
            .where(
                runs.c.id == run_id,
                runs.c.user_id == user_id,
                old.c.user_id == user_id,
                runs.c.parent_ref.is_(None),
                old.c.parent_ref.is_(None),
                messages.c.role == "user",
                old.c.input_msg_id < runs.c.input_msg_id,
            )
            .order_by(old.c.input_msg_id.desc())
            .limit(1)
        )
        async with self._engine.connect() as conn:
            row = (await conn.execute(query)).first()
            # A failed or cancelled turn breaks continuity. Do not skip over it.
            return str(row[1] or "") if row and row[0] == "succeeded" else ""

    async def _parents(self, hits: list[Hit], user_id: str, scope: Scope) -> list[Hit]:
        # A bounded parent window around the child in its section. Keep the original
        # chunk ids and offsets so a quote from a sibling never cites the anchor.
        anchor = chunks.alias("anchor")
        radius = self.options.parent_radius
        query = (
            _chunks_of(user_id, scope)
            .add_columns(anchor.c.id.label("anchor"), (chunks.c.ord - anchor.c.ord).label("offset"))
            .join(
                anchor,
                (anchor.c.document_id == chunks.c.document_id)
                & (anchor.c.headings == chunks.c.headings)
                & anchor.c.page.is_not_distinct_from(chunks.c.page)
                & chunks.c.ord.between(anchor.c.ord - radius, anchor.c.ord + radius),
            )
            .where(
                anchor.c.user_id == user_id,
                anchor.c.id.in_([h.chunk_id for h in hits]),
                chunks.c.id != anchor.c.id,
            )
        )
        async with self._engine.connect() as conn:
            rows = (await conn.execute(query)).all()
        neighbors = {
            (row.anchor, row.offset): Hit(
                row.id, row.document_id, row.title, tuple(row.headings), row.page, row.text, 0
            )
            for row in rows
        }
        return parent_context(hits, neighbors, radius)

    async def _embed(self, query: str) -> array[float]:
        if self._embeddings is None:
            raise VectorSearchUnavailable
        try:
            async with asyncio.timeout(self._embedding_timeout_s):
                return await self._embeddings.embed_query(query)
        except (ModelProviderError, TimeoutError) as error:
            # Only the kind: the text of the error may repeat the query.
            kind = error.kind if isinstance(error, ModelProviderError) else "TimeoutError"
            logger.warning("no vector for a search: %s", kind)
            raise VectorSearchUnavailable from error

    async def _by_word(
        self, conn: AsyncConnection, user_id: str, scope: Scope, words: list[str]
    ) -> list[Any]:
        query = cast(tsquery(words), TSQUERY)
        # Not ts_rank_cd: for terms joined by OR it only counts how often any of them occurs,
        # so one term five times would beat all the terms once.
        rank = func.ts_rank(chunks.c.tsv, query)
        found = await conn.execute(
            _chunks_of(user_id, scope)
            .where(chunks.c.tsv.op("@@")(query))
            .order_by(rank.desc(), chunks.c.id)
            .limit(CANDIDATES)
        )
        return list(found)

    async def _by_vector(
        self, conn: AsyncConnection, user_id: str, scope: Scope, vector: array[float]
    ) -> tuple[list[Any], bool]:
        """The flag says if all vectors were compared."""
        own = select(literal(1)).where(chunks.c.user_id == user_id)
        if scope != ALL:
            own = own.join(documents, documents.c.id == chunks.c.document_id)
            own = own.where(*_within(scope))
        own = own.limit(self._exact_limit + 1)
        size = await conn.execute(select(func.count()).select_from(own.subquery()))
        if size.scalar_one() > self._exact_limit:
            await conn.execute(
                select(
                    func.set_config("hnsw.iterative_scan", "strict_order", True),
                    func.set_config("hnsw.ef_search", _EF_SEARCH, True),
                    func.set_config("enable_sort", "off", True),
                )
            )
            distance = chunks.c.embedding.cosine_distance(list(vector))
            found = await conn.execute(
                self._comparable(user_id, scope).order_by(distance).limit(CANDIDATES)
            )
            if len(rows := list(found)) == CANDIDATES:
                return rows, False
        # MATERIALIZED keeps the planner from using the index.
        mine = (
            self._comparable(user_id, scope)
            .add_columns(chunks.c.embedding)
            .cte("mine")
            .prefix_with("MATERIALIZED", dialect="postgresql")
        )
        distance = mine.c.embedding.cosine_distance(list(vector))
        columns = [column for column in mine.c if column.name != "embedding"]
        found = await conn.execute(select(*columns).order_by(distance, mine.c.id).limit(CANDIDATES))
        return list(found), True

    async def _has_other_vectors(self, conn: AsyncConnection, user_id: str, scope: Scope) -> bool:
        assert self._embeddings
        others = select(documents.c.id).where(
            documents.c.user_id == user_id,
            documents.c.status == DocumentStatus.READY,
            documents.c.embedding_model != self._embeddings.model,
            *_within(scope),
        )
        return bool((await conn.execute(select(others.exists()))).scalar_one())

    def _comparable(self, user_id: str, scope: Scope) -> Any:
        """Vectors of another model mean something else. Their documents have to be deleted and
        uploaded again; until then they are found by their words."""
        assert self._embeddings
        return _chunks_of(user_id, scope).where(
            documents.c.embedding_model == self._embeddings.model
        )


def parent_context(
    hits: Sequence[Hit], neighbors: Mapping[tuple[int, int], Hit], radius: int
) -> list[Hit]:
    """Visit every child's immediate neighbors before extending a window further."""
    seen = {h.chunk_id for h in hits}
    content = {(*h.headings, h.text) for h in hits}
    remaining = MAX_CONTEXT_CHARS
    context: list[Hit] = []
    directions = [(child, step) for child in hits for step in (-1, 1)]
    for distance in range(1, radius + 1):
        continuing = []
        for child, step in directions:
            row = neighbors.get((child.chunk_id, step * distance))
            if (
                row is None
                or row.document_id != child.document_id
                or row.headings != child.headings
                or row.page != child.page
            ):
                continue  # Never jump over a section boundary or a missing chunk.
            key = (*row.headings, row.text)
            if row.chunk_id not in seen and key not in content:
                if len(row.text) > remaining:
                    continue
                context.append(replace(row, score=child.score))
                seen.add(row.chunk_id)
                content.add(key)
                remaining -= len(row.text)
            continuing.append((child, step))
        directions = continuing
    return context


def _within(scope: Scope) -> list[ColumnElement[bool]]:
    """Conditions about ``documents``. None for ALL, so that its queries stay as they were."""
    return [] if scope == ALL else [documents.c.collection.in_(sorted(scope))]


def _chunks_of(user_id: str, scope: Scope) -> Any:
    return (
        select(
            chunks.c.id,
            chunks.c.document_id,
            documents.c.title,
            chunks.c.headings,
            chunks.c.page,
            chunks.c.text,
        )
        .join(documents, documents.c.id == chunks.c.document_id)
        .where(
            chunks.c.user_id == user_id,
            documents.c.status == DocumentStatus.READY,
            *_within(scope),
        )
    )


def _merge(by_word: Sequence[Any], nearest: Sequence[Any]) -> list[Hit]:
    rows = {row.id: row for row in (*by_word, *nearest)}
    word_ranks = {row.id: rank for rank, row in enumerate(by_word, 1)}
    vector_ranks = {row.id: rank for rank, row in enumerate(nearest, 1)}
    hits: list[Hit] = []
    seen: set[tuple[str, ...]] = set()
    for chunk_id, score in fuse([list(word_ranks), list(vector_ranks)]):
        row = rows[chunk_id]
        same = (*row.headings, row.text)
        if same in seen:  # e.g. two versions of the same notes
            continue
        seen.add(same)
        hits.append(
            Hit(
                chunk_id=chunk_id,
                document_id=row.document_id,
                title=row.title,
                headings=tuple(row.headings),
                page=row.page,
                text=row.text,
                score=score,
                keyword_rank=word_ranks.get(chunk_id),
                vector_rank=vector_ranks.get(chunk_id),
            )
        )
    return hits
