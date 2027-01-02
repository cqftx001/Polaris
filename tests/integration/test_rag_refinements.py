"""The live retrieval path with isolated PostgreSQL data and deterministic embeddings."""

from __future__ import annotations

from collections.abc import AsyncIterator, Callable
from uuid import UUID, uuid4

import pytest
from sqlalchemy.ext.asyncio import AsyncEngine

from polaris.core.budget import Budget
from polaris.core.events import RunStatus
from polaris.core.journal import Journal
from polaris.core.messages import ToolCall
from polaris.core.sessions import Sessions
from polaris.db import create_engine
from polaris.model.mock import MockEmbedder
from polaris.rag.chunking import Chunk
from polaris.rag.documents import Documents
from polaris.rag.refine import Refinements
from polaris.rag.retrieve import Retriever, SearchMode
from polaris.rag.status import ALL, Collection
from polaris.tools.executor import ToolExecutor
from polaris.tools.registry import ToolContext, ToolRegistry
from polaris.tools.search import search_tool
from tests.integration.api_server import ALICE, BOB
from tests.integration.test_search import gateway, store

pytestmark = pytest.mark.integration


@pytest.fixture
async def engine(new_database: Callable[..., str]) -> AsyncIterator[AsyncEngine]:
    db = create_engine(new_database())
    try:
        yield db
    finally:
        await db.dispose()


async def test_history_is_only_the_immediately_preceding_success(engine: AsyncEngine) -> None:
    journal = Journal(engine)
    sessions = Sessions(engine, journal)
    session = await sessions.create(user_id=ALICE)
    embedder = MockEmbedder()
    retriever = Retriever(engine, gateway(embedder), refinements=Refinements(rewrite=True))

    async def turn(question: str, status: RunStatus) -> UUID:
        rid, _ = await sessions.start_run(session.id, question, user_id=ALICE, budget=Budget())
        await journal.set_status(rid, RunStatus.RUNNING)
        await journal.set_status(rid, status)
        return rid

    first = await turn("Redis 分布式锁", RunStatus.SUCCEEDED)
    second = await turn("它的超时呢", RunStatus.CANCELLED)
    third = await turn("它的重试呢", RunStatus.SUCCEEDED)
    await retriever.search("请帮我查一下它的超时机制", user_id=ALICE, scope=ALL, run_id=second)
    assert embedder.requests[-1] == ["Redis 分布式锁 它的超时机制"]
    for user, rid in [(ALICE, first), (BOB, second), (ALICE, third), (ALICE, None)]:
        await retriever.search("它的重试呢", user_id=user, scope=ALL, run_id=rid)
        assert embedder.requests[-1] == ["它的重试呢"]
    fourth = await turn("它在什么情况下失效", RunStatus.SUCCEEDED)
    await retriever.search("它在什么情况下失效", user_id=ALICE, scope=ALL, run_id=fourth)
    assert embedder.requests[-1] == ["它的重试呢 它在什么情况下失效"]
    await retriever.search("搜索引擎", user_id=ALICE, scope=ALL, run_id=second)
    assert embedder.requests[-1] == ["搜索引擎"]
    await retriever.search(
        "它的超时", user_id=ALICE, scope=ALL, run_id=second, mode=SearchMode.VECTOR
    )
    assert embedder.requests[-1] == ["它的超时"]


async def test_parent_windows_respect_gaps_and_render_citable_siblings(engine: AsyncEngine) -> None:
    doc = await store(
        engine,
        [
            Chunk("unrelated", ("A",), 1),
            Chunk("boundary", ("B",), 1),
            Chunk("needle", ("A",), 1),
            Chunk("definition", ("A",), 1),
            Chunk("evidence", ("A",), 1),
            Chunk("far away", ("A",), 1),
        ],
    )
    await store(engine, ["needle", "secret"], user=BOB)
    narrow = Retriever(engine, None, refinements=Refinements(parents=True))
    initial = await narrow.search("needle", user_id=ALICE, scope=ALL, limit=1)
    assert [h.text for h in initial.context] == ["definition"]
    retriever = Retriever(engine, None, refinements=Refinements(parents=True, parent_radius=2))
    result = await retriever.search("needle", user_id=ALICE, scope=ALL, limit=1)
    assert len(result.hits) == 1
    assert [h.text for h in result.context] == ["definition", "evidence"]
    assert not (await Retriever(engine, None).search("needle", user_id=ALICE, scope=ALL)).context
    baseline = await retriever.search("needle", user_id=ALICE, scope=ALL, mode=SearchMode.KEYWORD)
    assert not baseline.context
    tool = ToolExecutor(ToolRegistry([search_tool(retriever, ALL)]))
    request = ToolCall(id="c", name="search_documents", arguments={"query": "needle", "limit": 1})
    ctx = ToolContext(user_id=ALICE, run_id=uuid4(), invocation_id=uuid4())
    output = await tool.execute(request, ctx)
    assert output.status == "ok" and isinstance(output.data, dict)
    chunks = output.data["chunks"]
    assert isinstance(chunks, list) and len(chunks) == 3
    for shown, hit in zip(chunks, [*result.hits, *result.context], strict=True):
        assert isinstance(shown, dict)
        assert shown["chunk_id"] == hit.chunk_id and shown["document_id"] == str(doc)
        start, end = shown["start"], shown["end"]
        assert isinstance(start, int) and isinstance(end, int)
        assert output.content[start:end] == hit.text
    assert "secret" not in output.content
    assert output.content.endswith("Direct hits: 1. Neighboring passages: 2.")


async def test_neighbours_stay_in_the_collections_of_the_search(engine: AsyncEngine) -> None:
    document = await store(engine, ["before", "needle", "after"])
    retriever = Retriever(engine, None, refinements=Refinements(parents=True))
    general = frozenset({Collection.GENERAL})
    result = await retriever.search("needle", user_id=ALICE, scope=general, limit=1)
    assert [h.text for h in result.context] == ["before", "after"]
    await Documents(engine).move(document, Collection.RESUME, user_id=ALICE)
    result = await retriever.search("needle", user_id=ALICE, scope=general, limit=1)
    assert not result.hits and not result.context


async def test_parent_context_deduplicates_copies_across_notes(engine: AsyncEngine) -> None:
    await store(engine, ["needle v1", "shared"], title="a.md")
    await store(engine, ["needle v2", "shared"], title="b.md")
    retriever = Retriever(engine, None, refinements=Refinements(parents=True))
    result = await retriever.search("needle", user_id=ALICE, scope=ALL, limit=2)
    assert {h.text for h in result.hits} == {"needle v1", "needle v2"}
    assert [h.text for h in result.context] == ["shared"]


async def test_no_neighbors_preserves_tool_output(
    engine: AsyncEngine, monkeypatch: pytest.MonkeyPatch
) -> None:
    await store(engine, ["needle"])
    monkeypatch.setattr("polaris.tools.search.new_id", lambda: "01234567")
    monkeypatch.setenv("POLARIS_RAG", "")
    request = ToolCall(id="c", name="search_documents", arguments={"query": "needle"})
    ctx = ToolContext(user_id=ALICE, run_id=uuid4(), invocation_id=uuid4())
    baseline = Retriever(engine, None)
    plain = await baseline.search("needle", user_id=ALICE, scope=ALL)
    tool = ToolExecutor(ToolRegistry([search_tool(baseline, ALL)]))
    expected = await tool.execute(request, ctx)
    assert expected.status == "ok"
    for options in (Refinements.configured(), Refinements(parents=True)):
        retriever = Retriever(engine, None, refinements=options)
        assert await retriever.search("needle", user_id=ALICE, scope=ALL) == plain
        tool = ToolExecutor(ToolRegistry([search_tool(retriever, ALL)]))
        actual = await tool.execute(request, ctx)
        assert actual.content == expected.content
        assert actual.data == expected.data


async def test_short_follow_up_recovers_a_missing_subject_without_embeddings(
    engine: AsyncEngine,
) -> None:
    journal = Journal(engine)
    sessions = Sessions(engine, journal)
    session = await sessions.create(user_id=ALICE)
    await store(engine, ["Redis", "PostgreSQL"])
    first, _ = await sessions.start_run(session.id, "Redis", user_id=ALICE, budget=Budget())
    await journal.set_status(first, RunStatus.RUNNING)
    await journal.set_status(first, RunStatus.SUCCEEDED)
    rid, _ = await sessions.start_run(session.id, "它的用途", user_id=ALICE, budget=Budget())
    plain = await Retriever(engine, None).search("它的用途", user_id=ALICE, scope=ALL, run_id=rid)
    assert not plain.hits
    enhanced = Retriever(engine, None, refinements=Refinements(rewrite=True))
    answer = await enhanced.search("它的用途", user_id=ALICE, scope=ALL, run_id=rid)
    assert [h.text for h in answer.hits] == ["Redis"]
    other = await enhanced.search("那 PostgreSQL 呢", user_id=ALICE, scope=ALL, run_id=rid)
    assert [h.text for h in other.hits] == ["PostgreSQL"]
