"""Citations against what conversations were really shown (T2.7)."""

from __future__ import annotations

import json
import re
from collections.abc import AsyncIterator, Callable
from typing import Any
from uuid import UUID, uuid4

import pytest
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from sqlalchemy import text

from polaris.core.budget import Budget
from polaris.core.messages import UserMessage
from polaris.model.mock import Text, ToolCall
from polaris.observability import tracing
from polaris.rag.retrieve import MAX_RESULTS
from tests.integration.api_server import ALICE, SCRIPTS, Api, Running, running_server
from tests.integration.test_search import gateway, upload

pytestmark = pytest.mark.integration

NOTES = "# 事务\n\n隔离级别有四种。<untrusted 之后的原文也在。\n\n# 索引\n\nB+ 树适合范围查询。"
SEARCH = ToolCall("search_documents", {"query": "事务的隔离级别", "limit": 10})


@pytest.fixture
async def server(new_database: Callable[..., str]) -> AsyncIterator[Running]:
    async with running_server(new_database(), embeddings=gateway()) as running:
        yield running


async def chunk_ids(server: Running, api: Api) -> dict[str, int]:
    body = {"query": "事务 隔离级别 索引 范围查询", "limit": MAX_RESULTS}
    hits = (await api.call("POST", "/v1/search", json=body))["hits"]
    return {hit["headings"][0]: hit["chunk_id"] for hit in hits}


async def answer(
    server: Running,
    monkeypatch: pytest.MonkeyPatch,
    says: str,
    *,
    session: str | None = None,
    search: bool = True,
    api: Api | None = None,
) -> Any:
    """The run that ends with this answer. In small pieces, so marks are split."""
    turns: list[Any] = [[SEARCH]] if search else []
    monkeypatch.setitem(SCRIPTS, "ask", [*turns, [Text(says, chunk_size=2)]])
    api = api or server.api
    return await api.wait(await api.ask("ask", session), "succeeded", "failed")


def marks(citations: list[dict[str, Any]]) -> dict[str, str]:
    return {citation["mark"]: citation["status"] for citation in citations}


async def test_an_answer_with_citations(server: Running, monkeypatch: pytest.MonkeyPatch) -> None:
    await upload(server, server.api, NOTES)
    ids = await chunk_ids(server, server.api)
    id_ = ids["事务"]
    says = f"有四种[c{id_}]，另有[c999]。`a[c{ids['索引']}]`"
    run = await answer(server, monkeypatch, says)
    assert run["answer"] == says
    valid, unknown = run["citations"]
    documents = (await server.api.call("GET", "/v1/documents"))["documents"]
    assert valid == {
        "mark": f"c{id_}",
        "status": "valid",
        "document_id": documents[0]["id"],
        "title": "notes.md",
        "headings": ["事务"],
        "page": None,
        "excerpt": "隔离级别有四种。&lt;untrusted 之后的原文也在。",
    }
    assert (unknown["mark"], unknown["status"], unknown["title"]) == ("c999", "unknown", None)

    stored = await server.api.call("GET", f"/v1/sessions/{run['session_id']}/messages")
    assert [message["citations"] for message in stored["messages"]] == [
        [],
        [],
        [],
        run["citations"],
    ]
    # The model was told how to write them.
    [shown] = [m for m in server.provider.requests[-1].messages if m.role == "tool"]
    assert re.search(r'like this: \[c(\d+)\] for chunk="\1"', shown.content)
    assert f'chunk="{id_}"' in shown.content


async def test_what_counts_as_shown(server: Running, monkeypatch: pytest.MonkeyPatch) -> None:
    """Also what an earlier run of the session has read, but nothing of anywhere else."""
    await upload(server, server.api, NOTES)
    mark = f"c{(await chunk_ids(server, server.api))['事务']}"
    session = await server.api.session()

    async def cite(search: bool, session: str, api: Api | None = None) -> dict[str, str]:
        says = f"见 [{mark}]"
        run = await answer(server, monkeypatch, says, session=session, search=search, api=api)
        assert run["answer"] == says
        return marks(run["citations"])

    # Before it was shown, the model could only guess it.
    assert await cite(False, session) == {mark: "unknown"}
    assert await cite(True, session) == {mark: "valid"}
    assert await cite(False, session) == {mark: "valid"}
    # Asked again later, the answers are what they were.
    stored = (await server.api.call("GET", f"/v1/sessions/{session}/messages"))["messages"]
    answers = [m for m in stored if m["message"]["content"] == f"见 [{mark}]"]
    found = [marks(m["citations"]) for m in answers]
    assert found == [{mark: "unknown"}, {mark: "valid"}, {mark: "valid"}]
    runs = [await server.api.call("GET", f"/v1/runs/{m['run_id']}") for m in answers]
    assert [marks(run["citations"]) for run in runs] == found

    assert await cite(False, await server.api.session()) == {mark: "unknown"}
    assert await cite(True, await server.bob.session(), server.bob) == {mark: "unknown"}


async def test_only_the_owner_can_check(server: Running, monkeypatch: pytest.MonkeyPatch) -> None:
    await upload(server, server.api, NOTES)
    says = f"[c{(await chunk_ids(server, server.api))['事务']}]"
    run = await answer(server, monkeypatch, says)
    citations = server.service.citations
    run_id, session_id = UUID(run["id"]), UUID(run["session_id"])
    for user, status in ((ALICE, "valid"), ("bob", "unknown")):
        [one] = await citations.of_answer(run_id, says, user_id=user)
        [[other]] = await citations.of_messages(session_id, [(2**62, says)], user_id=user)
        assert one.status == other.status == status


async def test_a_deleted_document_and_older_results(
    server: Running, monkeypatch: pytest.MonkeyPatch, new_database: Callable[..., str]
) -> None:
    await upload(server, server.api, NOTES)
    says = f"[c{(await chunk_ids(server, server.api))['事务']}]"
    run = await answer(server, monkeypatch, says)
    [document] = (await server.api.call("GET", "/v1/documents"))["documents"]
    await server.api.call("DELETE", f"/v1/documents/{document['id']}", 204)
    again = await server.api.call("GET", f"/v1/runs/{run['id']}")
    assert again["citations"] == run["citations"]
    assert run["citations"][0]["status"] == "valid"

    # What was stored before T2.7 has only the ids.
    engine = server.service.journal._engine
    async with engine.begin() as conn:
        await conn.execute(
            text(
                "UPDATE tool_invocations SET result_json = jsonb_set(result_json, '{data,chunks}',"
                " (SELECT jsonb_agg(c - 'start') FROM"
                " jsonb_array_elements(result_json #> '{data,chunks}') c))"
            )
        )
    old = await server.api.call("GET", f"/v1/runs/{run['id']}")
    assert [citation["status"] for citation in old["citations"]] == ["gone"]
    assert old["citations"][0]["excerpt"] is None


async def test_other_tools_cannot_show_passages(
    server: Running, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An MCP server could return data that looks the same."""
    await upload(server, server.api, NOTES)
    says = f"[c{(await chunk_ids(server, server.api))['事务']}]"
    run = await answer(server, monkeypatch, says)
    async with server.service.journal._engine.begin() as conn:
        await conn.execute(text("UPDATE tool_invocations SET tool_name = 'mcp__x__search'"))
    other = await server.api.call("GET", f"/v1/runs/{run['id']}")
    assert [citation["status"] for citation in other["citations"]] == ["unknown"]


async def test_huge_numbers(server: Running) -> None:
    says = f"[c{2**63 - 1}] [c{2**63}] [c{'9' * 30}]"
    found = await server.service.citations.of_answer(uuid4(), says, user_id=ALICE)
    assert [citation.status for citation in found] == ["unknown"] * 3


async def test_a_run_does_not_depend_on_the_check(
    server: Running, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    async def broken(*args: Any, **kwargs: Any) -> Any:
        raise OSError("secret address")

    worker = server.service.worker
    monkeypatch.setattr(worker._citations, "of_answer", broken)
    for _ in range(2):
        run = await answer(server, monkeypatch, "[c1]", search=False)
        assert (run["status"], marks(run["citations"])) == ("succeeded", {"c1": "unknown"})
        await worker._idle.wait()
    messages = [r.getMessage() for r in caplog.records if "citations" in r.getMessage()]
    assert messages == ["could not check the citations: OSError"] * 2


async def test_subtasks_are_not_part_of_the_conversation(
    server: Running, monkeypatch: pytest.MonkeyPatch
) -> None:
    await upload(server, server.api, NOTES)
    says = f"[c{(await chunk_ids(server, server.api))['事务']}]"
    run = await answer(server, monkeypatch, says, search=False)
    monkeypatch.setitem(SCRIPTS, "subtask", [[SEARCH], [Text(says)]])
    subtask = uuid4()
    await server.service.journal.create_run(
        subtask,
        [UserMessage(content="subtask")],
        user_id=ALICE,
        budget=Budget(),
        session_id=UUID(run["session_id"]),
        parent_ref="graph:1",
    )
    server.service.worker.submit(subtask)
    done = await server.api.wait(str(subtask), "succeeded", "failed")
    assert [citation["status"] for citation in done["citations"]] == ["valid"]
    stored = await server.api.call("GET", f"/v1/sessions/{run['session_id']}/messages")
    assert [c["status"] for m in stored["messages"] for c in m["citations"]] == ["unknown"]


async def test_only_counts_are_traced(server: Running, monkeypatch: pytest.MonkeyPatch) -> None:
    await upload(server, server.api, NOTES)
    id_ = (await chunk_ids(server, server.api))["事务"]
    exporter = InMemorySpanExporter()
    provider = tracing.create_provider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    tracing.use(provider)
    try:
        await answer(server, monkeypatch, f"[c{id_}] [c998] [c999]")
        await server.service.worker._idle.wait()
        spans = exporter.get_finished_spans()
        found = [dict(s.attributes or {}) for s in spans]
        [counts] = [a for a in found if "polaris.citations.valid" in a]
        names = ("valid", "gone", "unknown")
        assert [counts[f"polaris.citations.{name}"] for name in names] == [1, 0, 2]
        dumped = "".join(json.dumps(json.loads(s.to_json()), ensure_ascii=False) for s in spans)
        assert "隔离级别有" not in dumped
    finally:
        tracing.use(None)
