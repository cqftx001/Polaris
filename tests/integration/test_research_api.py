"""The research as a workflow of the API (T4.3, T4.4)."""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncGenerator
from typing import Any

import pytest

from polaris.model.mock import EmitUsage, MockProvider, Text, ToolCall
from polaris.model.types import ModelEvent, ModelRequest
from polaris.tools.registry import SEARCH_TOOL
from tests.integration.api_server import ScriptedProvider
from tests.integration.test_lecture import Class, lesson
from tests.integration.test_mcp import rule
from tests.integration.workflow_child import Scholar

__all__ = ["lesson"]

pytestmark = pytest.mark.integration


async def begin(server: Class, status: int = 202, **given: Any) -> Any:
    body = {"name": "research", "input": given or {"question": " Why locks? "}}
    found = await server.api.call("POST", "/v1/workflows", status, json=body)
    return found["id"] if status == 202 else found


async def test_from_the_question_to_the_report(lesson: Class) -> None:
    async with lesson.open(provider=Scholar(), workflows=()):
        assert (await lesson.api.call("GET", "/v1/workflows"))["available"] == ["research"]
        workflow_id = await begin(lesson)
        progress = await lesson.end(workflow_id, "completed")
        assert progress["report"].startswith("It is so [c")
        assert "> Readers see an old version." in progress["report"]
        assert (progress["question"], progress["round"]) == ("Why locks?", 2)
        assert progress["topics"] == [
            {"title": title, "ask": title, "found": True} for title in ("Lock", "Snapshot")
        ]
        async with asyncio.timeout(10):  # its state goes after the end
            while await lesson.sql("SELECT 1 FROM checkpoints"):
                await asyncio.sleep(0.02)
        path = f"/v1/workflows/{workflow_id}"
        await lesson.running.bob.call("GET", path, 404)
        # The documents of Bob are others: there are none.
        body = {"name": "research", "input": {"question": "Why locks?"}}
        his = await lesson.running.bob.call("POST", "/v1/workflows", 202, json=body)
        async with asyncio.timeout(20):
            while (view := await lesson.running.bob.call("GET", f"/v1/workflows/{his['id']}"))[
                "status"
            ] == "running":
                await asyncio.sleep(0.02)
        assert (view["status"], view["reason"]) == ("completed_with_skips", "missing_topics")
        assert not any(topic["found"] for topic in view["progress"]["topics"])


async def test_what_the_documents_do_not_say(lesson: Class) -> None:
    async with lesson.open(provider=Scholar(again="Undo log")):
        progress = await lesson.end(await begin(lesson), "completed_with_skips", "missing_topics")
    assert (progress["missing"], progress["unfinished"]) == (["Snapshot"], [])
    assert "## Nothing found in the documents\n\n- Snapshot" in progress["report"]


async def test_without_a_model(lesson: Class) -> None:
    scholar = Scholar()
    scholar.gone = True
    async with lesson.open(provider=scholar):
        progress = await lesson.end(await begin(lesson), "failed", "search_not_finished")
    assert "did not finish" in progress["report"]


async def test_a_search_without_any_words_is_none(lesson: Class) -> None:
    """This server has no vectors, and "==" is no word."""
    scholar = Scholar(again="==")
    scholar.first = [("Lock", None), ("!=", None)]
    async with lesson.open(provider=scholar):
        progress = await lesson.end(await begin(lesson), "completed_with_skips", "missing_topics")
    assert (progress["missing"], progress["unfinished"]) == (["!="], ["!="])


async def test_wrong_input(lesson: Class) -> None:
    async with lesson.open(provider=Scholar()):
        for given in ({"question": " "}, {"question": 1}, {"question": "x", "more": 1}):
            await begin(lesson, 422, **given)
        await begin(lesson, 422, question="x" * 4_001)


async def test_a_search_that_the_user_wants_to_approve(lesson: Class) -> None:
    async with lesson.open(provider=Scholar()):
        await rule(lesson.api, SEARCH_TOOL, "ask")
        workflow_id = await begin(lesson)
        async with asyncio.timeout(20):
            while (view := await lesson.get(workflow_id))["status"] in {"running", "waiting"}:
                for question in view["questions"]:
                    await lesson.answer(workflow_id, question["about"], "yes", 409)
                    run = await lesson.api.call("GET", f"/v1/runs/{question['run_id']}")
                    for call in run["needs_approval"]:
                        path = f"/v1/runs/{run['id']}/invocations/{call['invocation_id']}/approval"
                        await lesson.api.call("POST", path, 202, json={"decision": "approve"})
                await asyncio.sleep(0.02)
        assert view["status"] == "completed"
        assert len(await lesson.sql("SELECT 1 FROM approvals WHERE status = 'approved'")) == 3

        for what in ("workflow", "run"):
            workflow_id = await begin(lesson)
            async with asyncio.timeout(20):
                while len(questions := (await lesson.get(workflow_id))["questions"]) < 2:
                    await asyncio.sleep(0.02)
            path = f"/v1/workflows/{workflow_id}"
            if what == "run":  # one of the two that wait
                path = f"/v1/runs/{questions[0]['run_id']}"
            await lesson.api.call("POST", f"{path}/cancel", 202)
            await lesson.end(workflow_id, "aborted", "cancelled")
            assert not await lesson.sql("SELECT 1 FROM runs WHERE status = 'paused'")


@pytest.mark.parametrize("what", ["workflow", "run"])
async def test_cancelling_it(lesson: Class, what: str) -> None:
    scholar = Scholar()
    scholar.gate = asyncio.Event()
    async with lesson.open(provider=scholar):
        workflow_id = await begin(lesson)
        async with asyncio.timeout(10):
            while not scholar.requests:
                await asyncio.sleep(0.01)
        [run] = await lesson.sql("SELECT id FROM runs")
        path = f"/v1/workflows/{workflow_id}" if what == "workflow" else f"/v1/runs/{run.id}"
        await lesson.api.call("POST", f"{path}/cancel", 202)
        progress = await lesson.end(workflow_id, "aborted", "cancelled")
        assert progress["report"] == "" and len(scholar.requests) == 1


async def test_auto_reports_batch_usage_with_real_search_results(lesson: Class) -> None:
    passages = await lesson.sql("SELECT id, text FROM chunks ORDER BY ord")
    labels = ["Locks", "Versions"]
    plan = [{"title": name, "ask": name, "checks": ["What happens?"]} for name in labels]
    findings = [
        {"point": n, "chunk": chunk, "claim": text, "quote": text}
        for n, (chunk, text) in enumerate(passages, 1)
    ]
    report = " ".join(f"{text} [c{chunk}]" for chunk, text in passages)
    usage = EmitUsage(100, 10)
    model = MockProvider(
        [
            [Text(json.dumps({"topics": plan})), usage],
            [ToolCall(SEARCH_TOOL, {"query": "lock version"}), usage],
            [Text(json.dumps({"findings": findings})), usage],
            [Text(report), usage],
        ]
    )

    class Provider(ScriptedProvider):
        async def stream(self, request: ModelRequest) -> AsyncGenerator[ModelEvent, None]:
            async for event in model.stream(request):
                yield event

    async with lesson.open(provider=Provider(), workflows=()):
        workflow_id = await begin(lesson, question="Compare locks and versions", mode="auto")
        progress = await lesson.end(workflow_id, "completed")
        assert progress["mode"] == "adaptive"
        assert progress["report"].startswith(report) and progress["round"] == 1
        assert [topic["title"] for topic in progress["topics"] if topic["found"]] == labels
        assert progress["checks_covered"] == progress["checks_total"] == 2
        assert progress["runs"] == 3 and progress["steps"] == 4
        assert progress["tool_calls"] == 1
        assert progress["stages"]["research"]["input_tokens"] == 200
        assert (await lesson.get(workflow_id))["progress"] == progress
        await lesson.running.bob.call("GET", f"/v1/workflows/{workflow_id}", 404)
