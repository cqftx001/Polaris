"""Notes and the tool that saves them (T2.7)."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Callable
from typing import Any
from uuid import UUID, uuid4

import pytest

from polaris.core.messages import ToolCall
from polaris.model import mock
from polaris.model.mock import Text
from polaris.tools.executor import ToolExecutor
from polaris.tools.notes import MAX_BODY_CHARS, MAX_TITLE_CHARS, Notes, note_tool
from polaris.tools.registry import ToolContext, ToolRegistry
from tests.integration.api_server import ALICE, BOB, SCRIPTS, Running, running_server
from tests.integration.test_search import gateway, upload

pytestmark = pytest.mark.integration


@pytest.fixture
async def server(new_database: Callable[..., str]) -> AsyncIterator[Running]:
    async with running_server(new_database(), embeddings=gateway()) as running:
        yield running


async def call(server: Running, key: UUID, user: str = ALICE, **arguments: Any) -> Any:
    executor = ToolExecutor(ToolRegistry([note_tool(server.service.notes)]))
    ctx = ToolContext(user_id=user, run_id=uuid4(), invocation_id=key)
    return await executor.execute(ToolCall(id="c", name="save_note", arguments=arguments), ctx)


async def test_in_a_conversation(server: Running, monkeypatch: pytest.MonkeyPatch) -> None:
    """Nobody is asked, also after reading a document: a note stays with the user."""
    await upload(server, server.api, "# 事务\n\n隔离级别有四种。")
    note = {"title": " 隔离\n级别 ", "body": "四种：\n- 读未提交\n- …"}
    script = [
        [mock.ToolCall("search_documents", {"query": "隔离级别"})],
        [mock.ToolCall("save_note", note)],
        [Text("Saved.")],
    ]
    monkeypatch.setitem(SCRIPTS, "keep", script)
    run = await server.api.wait(await server.api.ask("keep"), "succeeded", "failed", "paused")
    assert (run["status"], run["tainted"]) == ("succeeded", True)
    saved = server.provider.requests[-1].messages[-1]
    assert (saved.role, saved.content) == ("tool", "The note was saved.")

    [summary] = (await server.api.call("GET", "/v1/notes"))["notes"]
    assert summary["title"] == "隔离 级别"
    assert "body" not in summary
    path = f"/v1/notes/{summary['id']}"
    assert await server.api.call("GET", path) == {**summary, "body": note["body"]}

    for method in ("GET", "DELETE"):
        await server.bob.call(method, path, 404)
    assert (await server.bob.call("GET", "/v1/notes"))["notes"] == []
    await server.api.call("DELETE", path, 204)
    for method in ("GET", "DELETE"):
        error = await server.api.call(method, path, 404)
        assert error["error"]["message"] == "There is no such note."


async def test_saving_does_not_taint_the_run(
    server: Running, monkeypatch: pytest.MonkeyPatch
) -> None:
    script = [[mock.ToolCall("save_note", {"title": "t", "body": "b"})], [Text("Saved.")]]
    monkeypatch.setitem(SCRIPTS, "keep", script)
    run = await server.api.wait(await server.api.ask("keep"), "succeeded", "failed", "paused")
    assert (run["status"], run["tainted"]) == ("succeeded", False)


async def test_the_same_call_again_makes_no_second_note(server: Running) -> None:
    key = uuid4()
    arguments = {"title": "T", "body": "B"}
    results = await asyncio.gather(*(call(server, key, **arguments) for _ in range(5)))
    assert len({result.data["note_id"] for result in results}) == 1
    other = await call(server, uuid4(), **arguments)
    bobs = await call(server, key, BOB, **arguments)
    ids = {results[0].data["note_id"], other.data["note_id"]}
    notes = await server.service.notes.list_recent(user_id=ALICE, limit=9)
    assert {str(note.id) for note in notes} == ids
    assert bobs.data["note_id"] not in ids


async def test_the_newest_come_first(server: Running) -> None:
    notes: Notes = server.service.notes
    for n in range(3):
        await notes.save(f"n{n}", "b", user_id=ALICE, key=uuid4())
    for query, titles in (("", "n2 n1 n0"), ("?limit=2", "n2 n1"), ("?limit=2&offset=2", "n0")):
        found = (await server.api.call("GET", f"/v1/notes{query}"))["notes"]
        assert " ".join(note["title"] for note in found) == titles


async def test_what_can_be_saved(server: Running) -> None:
    for title, body in (
        ("", "b"),
        (" ", "b"),
        ("t", " \n"),
        ("t" * (MAX_TITLE_CHARS + 1), "b"),
        ("t", "b" * (MAX_BODY_CHARS + 1)),
    ):
        refused = await call(server, uuid4(), title=title, body=body)
        assert refused.error_code == "invalid_arguments"
    refused = await call(server, uuid4(), title="t", body="b", user_id=BOB)
    assert refused.error_code == "invalid_arguments"
    longest = {"title": "t" * MAX_TITLE_CHARS, "body": "b" * MAX_BODY_CHARS}
    assert (await call(server, uuid4(), **longest)).status == "ok"
    saved = await call(server, uuid4(), title="a\0b", body="x\0y")
    note = await server.service.notes.get(UUID(saved.data["note_id"]), user_id=ALICE)
    assert (note.title, note.body) == ("a\ufffdb", "x\ufffdy")
