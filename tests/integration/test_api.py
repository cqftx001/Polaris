"""The HTTP API without its event stream (T1.7)."""

from __future__ import annotations

import asyncio
import json
import os
import re
import sys
from collections.abc import AsyncIterator, Callable
from datetime import date
from pathlib import Path
from typing import Any
from uuid import UUID, uuid4

import httpx2
import pytest
from alembic import command
from fastapi.routing import APIRoute
from sqlalchemy import insert, text
from sqlalchemy.exc import DBAPIError, IntegrityError

from polaris.api.app import MAX_BODY_BYTES
from polaris.api.schemas import MAX_MESSAGE_CHARS
from polaris.api.service import Service
from polaris.core.budget import Budget
from polaris.core.journal import JournalError
from polaris.core.loop import AgentLoop
from polaris.core.messages import UserMessage
from polaris.core.worker import WorkerAlreadyRunning
from polaris.db import skill_versions, workflows
from polaris.ext.mcp_host import lock
from polaris.memory.curator import MemoryOptions
from polaris.memory.kinds import FactKind
from polaris.model.gateway import ModelGateway
from polaris.rag.parsing import Format
from polaris.tools.executor import ToolExecutor
from polaris.tools.registry import ToolRegistry
from tests.integration.api_server import (
    ALICE,
    Api,
    Proxy,
    Running,
    free_port,
    running_server,
)
from tests.integration.conftest import alembic_config
from tests.integration.test_search import gateway
from tests.unit.ext.test_mcp_host import server as mcp_server

pytestmark = pytest.mark.integration

JSON = {"Content-Type": "application/json"}
FINAL = ("succeeded", "failed", "cancelled")


@pytest.fixture
async def server(new_database: Callable[..., str]) -> AsyncIterator[Running]:
    async with running_server(new_database()) as running:
        yield running


@pytest.fixture
def api(server: Running) -> Api:
    return server.api


def check_history(messages: list[dict[str, Any]]) -> None:
    """What strict providers require."""
    open_calls: list[str] = []
    previous = None
    for message in messages:
        if message["role"] == "tool":
            assert message["tool_call_id"] == open_calls.pop(0)
        else:
            assert not open_calls
            assert message["role"] != previous or message["role"] != "user"
            open_calls = [call["id"] for call in message.get("tool_calls", [])]
        previous = message["role"]
    assert not open_calls


# --- runs and history ---


async def test_a_conversation(server: Running, api: Api) -> None:
    session = await api.session()
    run = await api.wait(await api.ask("look", session), *FINAL)
    assert (run["status"], run["answer"], run["status_reason"]) == ("succeeded", "I saw it.", None)
    assert run["session_id"] == session
    assert run["usage"]["steps"] == 2

    await api.wait(await api.ask("hello", session), *FINAL)
    messages = await api.messages(session)
    assert [(m["role"], m["content"]) for m in messages] == [
        ("user", "look"),
        ("assistant", "Let me look."),
        ("tool", "seen"),
        ("assistant", "I saw it."),
        ("user", "hello"),
        ("assistant", "Hello there!"),
    ]
    check_history(messages)
    # The model saw the same history as the session shows.
    sent = [m.model_dump(mode="json") for m in server.provider.requests[-1].messages]
    assert sent[1:] == messages[:-1]
    stored = await api.call("GET", f"/v1/sessions/{session}")
    assert (stored["title"], stored["active_run_id"]) == ("look", None)


async def finish_refused(api: Api, session: str) -> str:
    run = await api.wait(await api.ask("refused", session), *FINAL)
    assert (run["status"], run["answer"]) == ("failed", None)
    assert "secret" not in str(run)
    return "model_error:fatal"


async def finish_cancelled(api: Api, session: str) -> str:
    run_id = await api.ask("hang", session)
    async with api.events(run_id) as events:
        async for event in events:
            if event.event == "text_delta":
                break
    await api.call("POST", f"/v1/runs/{run_id}/cancel", 202)
    assert (await api.wait(run_id, *FINAL))["status"] == "cancelled"
    return "cancelled"


async def finish_undecided(api: Api, session: str) -> str:
    run_id = await api.ask("send", session)
    await api.wait(run_id, "needs_attention")
    run = await api.call("POST", f"/v1/runs/{run_id}/cancel", 202)
    assert (run["status"], run["needs_decision"]) == ("cancelled", [])
    return "cancelled"


@pytest.mark.parametrize("finish", [finish_refused, finish_cancelled, finish_undecided])
async def test_a_run_without_an_answer_leaves_a_valid_history(
    server: Running, api: Api, finish: Callable[[Api, str], Any]
) -> None:
    session = await api.session()
    reason = await finish(api, session)
    before = await api.messages(session)
    assert before[-1] == {
        "role": "assistant",
        "content": f"[No answer. The run ended early: {reason}]",
        "tool_calls": [],
    }
    stored = (await api.call("GET", f"/v1/sessions/{session}/messages"))["messages"]
    assert {m["run_status_reason"] for m in stored} == {reason}
    assert stored[0]["run_status"] in {"failed", "cancelled"}
    run = await api.wait(await api.ask("hello", session), *FINAL)
    assert run["answer"] == "Hello there!"
    check_history(await api.messages(session))
    assert len(server.provider.requests[-1].messages) == 1 + len(before) + 1


async def test_a_run_recovered_by_the_next_server_is_in_the_history_once(
    new_database: Callable[..., str],
) -> None:
    url = new_database()
    async with running_server(url) as server:
        session = await server.api.session()
        run_id = await server.api.ask("slow", session)
        await server.api.read(run_id, limit=5)
    async with running_server(url) as server:
        run = await server.api.wait(run_id, *FINAL)
        assert run["status"] == "succeeded"
        messages = await server.api.messages(session)
    assert [m["role"] for m in messages] == ["user", "assistant"]
    assert messages[1]["content"] == run["answer"]


async def test_a_session_stays_tainted(server: Running, api: Api) -> None:
    """The next run reads what the tainted one produced, and so does the one after it."""
    journal = server.service.journal

    async def tainted(run_id: str) -> bool:
        return (await journal.get_run(UUID(run_id), user_id=ALICE)).tainted

    session, other = await api.session(), await api.session()
    first = await api.ask("hang", session)
    await api.wait(first, "running")
    await journal.mark_tainted(UUID(first))
    await api.call("POST", f"/v1/runs/{first}/cancel", 202)
    await api.wait(first, *FINAL)
    for _ in range(2):
        run_id = await api.ask("hello", session)
        assert await tainted(run_id)
        await api.wait(run_id, *FINAL)
    clean = await api.ask("hello", other)
    assert not await tainted(clean)
    await api.wait(clean, *FINAL)
    # So it cannot become tainted behind the back of a run that has read it already.
    with pytest.raises(JournalError, match="ended"):
        await journal.mark_tainted(UUID(clean))


# --- starting runs ---


async def test_a_repeated_request_gets_the_same_run(api: Api) -> None:
    session = await api.session()
    path = f"/v1/sessions/{session}/runs"

    async def post(content: str, key: str, status: int = 202) -> Any:
        headers = {"Idempotency-Key": key}
        return await api.call("POST", path, status, json={"content": content}, headers=headers)

    runs = await asyncio.gather(*(post("look", "k1") for _ in range(8)))
    assert len({run["id"] for run in runs}) == 1
    await api.wait(runs[0]["id"], *FINAL)
    # Also after the history has grown.
    assert (await post("look", "k1"))["id"] == runs[0]["id"]
    error = await post("hello", "k1", 409)
    assert error["error"]["code"] == "idempotency_conflict"
    assert (await post("look", "k2"))["id"] != runs[0]["id"]
    # A key belongs to its session.
    path = f"/v1/sessions/{await api.session()}/runs"
    assert (await post("hello", "k1"))["id"] != runs[0]["id"]


async def test_a_repeated_request_starts_a_run_that_was_never_queued(
    server: Running, api: Api
) -> None:
    """The process can die between creating a run and giving it to the worker."""
    session = await api.session()
    run_id, created = await server.service.sessions.start_run(
        UUID(session), "hello", user_id=ALICE, budget=Budget(), idempotency_key="k"
    )
    assert created
    await asyncio.sleep(0.1)
    assert (await api.call("GET", f"/v1/runs/{run_id}"))["status"] == "queued"
    path = f"/v1/sessions/{session}/runs"
    await api.call("POST", path, 202, json={"content": "hello"}, headers={"Idempotency-Key": "k"})
    await api.wait(str(run_id), "succeeded")


async def test_a_session_has_one_active_run(server: Running, api: Api) -> None:
    session = await api.session()
    path = f"/v1/sessions/{session}/runs"
    answers = await asyncio.gather(
        *(api.http.post(path, json={"content": "hang"}) for _ in range(6))
    )
    assert sorted(a.status_code for a in answers) == [202] + [409] * 5
    [run] = [a.json() for a in answers if a.status_code == 202]
    for answer in answers:
        if answer.status_code == 409:
            assert answer.json()["error"]["code"] == "session_busy"
            assert answer.json()["error"]["details"] == {"active_run_id": run["id"]}
    assert (await api.call("GET", f"/v1/sessions/{session}"))["active_run_id"] == run["id"]
    assert len(await api.messages(session)) == 1

    subtasks: list[UUID] = []

    # The database enforces it for any writer. Subtasks of a workflow are exempt.
    async def create(parent_ref: str | None) -> None:
        run_id = uuid4()
        subtasks.append(run_id)
        await server.service.journal.create_run(
            run_id,
            [UserMessage(content="x")],
            user_id=ALICE,
            budget=Budget(),
            session_id=UUID(session),
            parent_ref=parent_ref,
        )

    with pytest.raises(IntegrityError, match="uq_runs_active_session"):
        await create(None)
    await create("thread:node:1")
    await create("thread:node:2")
    # Their messages are not part of the conversation.
    for run_id in subtasks[1:]:
        assert await server.service.journal.request_cancel(run_id, user_id=ALICE)
    assert len(await api.messages(session)) == 1
    await api.call("POST", f"/v1/runs/{run['id']}/cancel", 202)


# --- cancelling and deciding ---


async def test_a_queued_run_is_cancelled_at_once(server: Running, api: Api) -> None:
    session = await api.session()
    run_id, _ = await server.service.sessions.start_run(
        UUID(session), "hello", user_id=ALICE, budget=Budget()
    )
    run = await api.call("POST", f"/v1/runs/{run_id}/cancel", 202)
    assert (run["status"], run["status_reason"]) == ("cancelled", "cancelled")
    server.service.worker.submit(run_id)
    await server.service.worker._idle.wait()  # it has looked at the run
    assert server.provider.requests == []
    check_history(await api.messages(session))


async def test_cancelling_a_finished_run_changes_nothing(api: Api) -> None:
    run = await api.wait(await api.ask("hello"), *FINAL)
    assert await api.call("POST", f"/v1/runs/{run['id']}/cancel", 202) == run


@pytest.mark.parametrize(
    ("decision", "note", "shown"),
    [
        ("succeeded", "It arrived.", "It arrived."),
        ("failed", "", "The user confirmed that the call did not take effect."),
    ],
)
async def test_a_decision_lets_the_run_continue(
    server: Running, api: Api, decision: str, note: str, shown: str
) -> None:
    run_id = await api.ask("send")
    run = await api.wait(run_id, "needs_attention")
    [call] = run["needs_decision"]
    assert (call["tool_name"], call["arguments"]) == ("send", {})
    assert "may already have taken effect" in call["message"]
    path = f"/v1/runs/{run_id}/invocations/{call['invocation_id']}/decision"
    await api.call("POST", path, 202, json={"decision": decision, "note": note})
    assert (await api.wait(run_id, *FINAL))["answer"] == "Done."
    assert server.provider.requests[-1].messages[3].content == shown
    error = await api.call("POST", path, 409, json={"decision": decision})
    assert error["error"]["code"] == "conflict"


async def test_a_retry_runs_the_call_again(server: Running, api: Api) -> None:
    run_id = await api.ask("send")
    [call] = (await api.wait(run_id, "needs_attention"))["needs_decision"]
    path = f"/v1/runs/{run_id}/invocations/{call['invocation_id']}/decision"
    await api.call("POST", path, 202, json={"decision": "retry"})
    async with asyncio.timeout(10):
        while (await server.service.journal.invocations(UUID(run_id), user_id=ALICE))[
            0
        ].attempts < 2:
            await asyncio.sleep(0.01)
    # It fails in the same way. The same request again is about the first time, not this one.
    [again] = (await api.wait(run_id, "needs_attention"))["needs_decision"]
    assert (call["retries"], again["retries"]) == (0, 1)
    await api.call("POST", path, 409, json={"decision": "retry"})
    await api.call("POST", path, 409, json={"decision": "failed", "retries": 0})
    await api.call("POST", path, 422, json={"decision": "retry", "retries": -1})
    [stored, _] = await server.service.journal.invocations(UUID(run_id), user_id=ALICE)
    assert (stored.attempts, stored.status) == (2, "unknown")
    # Twice at the same time: one of them counts.
    answers = await asyncio.gather(
        *(api.http.post(path, json={"decision": "retry", "retries": 1}) for _ in range(2))
    )
    assert sorted(answer.status_code for answer in answers) == [202, 409]
    while (await server.service.journal.invocations(UUID(run_id), user_id=ALICE))[0].attempts < 3:
        await asyncio.sleep(0.01)
    [last] = (await api.wait(run_id, "needs_attention"))["needs_decision"]
    [stored, _] = await server.service.journal.invocations(UUID(run_id), user_id=ALICE)
    assert (last["retries"], stored.attempts) == (2, 3)


async def test_cancelling_an_undecided_run_keeps_the_outcome_unknown(
    server: Running, api: Api
) -> None:
    run_id = await api.ask("send")
    await api.wait(run_id, "needs_attention")
    await api.call("POST", f"/v1/runs/{run_id}/cancel", 202)
    calls = await server.service.journal.invocations(UUID(run_id), user_id=ALICE)
    assert [call.status for call in calls] == ["unknown", "failed"]
    assert calls[0].result
    assert calls[0].result.error_code == "outcome_unknown"


# --- access ---


async def requests_to_every_route(server: Running, run_id: str) -> list[tuple[str, str, Any]]:
    """Every route under /v1, with ids of Alice's resources. New routes are included."""
    run = await server.api.call("GET", f"/v1/runs/{run_id}")
    document, _ = await server.service.documents.add(
        b"text", user_id=ALICE, title="a.md", format=Format.MARKDOWN
    )
    ids = {
        "document_id": document.id,
        "session_id": run["session_id"],
        "run_id": run_id,
        "invocation_id": run["needs_decision"][0]["invocation_id"],
        "tool_name": "send",
        "note_id": await server.service.notes.save("t", "b", user_id=ALICE, key=uuid4()),
        "day": date(2026, 12, 25),
    }
    learned = await server.service.facts.add("likes Go", user_id=ALICE, kind=FactKind.PREFERENCE)
    assert learned.fact
    ids["fact_id"] = learned.fact.id
    await server.service.episodes.save_daily_note(ids["day"], "b", user_id=ALICE, episodes=1)
    ids["workflow_id"] = uuid4()
    async with server.service._engine.begin() as conn:
        ended = {"name": "lecture", "input": {}, "status": "completed", "result": {}}
        await conn.execute(insert(workflows).values(id=ids["workflow_id"], user_id=ALICE, **ended))
        learned_skill = {"name": "jot", "description": "d", "text": "t", "status": "ready"}
        ids["version_id"] = uuid4()
        await conn.execute(
            insert(skill_versions).values(
                id=ids["version_id"], user_id=ALICE, tools=[], source_run_ids=[], **learned_skill
            )
        )
    bodies = {
        "/v1/skills/learned/{version_id}/decision": {"decision": "enable"},
        "/v1/sessions": {},
        "/v1/sessions/{session_id}/runs": {"content": "hello"},
        "/v1/sessions/{session_id}/ask": {"content": "hello", "mode": "adaptive"},
        "/v1/runs/{run_id}/invocations/{invocation_id}/decision": {"decision": "retry"},
        "/v1/runs/{run_id}/invocations/{invocation_id}/approval": {"decision": "approve"},
        "/v1/permissions/{tool_name}": {"permission": "deny"},
        "/v1/documents/{document_id}": {"collection": "resume"},
        "/v1/search": {"query": "text"},
        "/v1/facts": {"content": "likes tea", "kind": "preference"},
        "/v1/facts/{fact_id}": {"content": "likes Rust"},
        "/v1/workflows": {"name": "lecture", "input": {}},
        "/v1/workflows/{workflow_id}/answers": {"about": "path:1", "answer": "x"},
    }
    found = []
    schema = server.app.openapi()["paths"]
    for path, methods in schema.items():
        if path.startswith("/v1"):
            for method in methods:
                url = re.sub(r"\{(\w+)\}", lambda match: str(ids[match[1]]), path)
                body = bodies.get(path) if method in {"post", "put", "patch"} else None
                found.append((method.upper(), url, body))
    assert len(found) == 46
    return found


async def test_every_route_needs_a_valid_token(server: Running, api: Api) -> None:
    run_id = await api.ask("send")
    await api.wait(run_id, "needs_attention")
    for method, url, body in await requests_to_every_route(server, run_id):
        for value in ("", "Bearer", "Bearer wrong", f"Basic {'a' * 32}", f"Bearer {'a' * 31}"):
            answer = await api.http.request(
                method, url, json=body, headers={"Authorization": value}
            )
            assert answer.status_code == 401, (method, url, value)
            assert answer.headers["www-authenticate"] == "Bearer"
            assert answer.json()["error"]["code"] == "unauthorized"
    answer = await api.http.get("/health", headers={"Authorization": ""})
    assert (answer.status_code, answer.json()) == (200, {"status": "ok"})


async def test_other_users_see_and_change_nothing(server: Running, api: Api) -> None:
    run_id = await api.ask("send")
    before = await api.wait(run_id, "needs_attention")
    await api.call("PUT", "/v1/permissions/send", json={"permission": "ask"})
    rules = await api.call("GET", "/v1/permissions")
    for method, url, body in await requests_to_every_route(server, run_id):
        answer = await server.bob.http.request(method, url, json=body)
        if url == "/v1/sessions":
            assert answer.status_code == (200 if method == "GET" else 201)
            if method == "GET":
                assert run_id not in answer.text
                assert before["session_id"] not in answer.text
        elif url == "/v1/search":
            assert answer.json() == {"hits": [], "complete": False}
        elif url == "/v1/documents":  # this server takes none
            assert (method, answer.status_code) in {("GET", 200), ("POST", 503)}
            assert method == "POST" or answer.json() == {"documents": []}
        elif url == "/v1/facts":  # his own
            assert answer.status_code == (200 if method == "GET" else 201)
            assert "likes Go" not in answer.text
        elif url in {"/v1/notes", "/v1/daily-notes"}:
            assert (answer.status_code, answer.json()) == (200, {"notes": []})
        elif url == "/v1/usage":  # his own: he has not asked anything
            assert (answer.status_code, answer.json()["used"]) == (200, 0)
        elif url == "/v1/skills":  # the same for everyone, and nobody's data
            assert (answer.status_code, answer.json()) == (200, {"skills": []})
        elif url == "/v1/skills/learned":
            assert (answer.status_code, answer.json()["skills"]) == (200, [])
        elif (method, url) == ("GET", "/v1/workflows"):
            assert answer.status_code == 200
            assert answer.json() == {"available": ["research"], "workflows": []}
        elif url == "/v1/mcp/servers":  # the same
            assert (answer.status_code, answer.json()) == (200, {"servers": []})
        elif url.startswith("/v1/permissions"):  # Bob's own rules
            assert answer.is_success
        else:
            assert answer.status_code == 404, (method, url)
            missing = re.sub(r"[0-9a-f-]{36}", str(uuid4()), url)
            assert (await server.bob.http.request(method, missing, json=body)).json() == (
                answer.json()
            )
    assert await api.call("GET", f"/v1/runs/{run_id}") == before
    assert await api.call("GET", "/v1/permissions") == rules
    assert len((await api.call("GET", "/v1/documents"))["documents"]) == 1
    assert len((await api.call("GET", "/v1/notes"))["notes"]) == 1
    [skill] = (await api.call("GET", "/v1/skills/learned"))["skills"]
    assert skill["status"] == "ready"


# --- input and errors ---


async def chunks() -> AsyncIterator[bytes]:
    for _ in range(100):
        yield b"x" * 10_000


async def test_invalid_input_is_rejected_in_one_format(api: Api) -> None:
    session = await api.session()
    runs = f"/v1/sessions/{session}/runs"
    long = "x" * (MAX_MESSAGE_CHARS + 1)
    cases: list[tuple[int, str, str, dict[str, Any]]] = [
        (422, "POST", runs, {"json": {}}),
        (422, "POST", runs, {"json": {"content": " \n"}}),
        (422, "POST", runs, {"json": {"content": long}}),
        (422, "POST", runs, {"json": {"content": "hello", "other": 1}}),
        (422, "POST", runs, {"content": b"{", "headers": JSON}),
        (422, "POST", runs, {"json": {"content": "x"}, "headers": {"Idempotency-Key": "k" * 201}}),
        (413, "POST", runs, {"json": {"content": "x" * 400_000}}),
        (413, "POST", runs, {"content": chunks(), "headers": JSON}),
        (422, "GET", "/v1/sessions?limit=0", {}),
        (422, "GET", "/v1/sessions?limit=1000", {}),
        (422, "GET", f"/v1/sessions/{session}/messages?after={2**63}", {}),
        (422, "GET", "/v1/runs/nonsense", {}),
        (404, "GET", "/v1/nothing", {}),
        (405, "DELETE", "/v1/sessions", {}),
    ]
    for status, method, url, arguments in cases:
        answer = await api.http.request(method, url, **arguments)
        assert answer.status_code == status, (method, url, answer.text[:200])
        assert set(answer.json()) == {"error"}, answer.text
        assert {"code", "message"} <= set(answer.json()["error"])
        assert "xxxxx" not in answer.text
    assert await api.messages(session) == []


async def test_unusual_text(api: Api) -> None:
    session = await api.session()
    path = f"/v1/sessions/{session}/runs"
    # Half of a surrogate pair is not text.
    await api.call("POST", path, 422, content=b'{"content": "\\ud800"}', headers=JSON)
    # PostgreSQL cannot store NUL.
    await api.call("POST", path, 202, json={"content": "NUL \x00 and 🌲"})
    assert (await api.messages(session))[0]["content"] == "NUL \ufffd and 🌲"


async def test_an_unexpected_error_reveals_nothing(
    server: Running, api: Api, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def fail(*args: Any, **kwargs: Any) -> None:
        raise RuntimeError("password=hunter2")

    monkeypatch.setattr(server.service.sessions, "list_recent", fail)
    error = await api.call("GET", "/v1/sessions", 500)
    assert error["error"]["code"] == "internal_error"
    assert "hunter2" not in str(error)


async def test_lists_have_pages(api: Api) -> None:
    ids = [await api.session() for _ in range(3)]
    await api.wait(await api.ask("look", ids[0]), *FINAL)  # now the most recent one

    async def page(query: str) -> list[str]:
        return [s["id"] for s in (await api.call("GET", f"/v1/sessions?{query}"))["sessions"]]

    assert await page("limit=2") == [ids[0], ids[2]]
    assert await page("limit=2&offset=2") == [ids[1]]
    path = f"/v1/sessions/{ids[0]}/messages"
    everything = (await api.call("GET", path))["messages"]
    first = (await api.call("GET", f"{path}?limit=3"))["messages"]
    rest = (await api.call("GET", f"{path}?after={first[-1]['id']}"))["messages"]
    assert first + rest == everything
    assert len(everything) == 4


def test_a_message_of_the_allowed_length_fits_however_it_is_encoded() -> None:
    body = json.dumps({"content": "🌲" * MAX_MESSAGE_CHARS})  # as \\ud83c\\udf32
    assert len(body) <= MAX_BODY_BYTES


async def test_database_errors_do_not_show_the_data(server: Running) -> None:
    with pytest.raises(DBAPIError) as error:
        async with server.service.worker._engine.connect() as conn:
            await conn.execute(text("SELECT 1 / :zero, :secret"), {"zero": 0, "secret": "hunter2"})
    assert "hunter2" not in str(error.value)


# --- the worker ---


async def test_while_the_database_is_down(new_database: Callable[..., str]) -> None:
    proxy = Proxy(new_database())
    await proxy.up()
    async with running_server(proxy.url) as server:
        api = server.api
        path = f"/v1/sessions/{await api.session()}/runs"

        async def health() -> tuple[int, str]:
            answer = await api.http.get("/health")
            return answer.status_code, answer.json()["status"]

        assert await health() == (200, "ok")
        await proxy.down()
        async with asyncio.timeout(5):
            while (now := await health())[0] == 200:
                await asyncio.sleep(0.05)
        assert now == (503, "recovering")
        error = await api.call("POST", path, 503, json={"content": "hello"})
        assert error["error"]["code"] == "database_unavailable"
        await proxy.up()
        async with asyncio.timeout(10):
            while await health() != (200, "ok"):
                await asyncio.sleep(0.05)
        run = await api.call("POST", path, 202, json={"content": "hello"})
        await api.wait(run["id"], "succeeded")
    await proxy.down()


async def test_an_older_database_is_refused(empty_schema: str) -> None:
    await asyncio.to_thread(command.upgrade, alembic_config(empty_schema), "0002")
    process = await start_entry_point(empty_schema, free_port())
    try:
        _, output = await asyncio.wait_for(process.communicate(), 15)
    finally:
        if process.returncode is None:
            process.kill()
    assert process.returncode == 3
    assert b"0002" in output
    assert b"run `make migrate`" in output


async def test_a_second_server_on_the_database_does_not_start(server: Running) -> None:
    loop = AgentLoop(ModelGateway(server.provider), ToolExecutor(ToolRegistry()))
    second = Service(server.service.worker._engine, loop)
    second.worker._lock_wait_s = 0.2
    with pytest.raises(WorkerAlreadyRunning):
        await second.start()
    await second.stop()
    await server.api.wait(await server.api.ask("hello"), "succeeded")


async def start_entry_point(
    database_url: str, port: int, mcp_config: str = os.devnull
) -> asyncio.subprocess.Process:
    env = {
        **os.environ,
        "POLARIS_MCP_CONFIG": mcp_config,  # not the real one, whose server needs the network
        "POLARIS_DATABASE_URL": database_url,
        "POLARIS_PORT": str(port),
        "POLARIS_API_TOKENS": f"{ALICE}:{'a' * 32}",
        "POLARIS_PROVIDER": "deepseek",
        "DEEPSEEK_API_KEY": "not-a-key",
        "POLARIS_DEEPSEEK_MODEL": "none",
    }
    return await asyncio.create_subprocess_exec(
        sys.executable, "-m", "polaris.api", env=env, stderr=asyncio.subprocess.PIPE
    )


async def test_the_real_entry_point(
    new_database: Callable[..., str], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("MCP_TEST_DIR", str(tmp_path))
    config = tmp_path / "mcp_servers.toml"
    config.write_text(mcp_server())
    await lock.update(config)
    port = free_port()
    process = await start_entry_point(new_database(), port, str(config))
    api = Api(f"http://127.0.0.1:{port}")
    try:
        async with asyncio.timeout(20):
            while True:
                try:
                    assert await api.call("GET", "/health") == {"status": "ok"}
                    break
                except httpx2.TransportError:
                    await asyncio.sleep(0.05)
        assert await api.session()
        # The skills of the repository, where the tests are started.
        assert len((await api.call("GET", "/v1/skills"))["skills"]) == 2
        [test] = (await api.call("GET", "/v1/mcp/servers"))["servers"]
        assert (test["name"], test["state"]) == ("test", "ready")
        process.terminate()
        _, output = await asyncio.wait_for(process.communicate(), 10)
    finally:
        if process.returncode is None:
            process.kill()
        await api.http.aclose()
    assert b"Application shutdown complete" in output
    assert b"Traceback" not in output


async def test_without_tables_the_server_says_what_to_do(empty_schema: str) -> None:
    process = await start_entry_point(empty_schema, free_port())
    _, output = await asyncio.wait_for(process.communicate(), 20)
    assert process.returncode == 3
    assert b"run `make migrate`" in output


async def test_without_its_worker_the_server_still_answers(server: Running, api: Api) -> None:
    run = await api.wait(await api.ask("hello"), "succeeded")
    undecided = await api.ask("send")
    await api.wait(undecided, "needs_attention")
    task = server.service._task
    assert task
    task.cancel()
    await asyncio.wait({task})

    assert (await api.http.get("/health")).status_code == 503
    path = f"/v1/sessions/{await api.session()}/runs"
    error = await api.call("POST", path, 503, json={"content": "hello"})
    assert error["error"]["code"] == "worker_stopped"
    assert await api.call("GET", f"/v1/runs/{run['id']}") == run
    cancelled = await api.call("POST", f"/v1/runs/{undecided}/cancel", 202)
    assert cancelled["status"] == "cancelled"


async def test_without_its_worker_the_server_does_no_background_work(
    new_database: Callable[..., str],
) -> None:
    """Another server has the database then, and would pay for the same calls."""
    memory = MemoryOptions()
    async with running_server(new_database(), embeddings=gateway(), memory=memory) as running:
        service = running.service
        assert service._task and service._ingesting and service._curating
        service._task.cancel()
        tasks = {service._task, service._ingesting, service._curating}
        _, left = await asyncio.wait(tasks, timeout=5)
        assert not left


def test_every_v1_route_is_in_the_schema(server: Running) -> None:
    """So that the tests of access above cannot miss one."""
    assert all(r.include_in_schema for r in server.app.routes if isinstance(r, APIRoute))
