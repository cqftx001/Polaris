"""Acceptance for T1.7: whatever happens to the connection, a client that reconnects with
the last event id gets the complete sequence. Real server, real HTTP connections."""

from __future__ import annotations

import asyncio
import multiprocessing
from collections.abc import AsyncIterator, Callable
from contextlib import suppress
from typing import Any
from unittest.mock import Mock
from uuid import UUID

import httpx2
import pytest

from polaris.api.app import Connection
from polaris.api.sse import StreamOptions
from tests.integration import api_server
from tests.integration.api_server import ALICE, Api, Received, Running, running_server

pytestmark = pytest.mark.integration

PROCESSES = multiprocessing.get_context("forkserver")
PROCESSES.set_forkserver_preload(["tests.integration.api_server"])


@pytest.fixture
async def server(new_database: Callable[..., str]) -> AsyncIterator[Running]:
    async with running_server(new_database()) as running:
        yield running


@pytest.fixture
def api(server: Running) -> Api:
    return server.api


async def stored(server: Running, run_id: str) -> list[Received]:
    events = await server.service.journal.events_after(UUID(run_id), user_id=ALICE)
    return [Received(e.seq, e.payload.type, e.model_dump(mode="json")) for e in events]


def shown_text(events: list[Received]) -> str:
    """The text of the last step, as a client shows it."""
    text = ""
    for event in events:
        if event.event in {"text_reset", "tool_invocation"}:
            text = ""
        elif event.event == "text_delta":
            text += event.data["payload"]["text"]
    return text


async def until(condition: Callable[[], bool]) -> None:
    async with asyncio.timeout(10):
        while not condition():
            await asyncio.sleep(0.01)


async def follow(api: Api, run_id: str, received: list[Received]) -> None:
    async with api.events(run_id) as events:
        async for event in events:
            received.append(event)


# --- complete sequences ---


@pytest.mark.parametrize("question", ["look", "flaky"])
async def test_reconnecting_at_every_position(server: Running, api: Api, question: str) -> None:
    run_id = await api.ask(question)
    everything = await api.read(run_id)
    assert everything == await stored(server, run_id)
    assert [e.id for e in everything] == list(range(1, len(everything) + 1))
    assert ("text_reset" in {e.event for e in everything}) == (question == "flaky")
    run = await api.call("GET", f"/v1/runs/{run_id}")
    assert shown_text(everything) == run["answer"]

    async def split(position: int) -> None:
        first = await api.read(run_id, limit=position)
        rest = await api.read(run_id, after=position)
        assert first + rest == everything, position

    await asyncio.gather(*(split(n) for n in range(len(everything) + 1)))


@pytest.mark.parametrize("question", ["slow", "flaky", "look"])
async def test_reconnecting_after_every_event_of_a_live_run(
    server: Running, api: Api, question: str
) -> None:
    run_id = await api.ask(question)
    received: list[Received] = []
    while batch := await api.read(run_id, after=len(received), limit=1):
        received += batch
    assert received == await stored(server, run_id)
    assert (await api.call("GET", f"/v1/runs/{run_id}"))["status"] == "succeeded"


async def test_clients_that_come_at_different_times_get_the_same(server: Running, api: Api) -> None:
    run_id = await api.ask("slow")

    async def join(delay: float) -> list[Received]:
        await asyncio.sleep(delay)
        return await api.read(run_id)

    results = await asyncio.gather(*(join(n * 0.05) for n in range(16)))
    expected = await stored(server, run_id)
    assert len(expected) > 25
    assert all(result == expected for result in results)


async def test_a_client_sees_events_as_they_happen(api: Api) -> None:
    """Woken by the writer: the fallback poll alone would take 5 seconds."""
    run_id = await api.ask("hang")
    async with asyncio.timeout(3), api.events(run_id) as events:
        async for event in events:
            if event.event == "text_delta":
                break
        await api.call("POST", f"/v1/runs/{run_id}/cancel", 202)
        rest = [event async for event in events]
    assert rest[-1] == Received(None, "end", {"status": "cancelled"})


async def test_a_missed_wake_up_only_costs_time(
    new_database: Callable[..., str], monkeypatch: pytest.MonkeyPatch
) -> None:
    async with running_server(new_database(), StreamOptions(poll_s=0.05)) as server:
        monkeypatch.setattr(server.service.journal, "_on_write", None)
        run_id = await server.api.ask("slow")
        assert await server.api.read(run_id) == await stored(server, run_id)


async def test_the_server_is_killed_and_restarted(new_database: Callable[..., str]) -> None:
    """The client only ever reconnects with the last id it has seen."""
    url, port = new_database(), api_server.free_port()
    api = Api(f"http://127.0.0.1:{port}")

    async def start() -> Any:
        child = PROCESSES.Process(target=api_server.run_child, args=(url, port))
        child.start()
        async with asyncio.timeout(20):
            while True:
                try:
                    if (await api.http.get("/health")).status_code == 200:
                        return child
                except httpx2.TransportError:
                    await asyncio.sleep(0.02)

    received: list[Received] = []

    async def follow(run_id: str) -> None:
        while not received or received[-1].data["payload"].get("to_status") != "succeeded":
            try:
                async with api.events(run_id, after=len(received)) as events:
                    async for event in events:
                        if event.id is not None:
                            assert event.id == len(received) + 1
                            received.append(event)
            except httpx2.TransportError:
                await asyncio.sleep(0.02)

    child = await start()
    try:
        run_id = await api.ask("slow")
        client = asyncio.create_task(follow(run_id))
        await until(lambda: len(received) >= 10)
        child.kill()
        await asyncio.to_thread(child.join)
        child = await start()
        async with asyncio.timeout(20):
            await client
        run = await api.call("GET", f"/v1/runs/{run_id}")
    finally:
        child.kill()
        await asyncio.to_thread(child.join)
        await api.http.aclose()
    assert "text_reset" in {event.event for event in received}
    assert shown_text(received) == run["answer"]


# --- ids, end and waiting ---


async def test_event_ids(server: Running, api: Api) -> None:
    run_id = await api.ask("hello")
    everything = await api.read(run_id)
    url, last = f"/v1/runs/{run_id}/events", len(everything)
    for value in ("abc", "-1", "1.5", "99999999999", "\u0661", str(last + 1)):
        requests: list[dict[str, Any]] = [
            {"headers": {"Last-Event-ID": value.encode()}},
            {"params": {"last_event_id": value}},
        ]
        for arguments in requests:
            answer = await api.http.get(url, **arguments)
            assert (answer.status_code, answer.json()["error"]["code"]) == (
                400,
                "invalid_event_id",
            ), value
    # Nothing left: 204 makes a browser's EventSource stop reconnecting.
    assert (await api.http.get(url, headers={"Last-Event-ID": str(last)})).status_code == 204
    # A browser reconnects with the original URL and a newer header, so the header wins.
    answer = await api.http.get(f"{url}?last_event_id=1", headers={"Last-Event-ID": str(last - 1)})
    assert f"id: {last}\n" in answer.text
    assert "id: 2\n" not in answer.text
    assert "id: 1\n" not in (await api.http.get(f"{url}?last_event_id=1")).text


async def test_a_waiting_run_says_so_once_and_goes_on(
    new_database: Callable[..., str], monkeypatch: pytest.MonkeyPatch
) -> None:
    async with running_server(new_database(), StreamOptions(poll_s=0.02)) as server:
        reads = Mock(wraps=server.service.journal.events_page)
        monkeypatch.setattr(server.service.journal, "events_page", reads)
        await check_waiting(server, server.api, reads)


async def check_waiting(server: Running, api: Api, reads: Mock) -> None:
    run_id = await api.ask("send")
    waiting = Received(None, "waiting", {"status": "needs_attention", "action": "decide"})
    [call] = (await api.wait(run_id, "needs_attention"))["needs_decision"]
    async with asyncio.timeout(10), api.events(run_id) as events:
        seen = []
        async for event in events:
            seen.append(event)
            if event == waiting:
                break
        looks = reads.call_count
        await until(lambda: reads.call_count > looks + 3)  # and it does not repeat itself
        path = f"/v1/runs/{run_id}/invocations/{call['invocation_id']}/decision"
        await api.call("POST", path, 202, json={"decision": "succeeded"})
        seen += [event async for event in events]
    assert seen.count(waiting) == 1
    assert seen[-1] == Received(None, "end", {"status": "succeeded"})
    assert [e for e in seen if e.id is not None] == await stored(server, run_id)


# --- clients that go away, and shutdown ---


async def test_idle_streams_hold_nothing_and_vanished_clients_leave_nothing(
    server: Running, api: Api
) -> None:
    run_id = await api.ask("hang")
    pool: Any = server.service.worker._engine.pool
    broadcaster = server.service.broadcaster
    async with api.events(run_id) as events:  # until the model hangs
        async for event in events:
            if event.event == "text_delta":
                break
    await until(lambda: broadcaster.reader_count == 0)
    tasks = len(asyncio.all_tasks())

    received: list[list[Received]] = [[] for _ in range(30)]
    clients = [asyncio.create_task(follow(api, run_id, own)) for own in received]
    await until(lambda: all(shown_text(own) == "Wait" for own in received))
    assert broadcaster.reader_count == 30
    await until(lambda: pool.checkedout() == 1)  # the worker's lock
    for client in clients:
        client.cancel()
    await asyncio.gather(*clients, return_exceptions=True)
    await until(lambda: broadcaster.reader_count == 0)
    await until(lambda: len(asyncio.all_tasks()) <= tasks + 1)
    assert not broadcaster._readers


def stalled_for_s(server: Running) -> float:
    """How long the server has been unable to send to some client. 0 if there is none."""
    now = asyncio.get_running_loop().time()
    return max(
        (
            c.write_timeout_s - (c._stalled.when() - now)
            for c in server.server.server_state.connections
            if isinstance(c, Connection) and c._stalled
        ),
        default=0.0,
    )


async def stalled_client(
    server: Running, run_id: str
) -> tuple[asyncio.StreamReader, asyncio.StreamWriter]:
    """Asks for the events and does not read them. Returns once the server cannot send more.

    Keep the result: it is the connection.
    """
    host, port = server.base_url.removeprefix("http://").split(":")
    reader, writer = await asyncio.open_connection(host, int(port), limit=1024)
    writer.write(
        f"GET /v1/runs/{run_id}/events HTTP/1.1\r\nHost: x\r\n"
        f"Authorization: Bearer {'a' * 32}\r\n\r\n".encode()
    )
    await until(lambda: stalled_for_s(server) > 0)
    return reader, writer


async def test_a_client_that_stops_reading_is_disconnected_and_does_not_block_the_run(
    new_database: Callable[..., str],
) -> None:
    async with running_server(new_database(), StreamOptions(send_timeout_s=1.0)) as server:
        run_id = await server.api.ask("flood")  # 6 MB, more than all buffers hold
        reader, _writer = await stalled_client(server, run_id)
        # Another client is not affected.
        answer = await server.api.http.get(f"/v1/runs/{run_id}/events")
        assert answer.text.endswith('event: end\ndata: {"status": "succeeded"}\n\n')
        await until(lambda: server.service.broadcaster.reader_count == 0)
        await server.api.http.aclose()
        await until(lambda: not server.server.server_state.connections)
        received = b""
        with suppress(ConnectionResetError):
            received = await reader.read()
        assert b"event: end" not in received


async def test_shutdown_does_not_wait_for_a_client_that_stopped_reading(
    new_database: Callable[..., str], caplog: pytest.LogCaptureFixture
) -> None:
    async with running_server(new_database()) as server:
        run_id = await server.api.ask("flood")
        client = await stalled_client(server, run_id)
        await server.api.wait(run_id, "succeeded")
        # For a while already: the system's buffers are full too.
        await until(lambda: stalled_for_s(server) > 0.2)
        assert "stopped reading" not in caplog.text
    assert server.stopped_in_s < 3
    assert "disconnected a client that stopped reading" in caplog.text
    client[1].close()


async def test_heartbeats(new_database: Callable[..., str]) -> None:
    options = StreamOptions(heartbeat_s=0.1, poll_s=0.05)
    async with running_server(new_database(), options) as server:
        run_id = await server.api.ask("hang")
        beats = 0
        async with (
            asyncio.timeout(5),
            server.api.http.stream("GET", f"/v1/runs/{run_id}/events") as answer,
        ):
            async for line in answer.aiter_lines():
                beats += line == ": heartbeat"
                if beats == 3:
                    break


async def test_shutdown_ends_open_streams_and_keeps_the_run(
    new_database: Callable[..., str],
) -> None:
    url = new_database()
    async with running_server(url) as server:
        run_id = await server.api.ask("hang")
        received: list[Received] = []
        client = asyncio.create_task(follow(server.api, run_id, received))
        # Not reader_count: that says nothing about what this client has got.
        await until(lambda: shown_text(received) == "Wait")
        assert not client.done()
        before = await stored(server, run_id)
    assert server.stopped_in_s < 2
    assert server.provider.closed
    await client
    assert received == before  # and no "end": the client is to reconnect
    async with running_server(url) as server:
        assert (await server.api.call("GET", f"/v1/runs/{run_id}"))["status"] == "running"
