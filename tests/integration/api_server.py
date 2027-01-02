"""A real API server with a scripted model, in this process or in a child (T1.7 tests)."""

from __future__ import annotations

import asyncio
import json
import socket
import time
from collections.abc import AsyncGenerator, AsyncIterator, Sequence
from contextlib import asynccontextmanager
from dataclasses import dataclass
from datetime import timedelta
from typing import Any

import httpx2
from fastapi import FastAPI
from sqlalchemy.engine import make_url

from polaris.api.app import Server, create_app
from polaris.api.service import Service
from polaris.api.sse import StreamOptions
from polaris.core.loop import AgentLoop
from polaris.core.quota import QuotaOptions
from polaris.ext.mcp_host.host import McpHost
from polaris.ext.skills import Skill
from polaris.memory.curator import MemoryOptions
from polaris.model.embedding import EmbeddingGateway
from polaris.model.gateway import ModelGateway, RetryPolicy
from polaris.model.mock import Delay, Fail, MockProvider, Text, ToolCall, Turn
from polaris.model.types import ModelErrorKind, ModelEvent, ModelRequest
from polaris.skills.learner import SkillOptions
from polaris.tools.executor import ToolExecutor
from polaris.tools.registry import SideEffect, Tool, ToolArgs, ToolContext, ToolRegistry
from polaris.tools.sandbox import Sandbox
from polaris.workflow.definition import Workflow

ALICE, BOB = "alice", "bob"
TOKENS = {"a" * 32: ALICE, "b" * 32: BOB}

# What the model does, by the user's message. One list of turns per message: the first
# for the message itself, the next for the results of its tool calls.
SCRIPTS: dict[str, list[Turn]] = {
    "hello": [[Text("Hello there!", chunk_size=2)]],
    "look": [[Text("Let me look."), ToolCall("look")], [Text("I saw it.", chunk_size=3)]],
    "slow": [[step for i in range(25) for step in (Text(f"{i} "), Delay(0.02))]],
    "hang": [[Text("Wait"), Delay(600)]],
    "send": [[ToolCall("send"), ToolCall("look")], [Text("Done.")]],
    "mail": [
        [ToolCall("look"), ToolCall("mail", {"to": "ann"}), ToolCall("look")],
        [Text("Mailed.")],
    ],
    "search and mail": [
        [ToolCall("search_documents", {"query": "事务的隔离级别"})],
        [ToolCall("mail", {"to": "ann"})],
        [Text("Ok.")],
    ],
    "browse and mail": [[ToolCall("browse"), ToolCall("mail", {"to": "ann"})], [Text("Ok.")]],
    "explain": [
        [ToolCall("load_skill", {"name": "explain"})],
        [ToolCall("load_skill", {"name": "explain", "file": "more/x.md"})],
        [ToolCall("mail", {"to": "ann"})],
        [Text("Ok.")],
    ],
    "mcp echo": [[ToolCall("mcp__test__echo", {"text": "hi"})], [Text("Ok.")]],
    "mcp echo twice": [
        [ToolCall("mcp__test__echo", {"text": "hi"})],
        [ToolCall("mcp__test__echo", {"text": "again"})],
        [Text("Ok.")],
    ],
    "mcp grade": [[ToolCall("mcp__test__grade", {"score": 1})], [Text("Ok.")]],
    "mcp write": [[ToolCall("mcp__test__write", {"text": "x"})], [Text("Ok.")]],
    "mcp crash": [
        [ToolCall("mcp__test__write", {"text": "x", "how": "die after"})],
        [Text("Ok.")],
    ],
    "study rate": [
        [ToolCall("mcp__study__record_review", {"title": "MVCC", "rating": "forgot"})],
        [ToolCall("mcp__study__record_review", {"title": "mvcc", "rating": "forgot"})],
        [Text("Ok.")],
    ],
    "study rate again": [
        [ToolCall("mcp__study__record_review", {"title": "MVCC", "rating": "remembered"})],
        [Text("Ok.")],
    ],
    "study due": [
        [ToolCall("mcp__study__list_due_reviews")],
        [ToolCall("mail", {"to": "ann"})],
        [Text("Ok.")],
    ],
    "agenda add": [
        [ToolCall("mcp__agenda__add_items", {"items": [{"kind": "todo", "title": "复习 Redis"}]})],
        [ToolCall("mcp__agenda__list_agenda")],
        [Text("Ok.")],
    ],
    "agenda list": [
        [ToolCall("mcp__agenda__list_agenda")],
        [ToolCall("mail", {"to": "ann"})],
        [Text("Ok.")],
    ],
    "mails": [[ToolCall("mcp__mail__list_mails")], [Text("Ok.")]],
    "run code": [
        [ToolCall("run_python", {"code": "print(6 * 7)"})],
        [ToolCall("mail", {"to": "ann"})],
        [Text("Ok.")],
    ],
    "refused": [[Fail(ModelErrorKind.FATAL, "secret provider message")]],
    "flood": [[Text("x" * 30_000 * 200, chunk_size=30_000)]],
}


class ScriptedProvider:
    def __init__(self) -> None:
        self.requests: list[ModelRequest] = []
        self.closed = False
        self._flaky_calls = 0

    async def aclose(self) -> None:
        self.closed = True

    async def stream(self, request: ModelRequest) -> AsyncGenerator[ModelEvent, None]:
        self.requests.append(request)
        roles = [message.role for message in request.messages]
        asked = len(roles) - 1 - roles[::-1].index("user")
        step = roles[asked:].count("assistant")
        question = request.messages[asked].content
        if question == "flaky":  # the stream breaks once
            self._flaky_calls += 1
            turn: Turn = [Text("Better now.", chunk_size=4)]
            if self._flaky_calls == 1:
                turn = [Text("Broken", chunk_size=2), Fail(ModelErrorKind.STREAM_INTERRUPTED)]
        else:
            turn = SCRIPTS[question][step]
        async for event in MockProvider([turn]).stream(request):
            yield event


class NoArgs(ToolArgs):
    pass


class MailArgs(ToolArgs):
    to: str = ""


async def look(args: NoArgs, ctx: ToolContext) -> str:
    return "seen"


async def send(args: NoArgs, ctx: ToolContext) -> str:
    raise RuntimeError("no answer from the other side")  # so its outcome is unknown


async def mail(args: MailArgs, ctx: ToolContext) -> str:
    return f"sent to {args.to}"


def build_app(
    database_url: str,
    provider: ScriptedProvider,
    options: StreamOptions,
    approval_ttl: timedelta = timedelta(hours=1),
    embeddings: EmbeddingGateway | None = None,
    skills: Sequence[Skill] = (),
    mcp: McpHost | None = None,
    sandbox: Sandbox | None = None,
    memory: MemoryOptions | None = None,
    workflows: Sequence[Workflow] = (),
    tools: Sequence[Tool[Any]] = (),
    quota: QuotaOptions | None = None,
    skill_learning: SkillOptions | None = None,
    agents: bool = False,
) -> FastAPI:
    registry = ToolRegistry(
        [
            Tool(
                "look",
                "Look.",
                NoArgs,
                look,
                side_effect=SideEffect.NONE,
                data_egress=False,
                untrusted_output=False,
            ),
            # Local, so that nobody is asked before it runs.
            Tool("send", "Send.", NoArgs, send, side_effect=SideEffect.LOCAL),
            Tool("browse", "Read a web page.", NoArgs, look, side_effect=SideEffect.NONE),
            Tool("mail", "Send an e-mail.", MailArgs, mail, untrusted_output=False),
            *tools,
        ]
    )
    gateway = ModelGateway(provider, RetryPolicy(base_delay_s=0.0))
    return create_app(
        database_url,
        AgentLoop(gateway, ToolExecutor(registry)),
        TOKENS,
        stream_options=options,
        approval_ttl=approval_ttl,
        embeddings=embeddings,
        skills=skills,
        mcp=mcp,
        sandbox=sandbox,
        memory=memory,
        workflows=workflows,
        quota=quota,
        skill_learning=skill_learning,
        agents=agents,
        on_stop=provider.aclose,
    )


def free_port() -> int:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port: int = probe.getsockname()[1]
        return port


def run_child(database_url: str, port: int) -> None:
    """Entry point of a server process that a test can kill."""
    app = build_app(database_url, ScriptedProvider(), StreamOptions())
    Server(app, "127.0.0.1", port).run()


@dataclass(frozen=True)
class Received:
    id: int | None
    event: str
    data: Any


class Api:
    """A client for one user."""

    def __init__(self, base_url: str, user_id: str = ALICE):
        token = next(token for token, user in TOKENS.items() if user == user_id)
        self.http = httpx2.AsyncClient(
            base_url=base_url, headers={"Authorization": f"Bearer {token}"}, timeout=10
        )

    async def call(self, method: str, path: str, status: int = 200, **kwargs: Any) -> Any:
        response = await self.http.request(method, path, **kwargs)
        assert response.status_code == status, response.text
        return response.json() if response.content else None

    async def session(self) -> str:
        session: dict[str, str] = await self.call("POST", "/v1/sessions", 201, json={})
        return session["id"]

    async def ask(self, question: str, session_id: str | None = None) -> str:
        """Start a run, in a new session by default."""
        path = f"/v1/sessions/{session_id or await self.session()}/runs"
        run: dict[str, str] = await self.call("POST", path, 202, json={"content": question})
        return run["id"]

    async def wait(self, run_id: str, *statuses: str) -> Any:
        async with asyncio.timeout(15):
            while (run := await self.call("GET", f"/v1/runs/{run_id}"))["status"] not in statuses:
                await asyncio.sleep(0.01)
            return run

    async def messages(self, session_id: str) -> list[dict[str, Any]]:
        body = await self.call("GET", f"/v1/sessions/{session_id}/messages")
        return [stored["message"] for stored in body["messages"]]

    @asynccontextmanager
    async def events(
        self, run_id: str, after: int | None = None
    ) -> AsyncIterator[AsyncGenerator[Received, None]]:
        headers = {} if after is None else {"Last-Event-ID": str(after)}
        async with self.http.stream("GET", f"/v1/runs/{run_id}/events", headers=headers) as answer:
            if answer.status_code != 204:
                assert answer.status_code == 200, await answer.aread()
                assert answer.headers["content-type"].startswith("text/event-stream")
            stream = _parse(answer.aiter_lines())
            try:
                yield stream
            finally:
                await stream.aclose()

    async def read(
        self, run_id: str, after: int | None = None, limit: int | None = None
    ) -> list[Received]:
        """The stored events, up to the end of the stream or ``limit`` of them."""
        received: list[Received] = []
        async with asyncio.timeout(20), self.events(run_id, after) as events:
            if limit == 0:
                return []
            async for event in events:
                if event.id is not None:
                    received.append(event)
                if len(received) == limit:
                    break
        return received


async def _parse(lines: AsyncIterator[str]) -> AsyncGenerator[Received, None]:
    fields: dict[str, str] = {}
    async for line in lines:
        if line and not line.startswith(":"):
            name, _, value = line.partition(": ")
            fields[name] = value
        elif not line and fields:
            seq = fields.get("id")
            yield Received(int(seq) if seq else None, fields["event"], json.loads(fields["data"]))
            fields = {}


class Proxy:
    """Stands between the server and PostgreSQL, so that a test can cut the connection."""

    def __init__(self, database_url: str):
        self._target = make_url(database_url)
        self.port = free_port()
        self.url = self._target.set(host="127.0.0.1", port=self.port).render_as_string(
            hide_password=False
        )
        self._server: asyncio.Server | None = None
        self._writers: set[asyncio.StreamWriter] = set()

    async def up(self) -> None:
        self._server = await asyncio.start_server(self._serve, "127.0.0.1", self.port)

    async def down(self) -> None:
        if self._server:
            self._server.close()
        for writer in list(self._writers):
            writer.transport.abort()

    async def _serve(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        other_reader, other_writer = await asyncio.open_connection(
            self._target.host, self._target.port
        )
        self._writers |= {writer, other_writer}

        async def copy(source: asyncio.StreamReader, sink: asyncio.StreamWriter) -> None:
            try:
                while data := await source.read(65536):
                    sink.write(data)
                    await sink.drain()
            except OSError:
                pass
            finally:
                sink.close()
                self._writers.discard(sink)

        await asyncio.gather(copy(reader, other_writer), copy(other_reader, writer))


class Running:
    """A server in this process."""

    def __init__(self, app: FastAPI, provider: ScriptedProvider, base_url: str, server: Server):
        self.app = app
        self.server = server
        self.provider = provider
        self.base_url = base_url
        self.api = Api(base_url)
        self.bob = Api(base_url, BOB)
        self.stopped_in_s = 0.0

    @property
    def service(self) -> Service:
        service: Service = self.app.state.service
        return service


@asynccontextmanager
async def running_server(
    database_url: str,
    options: StreamOptions | None = None,
    approval_ttl: timedelta = timedelta(hours=1),
    embeddings: EmbeddingGateway | None = None,
    skills: Sequence[Skill] = (),
    mcp: McpHost | None = None,
    sandbox: Sandbox | None = None,
    memory: MemoryOptions | None = None,
    workflows: Sequence[Workflow] = (),
    tools: Sequence[Tool[Any]] = (),
    provider: ScriptedProvider | None = None,
    quota: QuotaOptions | None = None,
    skill_learning: SkillOptions | None = None,
    agents: bool = False,
) -> AsyncIterator[Running]:
    provider = provider or ScriptedProvider()
    app = build_app(
        database_url,
        provider,
        options or StreamOptions(),
        approval_ttl,
        embeddings,
        skills,
        mcp,
        sandbox,
        memory,
        workflows,
        tools,
        quota,
        skill_learning,
        agents,
    )
    port = free_port()
    server = Server(app, "127.0.0.1", port)
    task = asyncio.create_task(server.serve())
    running = Running(app, provider, f"http://127.0.0.1:{port}", server)
    try:
        async with asyncio.timeout(15):
            while not server.started and not task.done():
                await asyncio.sleep(0.01)
        if task.done():
            task.result()
            raise RuntimeError("the server did not start")
        yield running
    finally:
        began = time.monotonic()
        server.should_exit = True
        await task
        running.stopped_in_s = time.monotonic() - began
        await running.api.http.aclose()
        await running.bob.http.aclose()
