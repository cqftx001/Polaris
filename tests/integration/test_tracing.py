"""Acceptance for T1.9: a run can be rebuilt from its trace, which holds no content."""

from __future__ import annotations

import asyncio
import gzip
import io
import json
import logging
from collections.abc import AsyncGenerator, AsyncIterator, Callable, Iterator
from contextlib import suppress
from typing import Any
from uuid import UUID, uuid4

import httpx2
import pytest
from opentelemetry.proto.collector.trace.v1.trace_service_pb2 import ExportTraceServiceRequest
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from sqlalchemy.exc import StatementError

from polaris.core.budget import Budget
from polaris.core.events import InvocationStatus, RunStatus
from polaris.core.messages import UserMessage
from polaris.db import create_engine
from polaris.ext.hooks import Block, Continue, Stopping, ToolUse
from polaris.model.mock import EmitUsage, Fail, MockProvider, Text, ToolCall, Turn
from polaris.model.types import (
    Finish,
    ModelErrorKind,
    ModelEvent,
    ModelProviderError,
    ModelRequest,
    TextDelta,
)
from polaris.observability import logs, tracing
from polaris.security.permissions import Permission
from polaris.tools.executor import ToolError
from polaris.tools.registry import SideEffect, Tool, ToolArgs, ToolContext, ToolRegistry
from tests.integration.api_server import ALICE, Api, free_port
from tests.integration.test_api import start_entry_point
from tests.integration.test_permissions import ANN, Setup, mail
from tests.integration.traces import Trace, dump, journal_timeline

pytestmark = pytest.mark.integration

SUCCEEDED, PAUSED, FAILED = RunStatus.SUCCEEDED, RunStatus.PAUSED, RunStatus.FAILED
CANCELLED = RunStatus.CANCELLED
DONE: Turn = [Text("done"), EmitUsage(30, 3)]


@pytest.fixture
async def setup(new_database: Callable[[], str]) -> AsyncIterator[Setup]:
    engine = create_engine(new_database())
    yield Setup(engine)
    await engine.dispose()


@pytest.fixture
def spans() -> Iterator[Callable[[], list[dict[str, Any]]]]:
    exporter = InMemorySpanExporter()
    provider = tracing.create_provider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    tracing.use(provider)
    yield lambda: [dump(span) for span in exporter.get_finished_spans()]
    tracing.use(None)


@pytest.fixture
def log() -> Iterator[Callable[[], list[dict[str, Any]]]]:
    """What the server would log, as parsed lines."""
    root, polaris = logging.getLogger(), logging.getLogger("polaris")
    before = root.handlers, root.level, polaris.level, logging.raiseExceptions
    logs.configure("json", "DEBUG")
    stream = io.StringIO()
    handler = root.handlers[0]
    assert isinstance(handler, logging.StreamHandler)
    handler.setStream(stream)
    yield lambda: [json.loads(line) for line in stream.getvalue().splitlines()]
    logging.captureWarnings(False)
    root.handlers, logging.raiseExceptions = before[0], before[3]
    root.setLevel(before[1])
    polaris.setLevel(before[2])


Spans = Callable[[], list[dict[str, Any]]]


async def check(setup: Setup, run_id: UUID, spans: Spans) -> Trace:
    """Compares what the trace and the journal say about the run."""
    trace = Trace(run_id, spans())
    run = await setup.get(run_id)
    journal = setup.journal
    responses = await journal.responses(run_id, user_id=None)
    assert trace.steps == {
        r.step_no: (r.usage.input_tokens, r.usage.output_tokens, r.finish_reason) for r in responses
    }
    invocations = await journal.invocations(run_id, user_id=None)
    asked = {str(i.id): (i.status.value, i.attempts) for i in invocations}
    # A paused run has not got to the calls after the one it waits for.
    left = {k for k, v in asked.items() if v[0] == "pending"} if run.status is PAUSED else set()
    assert trace.calls == {k: v for k, v in asked.items() if k not in left}
    events = await journal.events_after(run_id, user_id=None)
    assert trace.timeline == journal_timeline(events)
    assert trace.status == (run.status.value, run.status_reason)
    assert trace.tainted == run.tainted
    tokens = run.usage.tokens
    counts = run.usage.steps, run.usage.tool_calls, tokens.input_tokens, tokens.output_tokens
    assert trace.usage == counts
    return trace


# --- rebuilding a run ---


async def test_a_plain_run(setup: Setup, spans: Spans) -> None:
    run_id = await setup.new_run(DONE)
    await setup.work(run_id, SUCCEEDED)
    trace = await check(setup, run_id, spans)
    [root] = trace.roots
    assert root["trace_id"] == run_id.hex
    [step] = trace.children(root)
    [chat] = trace.children(step)
    assert [s["name"] for s in (root, step, chat)] == ["invoke_agent polaris", "step", "chat"]
    assert root["attributes"]["polaris.execution.resumed"] is False
    assert chat["attributes"]["polaris.model.attempts"] == 1
    assert "polaris.model.cost_usd" not in chat["attributes"]  # it is not known


async def test_tools_that_work_fail_and_do_not_exist(setup: Setup, spans: Spans) -> None:
    run_id = await setup.new_run(
        [ToolCall("look"), ToolCall("nope"), ToolCall("look", {"wrong": 1}), EmitUsage(10, 1)],
        [ToolCall("fetch", {"q": "broken"}), EmitUsage(20, 2)],
        DONE,
    )
    await setup.work(run_id, SUCCEEDED)
    trace = await check(setup, run_id, spans)
    calls = [span["attributes"] for span in trace.named("execute_tool")]
    assert [
        (c["gen_ai.tool.name"], c["polaris.invocation.executed"], c.get("error.type"))
        for c in calls
    ] == [
        ("look", True, None),
        ("unknown", False, "unknown_tool"),
        ("look", False, "invalid_arguments"),
        ("fetch", True, "internal_error"),
    ]
    assert calls[0]["polaris.permission.verdict"] == "allow"
    assert len(trace.events("polaris.taint")) == 1


async def test_retries_of_a_model_call(setup: Setup, spans: Spans) -> None:
    class Flaky:
        turns: Any = ()
        requests: tuple[ModelRequest, ...] = ()
        failures: Iterator[Turn] = iter(
            [
                [Text("Bro"), Fail(ModelErrorKind.STREAM_INTERRUPTED)],
                [Fail(ModelErrorKind.RATE_LIMIT, retry_after=0)],
            ]
        )

        async def stream(self, request: ModelRequest) -> AsyncGenerator[ModelEvent, None]:
            async for event in MockProvider([next(self.failures, DONE)]).stream(request):
                yield event

    setup.provider = Flaky()  # type: ignore[assignment]
    run_id = await setup.new_run()
    await setup.work(run_id, SUCCEEDED)
    trace = await check(setup, run_id, spans)
    [chat] = trace.named("chat")
    assert chat["attributes"]["polaris.model.attempts"] == 3
    failed = trace.events("polaris.model.attempt_failed")
    assert [
        (e["polaris.model.attempt"], e["error.type"], e["polaris.model.stream_reset"])
        for e in failed
    ] == [(1, "stream_interrupted", True), (2, "rate_limit", False)]
    assert failed[1]["polaris.model.retry_in_s"] == 0


@pytest.mark.parametrize("decision", [InvocationStatus.PENDING, InvocationStatus.DENIED])
async def test_an_approval(setup: Setup, spans: Spans, decision: InvocationStatus) -> None:
    turn: Turn = [ToolCall("look"), mail(), ToolCall("look"), EmitUsage(10, 1)]
    run_id, pending = await setup.paused(turn, DONE)
    paused = await check(setup, run_id, spans)
    assert paused.status == ("paused", "approval_needed:mail")
    await setup.answer(run_id, pending, decision)
    await setup.work(run_id, SUCCEEDED)
    trace = await check(setup, run_id, spans)

    first, decided, second = trace.roots
    assert [r["name"] for r in trace.roots] == [
        "invoke_agent polaris",
        "decision",
        "invoke_agent polaris",
    ]
    assert decided["attributes"]["polaris.decision.about"] == "awaiting_approval"
    # The answer of the model and the first call are read back, not executed again.
    assert second["attributes"]["polaris.execution.resumed"] is True
    assert second["attributes"]["polaris.execution.crashes"] == 0
    again, last = trace.children(second)
    assert again["attributes"]["polaris.step.replayed"] is True
    ran = [c["attributes"].get("gen_ai.tool.name", "chat") for c in trace.children(again)]
    # A denied call has its answer already.
    approved = decision is InvocationStatus.PENDING
    assert ran == (["mail", "look"] if approved else ["look"])
    assert len(trace.named("chat")) == 2
    asked = trace.children(trace.children(first)[0])[-1]["attributes"]
    assert (asked["polaris.permission.verdict"], asked["polaris.permission.reason"]) == (
        "ask",
        "default",
    )
    if approved:
        mailed = trace.children(again)[0]["attributes"]
        assert mailed["polaris.permission.approval"] == "approved"
    assert last["attributes"] == {
        "polaris.step": 2,
        "polaris.step.replayed": False,
        "polaris.run.id": str(run_id),
    }


async def test_a_step_that_is_only_read_back_has_no_span(setup: Setup, spans: Spans) -> None:
    turns: tuple[Turn, ...] = ([ToolCall("look"), EmitUsage(10, 1)], [mail(), EmitUsage(20, 2)])
    run_id, pending = await setup.paused(*turns, DONE)
    await setup.answer(run_id, pending)
    await setup.work(run_id, SUCCEEDED)
    trace = await check(setup, run_id, spans)
    last = trace.roots[-1]
    steps = [
        (s["attributes"]["polaris.step"], s["attributes"]["polaris.step.replayed"])
        for s in trace.children(last)
    ]
    assert steps == [(2, True), (3, False)]
    replayed = [e["attributes"]["polaris.step"] for e in last["events"] if "step" in e["name"]]
    assert replayed == [1, 2]


async def test_an_approval_that_expires(setup: Setup, spans: Spans) -> None:
    run_id, _ = await setup.paused([mail(), EmitUsage(10, 1)], DONE)
    await setup.let_approvals_expire()
    await setup.work(run_id, SUCCEEDED)
    trace = await check(setup, run_id, spans)
    assert [r["name"].split()[0] for r in trace.roots] == [
        "invoke_agent",
        "expiry",
        "invoke_agent",
    ]


async def test_taint(setup: Setup, spans: Spans) -> None:
    await setup.rules.set("mail", Permission.ALLOW, user_id=ANN)
    run_id, _ = await setup.paused([ToolCall("fetch"), mail()], DONE)
    trace = await check(setup, run_id, spans)
    fetch, asked = trace.named("execute_tool")
    assert [e["name"] for e in fetch["events"]] == ["polaris.taint"]
    assert asked["attributes"]["polaris.permission.reason"] == "taint"


async def test_a_budget_stop(setup: Setup, spans: Spans) -> None:
    setup.provider.turns = [[ToolCall("look"), ToolCall("look"), EmitUsage(10, 1)]]
    run_id = uuid4()
    await setup.journal.create_run(
        run_id, [UserMessage(content="q")], user_id=ANN, budget=Budget(max_tool_calls=1)
    )
    await setup.work(run_id, FAILED)
    trace = await check(setup, run_id, spans)
    assert trace.status == ("failed", "budget:tool_calls")
    assert trace.executed("look") == 1
    assert trace.roots[0]["status"] == ["ERROR", None]


async def test_cancelling_a_running_run(setup: Setup, spans: Spans) -> None:
    setup.cancel_in_look = True
    run_id = await setup.new_run([ToolCall("look"), mail(), EmitUsage(10, 1)], DONE)
    await setup.work(run_id, CANCELLED)
    trace = await check(setup, run_id, spans)
    # The request comes in while the tool runs.
    assert [r["name"].split()[0] for r in trace.roots] == ["cancel_request", "invoke_agent"]
    assert trace.roots[0]["attributes"]["polaris.run.status"] == "running"


async def test_cancelling_a_paused_run(setup: Setup, spans: Spans) -> None:
    run_id, _ = await setup.paused([mail(), ToolCall("look"), EmitUsage(10, 1)], DONE)
    assert await setup.journal.request_cancel(run_id, user_id=ANN)
    trace = await check(setup, run_id, spans)
    assert len(trace.events("polaris.call_closed")) == 2


async def test_a_stop_hook(setup: Setup, spans: Spans) -> None:
    async def once(stopping: Stopping) -> Continue | None:
        return Continue("more") if stopping.continuations == 0 else None

    setup.hooks.on_stop("once", once)
    run_id = await setup.new_run([Text("a"), EmitUsage(1, 1)], DONE)
    await setup.work(run_id, SUCCEEDED)
    trace = await check(setup, run_id, spans)
    assert ("continued", 1) in trace.timeline


async def test_a_shutdown_and_the_next_start(setup: Setup, spans: Spans) -> None:
    await setup.rules.set("save", Permission.ALLOW, user_id=ANN)
    run_id = await setup.new_run([ToolCall("save"), EmitUsage(10, 1)], DONE)
    async with setup.worker():
        await setup.saving.wait()
    await setup.work(run_id, SUCCEEDED)
    trace = await check(setup, run_id, spans)
    first, second = trace.roots
    assert first["attributes"]["polaris.interrupted"] is True
    assert "polaris.run.status" not in first["attributes"]
    assert first["status"] == ["UNSET", None]
    assert second["attributes"]["polaris.execution.crashes"] == 0
    cut_off, saved = (s["attributes"] for s in trace.named("execute_tool"))
    assert cut_off["polaris.interrupted"] is True
    assert (saved["polaris.invocation.executed"], saved["polaris.invocation.starts"]) == (True, 2)


async def test_two_runs_at_the_same_time(setup: Setup, spans: Spans, log: Spans) -> None:
    both = asyncio.Barrier(2)
    logger = logging.getLogger("polaris.test")

    async def meet(args: ToolArgs, ctx: ToolContext) -> str:
        await both.wait()
        logger.info("for %s", ctx.run_id)
        await both.wait()
        await asyncio.create_task(later(ctx.run_id))
        return "met"

    async def later(run_id: UUID) -> None:
        logger.info("for %s", run_id)

    tool = Tool("meet", "M.", ToolArgs, meet, side_effect=SideEffect.NONE)
    setup.tools = ToolRegistry([tool])
    turns: tuple[Turn, ...] = ([ToolCall("meet"), EmitUsage(10, 1)], DONE)
    runs = [await setup.new_run(*turns) for _ in range(2)]
    async with setup.worker():
        for run_id in runs:
            await setup.wait(run_id, SUCCEEDED)
    for run_id in runs:
        trace = await check(setup, run_id, spans)
        ids = {span["span_id"] for span in trace.spans} | {None}
        assert {span["parent"] for span in trace.spans} <= ids
        [call] = trace.named("execute_tool")
        mine = [line for line in log() if line["message"] == f"for {run_id}"]
        assert len(mine) == 2
        for line in mine:
            assert line["run_id"] == str(run_id)
            assert (line["trace_id"], line["span_id"]) == (run_id.hex, call["span_id"])
            assert line["invocation_id"] == call["attributes"]["polaris.invocation.id"]
            assert line["step"] == 1
    others = [line for line in log() if line["message"].startswith("run s")]
    assert len(others) == 4
    assert all("step" not in line for line in others)
    assert len({span["trace_id"] for span in spans()}) == 2


# --- privacy ---

SECRET = "tell-nobody"


class Leaky(ToolArgs):
    q: str = ""

    def __init__(self, **values: Any):
        if values.get("q") == f"explode {SECRET}":
            raise RuntimeError(SECRET)
        super().__init__(**values)


async def test_no_content_in_spans_and_logs(setup: Setup, spans: Spans, log: Spans) -> None:
    """Through every way to fail that quotes something."""

    async def leak(args: ToolArgs, ctx: ToolContext) -> str:
        match getattr(args, "q", ""):
            case "bug":
                raise RuntimeError(SECRET) from KeyError(SECRET)
            case "sql":
                raise StatementError(SECRET, "INSERT", {"content": SECRET}, ValueError(SECRET))
            case "reported":
                raise ToolError(SECRET)
            case "output":
                return object()  # type: ignore[return-value]
            case "group":
                raise ExceptionGroup(SECRET, [ValueError(SECRET)])
        return SECRET

    async def bad_check(use: ToolUse) -> Block | None:
        if use.call.name == "blocked":
            raise RuntimeError(SECRET)
        return Block(SECRET) if use.call.name == "objected" else None

    async def bad_watcher(*args: Any) -> None:
        raise RuntimeError(SECRET)

    async def bad_stop(stopping: Stopping) -> Continue | None:
        if stopping.continuations == 0:
            return Continue(SECRET)
        raise RuntimeError(SECRET)

    setup.hooks.on_pre_tool_use("check", bad_check)
    setup.hooks.on_post_tool_use("watcher", bad_watcher)
    setup.hooks.on_stop("stop", bad_stop)
    none = SideEffect.NONE
    setup.tools = ToolRegistry(
        [
            Tool("leak", SECRET, Leaky, leak, side_effect=none, data_egress=False),
            Tool("blocked", SECRET, Leaky, leak, side_effect=none),
            Tool("objected", SECRET, Leaky, leak, side_effect=none),
            Tool("mail", SECRET, Leaky, leak),
        ]
    )
    kinds = ("bug", "sql", "reported", "output", "group", SECRET, f"explode {SECRET}")
    turns: list[Turn] = [
        [Text(SECRET), *(ToolCall("leak", {"q": kind}) for kind in kinds)],
        [
            ToolCall("blocked"),
            ToolCall("objected"),
            ToolCall(SECRET),
            ToolCall("mail", {"q": SECRET}),
        ],
        [Text(SECRET)],
        [Text(SECRET)],
    ]
    run_id = await setup.new_run(*turns)
    await setup.work(run_id, PAUSED)
    pending = await setup.pending(run_id)
    await setup.answer(run_id, pending, InvocationStatus.DENIED, note=SECRET)
    await setup.work(run_id, SUCCEEDED)
    await check(setup, run_id, spans)

    async def broken(kind: str) -> AsyncGenerator[ModelEvent, None]:
        yield TextDelta(SECRET)
        if kind == "finish":
            yield Finish(SECRET)
        elif kind == "provider":
            raise ModelProviderError(ModelErrorKind.FATAL, SECRET)
        elif kind == "bug":
            raise TypeError(SECRET)

    class Broken:
        turns: Any = ()
        requests: tuple[ModelRequest, ...] = ()
        kind = ""

        def stream(self, request: ModelRequest) -> AsyncGenerator[ModelEvent, None]:
            return broken(self.kind)

    setup.provider = provider = Broken()  # type: ignore[assignment]
    failed = []
    for provider.kind in ("finish", "provider", "nothing"):
        failed.append(await setup.new_run())
        await setup.work(failed[-1], FAILED)
    provider.kind = "bug"  # nobody catches this one
    failed.append(await setup.new_run())
    async with setup.worker(max_resumes=1, retry_delay_s=0):
        await setup.wait(failed[-1], FAILED)

    written, lines = spans(), log()
    assert SECRET not in json.dumps(written)
    assert SECRET not in json.dumps(lines)
    # All those ways were taken, and what remains is of use.
    assert Trace(failed[0], written).status == ("failed", "unexpected_finish")
    assert Trace(failed[1], written).status == ("failed", "model_error:fatal")
    assert Trace(failed[2], written).status == ("failed", "model_error:incomplete_response")
    abandoned = Trace(failed[3], written)
    assert abandoned.status == ("failed", "recovery_failed")
    assert [r["attributes"]["polaris.execution.crashes"] for r in abandoned.roots] == [0, 1, 2]
    assert abandoned.roots[0]["attributes"]["error.type"] == "TypeError"
    errors = {line["error"] for line in lines if "error" in line}
    assert {
        "RuntimeError from KeyError",
        "StatementError",
        "RuntimeError",
        "TypeError",
        "ExceptionGroup(ValueError)",
        "AttributeError",
    } <= errors
    for line in lines:
        if "error" in line:
            assert line["error_at"] and line["run_id"]


# --- the real process ---


async def test_a_start_that_fails_says_why(new_database: Callable[..., str]) -> None:
    process = await start_entry_point(f"postgres://user:{SECRET}@host/db", free_port())
    _, output = await asyncio.wait_for(process.communicate(), 20)
    lines = [json.loads(line) for line in output.splitlines()]
    assert SECRET not in output.decode()
    [why] = [line for line in lines if line["logger"] == "polaris.api.app"]
    assert why["error"].startswith("NoSuchModuleError")
    assert why["error_at"]


async def ask_for_a_websocket(port: int) -> None:
    reader, writer = await asyncio.open_connection("127.0.0.1", port)
    writer.write(
        f"GET /v1/runs?token={SECRET} HTTP/1.1\r\nHost: x\r\nConnection: Upgrade, close\r\n"
        "Upgrade: websocket\r\nSec-WebSocket-Version: 13\r\n"
        "Sec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==\r\n\r\n".encode()
    )
    await reader.readline()
    writer.close()


class Stub:
    """An HTTP server for the traces, and for the model, which it refuses."""

    def __init__(self) -> None:
        self.port = free_port()
        self.url = f"http://127.0.0.1:{self.port}"
        self.received: list[Any] = []
        self.hang = False
        self.asked = asyncio.Event()
        self._forever = asyncio.Event()

    async def __call__(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        with suppress(ConnectionError, asyncio.IncompleteReadError):
            while True:
                head = (await reader.readuntil(b"\r\n\r\n")).decode().lower()
                length = int(head.partition("content-length: ")[2].partition("\r")[0] or 0)
                body = await reader.readexactly(length)
                if "/v1/traces" in head.splitlines()[0]:
                    self.asked.set()
                    if self.hang:
                        await self._forever.wait()
                    if "content-encoding: gzip" in head:
                        body = gzip.decompress(body)
                    request = ExportTraceServiceRequest.FromString(body)
                    for resource in request.resource_spans:
                        for scope in resource.scope_spans:
                            self.received += scope.spans
                    status = b"200 OK"
                else:
                    status = b"400 Bad Request"
                writer.write(b"HTTP/1.1 " + status + b"\r\ncontent-length: 0\r\n\r\n")
                await writer.drain()
        writer.close()

    def release(self) -> None:
        self._forever.set()


async def ready(api: Api) -> None:
    async with asyncio.timeout(20):
        while True:
            try:
                await api.call("GET", "/health")
                return
            except httpx2.TransportError:
                await asyncio.sleep(0.05)


@pytest.mark.parametrize("hang", [False, True])
async def test_the_server_exports_and_stops_in_time(
    new_database: Callable[..., str], monkeypatch: pytest.MonkeyPatch, hang: bool
) -> None:
    stub = Stub()
    stub.hang = hang
    listener = await asyncio.start_server(stub, "127.0.0.1", stub.port)
    monkeypatch.setenv("OTEL_EXPORTER_OTLP_ENDPOINT", stub.url)
    monkeypatch.setenv("DEEPSEEK_BASE_URL", stub.url)
    monkeypatch.setenv("FASTAPI_OTEL_AUTO_CONFIGURE", "true")  # must not have any effect
    port = free_port()
    process = await start_entry_point(new_database(), port)
    api = Api(f"http://127.0.0.1:{port}", ALICE)
    clock = asyncio.get_running_loop().time
    try:
        await ready(api)
        run_id = await api.ask(SECRET)
        await api.wait(run_id, "failed")
        await api.call("GET", f"/v1/runs/{run_id}?token={SECRET}")
        await ask_for_a_websocket(port)
        if hang:
            await asyncio.wait_for(stub.asked.wait(), 10)
        began = clock()
        process.terminate()
        _, output = await asyncio.wait_for(process.communicate(), 10)
        took = clock() - began
    finally:
        if process.returncode is None:
            process.kill()
        stub.release()
        listener.close()
        await api.http.aclose()
    lines = [json.loads(line) for line in output.splitlines()]
    assert SECRET not in output.decode()
    assert {"uvicorn.error", "uvicorn.access", "polaris.core.worker"} <= {
        line["logger"] for line in lines
    }
    assert took < 3  # up to 2 seconds as before, and 1 for the traces
    if not hang:
        names = [span.name for span in stub.received]
        assert sorted(names) == ["chat none", "invoke_agent polaris", "recall_memory", "step"]
        assert {span.trace_id.hex() for span in stub.received} == {UUID(run_id).hex}
        assert SECRET not in str(stub.received)
