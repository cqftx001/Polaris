"""A worker process that kills itself at a chosen database commit (see test_crash.py).

With ``kill_at`` = "0" it works until the run has stopped and reports the number of
commits. Otherwise it dies by SIGKILL, right before or after that commit (``when``).
``kill_at`` may also be the name of a tool, to die in it after its effect, or "text", to
die while the last answer is streamed.

``action`` comes before the worker starts: "run" (nothing), "cancel", "decide:STATUS" for the
call with an unknown outcome, "approve", "deny" or "expire" for the call that waits for an
approval, or "abandon", to give up on an interrupted run.

A file "untrusted" in the work directory makes the output of ``look`` untrusted. A file
"insist" adds a Stop hook that always wants the run to go on. A file "program_TOOL" makes the
run a program run that calls this tool.
"""

from __future__ import annotations

import asyncio
import json
import os
import signal
import traceback
from collections.abc import AsyncGenerator, Sequence
from pathlib import Path
from typing import Any
from uuid import UUID

import psycopg
from opentelemetry.sdk.trace import ReadableSpan
from opentelemetry.sdk.trace.export import SimpleSpanProcessor, SpanExporter, SpanExportResult
from sqlalchemy import event as sa_event

from polaris.core.events import InvocationStatus
from polaris.core.journal import Journal
from polaris.core.loop import AgentLoop
from polaris.core.profiles import PROGRAM
from polaris.core.worker import Worker
from polaris.db import create_engine
from polaris.ext.hooks import Continue, Hooks, Stopping
from polaris.model.gateway import ModelGateway
from polaris.model.mock import EmitUsage, MockProvider, Text, ToolCall, Turn
from polaris.model.types import ModelEvent, ModelRequest
from polaris.observability import tracing
from polaris.tools.executor import ToolExecutor
from polaris.tools.registry import SideEffect, Tool, ToolArgs, ToolContext, ToolRegistry
from polaris.workflow.program import program_profile
from tests.integration.traces import dump

TURNS: list[Turn] = [
    [Text("先查一下", chunk_size=2), ToolCall("look"), ToolCall("save"), EmitUsage(100, 10)],
    [ToolCall("send"), ToolCall("look", {"q": "again"}), EmitUsage(200, 20)],
    [Text("done", chunk_size=2), EmitUsage(300, 30)],
]


class Args(ToolArgs):
    q: str = ""


def log(path: Path, line: str) -> None:
    with path.open("a") as file:
        file.write(line + "\n")


def die() -> None:
    os.kill(os.getpid(), signal.SIGKILL)


class ScriptedProvider:
    """Answers by position in the conversation, so it works across processes."""

    def __init__(self, work_dir: Path, kill_at: str):
        self._kill_at = kill_at
        self._calls = work_dir / "model_calls"

    async def stream(self, request: ModelRequest) -> AsyncGenerator[ModelEvent, None]:
        step = sum(message.role == "assistant" for message in request.messages) + 1
        log(self._calls, str(step))
        count = 0
        async for event in MockProvider([TURNS[min(step, len(TURNS)) - 1]]).stream(request):
            count += 1
            if self._kill_at == "text" and step == len(TURNS) and count == 2:
                die()  # the first piece of text is stored
            yield event


def tools(work_dir: Path, kill_at: str) -> ToolRegistry:
    def finished(name: str) -> None:
        if kill_at == name:
            die()

    async def look(args: Args, ctx: ToolContext) -> str:
        finished("look")
        return f"saw {args.q}"

    async def save(args: Args, ctx: ToolContext) -> str:
        log(work_dir / "save_calls", str(ctx.invocation_id))
        (work_dir / f"saved_{ctx.invocation_id}").touch()  # idempotent by key
        finished("save")
        return "saved"

    async def send(args: Args, ctx: ToolContext) -> str:
        log(work_dir / "sent", str(ctx.invocation_id))
        finished("send")
        return "sent"

    return ToolRegistry(
        [
            Tool(
                "look",
                "Look.",
                Args,
                look,
                side_effect=SideEffect.NONE,
                data_egress=False,
                untrusted_output=(work_dir / "untrusted").exists(),
            ),
            Tool(
                "save",
                "Save.",
                Args,
                save,
                side_effect=SideEffect.LOCAL,
                data_egress=False,
                untrusted_output=False,
                retry_safe=True,
            ),
            Tool("send", "Send.", Args, send, untrusted_output=False),
        ]
    )


class SpanFile(SpanExporter):
    """Written at once, so that a kill loses only the spans that are still open."""

    def __init__(self, path: Path):
        self._path = path

    def export(self, spans: Sequence[ReadableSpan]) -> SpanExportResult:
        for span in spans:
            log(self._path, json.dumps(dump(span)))
        return SpanExportResult.SUCCESS


async def act(journal: Journal, run_id: UUID, action: str) -> None:
    if action == "cancel":
        await journal.request_cancel(run_id, user_id=None)
    elif action in {"approve", "deny"}:
        decision = InvocationStatus.PENDING if action == "approve" else InvocationStatus.DENIED
        for pending in await journal.pending_approvals(run_id, user_id=None):
            await journal.decide(
                run_id,
                pending.invocation_id,
                decision,
                user_id="u",
                about=InvocationStatus.AWAITING_APPROVAL,
            )
    elif action.startswith("decide:"):
        decision = InvocationStatus(action.removeprefix("decide:"))
        for call in await journal.invocations(run_id, user_id=None):
            if call.status is InvocationStatus.UNKNOWN:
                await journal.decide(run_id, call.id, decision, user_id="u", attempt=call.attempts)


def hooks(work_dir: Path) -> Hooks:
    async def insist(stopping: Stopping) -> Continue:
        return Continue("Go on.")

    found = Hooks()
    if (work_dir / "insist").exists():
        found.on_stop("insist", insist)
    return found


async def main(url: str, work_dir: Path, run_id: UUID, kill_at: str, when: str, action: str) -> int:
    engine = create_engine(url)
    dialect: Any = engine.sync_engine.dialect
    commit = dialect.do_commit
    commits = 0

    def before_commit() -> None:
        nonlocal commits
        commits += 1
        if str(commits) == kill_at and when == "before":
            die()

    def after_commit() -> None:
        if str(commits) == kill_at:
            die()

    def do_commit(connection: Any) -> None:
        before_commit()
        commit(connection)
        after_commit()

    dialect.do_commit = do_commit

    # The connection with the worker lock commits every statement by itself.
    @sa_event.listens_for(engine.sync_engine, "before_cursor_execute")
    def before_statement(conn: Any, cursor: Any, statement: str, *rest: Any) -> None:
        if statement.startswith("UPDATE worker_state"):
            before_commit()

    @sa_event.listens_for(engine.sync_engine, "after_cursor_execute")
    def after_statement(conn: Any, cursor: Any, statement: str, *rest: Any) -> None:
        if statement.startswith("UPDATE worker_state"):
            after_commit()

    provider = tracing.create_provider()
    provider.add_span_processor(SimpleSpanProcessor(SpanFile(work_dir / "spans")))
    tracing.use(provider)
    await act(Journal(engine), run_id, action)
    loop = AgentLoop(
        ModelGateway(ScriptedProvider(work_dir, kill_at)),
        ToolExecutor(tools(work_dir, kill_at)),
        hooks=hooks(work_dir),
    )
    max_resumes = 0 if action == "abandon" else 5
    # No delay: the test starts one process after the other.
    working = Worker(
        engine,
        loop,
        max_resumes=max_resumes,
        takeover_delay_s=0,
        profiles={PROGRAM: program_profile(tools(work_dir, kill_at))},
    )
    worker = asyncio.create_task(working.run())
    # Not through the engine: watching must not add commits.
    plain_url = url.replace("postgresql+psycopg://", "postgresql://")
    async with await psycopg.AsyncConnection.connect(plain_url, autocommit=True) as conn:
        while not worker.done():
            idle = working._idle.is_set()  # so its sweep at the start is over
            row = await (
                await conn.execute("SELECT status FROM runs WHERE id = %s", [run_id])
            ).fetchone()
            if idle and row and row[0] not in ("queued", "running"):
                break
            await asyncio.sleep(0.01)
    if worker.done():
        await worker
    worker.cancel()
    await asyncio.gather(worker, return_exceptions=True)
    return commits


def start(url: str, work_dir: Path, *args: Any) -> None:
    """Entry point of the process. Leaves what it has to say in the work directory."""
    try:
        commits = asyncio.run(main(url, work_dir, *args))
        (work_dir / "commits").write_text(str(commits))
    except BaseException:
        (work_dir / "error").write_text(traceback.format_exc())
        raise
