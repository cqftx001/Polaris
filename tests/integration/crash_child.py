"""A worker process that kills itself at a chosen database commit (see test_crash.py).

usage: crash_child DATABASE_URL WORK_DIR RUN_ID COMMIT WHEN

With COMMIT = 0 it runs until the run has ended and prints the number of commits.
Otherwise it dies by SIGKILL right before or after that commit.
"""

from __future__ import annotations

import asyncio
import os
import signal
import sys
from collections.abc import AsyncGenerator
from pathlib import Path
from typing import Any
from uuid import UUID

import psycopg

from polaris.core.loop import AgentLoop
from polaris.core.worker import Worker
from polaris.db import create_engine
from polaris.model.gateway import ModelGateway
from polaris.model.mock import EmitUsage, MockProvider, Text, ToolCall, Turn
from polaris.model.types import ModelEvent, ModelRequest
from polaris.tools.executor import ToolExecutor
from polaris.tools.registry import SideEffect, Tool, ToolArgs, ToolContext, ToolRegistry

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


class ScriptedProvider:
    """Answers by position in the conversation, so it works across processes."""

    def __init__(self, work_dir: Path):
        self._calls = work_dir / "model_calls"

    async def stream(self, request: ModelRequest) -> AsyncGenerator[ModelEvent, None]:
        step = sum(message.role == "assistant" for message in request.messages) + 1
        log(self._calls, str(step))
        async for event in MockProvider([TURNS[step - 1]]).stream(request):
            yield event


def tools(work_dir: Path) -> ToolRegistry:
    async def look(args: Args, ctx: ToolContext) -> str:
        return f"saw {args.q}"

    async def save(args: Args, ctx: ToolContext) -> str:
        log(work_dir / "save_calls", str(ctx.invocation_id))
        (work_dir / f"saved_{ctx.invocation_id}").touch()  # idempotent by key
        return "saved"

    async def send(args: Args, ctx: ToolContext) -> str:
        log(work_dir / "sent", str(ctx.invocation_id))
        return "sent"

    return ToolRegistry(
        [
            Tool("look", "Look.", Args, look, side_effect=SideEffect.NONE),
            Tool("save", "Save.", Args, save, side_effect=SideEffect.LOCAL, retry_safe=True),
            Tool("send", "Send.", Args, send),
        ]
    )


async def main(url: str, work_dir: Path, run_id: UUID, kill_at: int, when: str) -> None:
    engine = create_engine(url)
    dialect: Any = engine.sync_engine.dialect
    commit = dialect.do_commit
    commits = 0

    def do_commit(connection: Any) -> None:
        nonlocal commits
        commits += 1
        if commits == kill_at and when == "before":
            os.kill(os.getpid(), signal.SIGKILL)
        commit(connection)
        if commits == kill_at:
            os.kill(os.getpid(), signal.SIGKILL)

    dialect.do_commit = do_commit
    loop = AgentLoop(ModelGateway(ScriptedProvider(work_dir)), ToolExecutor(tools(work_dir)))
    worker = asyncio.create_task(Worker(engine, loop).run())
    # Not through the engine: watching must not add commits.
    plain_url = url.replace("postgresql+psycopg://", "postgresql://")
    async with await psycopg.AsyncConnection.connect(plain_url, autocommit=True) as conn:
        while not worker.done():
            row = await (
                await conn.execute("SELECT status FROM runs WHERE id = %s", [run_id])
            ).fetchone()
            if row and row[0] not in ("queued", "running"):
                break
            await asyncio.sleep(0.01)
    if worker.done():
        await worker
    worker.cancel()
    await asyncio.gather(worker, return_exceptions=True)
    print(commits)


if __name__ == "__main__":
    url, work_dir, run_id, kill_at, when = sys.argv[1:]
    asyncio.run(main(url, Path(work_dir), UUID(run_id), int(kill_at), when))
