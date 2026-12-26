"""What the tests of the lecture workflow work with, and a process that kills itself in it.

The process does everything: it starts the workflow, answers its questions like a user, and
works on its runs. With ``kill_at`` = a number it dies before or after that write: a commit of
Polaris or a checkpoint of LangGraph. With "record" it dies in the tool, after its effect.
"""

from __future__ import annotations

import asyncio
import json
import os
import signal
import traceback
from collections.abc import AsyncGenerator, Awaitable, Callable
from pathlib import Path
from typing import Any
from uuid import UUID

from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
from sqlalchemy import insert
from sqlalchemy.ext.asyncio import AsyncEngine

from packs.study.lecture import RECORD_TOOL, Lecture
from polaris.api.service import Service
from polaris.core.loop import AgentLoop
from polaris.db import EMBEDDING_DIMENSIONS, chunks, create_engine, documents
from polaris.model.gateway import ModelGateway, RetryPolicy
from polaris.model.types import (
    Finish,
    ModelErrorKind,
    ModelEvent,
    ModelProviderError,
    ModelRequest,
    TextDelta,
    Usage,
)
from polaris.tools.executor import ToolExecutor
from polaris.tools.registry import SideEffect, Tool, ToolArgs, ToolContext, ToolRegistry
from tests.integration.api_server import ALICE, ScriptedProvider

DOCUMENT = UUID(int=42)
KEY = "one lecture"
TEXT_EXERCISE = {"kind": "text", "question": "Why?", "points": ["one", "two"]}
STEPS = {
    "Divide this lecture": "plan",
    "Explain this topic": "explain",
    "Write one exercise": "quiz",
    "A learner has answered": "grade",
    "A learner has not solved": "review",
}


class Teacher(ScriptedProvider):
    """Answers by what the prompt asks for. An answer of the learner with "right" is right, one
    with "half" makes the first of the two points."""

    def __init__(self, *titles: str) -> None:
        super().__init__()
        self.titles = list(titles) or ["Locks"]
        self.exercises: dict[str, list[Any]] = {}  # by topic, one after the other
        self.answers: dict[str, list[Any]] = {}  # by step, before the usual ones
        self.asked: list[tuple[str, str]] = []  # step and prompt
        self.gate: asyncio.Event | None = None

    def steps(self, step: str) -> list[str]:
        return [prompt for name, prompt in self.asked if name == step]

    async def stream(self, request: ModelRequest) -> AsyncGenerator[ModelEvent, None]:
        self.requests.append(request)
        prompt = next(m.content for m in reversed(request.messages) if m.role == "user")
        step = next(name for begin, name in STEPS.items() if prompt.startswith(begin))
        self.asked.append((step, prompt))
        if self.gate:
            await self.gate.wait()
        answer = self._answer(step, prompt)
        if isinstance(answer, Exception):
            raise answer
        yield Usage(100, 10)
        yield TextDelta(answer if isinstance(answer, str) else json.dumps(answer))
        yield Finish("stop")

    def _answer(self, step: str, prompt: str) -> Any:
        if waiting := self.answers.get(step):
            return waiting.pop(0)
        block = prompt.partition('source="topic">')[2]
        topic = block.partition("</untrusted")[0].strip()
        if step == "plan":
            titles = self.titles
            if "wants this to be different" in prompt:
                titles = [f"{title} again" for title in titles]
            return {
                "topics": [
                    {"title": title, "goal": f"know {title}", "passages": [n % 2]}
                    for n, title in enumerate(titles)
                ]
            }
        if step == "quiz":
            waiting = self.exercises.get(topic)
            return waiting.pop(0) if waiting else TEXT_EXERCISE
        if step == "grade":
            answer = prompt.rpartition('source="answer"')[2]
            return {
                "met": ["right" in answer or "half" in answer, "right" in answer],
                "feedback": "I see.",
            }
        return f"{step} {topic}"


def broken() -> ModelProviderError:
    return ModelProviderError(ModelErrorKind.FATAL, "secret text of the provider")


class RecordArgs(ToolArgs):
    event_id: str
    knowledge_id: str
    title: str
    source_ref: str
    score: float


class Study:
    """In place of the study server. It counts an event once, and keeps it over a restart."""

    def __init__(self, folder: Path, after: Callable[[], None] = lambda: None):
        self._folder = folder
        self._after = after
        self.failures: list[tuple[bool, Exception]] = []  # after the effect?, what is raised

    def tool(self) -> Tool[Any]:
        return Tool(
            RECORD_TOOL,
            "Record a score.",
            RecordArgs,
            self._record,
            side_effect=SideEffect.LOCAL,
            data_egress=False,
            untrusted_output=False,
            retry_safe=True,
        )

    async def _record(self, args: RecordArgs, ctx: ToolContext) -> str:
        with (self._folder / "calls").open("a") as file:
            file.write(json.dumps([args.event_id, ctx.user_id]) + "\n")
        late, failure = self.failures.pop(0) if self.failures else (True, None)
        if failure and not late:
            raise failure
        event = self._folder / f"event_{args.event_id}"
        if event.exists():
            if json.loads(event.read_text()) != args.model_dump():
                raise AssertionError("the same event with something else")
        else:
            event.write_text(args.model_dump_json())
        self._after()
        if failure:
            raise failure
        return "recorded"

    @property
    def calls(self) -> list[Any]:
        path = self._folder / "calls"
        return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []

    @property
    def events(self) -> dict[str, float]:
        """The scores by title. An event that counted twice would be there twice."""
        found = [json.loads(p.read_text()) for p in sorted(self._folder.glob("event_*"))]
        assert len({event["title"] for event in found}) == len(found)
        return {event["title"]: event["score"] for event in found}


async def add_document(engine: AsyncEngine, *, user_id: str = ALICE, status: str = "ready") -> str:
    passages = [("Locks", "A lock keeps others out."), ("Versions", "Readers see an old version.")]
    document_id = DOCUMENT if user_id == ALICE else UUID(int=43)
    async with engine.begin() as conn:
        await conn.execute(
            insert(documents).values(
                id=document_id,
                user_id=user_id,
                title="Databases.md",
                format="markdown",
                sha256=str(document_id),
                size_bytes=1,
                status=status,
            )
        )
        await conn.execute(
            insert(chunks),
            [
                {
                    "document_id": document_id,
                    "user_id": user_id,
                    "ord": n,
                    "text": text,
                    "headings": [heading],
                    "tokens": 5,
                    "tsv": "",
                    "embedding": [1.0] + [0.0] * (EMBEDDING_DIMENSIONS - 1),
                }
                for n, (heading, text) in enumerate(passages)
            ],
        )
    return str(document_id)


def die() -> None:
    os.kill(os.getpid(), signal.SIGKILL)


async def main(url: str, folder: Path, kill_at: str, when: str) -> int:
    engine = create_engine(url)
    writes = 0

    def before() -> int:
        nonlocal writes
        writes += 1
        if str(writes) == kill_at and when == "before":
            die()
        return writes

    def after(number: int) -> None:
        if str(number) == kill_at:
            die()

    dialect: Any = engine.sync_engine.dialect
    commit = dialect.do_commit

    def do_commit(connection: Any) -> None:
        number = before()
        commit(connection)
        after(number)

    dialect.do_commit = do_commit

    def counted(write: Callable[..., Awaitable[Any]]) -> Any:
        async def wrapped(*args: Any, **kwargs: Any) -> Any:
            number = before()
            result = await write(*args, **kwargs)
            after(number)
            return result

        return wrapped

    saver: Any = AsyncPostgresSaver
    for name in ("aput", "aput_writes", "adelete_thread"):
        setattr(saver, name, counted(getattr(saver, name)))

    study = Study(folder, die if kill_at == "record" else lambda: None)
    teacher = Teacher()
    service = Service(
        engine,
        AgentLoop(
            ModelGateway(teacher, RetryPolicy(base_delay_s=0)),
            ToolExecutor(ToolRegistry([study.tool()])),
        ),
        workflows=[Lecture()],
    )
    service.worker._takeover_delay_s = 0  # the test starts one process after the other
    await service.start()
    answers: dict[str, Any] = {
        "path:1": {"action": "accept"},
        "exercise:0:1": "wrong",
        "exercise:0:2": "half",
    }
    workflow_id = await service.workflows.start(
        "lecture", {"document_id": str(DOCUMENT)}, user_id=ALICE, key=KEY
    )
    async for change in service.workflows.watch(workflow_id, user_id=ALICE, poll_s=1):
        if change:
            for question in change[0].questions:
                about = str(question["about"])
                await service.workflows.answer(workflow_id, about, answers[about], user_id=ALICE)
    await asyncio.gather(*service.workflows._drivers.values())  # it still cleans up
    await service.stop()
    await engine.dispose()
    return writes


def start(url: str, folder: Path, kill_at: str, when: str) -> None:
    try:
        writes = asyncio.run(asyncio.wait_for(main(url, folder, kill_at, when), 40))
        (folder / "writes").write_text(str(writes))
    except BaseException:
        (folder / "error").write_text(traceback.format_exc())
        raise
