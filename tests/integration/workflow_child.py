"""What the tests of the workflows work with, and a process that kills itself in one.

The process does everything: it starts the workflow if there is none, answers its questions like
a user, and works on its runs. With ``kill_at`` = a number it dies before or after that write: a
commit of Polaris or a checkpoint of LangGraph. With "record" it dies in the tool, after its
effect, and with "model:2" when the model has given some of its second answer. With "alone:2" it
dies when the results of a step are stored, but not the second checkpoint, which comes at the same
time. With "branch" (research) the result of one of two topics is stored and the other one is not.
"""

from __future__ import annotations

import asyncio
import json
import os
import re
import signal
import traceback
from collections.abc import AsyncGenerator, Awaitable, Callable
from pathlib import Path
from typing import Any, ClassVar, LiteralString
from uuid import UUID

import psycopg
from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
from pydantic import JsonValue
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
    ToolCallComplete,
    Usage,
)
from polaris.rag.terms import terms, tsvector
from polaris.tools.executor import ToolExecutor
from polaris.tools.registry import (
    SEARCH_TOOL,
    SideEffect,
    Tool,
    ToolArgs,
    ToolContext,
    ToolRegistry,
)
from tests.integration.api_server import ALICE, ScriptedProvider

DOCUMENT = UUID(int=42)
KEY = "only once"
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


class Scholar(ScriptedProvider):
    """For the research: two topics, and nothing about the second one until it is looked for with
    other words. Which passages there are, it reads from what the search has found."""

    QUOTES: ClassVar = {
        "Lock": "A lock keeps others out.",
        "Old version": "Readers see an old version.",
    }

    def __init__(self, again: str = "Old version") -> None:
        super().__init__()
        self.first: list[tuple[str, int | None]] = [("Lock", None), ("Snapshot", None)]
        self.again = again  # what it looks for in the second round
        self.gate: asyncio.Event | None = None
        self.gone = False

    async def stream(self, request: ModelRequest) -> AsyncGenerator[ModelEvent, None]:
        self.requests.append(request)
        if self.gate:
            await self.gate.wait()
        if self.gone:
            raise broken()
        rules, *_, last = request.messages
        asked = next(m.content for m in request.messages if m.role == "user")
        yield Usage(100, 10)
        if rules.content.startswith("You plan"):
            found = self.first
            if "The gaps:" in asked:
                found = [(self.again, 1)]
            topics = [{"title": title, "ask": title, "gap": gap} for title, gap in found]
            yield TextDelta(json.dumps({"topics": topics}))
        elif rules.content.startswith("You write"):
            chunks = dict.fromkeys(re.findall(r'"chunk": (\d+)', asked))
            yield TextDelta("It is so " + " ".join(f"[c{chunk}]" for chunk in chunks))
        elif last.role != "tool":
            yield ToolCallComplete("c", SEARCH_TOOL, {"query": asked.split("\n")[0]})
            yield Finish("tool_calls")
            return
        else:
            quote = self.QUOTES.get(asked.split("\n")[0], "nothing")
            passages = re.findall(r'chunk="(\d+)"[^>]*>(.*?)</untrusted', last.content, re.DOTALL)
            findings = [
                {"claim": "So it is.", "chunk": int(chunk), "quote": quote}
                for chunk, text in passages
                if quote in text
            ]
            yield TextDelta(json.dumps({"findings": findings}))
        yield Finish("stop")


class Watched:
    """Notes each request, and may die in the middle of one."""

    def __init__(self, provider: ScriptedProvider, folder: Path, kill_at: str, url: str):
        self._url = url
        self._provider = provider
        self._folder = folder
        self._kill_at = kill_at
        self._number = 0
        self.name, self.model = "mock", "mock"

    async def stream(self, request: ModelRequest) -> AsyncGenerator[ModelEvent, None]:
        self._number += 1
        dies = self._kill_at == f"model:{self._number}"
        with (self._folder / "requests").open("a") as file:
            file.write("x")
        if self._kill_at == "branch" and request.messages[-1].role == "tool":
            asked = next(m.content for m in request.messages if m.role == "user")
            if asked.startswith("Snapshot"):
                async with asyncio.timeout(10):
                    while not await stored_results(self._url, "channel = 'looked'"):
                        await asyncio.sleep(0.02)
                die()
        async for event in self._provider.stream(request):
            yield event
            if dies and not isinstance(event, Usage):
                die()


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
                    "tsv": tsvector(terms(text)),
                    "embedding": [1.0] + [0.0] * (EMBEDDING_DIMENSIONS - 1),
                }
                for n, (heading, text) in enumerate(passages)
            ],
        )
    return str(document_id)


async def stored_results(url: str, where: LiteralString, *values: Any) -> int:
    async with await psycopg.AsyncConnection.connect(url.replace("+psycopg", "")) as conn:
        query: LiteralString = f"SELECT count(*) FROM checkpoint_writes WHERE {where}"
        row = await (await conn.execute(query, values)).fetchone()
    assert row
    return int(row[0])


def die() -> None:
    os.kill(os.getpid(), signal.SIGKILL)


async def main(url: str, folder: Path, name: str, kill_at: str, when: str) -> int:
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
    put, saves = saver.aput, 0

    async def aput(*args: Any, **kwargs: Any) -> Any:
        nonlocal saves
        saves += 1
        if kill_at == f"alone:{saves}":
            before_it = args[1]["configurable"].get("checkpoint_id")
            for _ in range(50 if before_it else 0):  # a few have no results
                if await stored_results(url, "checkpoint_id = %s", before_it):
                    await asyncio.sleep(0.1)  # for those of the other branches
                    (folder / "results").touch()
                    break
                await asyncio.sleep(0.02)
            die()
        return await put(*args, **kwargs)

    saver.aput = aput
    for write in ("aput", "aput_writes", "adelete_thread"):
        setattr(saver, write, counted(getattr(saver, write)))

    study = Study(folder, die if kill_at == "record" else lambda: None)
    provider = Teacher() if name == "lecture" else Scholar()
    service = Service(
        engine,
        AgentLoop(
            ModelGateway(Watched(provider, folder, kill_at, url), RetryPolicy(base_delay_s=0)),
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
    given: dict[str, JsonValue] = (
        {"document_id": str(DOCUMENT)} if name == "lecture" else {"question": "Why locks?"}
    )
    if when == "go on":
        [begun] = await service.workflows.list_recent(user_id=ALICE, limit=2)
        workflow_id = begun.id
        async with asyncio.timeout(10):  # by itself, before anybody answers
            while not begun.status.ended and workflow_id not in service.workflows._drivers:
                await asyncio.sleep(0.01)
    else:
        workflow_id = await service.workflows.start(name, given, user_id=ALICE, key=KEY)
    async for change in service.workflows.watch(workflow_id, user_id=ALICE, poll_s=1):
        if change:
            for question in change[0].questions:
                about = str(question["about"])
                await service.workflows.answer(workflow_id, about, answers[about], user_id=ALICE)
    await asyncio.gather(*service.workflows._drivers.values())  # it still cleans up
    await service.stop()
    await engine.dispose()
    (folder / "saves").write_text(str(saves))
    return writes


def start(url: str, folder: Path, name: str, kill_at: str, when: str) -> None:
    try:
        writes = asyncio.run(asyncio.wait_for(main(url, folder, name, kill_at, when), 40))
        (folder / "writes").write_text(str(writes))
    except BaseException:
        (folder / "error").write_text(traceback.format_exc())
        raise
