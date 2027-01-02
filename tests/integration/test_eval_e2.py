"""The steps of the E2 evaluation with invented users and no real model (T3.6)."""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncGenerator, Callable, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest

from eval import e2
from eval.common import read
from eval.report_e2 import recalled
from polaris.core.messages import SystemMessage, ToolMessage
from polaris.db import create_engine
from polaris.memory.facts import Facts
from polaris.model.embedding import EmbeddingGateway
from polaris.model.gateway import ModelGateway, RetryPolicy
from polaris.model.mock import (
    EmitUsage,
    Fail,
    MockEmbedder,
    MockProvider,
    Text,
    ToolCall,
    Turn,
)
from polaris.model.types import ModelErrorKind, ModelEvent, ModelProviderError, ModelRequest

pytestmark = pytest.mark.integration

NOW = datetime(2026, 12, 26, tzinfo=UTC)
ANN = e2.User.model_validate(
    {
        "id": "ann",
        "split": "test",
        "language": "en",
        "sessions": [
            {
                "days_ago": days,
                "messages": [
                    {"role": "user", "content": f"I use {name}."},
                    {"role": "assistant", "content": "All right."},
                ],
            }
            for days, name in ((30, "Java"), (5, "Go"))
        ],
        "questions": [
            {
                "id": "ann-q1",
                "type": "changed",
                "question": "- The user uses Go.",  # as the summary, or the mock vectors differ
                "sessions": [1],
                "key_points": ["Go"],
                "outdated": ["Java"],
            }
        ],
    }
)
BOB = ANN.model_copy(update={"id": "bob", "sessions": ANN.sessions[:1], "questions": ()})


class Model(MockProvider):
    """Remembers one fact from each session, and the later one replaces the earlier one."""

    def __init__(self) -> None:
        super().__init__([])
        self.fail_at = 0
        self.calls = 0

    async def stream(self, request: ModelRequest) -> AsyncGenerator[ModelEvent, None]:
        self.calls += 1
        self.requests.append(request)
        rules, asked = request.messages[0].content, request.messages[-1].content
        name = "Go" if "Go" in asked else "Java"
        turn: Turn
        if self.calls == self.fail_at:
            turn = [Fail(ModelErrorKind.FATAL)]
        elif "long-term memory" in rules:
            turn = [Text(f"- The user uses {name}."), EmitUsage(10, 2)]
        elif "Find what it says" in rules:
            fact = {"kind": "preference", "content": f"The user writes in {name}."}
            turn = [Text(json.dumps([fact]))]
        elif "Decide about each candidate" in rules:
            turn = [Text('[{"candidate": 1, "action": "update", "fact": 1}]')]
        else:
            turn = [Text(name)]
        async for event in MockProvider([turn]).stream(request):
            yield event


def models(provider: MockProvider) -> e2.Models:
    chat = ModelGateway(provider, RetryPolicy(max_attempts=1))
    return e2.Models(chat, EmbeddingGateway(MockEmbedder()))


async def test_from_the_sessions_to_the_judgements(
    new_database: Callable[..., str], tmp_path: Path
) -> None:
    database, users = new_database(), [ANN, BOB]
    broken = Model()
    broken.fail_at = 4
    with pytest.raises(RuntimeError, match="1 episodes not learned from"):
        await e2.build(database, users, NOW, models(broken), tmp_path)
    assert not (tmp_path / "memories.jsonl").exists()

    # Goes on from there: one episode to learn from, then the second session of Ann.
    model = Model()
    await e2.build(database, users, NOW, models(model), tmp_path)
    assert model.calls == 4
    memories = read(tmp_path / "memories.jsonl")
    assert [(m["user"], m["type"], m["sessions"], m.get("state")) for m in memories] == [
        ("ann", "episode", [0], None),
        ("ann", "episode", [1], None),
        ("ann", "fact", [0], "superseded"),
        ("ann", "fact", [1], "current"),
        ("bob", "episode", [0], None),
        ("bob", "fact", [0], "current"),
    ]
    assert len(read(tmp_path / "build.jsonl")) == 7  # those with an answer

    out, model = tmp_path / "answers.jsonl", Model()
    await e2.answer(database, users, NOW, models(model), out, 1)
    await e2.answer(database, users, NOW, models(model), out, 1)  # repeats nothing
    answers: dict[str, dict[str, Any]] = {row["mode"]: row for row in read(out)}
    assert len(read(out)) == len(answers) == 3
    assert answers["none"]["recalled"] == []
    assert {memory["type"] for memory in answers["l2"]["recalled"]} == {"episode"}
    known = answers["l2_l3"]["recalled"]
    assert {"type": "fact", "sessions": [1], "content": "The user writes in Go."} in known
    assert "Java" not in str([memory for memory in known if memory["type"] == "fact"])
    assert recalled(answers["l2_l3"], [1])
    assert not recalled(answers["none"], [1])
    for request in model.requests:
        assert isinstance(request.messages[0], SystemMessage)
        assert request.temperature == 0
    shown = [r.messages[-1].content for r in model.requests if "[preference, " in str(r.messages)]
    assert len(shown) == 1
    assert "[preference, 2026-12-21] The user writes in Go." in shown[0]  # not today

    # The judge is asked again if it writes something else, and learns nothing about the group.
    out = tmp_path / "judgements.jsonl"
    verdict = Text('{"points": [true], "outdated": [false], "invented": false}')
    judge = MockProvider([[Text("Fine.")], *[[verdict]] * 3, [Text("Fine.")]])
    given = read(tmp_path / "answers.jsonl")
    await e2.judge(users, NOW, given, models(judge).chat, out)
    assert [row["verdict"]["points"] for row in read(out)] == [[True]] * 3
    await e2.judge(users, NOW, given, models(MockProvider([])).chat, out)  # repeats nothing
    # One that it fails at twice is tried again the next time.
    out = tmp_path / "again.jsonl"
    failing = MockProvider([[Text("Fine.")], [Text("Fine.")]])
    await e2.judge(users, NOW, given[:1], models(failing).chat, out)
    await e2.judge(users, NOW, given[:1], models(MockProvider([[verdict]])).chat, out)
    assert [bool(row["verdict"]) for row in read(out)] == [False, True]
    assert "l2" not in str(judge.requests)
    assert "[preference, " not in str(judge.requests)
    # But what the user has said and when, or it would take what only a memory can know for
    # invented. That is the same for every group.
    for request in judge.requests[:4]:
        asked = str(request.messages[-1].content)
        assert "[2026-12-21]\nuser: " in asked
        assert asked.index("[2026-12-21]") < asked.index("I use Go.") < asked.index("Today:")
        assert f"Today:\n{NOW.date()}" in asked


class Curious(Model):
    """Looks into the memory if it can, and answers what it has found there."""

    async def stream(self, request: ModelRequest) -> AsyncGenerator[ModelEvent, None]:
        last = request.messages[-1]
        if not request.tools:
            async for event in super().stream(request):
                yield event
            return
        self.requests.append(request)
        turn: Turn = [Text("Go" if "writes in Go" in last.content else "?"), EmitUsage(10, 2)]
        if not isinstance(last, ToolMessage):
            turn = [ToolCall("search_memory", {"query": "user writes Go"}), EmitUsage(10, 2)]
        async for event in MockProvider([turn]).stream(request):
            yield event


async def test_looking_into_the_memory(new_database: Callable[..., str], tmp_path: Path) -> None:
    database, out = new_database(), tmp_path / "answers.jsonl"
    await e2.build(database, [ANN, BOB], NOW, models(Model()), tmp_path)
    model = Curious()
    await e2.answer(database, [ANN], NOW, models(model), out, 1, e2.LOOKUP)
    rows = {row["mode"]: row for row in read(out)}
    assert set(rows) == {*e2.LOOKUP}
    assert "tools" not in rows["l2_l3"]
    for mode in ("l2_l3_tools", "tools"):
        assert (rows[mode]["answer"], rows[mode]["finish"]) == ("Go", "stop")
        assert (rows[mode]["tools"], rows[mode]["steps"]) == (["search_memory"], 2)
        assert (rows[mode]["input_tokens"], rows[mode]["output_tokens"]) == (20, 4)
        assert recalled(rows[mode], [1])
    # The last group is told nothing but how much there is.
    assert all(memory["looked_up"] for memory in rows["tools"]["recalled"])
    asked = [str(r.messages) for r in model.requests if not isinstance(r.messages[-1], ToolMessage)]
    [only] = [text for text in asked if "How much more" in text and "writes in" not in text]
    assert "preferences: 1, notes of conversations: 2" in only

    # A model that is not there says nothing about the group.
    class Gone(Model):
        async def stream(self, request: ModelRequest) -> AsyncGenerator[ModelEvent, None]:
            async for event in MockProvider([[Fail(ModelErrorKind.FATAL)]]).stream(request):
                yield event

    again = tmp_path / "again.jsonl"
    with pytest.raises(ModelProviderError):
        await e2.answer(database, [ANN], NOW, models(Gone()), again, 1, [e2.Mode.TOOLS])
    assert read(again) == []


async def test_only_what_was_shown_counts_as_found(
    new_database: Callable[..., str], tmp_path: Path
) -> None:
    """The first version is from session 0, but the text ends before it."""
    database, out = new_database(), tmp_path / "answers.jsonl"
    await e2.build(database, [ANN], NOW, models(Model()), tmp_path)
    engine = create_engine(database)
    facts = Facts(engine)
    [fact] = await facts.list_current(user_id="ann", limit=5)
    said: dict[str, Any] = {"user_id": "ann", "kind": fact.kind, "tainted": False}
    for n in range(4):
        fact = (await facts.supersede(fact.id, f"{n}" + "x" * 990, **said)).fact or fact
    others = [(await facts.add(f"likes {n}", **said)).fact for n in range(4)]
    await engine.dispose()
    ids = [str(known.id) for known in (fact, *others) if known]
    wanted = [ids, ids[:1]]

    class Reader(Model):
        async def stream(self, request: ModelRequest) -> AsyncGenerator[ModelEvent, None]:
            turn: Turn = [ToolCall("read_memory", {"ids": list(wanted[0])})]
            if isinstance(request.messages[-1], ToolMessage):
                turn = [Text("Go")]
            async for event in MockProvider([turn]).stream(request):
                yield event

    await e2.answer(database, [ANN], NOW, models(Reader()), out, 1, [e2.Mode.TOOLS])
    [row] = read(out)
    assert row["tools"] == ["read_memory"]
    assert len(row["recalled"]) == 4 + 4
    assert not recalled(row, [0])
    # Alone the fact has room for all of its history.
    wanted.pop(0)
    out = tmp_path / "alone.jsonl"
    await e2.answer(database, [ANN], NOW, models(Reader()), out, 1, [e2.Mode.TOOLS])
    [row] = read(out)
    assert len(row["recalled"]) == 6
    assert recalled(row, [0])


async def test_a_slow_question_does_not_hold_up_the_others() -> None:
    release, calls = asyncio.Event(), []

    class Slow(MockEmbedder):
        async def embed(self, texts: Sequence[str]) -> Any:
            calls.append(texts[0])
            if "slow" in texts[0]:
                await release.wait()
            if "broken" in texts[0] and len(calls) == 2:
                raise ModelProviderError(ModelErrorKind.REJECTED, "")
            return await super().embed(texts)

    vectors = e2._Vectors(EmbeddingGateway(Slow()))
    known = await vectors.embed_query("known")
    with pytest.raises(ModelProviderError):
        await vectors.embed_query("broken")
    slow = [asyncio.create_task(vectors.embed_query("slow")) for _ in range(3)]
    await asyncio.sleep(0)
    async with asyncio.timeout(1):
        assert await vectors.embed_query("known") == known
        assert await vectors.embed_query("new")
        assert await vectors.embed_query("broken")  # another chance
    # One that gives up does not take it from the others.
    slow[0].cancel()
    with pytest.raises(asyncio.CancelledError):
        await slow[0]
    release.set()
    assert await slow[1] == await slow[2] == await vectors.embed_query("slow")
    assert [sum(name in text for text in calls) for name in ("known", "slow", "broken")] == [
        1,
        1,
        2,
    ]


async def test_what_is_done_is_kept_when_the_quota_ends(
    new_database: Callable[..., str], tmp_path: Path
) -> None:
    out = tmp_path / "answers.jsonl"
    model = Model()
    model.fail_at = 2
    with pytest.raises(ModelProviderError):
        await e2.answer(new_database(), [ANN], NOW, models(model), out, 1)
    assert len(read(out)) == 2
