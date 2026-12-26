"""The steps of the E2 evaluation with invented users and no real model (T3.6)."""

from __future__ import annotations

import json
from collections.abc import AsyncGenerator, Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest

from eval import e2
from eval.common import read
from eval.report_e2 import recalled
from polaris.core.messages import SystemMessage
from polaris.model.embedding import EmbeddingGateway
from polaris.model.gateway import ModelGateway, RetryPolicy
from polaris.model.mock import EmitUsage, Fail, MockEmbedder, MockProvider, Text, Turn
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
    await e2.judge(users, given, models(judge).chat, out)
    assert [row["verdict"]["points"] for row in read(out)] == [[True]] * 3
    await e2.judge(users, given, models(MockProvider([])).chat, out)  # repeats nothing
    # One that it fails at twice is tried again the next time.
    out = tmp_path / "again.jsonl"
    failing = MockProvider([[Text("Fine.")], [Text("Fine.")]])
    await e2.judge(users, given[:1], models(failing).chat, out)
    await e2.judge(users, given[:1], models(MockProvider([[verdict]])).chat, out)
    assert [bool(row["verdict"]) for row in read(out)] == [False, True]
    assert "l2" not in str(judge.requests)
    assert "2026-12-21" not in str(judge.requests)
    # But what the user has said, or it would take what only a memory can know for invented.
    assert all("I use Go." in str(request) for request in judge.requests)


async def test_what_is_done_is_kept_when_the_quota_ends(
    new_database: Callable[..., str], tmp_path: Path
) -> None:
    out = tmp_path / "answers.jsonl"
    model = Model()
    model.fail_at = 2
    with pytest.raises(ModelProviderError):
        await e2.answer(new_database(), [ANN], NOW, models(model), out, 1)
    assert len(read(out)) == 2
