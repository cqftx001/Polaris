"""Exercise the compiled graph, including partial evidence, without a model or database."""

from __future__ import annotations

import asyncio
import json
from typing import Any, cast
from uuid import UUID, uuid4

import pytest
from sqlalchemy.ext.asyncio import AsyncEngine

from polaris.core.budget import Budget, BudgetUsage
from polaris.core.events import RunStatus
from polaris.core.journal import StaleWorker
from polaris.core.scheduler import Claim, PoolOptions, Scheduler
from polaris.rag.citations import Citations, Passage
from polaris.rag.refine import Refinements, local_rank, ranked_results, rewrite
from polaris.rag.retrieve import Hit
from polaris.workflow.graph import config_for
from polaris.workflow.research import (
    RESEARCHER,
    SUPERVISOR,
    WRITER,
    Research,
    ResearchWorkflow,
    Topic,
    _allocate,
    route_question,
)
from polaris.workflow.runs import RunResult, Runs, Subtask


@pytest.mark.parametrize(
    ("query", "route"),
    [
        ("Redis 是什么", "chat"),
        ("按我的笔记解释 Redis", "single"),
        ("对比两份笔记的结论", "adaptive"),
        ("compare the papers", "adaptive"),
        ("what is on this slide?", "single"),
    ],
)
def test_routes(query: str, route: str) -> None:
    assert route_question(query) == route


def test_rewrite_and_ranking() -> None:
    assert rewrite("请帮我查一下它的超时机制", "Redis 锁") == "Redis 锁 它的超时机制"
    assert rewrite("C++17 和 C++20", "unrelated") == "C++17 和 C++20"
    hits = [
        Hit(1, uuid4(), "a", (), None, "database", 0.032, 1, 10),
        Hit(2, uuid4(), "b", ("redis",), None, "redis lock", 0.016, None, 1),
    ]
    assert local_rank(hits, ["redis", "lock"])[0].chunk_id == 2
    result = [{"index": 1, "relevance_score": 0.9}, {"index": 0, "relevance_score": 0.2}]
    assert ranked_results(hits, {"results": result})[0].chunk_id == 2
    for invalid in [result[:1], result * 2, [{"index": 0, "relevance_score": float("nan")}]]:
        with pytest.raises(ValueError):
            ranked_results(hits, {"results": invalid})


def test_bad_options(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("POLARIS_RAG", "rewrite,typo")
    with pytest.raises(ValueError):
        Refinements.configured()
    with pytest.raises(ValueError):
        PoolOptions(lease_s=0)


def test_token_weights() -> None:
    topics = [Topic(item=x, root=x, ask=x, title=x, checks=list(x)) for x in ["a", "bcd"]]
    a, b = _allocate(topics, Budget(max_total_tokens=20000))
    assert 4000 <= a.max_total_tokens < b.max_total_tokens
    assert a.max_total_tokens + b.max_total_tokens <= 40000


QUOTE = "A short list uses a compact representation."
SECOND = "The switch happens above a configured limit."


class Script:
    def __init__(self, recover: bool):
        self.recover = recover
        self.requests: list[tuple[str, str]] = []

    async def run(
        self, task: Subtask, messages: list[Any], *, profile: str, budget: Budget
    ) -> RunResult:
        self.requests.append((profile, messages[0].content))
        if profile == SUPERVISOR:
            plan = {"title": "zset", "ask": "describe zset", "checks": ["encoding", "switch limit"]}
            answer = json.dumps({"topics": [plan, plan]})
        elif profile == RESEARCHER:
            retry = task.item.startswith("2-")
            first = {"point": 1, "chunk": 1, "quote": QUOTE, "claim": "compact"}
            second = {
                "point": 1 if retry else 2,
                "chunk": 2,
                "quote": SECOND if retry and self.recover else "invented supporting quotation",
                "claim": "limit",
            }
            answer = json.dumps({"findings": [second] if retry else [first, first, second]})
        else:
            assert profile == WRITER
            answer = "compact [c1] and limit [c2]" if self.recover else "compact [c1]"
        return RunResult(
            task.run_id(),
            RunStatus.SUCCEEDED,
            None,
            answer,
            profile == RESEARCHER,
            {str(task.run_id()): BudgetUsage(steps=1)},
        )

    async def has_searched(self, run_id: UUID) -> bool:
        return True

    async def of_run(self, run_id: UUID, ids: set[int]) -> dict[int, Passage]:
        return {i: Passage(uuid4(), "doc", (), None, QUOTE if i == 1 else SECOND) for i in ids}


@pytest.mark.parametrize(
    "mode,recover", [("adaptive", True), ("adaptive", False), ("single", True)]
)
async def test_full_graph(mode: str, recover: bool) -> None:
    script = Script(recover)
    graph = Research(cast(Runs, script), cast(Citations, script)).graph().compile()
    state = await graph.ainvoke(
        Research.begin("zset", user_id="alice", mode=mode), config_for("abc")
    )
    view = ResearchWorkflow().view(state)
    assert view["runs"] == len(script.requests)
    assert view["mode"] == mode
    assert state["tainted"]
    assert "invented" not in state["report"]
    assert "[c1]" in state["report"]
    if mode == "single":
        assert [p for p, _ in script.requests] == [RESEARCHER]
        return
    assert [p for p, _ in script.requests] == [SUPERVISOR, RESEARCHER, RESEARCHER, WRITER]
    retry = script.requests[2][1]
    assert "switch limit" in retry and "encoding" not in retry
    assert script.requests[3][1].count(QUOTE) == 1
    assert len(state["used"]) == 4
    assert state["status"] == ("COMPLETED" if recover else "COMPLETED_WITH_GAPS")
    assert ("[c2]" in state["report"]) == recover
    if not recover:
        assert "switch limit" in state["missing"][0]


async def test_lease_loss_cancels_work(monkeypatch: pytest.MonkeyPatch) -> None:
    scheduler = Scheduler(cast(AsyncEngine, None), PoolOptions())
    ended = asyncio.Event()

    async def interrupted(claim: Claim) -> bool:
        raise StaleWorker("expired")

    async def work() -> None:
        try:
            await asyncio.Event().wait()
        finally:
            ended.set()

    monkeypatch.setattr(scheduler, "renew", interrupted)
    with pytest.raises(StaleWorker):
        async with asyncio.timeout(3):
            await scheduler.execute(Claim(uuid4(), 1, 0), asyncio.Event(), work)
    assert ended.is_set()
