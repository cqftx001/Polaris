"""The steps of the E3 evaluation with scripted models (T4.5)."""

from __future__ import annotations

import asyncio
import json
import re
from collections.abc import AsyncGenerator, Callable
from pathlib import Path
from typing import Any

import pytest

from eval import common, e3
from eval.common import add_files, append, read, sha256
from eval.e3_groups import BUDGETS, Group, Groups, body_of
from eval.outside import Interrupted
from polaris.context.compaction import ContextLimits
from polaris.db import create_engine
from polaris.model.embedding import EmbeddingGateway
from polaris.model.gateway import ModelGateway, RetryPolicy
from polaris.model.mock import MockEmbedder, MockProvider, Text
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
from polaris.tools.executor import ToolUnavailable
from polaris.tools.registry import SEARCH_TOOL
from polaris.tools.sandbox import Sandbox, SandboxResult
from polaris.workflow.research import BUDGET
from tests.integration.workflow_child import Scholar, Teacher

pytestmark = pytest.mark.integration

NOTE = """\
# Databases

## 1. Locks

A lock keeps others out.

## 2. Versions

Readers see an old version.

## 3. Logs

A log comes first.
"""
NOTES = {"notes/db.md": NOTE}
RESEARCH = e3.Research.model_validate(
    {
        "id": "r1",
        "split": "test",
        "task": "research",
        "question": "Why locks?",
        "points": [
            {"point": "Others stay out", "source": "notes/db.md", "evidence": "keeps others out"},
            {"point": "Who invented them", "source": None, "evidence": None},
        ],
    }
)
LESSON = e3.Lesson.model_validate(
    {
        "id": "l1",
        "split": "test",
        "task": "lecture",
        "source": "notes/db.md",
        "sections": [1, 2],
        "wish": "short, please",
        "topics": [
            {"topic": "Locks", "evidence": "A lock keeps others out."},
            {"topic": "Versions", "evidence": "Readers see an old version."},
        ],
    }
)
CODE = {
    "kind": "code",
    "question": "Write double(n).",
    "starter": "def double(n):",
    "solution": "def double(n):\n    return 2 * n",
    "tests": ["assert double(1) == 2", "assert double(2) == 4"],
}
WRONG = {**CODE, "solution": "def double(n):\n    return n"}


def lesson_of(*exercises: Any) -> str:
    topics = [
        {"title": f"T{n}", "goal": "know", "explanation": "so", "exercise": exercise}
        for n, exercise in enumerate(exercises)
    ]
    return "Here it is:\n```json\n" + json.dumps({"topics": topics}) + "\n```"


class Model:
    """All four ways of working, by the rules that a request begins with."""

    name, model = "mock", "mock"

    def __init__(self) -> None:
        self.scholar, self.teacher = Scholar(), Teacher("Locks", "Versions")
        self.lesson = lesson_of(CODE, WRONG, {"kind": "text", "question": "Why?"}, None)
        self.fail_at = 0
        self.kind = ModelErrorKind.FATAL
        self.requests: list[ModelRequest] = []

    async def stream(self, request: ModelRequest) -> AsyncGenerator[ModelEvent, None]:
        self.requests.append(request)
        if len(self.requests) == self.fail_at:
            raise ModelProviderError(self.kind, "no quota")
        rules = request.messages[0].content
        if rules.startswith("You answer a question"):
            yield Usage(50, 5)
            if request.messages[-1].role == "tool":
                found = re.search(r'chunk="(\d+)"', request.messages[-1].content)
                assert found
                yield TextDelta(f"Others stay out [c{found[1]}]. So it is. [c999] No mark here.")
                yield Finish("stop")
            else:
                yield ToolCallComplete("c", SEARCH_TOOL, {"query": "Lock"})
                yield Finish("tool_calls")
            return
        if rules.startswith("You teach"):
            yield Usage(70, 7)
            yield TextDelta(self.lesson)
            yield Finish("stop")
            return
        source = self.teacher if rules.startswith("You are one step") else self.scholar
        async for event in source.stream(request):
            yield event


class Stage:
    def __init__(self, url: str, folder: Path):
        self.retry = RetryPolicy(base_delay_s=0.01)
        self.url, self.folder = url, folder
        self.model = Model()
        self.embeddings = EmbeddingGateway(MockEmbedder())
        self.sandbox = Sandbox()

    async def index(self) -> None:
        await add_files(self.url, e3.files_of([RESEARCH, LESSON], NOTES), self.embeddings)

    async def answer(self, *rows: e3.Row, repeats: int = 1) -> dict[tuple[str, str], Any]:
        chat = ModelGateway(self.model, self.retry)
        await e3.answer(
            self.url, rows, NOTES, chat, self.embeddings, self.sandbox, self.folder, repeats
        )
        return {(row["id"], row["group"]): row for row in self.answers}

    @property
    def answers(self) -> list[dict[str, Any]]:
        return read(self.folder / "answers.jsonl")

    async def sql(self, query: Any) -> Any:
        engine = create_engine(self.url)
        async with engine.begin() as conn:
            found = await conn.exec_driver_sql(query)
            rows = found.all() if found.returns_rows else []
        await engine.dispose()
        return rows


@pytest.fixture
async def stage(new_database: Callable[..., str], tmp_path: Path) -> Stage:
    found = Stage(new_database(), tmp_path)
    await found.index()
    return found


async def test_from_the_tasks_to_the_report(
    stage: Stage, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    stage.model.teacher.exercises = {"Locks": [CODE]}
    found = await stage.answer(RESEARCH, LESSON)
    asked = len(stage.model.requests)
    await stage.answer(RESEARCH, LESSON)  # repeats nothing
    assert len(stage.model.requests) == asked and len(found) == len(stage.answers) == 4
    assert {request.temperature for request in stage.model.requests} == {0}

    single, workflow = found["r1", "single"], found["r1", "workflow"]
    assert (single["outcome"], single["calls"], single["tool_calls"]) == ("completed", 2, 1)
    assert (single["input_tokens"], single["output_tokens"]) == (100, 10)
    assert [c["real"] for c in single["citations"]] == [True, False]
    assert "keeps others out" in single["citations"][0]["text"]
    assert workflow["outcome"] == "completed" and workflow["calls"] > 5
    assert workflow["citations"] and all(c["real"] for c in workflow["citations"])
    assert [one["real"] for one in single["sample"]] == [True, False]
    assert "## Sources" in workflow["report"] and "## Sources" not in body_of(workflow["report"])

    single, workflow = found["l1", "single"], found["l1", "workflow"]
    assert (single["outcome"], single["calls"]) == ("incomplete", 1)
    assert [bool(topic["exercise"]) for topic in single["topics"]] == [True, True, True, False]
    assert (workflow["outcome"], workflow["calls"]) == ("completed", 5)
    assert [topic["title"] for topic in workflow["topics"]] == ["Locks", "Versions"]
    assert workflow["topics"][0]["exercise"] == CODE | {"points": []}  # with the solution
    assert workflow["topics"][0]["explanation"] == "explain Locks"
    [lecture] = [r for r in stage.model.requests if r.messages[0].content.startswith("You teach")]
    assert "old version" in lecture.messages[-1].content
    assert "A log comes first" not in lecture.messages[-1].content  # another section
    assert "short, please" in lecture.messages[-1].content
    assert {tool["function"]["name"] for tool in lecture.tools} == {"run_python", SEARCH_TOOL}
    # Nothing goes on when the step has ended.
    assert await stage.sql("SELECT 1 FROM workflows WHERE result IS NULL") == []
    active = "SELECT 1 FROM runs WHERE status IN ('queued', 'running', 'paused')"
    assert await stage.sql(active) == []

    checks = stage.folder / "checks.jsonl"
    await e3.check(stage.answers, stage.sandbox, checks)
    await e3.check(stage.answers, stage.sandbox, checks)
    problems = {row["group"]: row["problems"] for row in read(checks)}
    assert len(read(checks)) == 2
    assert problems["workflow"] == ["", ""]
    assert problems["single"][0] == ""
    assert "did not pass" in problems["single"][1] and "2 points" in problems["single"][2]
    assert problems["single"][3] == "no exercise"

    # The judge is asked again if it writes something else, and learns nothing about the group.
    out = stage.folder / "judgements.jsonl"
    rows: list[e3.Row] = [RESEARCH, LESSON]
    left = e3.to_judge(rows, stage.answers, NOTES, out)
    assert sorted((place["group"], part, n) for place, part, _, n in left) == [
        ("single", "points", 2),
        ("single", "support", 1),  # of two sentences, one cites nothing that is real
        ("single", "topics", 2),
        ("workflow", "exercises", 1),
        ("workflow", "points", 2),
        ("workflow", "support", 1),
        ("workflow", "topics", 2),
    ]
    prompts = "".join(m.content for _, _, request, _ in left for m in request.messages)
    assert not {"workflow", "single agent", "## Sources"} & {
        word for word in ("workflow", "single agent", "## Sources") if word in prompts
    }
    assert "NOT COVERED: Who invented them" in prompts
    answers = [
        [Text(json.dumps({"verdicts": [True] * n} | ({"missing": [[]] * n} if of else {})))]
        for _, part, _, n in left
        for of in [part == "points"]
    ]
    judge = MockProvider([[Text("Fine.")], *answers])
    await e3.judge(left, ModelGateway(judge), out)
    assert e3.to_judge(rows, stage.answers, NOTES, out) == []

    append(stage.folder / "human.jsonl", {**read(out)[0], "verdicts": [True, False]})
    report = _report(stage, monkeypatch, capsys)
    assert "| 测试集 | 单个 agent | 1 | 100.0%（2/2） | 100.0%（1/1） | 50.0%（1/2） " in report
    assert "| 单个 agent | 1 | 100.0%（2/2） | 25.0%（1/4） | 25.0% | 50.0%（1/2） " in report
    assert "| 工作流 | 1 | 100.0%（2/2） | 100.0%（2/2） | 100.0% | 100.0%（1/1） " in report
    assert "| l1 | 单个 agent | 1 | 不完整 | — |" in report
    assert "每个任务只跑了一次" in report and "| 要点 | 2 | 50.0% | 1 | 0 |" in report


def _report(
    stage: Stage, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> str:
    """By the program itself, from the files only."""
    dataset, runs = stage.folder / "e3-test", stage.folder / "runs"
    dataset.mkdir()
    expected = {"version": "e3-test"}
    for name, row in (("research", RESEARCH), ("lecture", LESSON)):
        data = (row.model_dump_json() + "\n").encode()
        (dataset / f"{name}.jsonl").write_bytes(data)
        expected[f"{name}_sha256"] = sha256(data)
    (dataset / "corpus.sha256").write_text("")
    (dataset / "dataset.json").write_text(json.dumps(expected))
    monkeypatch.setattr(e3, "DATASET", dataset)
    monkeypatch.setattr(common, "DATASETS", stage.folder)
    monkeypatch.setattr(e3, "load_rows", lambda folder=dataset: _load(folder))
    monkeypatch.setattr(e3, "RUNS", runs)
    monkeypatch.setattr(e3, "REPORTS", stage.folder)
    monkeypatch.setattr(e3, "ROOT", stage.folder)
    runs.mkdir()
    folder = runs / "e3-x"
    folder.mkdir()
    for file in stage.folder.glob("*.jsonl"):
        (folder / file.name).write_bytes(file.read_bytes())
    monkeypatch.setattr(e3, "settings", _settings)
    monkeypatch.setattr(e3, "ROOT", common.ROOT)
    e3.record(folder, ContextLimits(), answer="a", embedding="b")
    with pytest.raises(ValueError, match="another model"):
        e3.record(folder, ContextLimits(), judge="a")
    monkeypatch.setattr(common, "ROOT", stage.folder)
    status = e3.main(["report", "--run", "x"])
    assert status == 0, capsys.readouterr().err
    return (stage.folder / "e3-x.md").read_text()


_load = e3.load_rows
_settings = common.settings


async def test_a_quota_ends_in_the_middle(
    stage: Stage, new_database: Callable[..., str], tmp_path: Path
) -> None:
    """In each place where a model is asked. Nothing is taken for a result of the group, and
    nothing is asked after it."""
    template = stage.url
    stage.url = new_database(template)
    everything = await stage.answer(RESEARCH, LESSON)
    whole = len(stage.model.requests)
    for number in range(1, whole + 1):
        stage = Stage(new_database(template), tmp_path / str(number))
        stage.folder.mkdir()
        stage.model.fail_at = number
        with pytest.raises(ModelProviderError, match="no quota"):
            await stage.answer(RESEARCH, LESSON)
        assert len(stage.model.requests) == number
        kept = stage.answers
        stage.model = Model()
        found = await stage.answer(RESEARCH, LESSON)
        assert stage.answers[: len(kept)] == kept and len(stage.answers) == 4
        for key, row in everything.items():
            assert (found[key]["outcome"], found[key]["calls"]) == (row["outcome"], row["calls"])
        assert len(read(stage.folder / "interrupted.jsonl")) == 1
        logged = read(stage.folder / "requests.jsonl")
        assert len(logged) == number + len(stage.model.requests)


async def test_a_request_that_is_tried_again(stage: Stage) -> None:
    stage.model.fail_at, stage.model.kind = 2, ModelErrorKind.RATE_LIMIT
    found = await stage.answer(RESEARCH)
    assert sum(row["calls"] for row in found.values()) == len(stage.model.requests)
    assert not (stage.folder / "interrupted.jsonl").exists()


class Killed(BaseException):
    pass


@pytest.mark.parametrize("place", ["before the answer is stored", "in the middle", "after it"])
async def test_a_killed_evaluation(
    stage: Stage, monkeypatch: pytest.MonkeyPatch, place: str
) -> None:
    """Whoever comes after it uses what is in the database, and nothing old goes on."""

    async def dies(*args: Any, **more: Any) -> None:
        raise Killed

    for row in (RESEARCH, LESSON):
        with monkeypatch.context() as patch:
            patch.setattr(Groups, "_cancel", dies)  # a dead process does not tidy up
            if place == "before the answer is stored":
                patch.setattr(Groups, "_found", dies)
            elif place == "in the middle":

                async def later(self: Groups, *args: Any) -> None:
                    while not await stage.sql("SELECT 1 FROM steps LIMIT 1"):
                        await asyncio.sleep(0.01)
                    raise Killed

                patch.setattr(Groups, "_until_done", later)
            with pytest.raises(Killed):
                await stage.answer(row)
        before = len(stage.model.requests)
        await stage.answer(row)
        rows = [one for one in stage.answers if one["id"] == row.id]
        assert {one["group"] for one in rows} == {"single", "workflow"}
        assert len(rows) == 2
        first = rows[0]
        if place == "after it":
            assert first["seconds"] is not None
        else:
            assert first["seconds"] is None and first["outcome"] != "failed"
        if place != "in the middle":  # only the other group was still to do
            assert len(stage.model.requests) - before == rows[1]["calls"]
        # An answer that was not stored is asked again, but no others.
        assert first["calls"] <= first["steps"] + 3
        for name in ("answers.jsonl", "requests.jsonl"):
            (stage.folder / name).unlink()
        await stage.sql("TRUNCATE runs, steps, workflows CASCADE")
        await stage.sql("TRUNCATE checkpoints, checkpoint_blobs, checkpoint_writes")
    assert not (stage.folder / "interrupted.jsonl").exists()


async def test_what_was_begun_comes_first(stage: Stage, monkeypatch: pytest.MonkeyPatch) -> None:
    """Also if other tasks are chosen now, or all that it has paid for would be lost."""

    async def dies(*args: Any, **more: Any) -> None:
        raise Killed

    async def later(self: Groups, *args: Any) -> None:
        while not await stage.sql("SELECT 1 FROM steps LIMIT 1"):
            await asyncio.sleep(0.01)
        raise Killed

    with monkeypatch.context() as patch:
        patch.setattr(Groups, "_cancel", dies)
        patch.setattr(Groups, "_until_done", later)
        with pytest.raises(Killed):
            await stage.answer(LESSON)
    with pytest.raises(ValueError, match="l1 was begun"):  # it would be cancelled
        await stage.answer(RESEARCH)
    await stage.answer(RESEARCH, LESSON)
    first = stage.answers[0]
    assert (first["id"], first["seconds"]) == ("l1", None) and first["outcome"] != "failed"
    assert len(stage.answers) == 4


async def test_older_work_does_not_go_on(stage: Stage) -> None:
    await stage.sql(
        "INSERT INTO workflows (id, user_id, name, input) VALUES "
        "('00000000-0000-0000-0000-000000000001', 'e3', 'research', '{\"question\": \"Old?\"}')"
    )
    await stage.answer(RESEARCH)
    assert "Old?" not in str(stage.model.requests)


async def test_a_search_without_vectors_is_no_result(
    stage: Stage, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def slow(self: Any, query: str) -> Any:
        raise TimeoutError

    monkeypatch.setattr(EmbeddingGateway, "embed_query", slow)
    with pytest.raises(Interrupted, match="search_documents did not work"):
        await stage.answer(RESEARCH)
    assert stage.answers == []


async def test_the_sandbox_is_not_there(stage: Stage) -> None:
    class Leaves(Sandbox):
        left = 1

        async def run(self, code: str) -> SandboxResult:
            self.left -= 1
            if self.left < 0:
                raise ToolUnavailable("no Docker")
            return await super().run(code)

    stage.sandbox = Leaves()
    stage.model.teacher.exercises = {"Locks": [CODE]}
    with pytest.raises(Interrupted, match="no Docker"):
        await stage.answer(LESSON)
    with pytest.raises(ToolUnavailable):
        await stage.answer(LESSON)


async def test_answers_that_cannot_be_used(stage: Stage) -> None:
    stage.model.lesson = "Here is your lesson."
    stage.model.teacher.answers = {"plan": ["no"] * 3}
    found = await stage.answer(LESSON)
    said = {group: (row["outcome"], row["reason"]) for (_, group), row in found.items()}
    assert said == {
        "single": ("failed", "invalid_json"),
        "workflow": ("failed", "no_usable_path"),
    }
    out = stage.folder / "judgements.jsonl"
    assert e3.to_judge([LESSON], stage.answers, NOTES, out) == []  # there is nothing to judge

    # A provider that does not take the request is a result: here of the workflow.
    stage.model = Model()
    stage.model.fail_at, stage.model.kind = 2, ModelErrorKind.REJECTED
    await stage.answer(LESSON, repeats=2)
    rows = [row for row in stage.answers if row["repeat"] == 1]
    assert sorted(row["outcome"] for row in rows) == ["failed", "incomplete"]
    failed = next(row for row in rows if row["outcome"] == "failed")
    assert (failed["group"], failed["reason"]) == ("workflow", "model_error:rejected")


async def test_the_budget_is_used_up(stage: Stage, monkeypatch: pytest.MonkeyPatch) -> None:
    small = BUDGET.model_copy(update={"max_steps": 1})
    monkeypatch.setitem(BUDGETS, "research", small)
    row = (await stage.answer(RESEARCH))["r1", Group.SINGLE.value]
    assert (row["outcome"], row["budget_stop"], row["report"]) == ("failed", True, "")
    assert not row["over_budget"]  # it stopped in time


async def test_adaptive_e3_only_changes_the_workflow_arm(stage: Stage) -> None:
    e3.record(stage.folder, ContextLimits(), research_mode="adaptive")
    results = await stage.answer(RESEARCH)
    control = results["r1", Group.SINGLE.value]
    workflow = results["r1", Group.WORKFLOW.value]
    assert "adaptive" not in control and control["calls"] == 2
    # This provider makes plans without checklists, so the graph falls back to one check.
    metrics = workflow["adaptive"]
    assert metrics["checks_total"] == 1
    assert metrics["stages"]["plan"]["runs"] == 2
    assert "retry" in metrics["stages"]
    assert workflow["calls"] == sum(s["steps"] for s in metrics["stages"].values())
    await stage.answer(RESEARCH)
    assert len(stage.answers) == 2
