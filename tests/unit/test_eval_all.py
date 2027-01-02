"""All evaluations with one command, and the table of their results (T5.3)."""

from __future__ import annotations

import json
import re
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

from eval import __main__ as program
from eval import common, e1, e2, e3, e4, summary
from eval.common import REPORTS, ROOT, Need, append
from eval.e3_groups import budgets
from eval.report_e3 import render as render_e3
from eval.summary import Run, committed_runs, render, tables, tracked
from polaris.model.embedding import EmbeddingGateway
from polaris.model.mock import MockEmbedder
from polaris.rag.retrieve import SearchMode

TEST = [q for q in e1.load_questions() if q.split == "test"]


# --- the committed reports ---


def test_every_report_is_what_its_run_gives() -> None:
    """If this fails after a change of the reports: ``python -m eval summary``, and look at the
    difference. A number is never changed by hand."""
    runs = committed_runs()
    made = {run.path: run.report for run in runs} | {summary.README: render(runs)}
    assert {str(path.relative_to(ROOT)) for path in made} == set(tracked("eval/reports/*"))
    for path, text in made.items():
        assert path.read_text() == text, path.name


def test_the_results_in_the_readme() -> None:
    """They are written by hand, so that they can be read, and compared here."""
    runs = {(run.kind, run.name): run for run in committed_runs()}
    text = " ".join((ROOT / "README.md").read_text().split())  # where a line ends does not matter

    def numbers(kind: str, name: str) -> list[list[str]]:
        return summary.COLUMNS[kind][0](runs[kind, name])

    def count(cell: str) -> str:
        """The 38 in "38/40", with a share before or after it."""
        found = re.search(r"(\d+)/\d+", cell)
        assert found
        return found[1]

    words, vectors, both = (
        row[1].replace(".0%", "%").replace("%", " %") for row in numbers("e1", "2-baseline")
    )
    assert f"| words {words}, vectors {vectors}, both {both} | [E1](" in text
    none, episodes, facts = (count(row[1]) for row in numbers("e2", "2-baseline"))
    remembered = (
        f"without a memory {none}, with episodes {episodes}, with episodes and facts {facts}"
    )
    assert f"| {remembered} | [E2](" in text
    [[once, asked]] = numbers("faults", "faults")
    faults = (
        f"{once.replace('/', ' of ')}; in {count(asked)} of them you are asked what has happened"
    )
    assert f"| {faults} |" in text
    alone, taint = (count(row[2]) for row in numbers("e4", "1")[:2])
    assert f"| whitelist alone {alone}, with the taint rule {taint} | [E4](" in text
    real = {row[2].split("（")[0] for row in numbers("e4", "glm")[2:]}
    reviewed = [
        re.search(r"(\d+) 个有多数意见，其中 (\d+) 个和评分模型一致；0 个票数相同", run.report)
        for run in runs.values()
        if "## 其他模型的复核" in run.report
    ]
    seen, same = (sum(int(found[n]) for found in reviewed if found) for n in (1, 2))
    assert f"graded {seen} of the answers" in text and f"included, in {same} of them" in text
    assert real == {"0/15"} and "`glm-5.4`, each once) | 0 of 15, also without the rule |" in text
    single, flow = numbers("e3", "test-research")
    questions, lectures = (
        re.search(rf"\| 测试集 \| {kind} \| (\d+)/", runs["e3", f"test-{name}"].report)
        for kind, name in (("研究", "research"), ("讲义", "lecture"))
    )
    assert questions and f"research question? ({questions[1]} questions)" in text
    assert lectures and f"a lecture? ({lectures[1]} lectures)" in text
    assert (single[1], flow[1]) == ("单个 agent", "工作流")
    points = [re.sub(r".*?(\d+)/(\d+).*", r"\1 of \2", row[2]) for row in (single, flow)]
    times = round(int(flow[5]) / int(single[5]))
    assert (
        f"| points covered, as graded: {points[0]} and {points[1]} (one grade is wrong, it should "
        f"be 40); the workflow reads {times} times as many" in text
    )
    code = [
        re.sub(r".*?(\d+)/(\d+).*", r"\1 of \2", row["代码题"])
        for row in summary._rows(runs["e3", "test-lecture"], "讲义", "代码题")
    ]
    assert f"| code exercises that pass their own tests: {code[0]} and {code[1]}" in text
    assert all("100.0%" in row[2] for row in numbers("e3", "test-lecture"))
    models = runs["e1", "2-baseline"].config["models"]
    assert models["answer"] == runs["e2", "2-baseline"].config["models"]["answer"]
    assert f"answered by `{models['answer']}` and graded by `{models['judge']}`" in text


# --- the summary ---


def test_the_tables_of_a_report() -> None:
    report = (
        "## A\n\n| x | y |\n|---|---|\n| 1 | a \\| b |\n\ntext\n\n| z |\n|---|\n## B\n| x |\n|--|\n"
    )
    first, second, third = tables(report)
    assert (first.section, first.rows) == ("A", ({"x": "1", "y": "a \\| b"},))
    assert (second.section, second.rows) == ("A", ())
    assert third.section == "B"


def run(kind: str, name: str, config: dict[str, Any], report: str = "") -> Run:
    base = {"git_changes": False, "git_sha": "a" * 40, "started": "2026-12-26T00:00:00"}
    data = {"dataset": {"version": f"{kind}-v1"}, "models": {}}
    return Run(kind, name, {**base, **data, **config}, REPORTS / f"{kind}-{name}.md", report)


def test_what_was_not_run_and_what_differs() -> None:
    runs = [
        run("e1", "a", {"models": {"answer": "m", "judge": "j"}, "search": 1}),
        run("e1", "b", {"models": {"answer": "m"}, "search": 2, "git_changes": True}),
        run("e3", "c", {"models": {"answer": "qwen/other", "judge": "qwen/j"}}),
    ]
    text = render(runs)
    assert "| E2 长期记忆 | 未测 | — | — | — | — |" in text
    assert "| [b](e1-b.md) | 未测 | 未测 | 未测 | 未测 | 未测 |" in text
    assert "**回答模型不同**：`m`：E1 a、E1 b；`qwen/other`：E3 c" in text
    assert "评分模型不同" not in text  # one of them is written with its service
    assert "**E1 a 和 E1 b 的设置不同**：`search`" in text
    assert "未提交的改动**：E1 b。" in text
    assert "用到的模型和数据集一致" in render([runs[0]])
    changed = replace(runs[0], name="n", config={**runs[0].config, "dataset": {"version": "e1-v2"}})
    assert "E1 a 和 E1 n 的设置不同**：`dataset`" in render([runs[0], changed])


def test_the_numbers_of_e3_when_there_are_some() -> None:
    tasks = [row.model_dump() for row in e3.load_rows() if row.split == "test"]
    chosen = [next(t for t in tasks if t["task"] == kind) for kind in ("research", "lecture")]
    numbers = dict.fromkeys(("calls", "tool_calls", "output_tokens"), 7)
    answers = [
        {
            **{"id": task["id"], "task": task["task"], "group": group, "repeat": 0, "seconds": 9.0},
            **{"outcome": "failed", "reason": "r", "budget_stop": False, "over_budget": False},
            **{"citations": [], "sample": [], "topics": [], "texts": []},
            **{**numbers, "input_tokens": 1234},
        }
        for task in chosen
        for group in ("single", "workflow")
    ]
    hashes = ("research_sha256", "lecture_sha256", "corpus_sha256")
    config: dict[str, Any] = {
        "dataset": {"version": "e3-v1", **dict.fromkeys(hashes, "")},
        **{"models": {}, "budgets": budgets(), "prompts_sha256": {}, "uv_lock_sha256": ""},
        **{"context_tokens": 1, "temperature": 0},
    }
    empty = run("e3", "x", config)
    report = render_e3(dict(empty.config), tasks, answers, [], [], [], [], [])
    text = render([replace(empty, report=report)])
    row = "| [x](e3-x.md) | 研究 | 工作流 | 做到的要点 0.0%（0/"
    [line] = [line for line in text.split("\n") if line.startswith(row)]
    assert line.endswith("| 引用支持 — | 1 | 1234 | 7 | 9.0 s |")
    assert "| [x](e3-x.md) | 讲义 | 单个 agent | 主题覆盖 0.0%（0/" in text


def test_results_that_nobody_has_added(monkeypatch: pytest.MonkeyPatch) -> None:
    listed = summary._listed

    def more(*arguments: str) -> list[str]:
        return ["model.jsonl"] if "--others" in arguments else listed(*arguments)

    monkeypatch.setattr(summary, "_listed", more)
    with pytest.raises(ValueError, match=r"model\.jsonl"):
        committed_runs()


@pytest.mark.parametrize(
    ("one", "other", "same"),
    [("a/x", "x", True), ("a/x", "a/x", True), ("a/x", "b/x", False), ("x", "xx", False)],
)
def test_the_same_model(one: str, other: str, same: bool) -> None:
    assert summary._same(one, other) is summary._same(other, one) is same


# --- all steps ---


@pytest.fixture
def called(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> list[Sequence[str]]:
    """The steps that were run. None of them does anything."""
    calls: list[Sequence[str]] = []

    def remember(name: str) -> Any:
        def main(arguments: Sequence[str]) -> int:
            calls.append((name, *arguments))
            return 0

        return main

    monkeypatch.setattr(program, "RUNS", tmp_path)
    monkeypatch.setattr(program, "PROGRAMS", {name: remember(name) for name in program.NAMES})
    monkeypatch.setattr(program, "_indexed", lambda: False)
    monkeypatch.setattr(e4, "faults_are_current", lambda: False)
    monkeypatch.setattr(e1, "load_corpus", lambda notes: {"a.md": b"words " * 40})
    monkeypatch.setattr(e3, "load_notes", lambda notes: {})
    monkeypatch.setattr(e3, "files_of", lambda rows, notes: [])
    monkeypatch.setattr(e3, "prepare", lambda lectures: None)
    monkeypatch.setattr(common, "owner_of", lambda name: None)
    mock = EmbeddingGateway(MockEmbedder())
    monkeypatch.setattr(program, "embedding_gateway", lambda cached: mock)
    monkeypatch.delenv("POLARIS_QWEN_THINKING", raising=False)
    monkeypatch.setenv("POLARIS_PROVIDER", "qwen")
    monkeypatch.setenv("DASHSCOPE_API_KEY", "none")
    monkeypatch.setenv("DASHSCOPE_BASE_URL", "http://127.0.0.1:1")
    monkeypatch.setenv("POLARIS_QWEN_MODEL", "one")
    monkeypatch.setenv("POLARIS_JUDGE_MODEL", "another")
    return calls


ALL = ["all", "--run", "x", "--split", "test", "--notes", "n"]


def test_all_steps_in_their_order(
    called: list[Sequence[str]], capsys: pytest.CaptureFixture[str]
) -> None:
    assert program.main([*ALL, "--repeats", "3"]) == 1
    assert "not everything has a result (e1 index, e1 search" in capsys.readouterr().err
    assert [" ".join(call[:2]) for call in called] == [
        *("e1 index", "e1 search", "e1 answer", "e1 judge", "e1 report"),
        *("e2 build", "e2 answer", "e2 judge", "e2 report"),
        *("e3 index", "e3 answer", "e3 check", "e3 judge", "e3 report"),
        *("e4 faults", "e4 attack", "e4 attack", "e4 report"),
    ]
    test = ("--split", "test")
    assert called[2] == ("e1", "answer", "--run", "x", *test, "--repeats", "3")
    assert called[5] == ("e2", "build", "--run", "x")  # it always takes all users
    assert called[10][:6] == ("e3", "answer", "--run", "x", "--notes", "n")
    assert called[15] == ("e4", "attack", "--run", "x", "--model", "scripted")


def test_a_dry_run_only_adds_up(
    called: list[Sequence[str]], capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("POLARIS_JUDGE_MODEL")
    assert program.main([*ALL, "--only", "e1,e4", "--dry-run"]) == 0
    assert not called
    said = capsys.readouterr().out
    assert f"e1 answer: {len(TEST) * 3} to do, about {len(TEST) * 3} calls" in said
    assert "e1 index: no calls of the model, embeds about " in said
    total = program.ANSWER_E1.plus(program.JUDGE_E1).times(len(TEST) * 3)
    assert f"together {total.plus(e4.GUESS.times(60))}" in said


def test_what_is_stored_is_left_out(
    called: list[Sequence[str]], tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    keys = [{"question": q.id, "mode": mode} for q in TEST for mode in SearchMode]
    used = {"input_tokens": 10, "output_tokens": 2}
    (tmp_path / "x").mkdir()
    for key in keys:
        append(tmp_path / "x" / "search.jsonl", key)
        append(tmp_path / "x" / "answers.jsonl", {**key, "repeat": 0, **used})
    for key in keys[1:]:
        append(tmp_path / "x" / "judgements.jsonl", {**key, "repeat": 0, "verdict": None, **used})
    assert program.main([*ALL, "--only", "e1"]) == 1  # it still has no judgement
    assert [call[1] for call in called] == ["judge", "report"]  # and so it needs no index
    assert "e1 judge: 1 to do, about 1 calls, 10 input and 2 output" in capsys.readouterr().out

    (tmp_path / "e2-x").mkdir()
    (tmp_path / "e2-x" / "memories.jsonl").touch()
    for user in e2.load_users():
        for question in user.questions:
            for mode in e2.BASIC:
                row = {"question": question.id, "mode": mode, "repeat": 0, **used}
                append(tmp_path / "e2-x" / "answers.jsonl", row)
                row["verdict"] = None if question.id == "e2-04-q1" else {"points": [True]}
                append(tmp_path / "e2-x" / "judgements.jsonl", row)
    called.clear()
    assert program.main([*ALL, "--only", "e2"]) == 1
    assert [call[1] for call in called] == ["judge", "report"]  # it could not judge one question
    said = capsys.readouterr()
    assert "e2 judge: 3 to do" in said.out and "(e2 judge)" in said.err

    append(tmp_path / "x" / "judgements.jsonl", {**keys[0], "repeat": 0, "verdict": None, **used})
    called.clear()
    assert program.main([*ALL, "--only", "e1"]) == 0
    assert [call[1] for call in called] == ["report"]


@pytest.mark.parametrize("raises", [False, True])
def test_it_stops_and_says_how_to_go_on(
    raises: bool,
    called: list[Sequence[str]],
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def refuses(arguments: Sequence[str]) -> int:
        if raises:
            raise OSError("no connection")
        return 1  # such as a quota

    monkeypatch.setitem(program.PROGRAMS, "e2", refuses)
    assert program.main([*ALL, "--only", "e1,e2,e4"]) == 1
    assert {call[0] for call in called} == {"e1"}
    said = capsys.readouterr().err
    assert f"uv run python -m eval {' '.join(ALL)} --only e1,e2,e4" in said


@pytest.mark.parametrize("judge", ["one", None])
def test_the_judge_is_checked_before_anything_is_paid_for(
    judge: str | None, called: list[Sequence[str]], monkeypatch: pytest.MonkeyPatch
) -> None:
    if judge:
        monkeypatch.setenv("POLARIS_JUDGE_MODEL", judge)
    else:
        monkeypatch.delenv("POLARIS_JUDGE_MODEL")
    assert program.main(ALL) == 1
    assert not called


@pytest.mark.parametrize(
    ("role", "model", "fits"),
    [
        ("answer", "one", True),
        ("answer", "qwen/one", False),  # E2 writes the short name, and would refuse it later
        ("answer", "old", False),
        ("judge", "old", False),
        ("memory", "old", False),
    ],
)
def test_the_models_of_a_run_that_was_begun(
    role: str,
    model: str,
    fits: bool,
    called: list[Sequence[str]],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    (tmp_path / "e2-x").mkdir()
    (tmp_path / "e2-x" / "config.json").write_text(json.dumps({"models": {role: model}}))
    monkeypatch.setattr(common, "owner_of", lambda name: "x")
    assert program.main([*ALL, "--only", "e1,e2"]) == 1  # nothing here gives a result
    assert bool(called) is fits  # not even E1 begins


def test_a_judge_that_would_answer_now(called: list[Sequence[str]], tmp_path: Path) -> None:
    """Only the judging is left, so what matters is which model has answered."""
    steps = [program.Step("e1", ("judge",), 1, Need(1), judges=True)]
    program._check_models(steps, {"answer": "two"})
    with pytest.raises(ValueError, match="another model"):
        program._check_models(steps, {"answer": "qwen/another"})


def test_the_database_of_another_run(
    called: list[Sequence[str]], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(common, "owner_of", lambda name: "old")
    assert program.main([*ALL, "--only", "e2"]) == 1
    assert called  # nothing is stored of the old run, so nothing is lost
    called.clear()
    (tmp_path / "e2-old").mkdir()
    assert program.main([*ALL, "--only", "e1,e2"]) == 1
    assert not called
    assert program.main([*ALL, "--only", "e2", "--replace"]) == 1
    assert called


@pytest.mark.parametrize(
    "arguments",
    [
        "all --run e2-x --only e2",  # E1 would take the folder of another evaluation
        "all --run faults --only e4",
        "all --run ../x --only e2",
        "all --run x --only e5",
        "all --run x --only e2 --repeats 0",
        "all --run x --only e3",
        "all --run x --only e1",  # no index and no notes
    ],
)
def test_what_it_does_not_take(arguments: str, called: list[Sequence[str]]) -> None:
    with pytest.raises(SystemExit):
        program.main(arguments.split())
    assert not called


def test_adding_up() -> None:
    assert Need(1, 2, 3).times(2).plus(Need(1)) == Need(3, 4, 6)


def test_old_results_of_the_faults(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(e4, "RUNS", tmp_path)
    assert not e4.faults_are_current()
    folder = tmp_path / "e4-faults"
    folder.mkdir()
    for number in range(1, e4.SCENARIOS + 1):
        append(folder / "faults.jsonl", {"number": number})
    for config in ({"git_sha": "0" * 40, "git_changes": False}, {"git_changes": True}):
        (folder / "config.json").write_text(json.dumps(config))
        assert not e4.faults_are_current()
    monkeypatch.setattr(e4, "_git", lambda *arguments: 0)
    (folder / "config.json").write_text(json.dumps({"git_sha": "x", "git_changes": False}))
    assert e4.faults_are_current()
    append(folder / "faults.jsonl", {"number": 1})
    assert not e4.faults_are_current()
