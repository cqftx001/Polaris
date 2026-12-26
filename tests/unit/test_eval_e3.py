"""The parts of the E3 evaluation that need no database (T4.5)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from eval import e3
from eval.common import append, read, sha256
from eval.e3_groups import Group, _read_lesson, body_of, budgets
from eval.report_e3 import render
from polaris.model.types import ModelRequest

NOTE = """\
# Title

## 1. One

First words.

```bash
## 9. not a heading
```

### 1.1 Part

More words.

## 2. Two

Second words.

## Not numbered

Other words.
"""
NOTES = {"notes/a.md": NOTE}
LESSON: dict[str, Any] = {
    "id": "l1",
    "split": "dev",
    "task": "lecture",
    "source": "notes/a.md",
    "sections": [1],
    "wish": "",
    "topics": [{"topic": "One", "evidence": "First  words"}],
}
RESEARCH: dict[str, Any] = {
    "id": "r1",
    "split": "test",
    "task": "research",
    "question": "Q",
    "points": [{"point": "P", "source": "notes/a.md", "evidence": None}],
}


def lesson(**changes: Any) -> e3.Lesson:
    return e3.Lesson.model_validate(LESSON | changes)


def test_the_text_of_a_lecture() -> None:
    text = e3.lecture_of(lesson(), NOTES)
    assert text.startswith("## 1. One") and text.endswith("More words.\n")
    assert "## 9. not a heading" in text and "Second" not in text
    both = e3.lecture_of(lesson(sections=[1, 2]), NOTES)
    assert both.endswith("Second words.\n") and "Other words" not in both
    with pytest.raises(ValueError, match="no section 9"):
        e3.lecture_of(lesson(sections=[9]), NOTES)
    with pytest.raises(ValueError, match="not one of the notes"):
        e3.lecture_of(lesson(source="notes/b.md"), NOTES)


def test_the_evidence_has_to_be_there() -> None:
    e3.check_evidence([lesson(), e3.Research.model_validate(RESEARCH)], NOTES)
    wrong = [{"topic": "One", "evidence": "Second words"}]  # in another section
    with pytest.raises(ValueError, match="l1: these words are not in its source"):
        e3.check_evidence([lesson(topics=wrong)], NOTES)


def write(folder: Path, *lessons: dict[str, Any]) -> None:
    files = {"research": [RESEARCH], "lecture": list(lessons)}
    expected = {"version": "e3-test"}
    for name, rows in files.items():
        data = "".join(json.dumps(row) + "\n" for row in rows).encode()
        (folder / f"{name}.jsonl").write_bytes(data)
        expected[f"{name}_sha256"] = sha256(data)
    (folder / "dataset.json").write_text(json.dumps(expected))


def test_the_dataset_is_frozen(tmp_path: Path) -> None:
    write(tmp_path, LESSON)
    assert [row.id for row in e3.load_rows(tmp_path)] == ["r1", "l1"]
    (tmp_path / "lecture.jsonl").write_text(json.dumps(LESSON | {"wish": "x"}) + "\n")
    with pytest.raises(ValueError, match=r"lecture\.jsonl was changed"):
        e3.load_rows(tmp_path)
    write(tmp_path, LESSON | {"id": "r1"})
    with pytest.raises(ValueError, match="same id"):
        e3.load_rows(tmp_path)


def test_which_sentences_cite() -> None:
    report = """\
## Heading

It is so [c1]. And so. [c2, c3] Not this one. Version 1.5 is it [c4].
- 锁会挡住别人[c5]。读者看到旧版本。【c6】没有引用。

```
code [c7].
```
"""
    first, *_, last = lines = e3.cited_sentences(report)
    assert [sentence for sentence, _ in lines] == [
        "It is so [c1].",
        "And so. [c2, c3]",
        "Version 1.5 is it [c4].",
        "- 锁会挡住别人[c5]。",
        "读者看到旧版本。【c6】",
    ]
    assert "Not this one." in first[1] and "没有引用" in last[1]


def test_the_list_of_sources_is_left_out() -> None:
    gaps = "It is so [c1].\n\n## 文档里没有找到依据\n\n- X"
    assert body_of(f"{gaps}\n\n## 来源\n\n- [c1] a.md > One\n  > First words\n") == gaps
    both = "## Sources\n\nThey differ [c1].\n\n## Sources\n\n- [c1] a.md\n  > First"
    assert body_of(both) == "## Sources\n\nThey differ [c1]."  # a part of the answer
    own = "## Sources\n\n- The log comes first [c1].\n- Recovery reads it [c2]."
    assert body_of(own) == own


def test_a_sample_is_always_the_same() -> None:
    report = " ".join(f"Sentence {n} [c{n}]." for n in range(1, 30))
    given = {"id": "r1", "group": "single", "repeat": 0, "report": report}
    given["citations"] = [{"chunk": n, "real": n < 29} for n in range(1, 30)]
    chosen = e3.sample(given)
    assert len(chosen) == e3.SAMPLE and chosen == e3.sample(given)
    assert chosen != e3.sample(given | {"repeat": 1})
    assert chosen == e3.sample(given | {"group": "workflow"})
    [mixed] = e3.sample(given | {"report": "It is so [c1, c29]."})
    assert not mixed["real"]  # one invented citation is enough


@pytest.mark.parametrize(
    ("text", "found"),
    [
        ('```json\n{"verdicts": [true, false]}\n```', [True, False]),
        ('{"verdicts": [true]}', None),
        ('{"verdicts": [1, 0]}', None),
        ("yes, no", None),
    ],
)
def test_what_the_judge_writes(text: str, found: list[bool] | None) -> None:
    assert e3.parse_verdicts(text, 2) == found


def test_how_much_it_will_take(tmp_path: Path) -> None:
    out = tmp_path / "answers.jsonl"
    rows: list[e3.Row] = [e3.Research.model_validate(RESEARCH), lesson()]
    left = e3.to_answer(rows, 2, out)
    assert len(left) == 8 and left[0][1] is not left[2][1]  # the groups take turns
    assert "research/single: 2 x about 5 calls" in e3.estimate_answers(left, out)
    done = {"id": "r1", "task": "research", "group": "single", "repeat": 0}
    append(out, {**done, "calls": 3, "input_tokens": 1000, "output_tokens": 100})
    left = e3.to_answer(rows, 2, out)
    assert len(left) == 7 and (rows[0], Group.SINGLE, 0) not in left
    text = e3.estimate_answers(left, out)
    assert "research/single: 1 x about 3 calls, 1000 input and 100 output tokens (mean of 1" in text
    assert "0 calls" in e3.estimate_judgements([])
    assert "1 calls" in e3.estimate_judgements([({}, "points", ModelRequest([]), 2)])


def test_a_dry_run_calls_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    rows: list[e3.Row] = [e3.Research.model_validate(RESEARCH), lesson()]
    monkeypatch.setattr(e3, "load_rows", lambda: rows)
    monkeypatch.setattr(e3, "load_notes", lambda notes: NOTES)
    monkeypatch.setattr(e3, "RUNS", tmp_path)

    def never(*args: Any, **more: Any) -> Any:
        raise AssertionError("nothing may be called")

    for name in ("chat_gateway", "embedding_gateway", "new_database", "check_owner", "record"):
        monkeypatch.setattr(e3, name, never)
    for step in ("index", "answer", "judge"):
        assert e3.main([step, "--run", "x", "--notes", "n", "--split", "test", "--dry-run"]) == 0
    said = capsys.readouterr().out
    assert "index: 2 files" in said  # always all of them
    assert "answer: 2 to do" in said and "judge: 0 to do" in said
    assert list(tmp_path.iterdir()) == []

    folder = tmp_path / "e3-x"
    folder.mkdir()
    given = {"id": "r1", "group": "single", "repeat": 0, "task": "research", "report": "R"}
    append(folder / "answers.jsonl", given | {"outcome": "completed", "sample": []})
    assert e3.main(["judge", "--run", "x", "--notes", "n", "--dry-run"]) == 0
    assert "judge: 1 to do" in capsys.readouterr().out
    for step in ("check", "report"):
        with pytest.raises(SystemExit):
            e3.main([step, "--run", "x", "--dry-run"])


def test_a_row_that_was_not_written_to_its_end(tmp_path: Path) -> None:
    out = tmp_path / "rows.jsonl"
    append(out, {"n": 1})
    with out.open("a") as file:
        file.write('{"n": 2, "te')
    assert read(out) == [{"n": 1}]
    append(out, {"n": 3})
    assert read(out) == [{"n": 1}, {"n": 3}]


def topic(**changes: Any) -> dict[str, Any]:
    exercise = {"kind": "text", "question": "Why?", "points": ["a", "b"]}
    return {"title": "T", "goal": "G", "explanation": "E", "exercise": exercise} | changes


@pytest.mark.parametrize(
    ("topics", "outcome"),
    [
        ([topic()], "completed"),
        ([topic(exercise={"kind": "poem"})], "incomplete"),
        ([topic(), topic(title=" t ")], "failed"),
        ([topic(title=None)], "failed"),
        ([topic(title=f"T{n}") for n in range(9)], "failed"),
        ([], "failed"),
    ],
)
def test_the_lesson_of_the_single_agent(topics: list[Any], outcome: str) -> None:
    """By the same rules as the path of the workflow."""
    assert _read_lesson(json.dumps({"topics": topics}))["outcome"] == outcome


def test_what_is_not_judged_counts_for_neither_group() -> None:
    def answer(group: str, repeat: int, real: bool) -> dict[str, Any]:
        numbers = dict.fromkeys(("calls", "tool_calls", "input_tokens", "output_tokens"), 1)
        return {
            **{"id": "r1", "group": group, "repeat": repeat, "task": "research"},
            **{"outcome": "completed", "reason": None, "seconds": None, **numbers},
            **{"budget_stop": False, "over_budget": False},
            "citations": [{"chunk": 1, "real": real}],
            "sample": [{"real": real}],
        }

    answers = [answer(group, n, n == 0) for group in Group for n in (0, 1)]
    used = {"input_tokens": 1, "output_tokens": 1}
    verdicts = [
        {"id": "r1", "group": group, "repeat": n, "part": "points", "verdicts": [n == 0], **used}
        for group, n in (("single", 0), ("single", 1), ("workflow", 1))
    ]
    data = {"version": "v", "research_sha256": "", "lecture_sha256": "", "corpus_sha256": ""}
    config = {
        **{"dataset": data, "models": {}, "budgets": budgets(), "prompts_sha256": {}},
        **{"git_changes": False, "git_sha": "", "started": "", "uv_lock_sha256": ""},
        **{"context_tokens": 1, "temperature": 0},
    }
    text = render(config, [RESEARCH], answers, [], verdicts, [], [], [])
    # The points of the first time are not known for both. The invented citation of the second
    # time needs no judge.
    for name in ("单个 agent", "工作流"):
        assert (
            f"| 测试集 | {name} | 2 | 0.0%（0/1） | — | 50.0%（0.0%–100.0%） | 0.0%（0/1） " in text
        )
    assert "要点 1 个，引用支持 1 个" in text and "有 4 个回答中途换过进程" in text
