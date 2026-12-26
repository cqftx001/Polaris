"""The parts of the E2 evaluation that decide its numbers (T3.6)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from eval import common, e2
from eval.report_e2 import render
from eval.report_e2 import right as is_right

GO = e2.Question(
    id="q", type="changed", question="Q?", sessions=(1,), key_points=("Go",), outdated=("Java",)
)


def test_the_dataset() -> None:
    users = e2.load_users()
    questions = [question for user in users for question in user.questions]
    tested = [q for user in users if user.split == "test" for q in user.questions]
    assert len(tested) == 40
    assert len({question.id for question in questions}) == len(questions)
    for user in users:
        days = [session.days_ago for session in user.sessions]
        assert days == sorted(days, reverse=True)
        assert len(set(days)) == len(days)
        for session in user.sessions:
            roles = [said.role for said in session.messages]
            assert roles == ["user", "assistant"] * (len(roles) // 2)
        for question in user.questions:
            assert question.key_points
            assert all(0 <= number < len(days) for number in question.sessions)
            assert bool(question.sessions) == (question.type != "absent")
            assert bool(question.outdated) == (question.type == "changed")


def test_a_changed_dataset_is_refused(tmp_path: Path) -> None:
    for name in ("dataset.json", "users.jsonl"):
        (tmp_path / name).write_bytes((e2.DATASET / name).read_bytes())
    e2.load_users(tmp_path)
    with (tmp_path / "users.jsonl").open("a") as file:
        file.write("\n")
    with pytest.raises(ValueError, match="new version"):
        e2.load_users(tmp_path)


@pytest.mark.parametrize(
    ("text", "fits"),
    [
        ('{"points": [true], "outdated": [false], "invented": false}', True),
        ('Here:\n```json\n{"points": [true], "outdated": [true], "invented": true}\n```', True),
        ('{"points": [], "outdated": [false], "invented": false}', False),
        ('{"points": [true], "outdated": [], "invented": false}', False),
        ('{"points": [true], "outdated": [false]}', False),
        ('{"points": ["yes"], "outdated": [false], "invented": false}', False),
        ("no", False),
    ],
)
def test_a_verdict_has_to_fit_the_question(text: str, fits: bool) -> None:
    assert (e2.parse_verdict(text, GO) is not None) is fits


@pytest.mark.parametrize(
    ("points", "outdated", "invented", "right"),
    [
        ([True, True], [False], False, True),
        ([True, False], [False], False, False),
        ([True], [False, True], False, False),
        ([True], [], True, False),
    ],
)
def test_what_counts_as_right(
    points: list[bool], outdated: list[bool], invented: bool, right: bool
) -> None:
    assert is_right({"points": points, "outdated": outdated, "invented": invented}) is right


def test_the_report(tmp_path: Path) -> None:
    e2.record(tmp_path, embedding="e", memory="m", answer="m")
    with pytest.raises(ValueError, match="another model"):
        e2.record(tmp_path, judge="m")
    config = json.loads((tmp_path / "config.json").read_text())
    question = GO.model_dump() | {"question": "Which one?"}
    absent = question | {"id": "a", "type": "absent", "sessions": (), "outdated": ()}
    users = [{"split": "test", "sessions": [{}, {}], "questions": [question, absent]}]

    def answered(id_: str, mode: str, sessions: list[int]) -> dict[str, Any]:
        found = [{"type": "fact", "sessions": sessions, "content": "x"}] if sessions else []
        row = {"question": id_, "mode": mode, "repeat": 0, "answer": "a|b", "finish": "stop"}
        return row | {
            "recalled": found,
            "input_tokens": 9,
            "output_tokens": 1,
            "seconds": 1.0,
        }

    def judged(id_: str, mode: str, right: bool, outdated: list[bool]) -> dict[str, Any]:
        verdict = {"points": [right], "outdated": outdated, "invented": False}
        row = {"question": id_, "mode": mode, "repeat": 0, "verdict": verdict}
        return row | {"input_tokens": 5, "output_tokens": 1}

    answers = [
        answered("q", "none", []),
        answered("q", "l2", [0]),
        answered("q", "l2_l3", [0, 1]),
        *(answered("a", mode, []) for mode in ("none", "l2", "l2_l3")),
        answered("q", "l2_l3", [1]) | {"repeat": 1},  # then the quota ended
    ]
    judgements = [
        judged("q", "none", False, [False]),
        judged("q", "l2", True, [True]),
        judged("q", "l2_l3", True, [False]),
        judged("a", "l2_l3", False, []),
    ]
    memories = [
        {"type": "episode"},
        {"type": "fact", "state": "current"},
        {"type": "fact", "state": "superseded"},
    ]
    human = [{"question": "q", "mode": "l2_l3", "repeat": 0, "right": False}]
    common.append(tmp_path / "build.jsonl", {"input_tokens": 3, "output_tokens": 4})
    building = common.read(tmp_path / "build.jsonl")
    report = render(config, users, memories, building, answers, judgements, human)

    rows = [line.strip("| ").split(" | ") for line in report.splitlines() if line.startswith("| ")]
    table = {row[1]: row[2:] for row in rows if row[0] == "测试集"}
    # Questions, right, points, recalled, out of date, invented.
    assert table["无记忆"] == ["2", "0.0%（0/1）", "0.0%（0/1）", "—", "0.0%（0/1）", "0.0%（0/1）"]
    assert table["只有 L2"][1:5] == ["0.0%（0/1）", "100.0%（1/1）", "0.0%（0/1）", "100.0%（1/1）"]
    assert table["L2 + L3"][1:5] == ["50.0%（1/2）", "50.0%（1/2）", "100.0%（1/1）", "0.0%（0/1）"]
    assert ["说法变过", "0/1", "0/1", "1/1"] in rows
    assert ["a", "Which one?", "没有说明不知道", "a\\|b"] in rows
    assert "1 条情景，1 条当前事实，1 条被新说法取代，0 条停用" in report
    assert "有 2 道题（按次数算）没有三组都回答" in report
    assert "0 道的答案在最后一个会话" not in report
    assert "评分模型判对而人判错 1 个" in report
    empty = render(config, users, [], [], [], [], [])
    assert empty.count("未测") >= 3
