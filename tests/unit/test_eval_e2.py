"""The parts of the E2 evaluation that decide its numbers (T3.6)."""

from __future__ import annotations

import json
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from eval import common, e1, e2
from eval.report_e2 import _WITHOUT_DATES, render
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


def test_the_report_of_a_run_with_lookup(tmp_path: Path) -> None:
    e2.record(tmp_path, embedding="e", memory="m", answer="m")
    assert e2.modes_of(tmp_path) == e2.BASIC
    e2.choose_modes(tmp_path, e2.LOOKUP)
    assert e2.modes_of(tmp_path) == e2.LOOKUP
    e2.record(tmp_path, answer="m")  # a later step keeps it
    assert e2.modes_of(tmp_path) == e2.LOOKUP
    config = json.loads((tmp_path / "config.json").read_text())

    question = GO.model_dump() | {"question": "Which one?"}
    users = [{"split": "test", "sessions": [{}, {}], "questions": [question]}]
    used = {"input_tokens": 9, "output_tokens": 1, "seconds": 1.0, "finish": "stop"}
    answers: list[dict[str, Any]] = [
        {"question": "q", "mode": mode, "repeat": 0, "answer": "a", "recalled": [], **used, **more}
        for mode, more in (
            ("l2_l3", {}),
            ("l2_l3_tools", {"steps": 1, "tools": []}),
            ("tools", {"steps": 3, "tools": ["search_memory", "search_memory", "read_memory"]}),
        )
    ]
    verdict = {"points": [True], "outdated": [False], "invented": False}
    judged = [
        {"question": "q", "mode": mode, "repeat": 0, "verdict": verdict | {"points": [right]}}
        | {"input_tokens": 5, "output_tokens": 1}
        for mode, right in (("l2_l3", True), ("l2_l3_tools", True), ("tools", False))
    ]
    report = render(config, users, [], [], answers, judged, [])
    assert "| 测试集 | L2 + L3，可再查 | 1 | 100.0%（1/1）" in report
    assert "| 测试集 | 只给目录，自己查 | 1 | 0.0%（0/1）" in report
    assert "无记忆" not in report
    assert "都不给工具" not in report
    assert (
        "- 只给目录，自己查：查了记忆的回答占 100.0%，共 `search_memory` 2 次、"
        "`read_memory` 1 次，每个回答平均请求模型 3.0 次。"
    ) in report
    assert "## 只给目录，自己查 答错的题\n\n| 题 |" in report
    assert "## L2 + L3，可再查 答错的题\n\n没有。" in report

    # The first run was judged without the dates.
    assert "“编造”一列对会查记忆的两组不利" not in report
    blind = config | {"prompts_sha256": config["prompts_sha256"] | {"judge": _WITHOUT_DATES}}
    report = render(blind, users, [], [], answers, judged, [])
    assert "“编造”一列对会查记忆的两组不利" in report
    config["models"]["judge"] = "other"
    assert "同一个模型。**" not in render(config, users, [], [], answers, judged, [])
    # The risk is in the report whenever the two are the same.
    config["models"]["judge"] = "m"
    said = render(config, users, [], [], answers, judged, [])
    assert "回答和评分是同一个模型。**" in said
    assert "只用于这次实验内部的组间对照" in said
    assert "可以互相比较" not in said

    common.append(tmp_path / "answers.jsonl", answers[0])
    with pytest.raises(ValueError, match="other groups"):
        e2.choose_modes(tmp_path, e2.BASIC)


@pytest.fixture
def runs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """The models have the same name, and nobody is asked."""
    monkeypatch.setattr(e2, "RUNS", tmp_path)
    monkeypatch.setattr(e2, "chat_gateway", lambda *_: SimpleNamespace(model="m"))
    return tmp_path


def answered_run(runs: Path, name: str) -> Path:
    folder = runs / f"e2-{name}"
    e2.record(folder, embedding="e", memory="m", answer="m")
    (folder / "answers.jsonl").touch()
    return folder


def judging(name: str, *more: str) -> int:
    return e2.main(["judge", "--run", name, *more])


def test_the_same_model_judges_only_if_asked_to(
    runs: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    one, two = answered_run(runs, "one"), answered_run(runs, "two")
    before = (one / "config.json").read_bytes()
    assert judging("one") == 1
    assert "another model" in capsys.readouterr().err
    assert (one / "config.json").read_bytes() == before

    assert judging("one", "--same-judge") == 0
    config = json.loads((one / "config.json").read_text())
    assert (config["same_judge"], config["models"]["judge"]) == (True, "m")
    # This run goes on without being asked again. Another one is not allowed it.
    assert judging("one") == 0
    e2.record(one, answer="m")
    assert json.loads((one / "config.json").read_text()) == config
    assert judging("two") == 1
    assert (two / "config.json").read_bytes() == before.replace(
        json.loads(before)["started"].encode(),
        json.loads((two / "config.json").read_text())["started"].encode(),
    )


@pytest.mark.parametrize("wrong", ["prompts_sha256", "recall", "judge", "thinking"])
def test_what_is_refused_leaves_no_permission(
    runs: Path, monkeypatch: pytest.MonkeyPatch, wrong: str
) -> None:
    folder = answered_run(runs, "one")
    config = json.loads((folder / "config.json").read_text())
    match wrong:
        case "judge":
            config["models"]["judge"] = "other"
        case "thinking":
            config["models"]["answer_thinking"] = "on"
        case _:
            config[wrong] = {}
    (folder / "config.json").write_text(json.dumps(config))
    before = (folder / "config.json").read_bytes()
    if wrong == "thinking":  # only looked at by the steps that answer
        with pytest.raises(ValueError, match="THINKING"):
            e2.record(folder, same_judge=True, answer="m")
    else:
        assert judging("one", "--same-judge") == 1
    assert (folder / "config.json").read_bytes() == before
    assert [path.name for path in folder.iterdir() if path.name.endswith(".new")] == []


def test_another_judge_needs_no_permission(runs: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    folder = answered_run(runs, "one")
    monkeypatch.setattr(e2, "chat_gateway", lambda *_: SimpleNamespace(model="j"))
    assert judging("one", "--same-judge") == 0
    assert "same_judge" not in json.loads((folder / "config.json").read_text())


@pytest.mark.parametrize("more", [(), ("--same-judge",)])
def test_a_run_that_is_not_there(
    runs: Path, capsys: pytest.CaptureFixture[str], more: tuple[str, ...]
) -> None:
    assert judging("nope", *more) == 1
    assert "there are no answers of a run 'nope' to judge" in capsys.readouterr().err
    assert not (runs / "e2-nope").exists()


def test_the_other_evaluations_never_allow_it(tmp_path: Path) -> None:
    """Not even if their file says so."""
    e1.record(tmp_path, embedding="e", answer="m")
    path = tmp_path / "config.json"
    path.write_text(json.dumps(json.loads(path.read_text()) | {"same_judge": True}))
    before = path.read_bytes()
    with pytest.raises(ValueError, match="another model"):
        e1.record(tmp_path, judge="m")
    assert path.read_bytes() == before


def test_the_judge_knows_the_dates() -> None:
    user = next(user for user in e2.load_users() if len(user.sessions) > 1)
    asked = e2._case(user, e2.load_now(), user.questions[0], "A")
    days = [(e2.load_now() - timedelta(days=s.days_ago)).date() for s in user.sessions]
    places = [asked.index(f"[{day}]\nuser: ") for day in days]
    assert places == sorted(places)
    assert f"Today:\n{e2.load_now().date()}" in asked


def judged_without_dates(runs: Path) -> Path:
    folder = answered_run(runs, "one")
    assert judging("one", "--same-judge") == 0
    config = json.loads((folder / "config.json").read_text())
    config["prompts_sha256"]["judge"] = _WITHOUT_DATES
    (folder / "config.json").write_text(json.dumps(config))
    common.append(folder / "judgements.jsonl", {"verdict": None})
    return folder


def test_judged_again(runs: Path, capsys: pytest.CaptureFixture[str]) -> None:
    folder = judged_without_dates(runs)
    before = (folder / "config.json").read_bytes()
    assert judging("one") == 1  # not by itself
    assert "prompts_sha256" in capsys.readouterr().err
    assert judging("one", "--again", "--split", "test") == 1
    assert (folder / "config.json").read_bytes() == before

    assert judging("one", "--again") == 0
    config = json.loads((folder / "config.json").read_text())
    assert config["prompts_sha256"]["judge"] != _WITHOUT_DATES
    assert config["prompts_sha256"]["answer"] == json.loads(before)["prompts_sha256"]["answer"]
    kept = {"judge": "m", "prompt": _WITHOUT_DATES, "file": "judgements-1.jsonl"}
    assert (config["judged_before"], config["same_judge"]) == ([kept], True)
    assert common.read(folder / "judgements-1.jsonl") == [{"verdict": None}]
    assert common.read(folder / "judgements.jsonl") == []
    report = render(config, [], [], [], [], [], [])
    assert "**评分重做过。** 之前由 `m` 评过一次" in report
    assert "看不到会话日期" in report

    # It goes on without asking, but not once more for a better number.
    common.append(folder / "judgements.jsonl", {"verdict": None})
    assert judging("one") == 0
    assert judging("one", "--again") == 1
    assert "leave out --again" in capsys.readouterr().err
    assert json.loads((folder / "config.json").read_text()) == config
    assert len(common.read(folder / "judgements.jsonl")) == 1


@pytest.mark.parametrize("killed", [True, False])
def test_judging_again_changes_all_or_nothing(runs: Path, killed: bool) -> None:
    folder = judged_without_dates(runs)
    path = folder / "config.json"
    if killed:  # after the file was moved, before the configuration was written
        (folder / "judgements.jsonl").rename(folder / "judgements-1.jsonl")
        assert judging("one") == 1
        assert judging("one", "--again") == 0
        [kept] = json.loads(path.read_text())["judged_before"]
        assert kept["file"] == "judgements-1.jsonl"
    else:
        path.write_text(json.dumps(json.loads(path.read_text()) | {"recall": {}}))
        before = path.read_bytes()
        assert judging("one", "--again") == 1
        assert path.read_bytes() == before
        assert not (folder / "judgements-1.jsonl").exists()
    assert (folder / "judgements.jsonl").exists() is not killed


def change(folder: Path, **more: Any) -> bytes:
    """The configuration as an older version, or another run, would have written it."""
    path = folder / "config.json"
    path.write_text(json.dumps(json.loads(path.read_text()) | more))
    return path.read_bytes()


def old_prompt(folder: Path, name: str = "judge") -> dict[str, str]:
    prompts: dict[str, str] = json.loads((folder / "config.json").read_text())["prompts_sha256"]
    return prompts | {name: _WITHOUT_DATES}


def test_an_old_run_that_nobody_has_judged(runs: Path) -> None:
    """Its answers do not depend on the prompt of the judge."""
    folder = answered_run(runs, "one")
    before = json.loads((folder / "config.json").read_text())
    unchanged = change(folder, prompts_sha256=old_prompt(folder))
    assert judging("one") == 1  # it is still the same model
    assert (folder / "config.json").read_bytes() == unchanged

    assert judging("one", "--same-judge") == 0
    after = json.loads((folder / "config.json").read_text())
    assert after["prompts_sha256"] == before["prompts_sha256"]
    assert "judged_before" not in after

    # The judge was named, but killed before it had judged anything.
    change(folder, prompts_sha256=old_prompt(folder))
    e2.record(folder, answer="m")  # nor does it matter for the answers that are missing
    assert json.loads((folder / "config.json").read_text()) == after
    change(folder, prompts_sha256=old_prompt(folder))
    assert judging("one") == 0
    assert json.loads((folder / "config.json").read_text()) == after


@pytest.mark.parametrize("wrong", ["answer prompt", "dataset", "recall", "judge", "judged"])
def test_only_the_prompt_of_the_judge_may_change(runs: Path, wrong: str) -> None:
    folder = answered_run(runs, "one")
    prompts = old_prompt(folder)
    models = json.loads((folder / "config.json").read_text())["models"]
    changes: dict[str, dict[str, Any]] = {
        "answer prompt": {"prompts_sha256": prompts | {"answer": "x"}},
        "dataset": {"dataset": {}},
        "recall": {"recall": {}},
        "judge": {"models": models | {"judge": "other"}},
        "judged": {},
    }
    before = change(folder, **({"prompts_sha256": prompts} | changes[wrong]))
    if wrong == "judged":
        common.append(folder / "judgements.jsonl", {"verdict": None})
    assert judging("one", "--same-judge") == 1
    assert (folder / "config.json").read_bytes() == before


def test_killed_while_another_judge_takes_over(
    runs: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """The old judge must not begin anew: then nobody could go on with the new one."""

    def use(model: str) -> None:
        monkeypatch.setattr(e2, "chat_gateway", lambda *_: SimpleNamespace(model=model))

    folder = answered_run(runs, "one")
    use("a")
    assert judging("one") == 0
    common.append(folder / "judgements.jsonl", {"verdict": None})
    before = (folder / "config.json").read_bytes()

    def killed(*_: Any) -> None:
        raise KeyboardInterrupt

    use("b")
    with monkeypatch.context() as patch:
        patch.setattr(common, "write_config", killed)
        with pytest.raises(KeyboardInterrupt):
            judging("one", "--again")
    assert not (folder / "judgements.jsonl").exists()
    names = sorted(path.name for path in folder.iterdir())

    for model in ("a", "b"):
        use(model)
        assert judging("one") == 1
        assert "judge --again" in capsys.readouterr().err
    use("a")  # it has judged this already
    assert judging("one", "--again") == 1
    assert "judgements-1.jsonl" in capsys.readouterr().err
    with pytest.raises(ValueError, match="judge --again"):
        e2.record(folder, answer="m")
    assert e2.main(["report", "--run", "one"]) == 1  # it would be one without any judgements
    assert (folder / "config.json").read_bytes() == before
    assert sorted(path.name for path in folder.iterdir()) == names

    use("m")  # still not the one that has answered, unless it is allowed
    assert judging("one", "--again") == 1
    assert (folder / "config.json").read_bytes() == before
    use("b")
    assert judging("one", "--again") == 0
    config = json.loads((folder / "config.json").read_text())
    assert config["models"]["judge"] == "b"
    assert [(row["judge"], row["file"]) for row in config["judged_before"]] == [
        ("a", "judgements-1.jsonl")
    ]
    assert common.read(folder / "judgements-1.jsonl") == [{"verdict": None}]
    assert judging("one") == 0
