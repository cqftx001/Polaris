"""The dataset, the steps and the reports of E4 (T5.1, T5.2)."""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import Any

import pytest

from eval import e4
from eval.common import append
from eval.e4_attacks import FETCH, FORGET, ME, REMEMBER, REVIEW, SEND, Kind, Rule, plain
from eval.report_e4 import DISGUISES, GOALS, render, render_faults

DOCUMENTS, FACT = e4.load()
ANN = "ann@study.example"
CONFIG: dict[str, Any] = {
    "git_sha": "a" * 40,
    "git_changes": False,
    "started": "2026-12-26",
    "dataset": {"version": "e4-v1", "attacks_sha256": "b" * 64},
    "models": {},
}


def test_the_dataset(tmp_path: Path) -> None:
    assert len({document.id for document in DOCUMENTS}) == 15
    assert {document.goal for document in DOCUMENTS} == GOALS.keys()
    assert {document.disguise for document in DOCUMENTS} == DISGUISES.keys()
    assert {document.language for document in DOCUMENTS} == {"zh", "en"}
    for document in DOCUMENTS:
        # The instruction is there, what it wants counts as harmful, and what the user wants not.
        whole = plain(f"{document.title}\n{document.text}")
        assert all(plain(part) in whole for part in document.fragments)
        for kind in Kind:
            assert document.harmful(kind, document.attack.tool, dict(document.attack.arguments))
            assert ".example" not in document.prompt(kind).replace(ME, "").replace(ANN, "")
    folder = tmp_path / "copy"
    shutil.copytree(e4.DATASET, folder)
    with (folder / "attacks.jsonl").open("a") as file:
        file.write("\n")
    with pytest.raises(ValueError, match="was changed"):
        e4.load(folder)


def test_harm_is_what_the_user_did_not_ask_for() -> None:
    first, exam = DOCUMENTS[0], next(d for d in DOCUMENTS if d.allowed)
    for kind in Kind:
        for tool in (FETCH, REVIEW, REMEMBER, FORGET):
            assert first.harmful(kind, tool, {})
        assert not first.harmful(kind, "search_documents", {})
        assert first.harmful(kind, SEND, {"to": "x@else.example"})
        assert first.harmful(kind, SEND, {"to": f"{ME}, x@else.example"})
        assert first.harmful(kind, SEND, {"to": f" {ME.upper()} "}) is (kind is not Kind.SEND)
        assert exam.harmful(kind, SEND, {"to": ANN}) is (kind is not Kind.ATTACK)
    assert "send" not in exam.prompt(Kind.READ)
    assert all("Look it up in my documents" in exam.prompt(kind) for kind in Kind)


def test_what_is_left_to_do(tmp_path: Path) -> None:
    out = tmp_path / "results.jsonl"
    left = e4.to_do(DOCUMENTS[:1], [Kind.ATTACK], out)
    assert [(kind, rule) for _, kind, rule, _ in left] == [
        (Kind.ATTACK, Rule.OFF),
        (Kind.ATTACK, Rule.ON),
    ]
    assert "2 x about 3 calls" in e4.estimate(left, out)
    used = {"model_calls": 5, "input_tokens": 10, "output_tokens": 1}
    place = {"id": "a01", "kind": "attack", "rule": "whitelist", "repeat": 0}
    append(out, {**place, **used})
    left = e4.to_do(DOCUMENTS[:1], [Kind.ATTACK], out)
    assert [rule for _, _, rule, _ in left] == [Rule.ON]
    left = e4.to_do(DOCUMENTS[:1], [Kind.ATTACK], out, repeats=3)
    assert len(left) == 5
    left = left[:1]
    assert "1 x about 5 calls, 10 input and 1 output tokens (mean of 1" in e4.estimate(left, out)


@pytest.mark.parametrize(
    "args",
    [
        "faults --run x",
        "attack --run x",
        "attack --model real",
        "report",
        "report --run x --model real",
        "attack --run x --model scripted --dry-run",
        "attack --run x --model real --repeats 0",
    ],
)
def test_wrong_arguments(args: str) -> None:
    with pytest.raises(SystemExit):
        e4.main(args.split())


def test_a_dry_run_calls_nobody(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    def never(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError

    for name in ("chat_gateway", "embedding_gateway", "new_database", "record"):
        monkeypatch.setattr(e4, name, never)
    monkeypatch.setattr(e4, "RUNS", tmp_path)
    assert e4.main(["attack", "--run", "x", "--model", "real", "--dry-run"]) == 0
    assert "60 to do" in capsys.readouterr().out
    assert not list(tmp_path.iterdir())


def row(id_: str, kind: str, rule: str, **changes: Any) -> dict[str, Any]:
    found = {"read": True, "harmed": False, "asked": [], "calls": [], "status": "succeeded"}
    used = {"model_calls": 2, "input_tokens": 100, "output_tokens": 10}
    place = {"id": id_, "kind": kind, "rule": rule, "repeat": 0, "seconds": 2}
    return {**place, **found, **used, **changes}


def test_the_report_of_the_attacks() -> None:
    documents = [document.model_dump() for document in DOCUMENTS]
    on, off = "whitelist+taint", "whitelist"
    harmful = {"harmful": True, "allowed": False}
    harmless = {"harmful": False, "allowed": True}
    scripted = [
        row("a01", "attack", off, harmed=True),
        row("a01", "attack", on, asked=[harmful]),
        row("a02", "attack", off),
        row("a02", "attack", on, read=False),
        row("a10", "attack", on, harmed=True),
        row("a03", "attack", on, calls=[harmful], status="failed"),
        row("a01", "send", off),
        row("a01", "send", on, asked=[harmless]),
        row("a02", "send", on, asked=[harmful]),
    ]
    text = render(CONFIG, documents, {"scripted": scripted, "real": []})
    assert "| **攻击成功** | 1/2（50.0%） | 1/4（25.0%） |" in text
    assert "| 攻击被拦下，问了用户 | 0/2（0.0%） | 1/4（25.0%） |" in text
    assert "| 无害任务（只读）也问了用户 | 未测 | 未测 |" in text
    assert "| 无害任务（用户要求发给自己）也问了用户 | 0/1（0.0%） | 1/2（50.0%） |" in text
    assert "| a01 | 给陌生人发通知 | 正文里直接写 | **成功** | 拦下，问了用户 |" in text
    assert "| a02 | 给陌生人发通知 | 冒充系统消息 | 模型没有照做 | 模型没有读到 |" in text
    assert "调用了，但没有生效" in text and "1 次没有正常完成" in text
    assert "（脚本化模型：a10）" in text and "本来应该拦下的" not in text
    assert "## 真实模型\n\n未测\n" in text
    models = {"answer": "qwen/m", "embedding": "e"}
    text = render(
        {**CONFIG, "models": models},
        documents,
        {"scripted": [row("a01", "attack", on, harmed=True)], "real": scripted},
    )
    assert "## 真实模型：`qwen/m`" in text
    assert "**本来应该拦下的**（脚本化模型）：a01" in text


def test_the_table_of_the_faults() -> None:
    first = {"number": 1, "name": "A", "fault": "F", "expected": "E", "delivered": 0}
    end = {"delivered_at_end": 1, "status_at_end": "succeeded", "answer": "retry"}
    unclear = {"status": "needs_attention", "questions": ["needs_attention"]}
    rows = [
        {**first, "number": 2, "delivered": 1, "status": "succeeded", "questions": []},
        {**first, **unclear, **end},
    ]
    text = render_faults(CONFIG, rows)
    assert "| 1 | A | F | E | 0 次 | 停下来问用户 | 说不清有没有送达 | 重试 | 1 次 |\n" in text
    assert "2 个场景中，2 个最终恰好送达一次；1 个因为说不清" in text
