"""The parts of the E1 evaluation that decide its numbers (T2.7)."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import pytest

from eval import common, e1
from eval.report import render
from polaris.model.connect import provider_for
from polaris.model.openai_compat import OpenAICompatProvider, ProviderConfig

QUESTIONS = [
    {"id": id_, "split": split, "answerable": answerable, "category": "mysql", "question": "Q?"}
    for id_, split, answerable in [("a", "test", True), ("b", "test", True), ("u", "test", False)]
]
CONFIG: dict[str, Any] = {
    "started": "2026-12-26T00:00:00+00:00",
    "git_sha": "a" * 40,
    "git_changes": False,
    "uv_lock_sha256": "b" * 64,
    "dataset": {
        "version": "e1-v1",
        "corpus": "https://example.com/notes",
        "corpus_folder": "notes",
        "corpus_commit": "c" * 40,
        "questions_sha256": "d" * 64,
    },
    "prompts_sha256": {"answer": "e" * 64, "judge": "f" * 64},
    "search": {
        "chunk_chars": 1000,
        "overlap_chars": 120,
        "candidates": 20,
        "rrf_k": 60,
        "passages_in_prompt": 5,
    },
    "temperature": 0,
    "models": {"embedding": "m@1024"},
}


@pytest.fixture(autouse=True)
def nothing_about_thinking(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("POLARIS_QWEN_THINKING", raising=False)


def searched(id_: str, mode: str, rank: int | None) -> dict[str, Any]:
    return {"question": id_, "mode": mode, "rank": rank, "seconds": 0.01, "hits": []}


def answered(id_: str, mode: str, repeat: int = 0, **marks: str) -> dict[str, Any]:
    return {
        "question": id_,
        "mode": mode,
        "repeat": repeat,
        "finish": "stop",
        "citations": marks,
        "input_tokens": 100,
        "output_tokens": 10,
        "seconds": 1.0,
    }


def judged(
    id_: str, mode: str, points: list[bool], repeat: int = 0, **changes: Any
) -> dict[str, Any]:
    verdict = {"points": points, "wrong": False, "declined": False, "citations": {}} | changes
    row = {"question": id_, "mode": mode, "repeat": repeat, "verdict": verdict}
    return row | {"input_tokens": 50, "output_tokens": 5}


def row_of(report: str, *starts: str) -> list[str]:
    """The cells of the first table row that begins with these."""
    for line in report.splitlines():
        cells = [cell.strip() for cell in line.strip("|").split("|")]
        if cells[: len(starts)] == list(starts):
            return cells[len(starts) :]
    raise AssertionError(f"no row {starts}")


def test_the_dataset() -> None:
    questions = e1.load_questions()
    answerable = [q for q in questions if q.answerable]
    assert len(answerable) == 60
    assert len({q.id for q in questions}) == len(questions)
    assert all(q.evidence and q.sources and q.key_points for q in answerable)
    assert not any(q.evidence or q.sources for q in questions if not q.answerable)
    names = {
        line.split("  ")[1] for line in (e1.DATASET / "corpus.sha256").read_text().splitlines()
    }
    assert {source.removeprefix("notes/") for q in answerable for source in q.sources} <= names


def test_a_changed_dataset_or_corpus_is_refused(tmp_path: Path) -> None:
    data = b'{"id": "x"}\n'
    (tmp_path / "questions.jsonl").write_bytes(data)
    (tmp_path / "dataset.json").write_text(json.dumps({"questions_sha256": "0" * 64}))
    with pytest.raises(ValueError, match="new version"):
        e1.load_questions(tmp_path)
    (tmp_path / "corpus.sha256").write_text(f"{common.sha256(data)}  a/b.md\n")
    with pytest.raises(ValueError, match=r"a/b\.md"):
        e1.load_corpus(tmp_path / "notes", tmp_path)
    (tmp_path / "notes" / "a").mkdir(parents=True)
    (tmp_path / "notes" / "a" / "b.md").write_bytes(data)
    assert e1.load_corpus(tmp_path / "notes", tmp_path) == {"a/b.md": data}


def test_rank_of() -> None:
    assert e1.rank_of(["x", "y"], ["a", "by", "x"]) == 2
    assert e1.rank_of(["x"], ["a"]) is None
    assert e1.rank_of([], ["a"]) is None


@pytest.mark.parametrize(
    ("text", "good"),
    [
        ('{"points": [true, false], "wrong": false, "declined": false, "citations": {}}', True),
        ('```json\n{"points": [true, true], "wrong": false, "declined": false, '
         '"citations": {}}\n```', True),
        ('{"points": [true], "wrong": false, "declined": false, "citations": {}}', False),
        ('{"points": [true, true], "wrong": false, "declined": false, '
         '"citations": {"c1": true}}', False),
        ('{"points": [true, true]}', False),
        ("Both points are there.", False),
    ],
)  # fmt: skip
def test_parse_verdict(text: str, good: bool) -> None:
    question = next(q for q in e1.load_questions() if len(q.key_points) == 2)
    assert (e1.parse_verdict(text, question, set()) is not None) is good


def test_the_report_counts_searches() -> None:
    rows = [
        searched("a", "keyword", 1),
        searched("b", "keyword", None),
        searched("a", "hybrid", 2),
        searched("b", "hybrid", 6),
        searched("u", "keyword", None),  # it has no right passage, so it does not count
    ]
    report = render(CONFIG, QUESTIONS, rows, [], [], [])
    assert row_of(report, "测试集", "仅关键词")[:5] == ["2", "50.0%", "50.0%", "50.0%", "0.500"]
    assert row_of(report, "测试集", "混合")[:5] == ["2", "0.0%", "50.0%", "50.0%", "0.333"]
    assert row_of(report, "混合 对 仅关键词") == ["1", "0", "0", "1"]
    assert row_of(report, "MySQL") == ["2", "1/2", "未测", "1/2"]
    assert "- b Q?（第 6 段）" in report


def test_the_report_counts_answers() -> None:
    answers = [
        answered("a", "hybrid", c1="valid", c2="unknown"),
        answered("b", "hybrid"),
        answered("u", "hybrid"),
        answered("a", "hybrid", 1, c1="valid"),
        answered("b", "hybrid", 1, c1="valid"),
        answered("u", "hybrid", 1),
    ]
    judgements = [
        judged("a", "hybrid", [True, True], citations={"c1": True}),
        judged("b", "hybrid", [True, False]),
        judged("u", "hybrid", [True], declined=True),
        judged("a", "hybrid", [True, True], 1, citations={"c1": False}),
        judged("b", "hybrid", [True, True], 1, wrong=True),
        {**judged("u", "hybrid", [True], 1), "verdict": None},
    ]
    human = [
        {"question": "a", "mode": "hybrid", "repeat": 0, "right": True},
        {"question": "b", "mode": "hybrid", "repeat": 0, "right": True},
    ]
    report = render(CONFIG, QUESTIONS, [], answers, judgements, human)
    assert row_of(report, "测试集", "混合") == [
        "3",
        "50.0%（50.0%–50.0%）",  # right
        "87.5%（75.0%–100.0%）",  # points
        "25.0%（0.0%–50.0%）",  # wrong
        "75.0%（50.0%–100.0%）",  # marks that are valid
        "50.0%（0.0%–100.0%）",  # and support the statement
        "25.0%（0.0%–50.0%）",  # without a mark
        "0.0%（0.0%–0.0%）",  # declined although there is an answer
        "100.0%（1/1）",  # declined because there is none
    ]
    assert "有 1 个回答没有可用的评分" in report
    assert "复核了 2 个回答，1 个和评分模型一致" in report
    assert "评分模型判错而人判对 1 个" in report


def test_what_was_not_run_is_said() -> None:
    report = render(CONFIG, QUESTIONS, [], [], [], [])
    assert report.count("\n未测\n") == 2
    assert "还没有验证" in report


def test_the_models_are_those_of_polaris_but_the_judge_is_another(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    for name in [name for name in os.environ if name.startswith(("POLARIS_", "DASHSCOPE_"))]:
        monkeypatch.delenv(name)
    env = {
        "POLARIS_PROVIDER": "qwen",
        "POLARIS_QWEN_MODEL": "answers",
        "DASHSCOPE_API_KEY": "k",
        "DASHSCOPE_BASE_URL": "http://hosted.test/v1",
        "POLARIS_EMBEDDING_PROVIDER": "ollama",
    }
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    assert common.embedding_gateway(cached=False).model == "ollama/qwen3-embedding:8b@1024"
    assert common.chat_gateway().model == "answers"
    with pytest.raises(ValueError, match="POLARIS_JUDGE_MODEL"):
        common.chat_gateway("POLARIS_JUDGE_MODEL")
    monkeypatch.setenv("POLARIS_JUDGE_MODEL", "judge")
    assert common.chat_gateway("POLARIS_JUDGE_MODEL").model == "judge"


def test_results_are_read_as_they_were_written(tmp_path: Path) -> None:
    rows = [{"answer": "a\u2028b\u0085c\nd"}, {"answer": ""}]
    for row in rows:
        common.append(tmp_path / "x.jsonl", row)
    assert common.read(tmp_path / "x.jsonl") == rows


def test_changes_that_come_during_a_run_are_recorded(tmp_path: Path) -> None:
    clean = {"models": {"answer": "a"}, "git_sha": "x", "git_changes": False}
    for changes, expected in ((False, False), (True, True), (False, True)):
        common.record(tmp_path, {**clean, "git_changes": changes})
        saved = json.loads((tmp_path / "config.json").read_text())
        assert saved["git_changes"] is expected


def test_a_run_does_not_mix_thinking(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    index = {"chunks": 1, "chunks_sha256": "x"}
    monkeypatch.setenv("POLARIS_PROVIDER", "qwen")
    e1.record(tmp_path, index, embedding="e", answer="a")
    monkeypatch.setenv("POLARIS_QWEN_THINKING", "off")
    e1.record(tmp_path, judge="b")  # does not concern the judge
    with pytest.raises(ValueError, match="POLARIS_QWEN_THINKING"):
        e1.record(tmp_path, index, embedding="e", answer="a")
    e1.record(tmp_path / "off", index, embedding="e", answer="a")
    models = json.loads((tmp_path / "off" / "config.json").read_text())["models"]
    assert models == {"embedding": "e", "answer": "a", "answer_thinking": "off"}
    monkeypatch.setenv("POLARIS_QWEN_THINKING", "on")
    with pytest.raises(ValueError, match="POLARIS_QWEN_THINKING=off"):
        e1.record(tmp_path / "off", index, embedding="e", answer="a")


def test_the_judge_is_not_told_how_to_think(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in ("DASHSCOPE_BASE_URL", "DASHSCOPE_API_KEY", "POLARIS_QWEN_MODEL"):
        monkeypatch.setenv(name, "https://ws.example")
    monkeypatch.setenv("POLARIS_PROVIDER", "qwen")
    monkeypatch.setenv("POLARIS_JUDGE_MODEL", "judge")
    monkeypatch.setenv("POLARIS_QWEN_THINKING", "off")
    seen: list[ProviderConfig] = []

    def provider(config: ProviderConfig) -> OpenAICompatProvider:
        seen.append(config)
        return provider_for(config)

    monkeypatch.setattr(common, "provider_for", provider)
    common.chat_gateway()
    common.chat_gateway("POLARIS_JUDGE_MODEL")
    assert [config.thinking for config in seen] == [False, None]


def test_a_run_does_not_mix_settings(tmp_path: Path) -> None:
    index = {"chunks": 1, "chunks_sha256": "x"}
    e1.record(tmp_path, index, embedding="e", answer="a")
    e1.record(tmp_path, index, embedding="e", answer="a")
    with pytest.raises(ValueError, match="index"):
        e1.record(tmp_path, {**index, "chunks_sha256": "y"}, embedding="e")
    with pytest.raises(ValueError, match="another embedding model"):
        e1.record(tmp_path, index, embedding="f")
    with pytest.raises(ValueError, match="judge must be another"):
        e1.record(tmp_path, judge="a")
    e1.record(tmp_path, judge="b")
    config = json.loads((tmp_path / "config.json").read_text())
    assert config["models"] == {"embedding": "e", "answer": "a", "judge": "b"}
    assert config["index"] == index


def test_p95_is_not_the_slowest_of_twenty() -> None:
    rows = [searched("a", "hybrid", 1) | {"seconds": n / 100} for n in range(1, 21)]
    report = render(CONFIG, QUESTIONS, rows, [], [], [])
    assert row_of(report, "测试集", "混合")[-1] == "190 ms"
