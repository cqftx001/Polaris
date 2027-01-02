"""The offline replay must keep retrieval rank separate from context coverage."""

from __future__ import annotations

from pathlib import Path

import pytest

from eval import replay_rerank as replay
from eval.e1 import load_questions
from polaris.rag.refine import follow_up, rewrite


def test_misses_and_window_only_evidence_do_not_inflate_direct_scores() -> None:
    a = replay.Trial(
        "a",
        "test",
        {"keyword": None, "vector": 1, "hybrid": 3, "local": 2},
        {1: (False, 20), 2: (True, 60)},
    )
    b = replay.Trial(
        "b",
        "test",
        {"keyword": 1, "vector": None, "hybrid": 1, "local": None},
        {1: (False, 0), 2: (False, 0)},
    )
    report = replay.summary([a, b])
    assert report["direct"]["local"] == {"Hit@1": 0, "Hit@3": 0.5, "Hit@5": 0.5, "MRR": 0.25}
    assert report["local_vs"]["hybrid"] == {"improved": ["a"], "regressed": ["b"]}
    assert report["local_vs"]["vector"] == {"improved": [], "regressed": ["a"]}
    assert report["local_top1_with_neighbors"][2] == {
        "covered": 1,
        "additional": ["a"],
        "mean_extra_chars": 30,
    }


def test_replay_requires_complete_unique_baselines(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(replay, "load_corpus", lambda _: {})
    row: dict[str, object] = {"mode": "hybrid", "question": "e1-001", "hits": [], "rank": None}
    monkeypatch.setattr(replay, "read", lambda _: [row, row])
    with pytest.raises(ValueError, match="duplicate"):
        replay.replay(Path(), Path())
    monkeypatch.setattr(replay, "read", lambda _: [row])
    with pytest.raises(ValueError, match="missing search record"):
        replay.replay(Path(), Path())
    row["rank"] = 2
    with pytest.raises(ValueError, match="original rank"):
        replay.replay(Path(), Path())


def test_only_default_baseline_requires_pinned_digest(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    default = tmp_path / "search.jsonl"
    default.write_bytes(b"")
    custom = tmp_path / "other.jsonl"
    custom.write_bytes(b"")
    monkeypatch.setattr(replay, "DEFAULT_SAVED", default, raising=False)
    monkeypatch.setattr(replay, "load_corpus", lambda _: {})
    with pytest.raises(ValueError, match="SHA-256"):
        replay.replay(tmp_path, default)
    with pytest.raises(ValueError, match="missing search record"):
        replay.replay(tmp_path, custom)


def test_e1_has_no_rewrite_cases() -> None:
    for q in load_questions():
        assert not follow_up(q.question)
        assert rewrite(q.question, "Redis") == q.question
