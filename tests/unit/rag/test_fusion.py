from __future__ import annotations

import pytest

from polaris.rag.fusion import fuse


def test_by_hand() -> None:
    found = fuse([["a", "b", "c"], ["c", "d"]])
    assert [item for item, _ in found] == ["c", "a", "b", "d"]
    assert [score for _, score in found] == pytest.approx([1 / 63 + 1 / 61, 1 / 61, 1 / 62, 1 / 62])


def test_both_searches_beat_one() -> None:
    first, second = ["x", *"abcdefgh"], ["y", *"hgfedcba"]
    assert {item for item, _ in fuse([first, second])[:8]} == set("abcdefgh")


def test_ties() -> None:
    # The same score: the first ranking first.
    assert [item for item, _ in fuse([["a", "b"], ["c", "d"]])] == ["a", "c", "b", "d"]
    assert [item for item, _ in fuse([["b", "a"], ["a", "b"]])] == ["b", "a"]


def test_edges() -> None:
    assert fuse([]) == []
    assert fuse([[], ["a"]]) == [("a", 1 / 61)]
    assert fuse([["a", "a", "b"]]) == [("a", 1 / 61), ("b", 1 / 62)]
    assert fuse([["a"]], k=0) == [("a", 1.0)]
