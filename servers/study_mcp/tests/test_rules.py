from __future__ import annotations

import ast
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from study_mcp.errors import NotApplied
from study_mcp.rules import Progress, after, next_review
from study_mcp.titles import clean_title, title_key

NOW = datetime(2026, 1, 31, 22, tzinfo=UTC)


@pytest.mark.parametrize(
    ("old", "score", "mastery", "streak"),
    [
        (None, 1.0, 1.0, 1),
        (None, 0.0, 0.0, 0),
        (None, 0.6, 0.6, 1),
        (None, 0.59, 0.59, 0),
        (Progress(0.5, 2), 1.0, 0.7, 3),
        (Progress(1.0, 5), 0.5, 0.8, 0),
    ],
)
def test_a_score_changes_the_mastery(
    old: Progress | None, score: float, mastery: float, streak: int
) -> None:
    now = after(old, score)
    assert now.mastery == pytest.approx(mastery)
    assert now.streak == streak


def test_the_intervals_grow_up_to_a_limit() -> None:
    days = [(next_review(streak, NOW) - NOW) / timedelta(days=1) for streak in range(9)]
    assert days == [1, 1, 3, 7, 15, 30, 60, 60, 60]


def test_titles_that_look_the_same_are_the_same() -> None:
    assert clean_title("  B+\n 树\u200b\x00 ") == "B+ 树"
    keys = {
        title_key(clean_title(t))
        for t in ("B+ Tree", "b+  tree", "Ｂ＋ ＴＲＥＥ", "B+\ttree\u200b")
    }
    assert len(keys) == 1
    assert title_key("100㎒") == title_key("100 mhz".replace(" ", ""))
    assert title_key("B 树") != title_key("B+ 树")


@pytest.mark.parametrize("title", ["", " \u200b\n", "x" * 201, "\ufdfa" * 200])
def test_unusable_titles(title: str) -> None:
    with pytest.raises(NotApplied) as error:
        title_key(clean_title(title))
    assert error.value.code == "INVALID_ARGUMENTS"
    assert "xx" not in str(error.value)


def test_it_does_not_import_polaris() -> None:
    for path in Path(__file__).parents[1].rglob("src/**/*.py"):
        for node in ast.walk(ast.parse(path.read_text())):
            names = [alias.name for alias in node.names] if isinstance(node, ast.Import) else []
            if isinstance(node, ast.ImportFrom):
                names = [node.module or ""]
            assert not any(name.split(".")[0] == "polaris" for name in names), path
