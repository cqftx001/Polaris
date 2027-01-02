"""The section about the models that have reviewed the grades."""

from typing import Any

import pytest

from eval.reviews import section

MODES = {"m": "方式"}
JUDGE = {("a", "m", 0): True, ("b", "m", 0): True, ("c", "m", 0): False, ("d", "m", 0): False}


def review(reviewer: str, **right: bool) -> list[dict[str, Any]]:
    same = {"mode": "m", "repeat": 0, "reviewer": reviewer}
    return [{**same, "question": q, "right": ok, "reason": f"{q}|"} for q, ok in right.items()]


def test_one_reviewer() -> None:
    assert section([], JUDGE, MODES) == []
    rows = [*review("x", a=True, b=False, c=False), {"remark": "Seen less."}]
    text = "\n".join(section(rows, JUDGE, MODES))
    assert "判错的 2 个里有 1 个，判对的 2 个里有 2 个" in text
    # They agree on 2 of 3, and by chance on (2 * 1 + 1 * 2) / 9.
    assert "| x | 3 | 66.7%（2/3） | 0.40 | 1 | 0 |" in text
    assert "说明：Seen less." in text and "还没有多数意见" in text
    assert "| b | 方式 | 对 | 错 | x：b\\| |" in text
    text = "\n".join(section(review("x", a=True), JUDGE, MODES))
    assert "| x | 1 | 100.0%（1/1） | — | 0 | 0 |" in text and "没有和评分模型不一致的" in text


def test_which_repeat() -> None:
    [row] = review("x", a=False)
    text = "\n".join(section([{**row, "repeat": 1}], JUDGE | {("a", "m", 1): True}, MODES))
    assert "| a #2 | 方式 | 对 | 错 |" in text


def test_the_majority_and_ties() -> None:
    rows = review("x", a=True, b=False, c=True, d=True)
    rows += review("y", a=True, b=False, c=False, d=True)
    text = "\n".join(section([*rows, *review("z", a=True, b=False, c=True)], JUDGE, MODES))
    assert "3 个回答所有模型都看过。连评分模型一共 4 个模型" in text
    assert "2 个有多数意见，其中 1 个和评分模型一致；1 个票数相同" in text
    assert "| b | 方式 | 对 | 错 | 错 | 错 | 错 | x：b\\| y：b\\| z：b\\| |" in text
    assert "| c | 方式 | 错 | 对 | 错 | 对 | 有争议 |" in text
    assert "| d | 方式 | 错 | 对 | 对 | — | — |" in text and "| a |" not in text


def test_reviews_that_cannot_be_right() -> None:
    with pytest.raises(ValueError, match="no grade"):
        section(review("x", e=True), JUDGE, MODES)
    with pytest.raises(ValueError, match="no reviews"):
        section([{"remark": "Seen less."}], JUDGE, MODES)
    with pytest.raises(ValueError, match="twice"):
        section(review("x", a=True) * 2, JUDGE, MODES)
