from __future__ import annotations

import pytest

from polaris.memory.facts import content_hash


@pytest.mark.parametrize(
    ("one", "other"),
    [
        ("Prefers Python", "prefers  python."),
        ("喜欢用 Python 写代码。", "喜欢用Python写代码"),
        ("喜欢（简短）的回答！", "喜欢(简短)的回答"),
        ("Ｒｅｄｉｓ 掌握得不错", "redis掌握得不错"),
    ],
)
def test_the_same_fact_written_differently(one: str, other: str) -> None:
    assert content_hash(one) == content_hash(other)


@pytest.mark.parametrize(
    ("one", "other"),
    [
        ("knows C", "knows C++"),
        ("喜欢 Java", "不喜欢 Java"),
        ("finds this now here", "finds this nowhere"),
        ("用 Python 3.1", "用 Python 31"),
    ],
)
def test_different_facts(one: str, other: str) -> None:
    assert content_hash(one) != content_hash(other)
