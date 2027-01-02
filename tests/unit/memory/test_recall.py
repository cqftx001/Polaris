"""What recall chooses (T3.4)."""

from __future__ import annotations

from typing import Any
from uuid import uuid4

import pytest

from polaris.context.tokens import estimate_tokens
from polaris.memory.curator import without
from polaris.memory.recall import cut, decay, is_about, mmr, shares
from polaris.memory.rows import Hit
from polaris.rag.terms import terms


def test_an_episode_counts_half_after_thirty_days() -> None:
    assert [decay(days) for days in (0, 30, 60)] == [1, 0.5, 0.25]
    assert decay(-1) == 1  # another time zone


def test_of_those_that_say_the_same_one_is_enough() -> None:
    tea, more_tea, chess = [1.0, 0.0, 0.1], [1.0, 0.05, 0.1], [0.0, 1.0, 0.0]
    items = [(1.0, tea), (0.98, more_tea), (0.8, chess)]
    assert mmr(items, [], 2) == [0, 2]
    assert mmr(items, [], 9) == [0, 2, 1]
    # What is there already counts as well.
    assert mmr(items, [tea, None], 1) == [2]
    assert mmr([(1.0, tea), (0.98, None)], [], 2) == [0, 1]  # nobody can tell
    assert mmr([(0.02, tea), (0.01, chess)], [], 1) == [0]
    assert mmr([], [tea], 3) == []


@pytest.mark.parametrize(
    ("words", "similarity", "expected"),
    [
        ("", 0.6, True),
        ("", 0.59, False),
        ("a", 0.59, False),
        ("a b", 0.51, True),  # words in common make up for a little
        ("a b", 0.49, False),
        ("a b", None, True),
        ("a", None, False),
    ],
)
def test_what_is_about_the_question(words: str, similarity: float | None, expected: bool) -> None:
    hit: Hit[Any] = Hit(uuid4(), frozenset(words.split()), None, similarity)
    assert is_about(hit, ["a", "b", "c"], 0.6) is expected


def test_a_question_of_one_word_needs_one() -> None:
    hit: Hit[Any] = Hit(uuid4(), frozenset({"a"}), None, None)
    assert is_about(hit, ["a"], 0.6)
    assert not is_about(hit, [], 0.6)


def test_a_long_episode_is_cut() -> None:
    assert cut("short", 10) == "short"
    for text in (
        "数" * 5_000,
        "word " * 5_000,
        "a" * 4_000 + "数" * 1_000,
        "数" * 900 + "a" * 9_000,
    ):
        short = cut(text, 400)
        assert short.endswith(" [...]")
        assert estimate_tokens(short) < 410


def test_the_short_ones_leave_their_share_to_the_others() -> None:
    assert shares([], 600) == []
    assert shares([10, 20], 600) == [10, 20]
    assert shares([900, 30, 900], 600) == [285, 30, 285]
    assert shares([500] * 8, 600) == [75] * 8
    assert shares([100, 700, 250], 600) == [100, 250, 250]


def test_what_counts_as_the_new_notes() -> None:
    old = "- He likes tea.\n- He likes chess and plays every day."

    def new(answer: str) -> str:
        return without(answer, old, set(terms(old)), ["Likes tea."])

    assert new("- He likes chess.") == "- He likes chess."
    assert new(" NOTHING. ") == ""
    apology = "I am sorry, but I cannot comply with this request."
    for wrong in ("- He  likes\nTea, chess", "SAME", old, apology):
        with pytest.raises(ValueError):
            new(wrong)
    assert without("SAME", old, set(terms(old)), ["Lives in Rome"]) == old
