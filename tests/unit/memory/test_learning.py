from __future__ import annotations

import json

import pytest

from polaris.memory.kinds import FactKind
from polaris.memory.learning import (
    MAX_CANDIDATES,
    Action,
    Candidate,
    read_candidates,
    read_decisions,
)

GO = {"kind": "preference", "content": "likes Go"}


@pytest.mark.parametrize("wrap", ["{}", "```json\n{}\n```", "```\n{}\n```", "\n {} \n"])
def test_candidates(wrap: str) -> None:
    text = json.dumps([GO, {**GO, "content": "Likes Go."}, {**GO, "ended": True, "why": "x"}])
    found = read_candidates(wrap.replace("{}", text))
    assert [(item.content, item.ended) for item in found] == [
        ("Likes Go.", False),  # the same as the first
        ("likes Go", True),
    ]
    assert read_candidates(wrap.replace("{}", "[]")) == []


def test_no_more_than_ten_candidates() -> None:
    many = [{**GO, "content": f"likes {number}"} for number in range(30)]
    assert len(read_candidates(json.dumps(many))) == MAX_CANDIDATES


@pytest.mark.parametrize(
    "item",
    [
        {"kind": "rule", "content": "x"},
        {"kind": "weak", "content": " "},
        {"kind": "weak", "content": "x" * 1001},
        {"kind": "weak"},
        "likes Go",
    ],
)
def test_invented_candidates(item: object) -> None:
    with pytest.raises(ValueError):
        read_candidates(json.dumps([GO, item]))
    for text in ("There are none.", '{"facts": []}', '[{"kind": "weak"'):
        with pytest.raises(ValueError):
            read_candidates(text)


def test_decisions() -> None:
    now = Candidate(kind=FactKind.WEAK, content="a")
    past = Candidate(kind=FactKind.WEAK, content="b", ended=True)

    def read(*answer: tuple[int, str, int | None]) -> list[tuple[Action, int | None]]:
        items = [{"candidate": c, "action": a, "fact": f} for c, a, f in answer]
        return read_decisions(json.dumps(items), [(now, frozenset({1, 2})), (past, frozenset({3}))])

    assert read((2, "delete", 3), (1, "add", 7)) == [(Action.ADD, None), (Action.DELETE, 3)]
    assert read((1, "noop", 1), (2, "skip", None)) == [(Action.NOOP, 1), (Action.SKIP, None)]
    skip = (2, "skip", None)
    for answer in (
        [(1, "update", 1)],  # not all of them
        [(1, "update", 1), (1, "add", None), skip],
        [(1, "update", 1), skip, (3, "add", None)],
        [(1, "update", 4), skip],
        [(1, "update", 3), skip],  # that one is near the other candidate
        [(1, "update", 0), skip],
        [(1, "noop", None), skip],
        [(1, "delete", 1), skip],  # that the user prefers something deletes nothing
        [(1, "add", None), (2, "add", None)],
        [(1, "merge", 1), skip],
    ):
        with pytest.raises(ValueError):
            read(*answer)


def test_no_guessing_what_a_type_means() -> None:
    past = Candidate(kind=FactKind.WEAK, content="b", ended=True)
    for answer in (
        '[{"candidate": true, "action": "delete", "fact": 1}]',
        '[{"candidate": 1, "action": "delete", "fact": true}]',
        '[{"candidate": 1, "action": "delete", "fact": "1"}]',
    ):
        with pytest.raises(ValueError):
            read_decisions(answer, [(past, frozenset({1}))])
    with pytest.raises(ValueError):
        read_candidates(json.dumps([{**GO, "ended": "yes"}]))
