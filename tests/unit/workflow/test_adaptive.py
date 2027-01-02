"""Adaptive research keeps branch budgets and point numbers local to a search."""

from __future__ import annotations

import json
import time

import pytest

from polaris.core.budget import Budget
from polaris.workflow.research import (
    MAX_FINDINGS,
    Finding,
    Looked,
    Research,
    Topic,
    _allocate,
    _batch_topics,
    _read_findings,
    _split_batch,
    _version,
)


def topic(name: str, size: int) -> Topic:
    return Topic(item=name, root=name, title=name, ask=name, checks=[str(n) for n in range(size)])


def test_pairing_preserves_large_topics_and_a_fixed_token_budget() -> None:
    topics = [topic("a", 2), topic("b", 3), topic("c", 2), topic("d", 1)]
    work, members = _batch_topics(topics)
    assert [t["item"] for t in work] == ["a+c", "b", "d"]
    assert members == {"a+c": [topics[0], topics[2]]}
    assert [len(t["checks"]) for t in work] == [4, 3, 1]
    budgets = _allocate(work, Budget(max_total_tokens=9000))
    assert sum(b.max_total_tokens for b in budgets) <= 27000
    assert budgets[0].max_total_tokens > budgets[1].max_total_tokens > budgets[2].max_total_tokens
    assert _batch_topics(topics) == (work, members)


def test_batch_assigns_only_valid_numbers_even_when_both_topics_have_one_check() -> None:
    sample = Finding(claim="claim", chunk=1, quote="supporting quotation")
    unnumbered = Looked(
        run_id="id", problem="", finished=True, findings=[sample, {**sample, "point": 3}]
    )
    split = _split_batch([topic("a", 1), topic("b", 1)], unnumbered)
    assert all(not result["findings"] and not result["finished"] for result in split.values())
    assert sum(result.get("invalid_points", 0) for result in split.values()) == 2
    numbered = Looked(
        run_id="id", problem="", finished=True, findings=[{**sample, "point": i} for i in (4, 1, 3)]
    )
    parts = _split_batch([topic("a", 2), topic("b", 2)], numbered)
    assert [f["point"] for f in parts["a"]["findings"]] == [1]
    assert [f["point"] for f in parts["b"]["findings"]] == [2, 1]


def test_repeated_claims_do_not_starve_another_point_at_the_limit() -> None:
    row = {"claim": "a", "quote": "a supporting quotation", "chunk": 1}
    rows = [
        {**row, "point": True},
        *[{**row, "claim": str(i), "point": 1} for i in range(MAX_FINDINGS)],
        {**row, "point": 2},
    ]
    result = _read_findings(json.dumps({"findings": rows}), mode="adaptive", check_count=2)
    assert len(result) == MAX_FINDINGS
    assert [f["point"] for f in result[:2]] == [1, 2]
    assert result[0]["claim"] == "0"


def test_only_v2_rejects_boolean_ids_and_keeps_numeric_strings() -> None:
    sample = {"claim": "good", "quote": "supporting quotation", "chunk": "1", "point": "2"}
    rows = [
        {**sample, "claim": "bad chunk", "chunk": True},
        {**sample, "claim": "bad point", "point": True},
        sample,
    ]
    payload = json.dumps({"findings": rows})
    assert _read_findings(payload, mode="adaptive", check_count=2) == [
        {**sample, "chunk": 1, "point": 2}
    ]
    for mode in ("classic", "single", "adaptive"):
        legacy = _read_findings(payload, mode=mode)
        assert len(legacy) == 3 and legacy[0]["chunk"] == 1
        if mode == "adaptive":
            assert legacy[1]["point"] == 1
        else:
            assert all("point" not in f for f in legacy)


def test_one_broken_number_costs_only_its_own_finding() -> None:
    """From a real answer: the id of the tag instead of the number of the chunk, without quotes."""
    good = {"claim": 'she wrote "chunk": 97d3f94b, once', "chunk": 442, "quote": "a quotation"}
    bad = '{"claim": "c", "chunk": 97d3f94b, "quote": "q"}'
    text = f'```json\n{{"findings": [{json.dumps(good)}, {bad}]}}\n```'
    assert _read_findings(text) == [good]
    with pytest.raises(ValueError, match="no finding"):
        _read_findings(f'{{"findings": [{bad}]}}')
    with pytest.raises(ValueError):  # broken in another way
        _read_findings('{"findings": [{"claim": "c", "chunk": 1, "quote": "q"')


@pytest.mark.parametrize("version", [None, 2])
def test_older_checkpoints_keep_their_version(version: int | None) -> None:
    assert _version({} if version is None else {"adaptive_version": version}) == (version or 0)
    assert Research.begin("q", user_id="u", mode="adaptive")["adaptive_version"] == 3
    assert "adaptive_version" not in Research.begin("q", user_id="u")


def test_the_repair_leaves_null_alone_and_is_fast() -> None:
    good = {"claim": "c", "chunk": 1, "quote": "q", "point": None}
    bad = '{"claim": "c", "chunk": 97d3f94b, "quote": "q"}'
    text = f'{{"findings": [{json.dumps(good)}, {bad}]}}'
    kept = [{"claim": "c", "chunk": 1, "quote": "q"}]
    assert _read_findings(text, mode="adaptive", check_count=1) == kept
    began = time.monotonic()
    with pytest.raises(ValueError):
        _read_findings('{"findings": [{"chunk": ' + "a" * 50_000 + "]}")
    assert time.monotonic() - began < 1
