from __future__ import annotations

import json

import pytest

from polaris.core.text import json_in

ANSWER = '{"findings": [{"claim": "用 {x}", "chunk": 1, "quote": "a } b"}]}'


@pytest.mark.parametrize(
    "text",
    [
        ANSWER,
        f"```json\n{ANSWER}\n```",
        f"I have enough on {{keys}}, see [c12] and [3].\n\n{ANSWER}",
        f"See [[c1]], [2024], [1, 2] and [c3, c4] for it.\n{ANSWER}",
        f"{ANSWER}\n\nThat is all: {{done}} [c1].",
        f"Here it is:\n```\n{ANSWER}\n```\nTell me if you need more.",
    ],
)
def test_the_json_is_found_with_text_around_it(text: str) -> None:
    assert json_in(text) == ANSWER


def test_a_list_and_empty_values() -> None:
    assert json_in("Nothing new: []") == "[]"
    assert json_in('Done.\n[{"a": 1}]\n') == '[{"a": 1}]'
    assert json_in("```\n{}\n```") == "{}"


@pytest.mark.parametrize(
    "text",
    [
        "I found nothing.",
        "",
        ANSWER[:-2],  # cut off: a finding in it must not pass for the answer
        'So: {"findings": [{"claim": "a"}, {"cl',
        f"[0, {ANSWER}",
        f"[true, false] {ANSWER}",
        f"{ANSWER} and {{",
        f"First: {ANSWER} But better: {ANSWER}",  # which one counts?
        "[" * 100_000,
    ],
)
def test_what_is_not_one_whole_value_stays_as_it_is(text: str) -> None:
    assert json_in(text) == text
    with pytest.raises((ValueError, RecursionError)):
        json.loads(json_in(text))
