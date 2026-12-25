from __future__ import annotations

from polaris.core.journal import content_hash


def test_content_hash_ignores_key_order_but_not_values() -> None:
    assert content_hash({"a": 1, "b": [1, 2]}) == content_hash({"b": [1, 2], "a": 1})
    assert content_hash({"a": [1, 2]}) != content_hash({"a": [2, 1]})
    assert content_hash({"a": 1}) != content_hash({"a": "1"})


def test_content_hash_is_the_documented_format() -> None:
    # SHA-256 of {"a":"树","b":1} in UTF-8. Stored hashes depend on it: never change it.
    assert content_hash({"b": 1, "a": "树"}) == (
        "1bdbc61118fa70d36db59b6fb8fa76873ec8e35fd3b0efdc85df84a7a52bf606"
    )
