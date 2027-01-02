from __future__ import annotations

from polaris.core.journal import content_hash, run_input_hash
from polaris.core.messages import (
    AssistantMessage,
    Message,
    SystemMessage,
    ToolCall,
    ToolMessage,
    UserMessage,
)


def test_content_hash_ignores_key_order_but_not_values() -> None:
    assert content_hash({"a": 1, "b": [1, 2]}) == content_hash({"b": [1, 2], "a": 1})
    assert content_hash({"a": [1, 2]}) != content_hash({"a": [2, 1]})
    assert content_hash({"a": 1}) != content_hash({"a": "1"})


def test_content_hash_is_the_documented_format() -> None:
    # SHA-256 of {"a":"树","b":1} in UTF-8. Stored hashes depend on it: never change it.
    assert content_hash({"b": 1, "a": "树"}) == (
        "1bdbc61118fa70d36db59b6fb8fa76873ec8e35fd3b0efdc85df84a7a52bf606"
    )


# One message of every role. The hash is stored with runs: if this test fails, runs
# created before the change can no longer be found by their input.
EVERY_ROLE: list[Message] = [
    SystemMessage(content="Be brief."),
    UserMessage(content="B+ 树"),
    AssistantMessage(
        content="hm",
        tool_calls=(
            ToolCall(id="c1", name="look", arguments={"q": "x", "n": 1.5}),
            ToolCall(id="c2", name="look", invalid_arguments="{"),
        ),
    ),
    ToolMessage(tool_call_id="c1", name="look", content="ok"),
    ToolMessage(tool_call_id="c2", name="look", content="bad", is_error=True),
    AssistantMessage(content="done"),
]


def test_the_input_hash_of_every_message_type_is_pinned() -> None:
    assert (
        run_input_hash("kevin", EVERY_ROLE)
        == "ab04974072c2b5c1589ff7ef893d31437ea448a8065f3af5300ae9f90f17071b"
    )


def test_the_input_hash_ignores_fields_at_their_default() -> None:
    class LaterUserMessage(UserMessage):
        added_later: str | None = None

    old = run_input_hash("kevin", [UserMessage(content="x")])
    assert run_input_hash("kevin", [LaterUserMessage(content="x")]) == old
    assert run_input_hash("kevin", [LaterUserMessage(content="x", added_later="y")]) != old
    # The role is a default too, but it must count.
    assert run_input_hash("kevin", [SystemMessage(content="x")]) != old
