from __future__ import annotations

import pytest
from pydantic import ValidationError

from polaris.core.messages import (
    MESSAGE_LIST,
    AssistantMessage,
    SystemMessage,
    ToolCall,
    ToolMessage,
    ToolResult,
    UserMessage,
)


def _conversation() -> list[SystemMessage | UserMessage | AssistantMessage | ToolMessage]:
    call = ToolCall(id="call_1", name="search_notes", arguments={"q": "B+ 树", "k": 5})
    return [
        SystemMessage(content="你是学习助手"),
        UserMessage(content="讲一下 B+ 树"),
        AssistantMessage(tool_calls=(call,)),
        ToolMessage(tool_call_id="call_1", name="search_notes", content="[片段1] ..."),
        AssistantMessage(content="B+ 树的叶子节点用链表相连……"),
    ]


def test_mixed_message_list_round_trips_through_json() -> None:
    messages = _conversation()

    raw = MESSAGE_LIST.dump_json(messages)
    restored = MESSAGE_LIST.validate_json(raw)

    assert restored == messages
    assert [type(m) for m in restored] == [type(m) for m in messages]


def test_non_ascii_and_nested_arguments_survive() -> None:
    call = ToolCall(
        id="c", name="run_python", arguments={"code": "print('你好')", "opts": {"t": 1.5}}
    )
    assert ToolCall.model_validate_json(call.model_dump_json()) == call


def test_assistant_needs_content_or_tool_calls() -> None:
    with pytest.raises(ValidationError, match="content or tool calls"):
        AssistantMessage()


def test_duplicate_tool_call_ids_are_rejected() -> None:
    call = ToolCall(id="dup", name="a")
    with pytest.raises(ValidationError, match="unique"):
        AssistantMessage(tool_calls=(call, call))


@pytest.mark.parametrize("name", ["", "has space", "dot.name", "x" * 65])
def test_tool_name_must_match_provider_pattern(name: str) -> None:
    with pytest.raises(ValidationError):
        ToolCall(id="c", name=name)


def test_unknown_fields_and_wrong_role_are_rejected() -> None:
    with pytest.raises(ValidationError):
        MESSAGE_LIST.validate_python([{"role": "user", "content": "x", "extra": 1}])
    with pytest.raises(ValidationError):
        MESSAGE_LIST.validate_python([{"role": "robot", "content": "x"}])


def test_messages_are_immutable() -> None:
    msg = UserMessage(content="x")
    with pytest.raises(ValidationError):
        msg.content = "y"


def test_tool_result_round_trip_and_to_message() -> None:
    ok = ToolResult(call_id="c1", name="search_notes", status="ok", content="3 hits", data={"n": 3})
    assert ToolResult.model_validate_json(ok.model_dump_json()) == ok
    assert ok.to_message() == ToolMessage(tool_call_id="c1", name="search_notes", content="3 hits")

    denied = ToolResult(call_id="c2", name="send_x", status="denied", content="user denied")
    assert denied.to_message().is_error is True


def test_error_result_needs_error_code_and_only_errors_have_one() -> None:
    with pytest.raises(ValidationError, match="error_code"):
        ToolResult(call_id="c", name="t", status="error", content="boom")
    with pytest.raises(ValidationError, match="only allowed"):
        ToolResult(call_id="c", name="t", status="ok", content="fine", error_code="X")
    err = ToolResult(call_id="c", name="t", status="error", content="timeout", error_code="TIMEOUT")
    assert ToolResult.model_validate_json(err.model_dump_json()) == err


def test_invalid_arguments_round_trip_and_exclude_parsed_arguments() -> None:
    call = ToolCall(id="c1", name="search", invalid_arguments="{oops")
    assert ToolCall.model_validate_json(call.model_dump_json()) == call
    with pytest.raises(ValidationError):
        ToolCall(id="c1", name="search", arguments={"q": 1}, invalid_arguments="{oops")
