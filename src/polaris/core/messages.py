"""Conversation messages, tool calls and tool results (Plan.md §6, T1.1).

Messages form a discriminated union on ``role`` so a list of mixed messages
round-trips through JSON (the execution journal) without losing its types.
"""

from __future__ import annotations

from typing import Annotated, Literal

from pydantic import Field, JsonValue, TypeAdapter, model_validator

from polaris.core._base import DomainModel

# OpenAI-compatible providers (Qwen, DeepSeek) accept this tool-name pattern.
TOOL_NAME_PATTERN = r"^[A-Za-z0-9_-]{1,64}$"
# Stands in for a requested name that breaks the pattern. No tool may use it, so
# the executor answers "unknown tool" and the history stays valid for providers.
INVALID_TOOL_NAME = "invalid_tool_name"


class ToolCall(DomainModel):
    """A complete tool call requested by the model."""

    id: str = Field(min_length=1)
    name: str = Field(pattern=TOOL_NAME_PATTERN)
    arguments: dict[str, JsonValue] = Field(default_factory=dict)
    # Raw argument text when it was not a JSON object. The executor rejects such
    # a call and tells the model why; ``arguments`` is then empty.
    invalid_arguments: str | None = None

    @model_validator(mode="after")
    def _check(self) -> ToolCall:
        if self.invalid_arguments is not None and self.arguments:
            raise ValueError("a call with invalid_arguments cannot also have arguments")
        return self


class SystemMessage(DomainModel):
    role: Literal["system"] = "system"
    content: str


class UserMessage(DomainModel):
    role: Literal["user"] = "user"
    content: str


class AssistantMessage(DomainModel):
    role: Literal["assistant"] = "assistant"
    content: str = ""
    tool_calls: tuple[ToolCall, ...] = ()

    @model_validator(mode="after")
    def _check(self) -> AssistantMessage:
        if not self.content and not self.tool_calls:
            raise ValueError("assistant message needs content or tool calls")
        ids = [call.id for call in self.tool_calls]
        if len(ids) != len(set(ids)):
            raise ValueError("tool call ids must be unique within a message")
        return self


class ToolMessage(DomainModel):
    """The result of one tool call, as shown to the model."""

    role: Literal["tool"] = "tool"
    tool_call_id: str = Field(min_length=1)
    name: str = Field(pattern=TOOL_NAME_PATTERN)
    content: str
    is_error: bool = False


Message = Annotated[
    SystemMessage | UserMessage | AssistantMessage | ToolMessage,
    Field(discriminator="role"),
]
MESSAGE_LIST = TypeAdapter(list[Message])


class ToolResult(DomainModel):
    """What a tool execution produced.

    ``content`` is the text the model sees. ``data`` is optional structured
    output for programs (tests, workflows). ``denied`` means the permission
    check or the user refused the call; the tool never ran.
    """

    call_id: str = Field(min_length=1)
    name: str = Field(pattern=TOOL_NAME_PATTERN)
    status: Literal["ok", "error", "denied"]
    content: str
    data: JsonValue = None
    truncated: bool = False
    tainted: bool = False  # it has untrusted text, although its tool usually has none
    # The whole text, if ``content`` is only a part of it. The journal stores it on its own;
    # it must not get into the events, so it is never part of the JSON.
    full_content: str | None = Field(default=None, exclude=True, repr=False)
    error_code: str | None = None

    @model_validator(mode="after")
    def _check(self) -> ToolResult:
        if self.status == "error" and not self.error_code:
            raise ValueError("error results need an error_code")
        if self.status != "error" and self.error_code is not None:
            raise ValueError("error_code is only allowed on error results")
        return self

    def to_message(self) -> ToolMessage:
        return ToolMessage(
            tool_call_id=self.call_id,
            name=self.name,
            content=self.content,
            is_error=self.status != "ok",
        )
