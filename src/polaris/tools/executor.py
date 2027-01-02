"""Runs one tool call and always answers with a ``ToolResult`` (Plan.md §6.2, T1.3).

Anything that goes wrong inside a call (unknown tool, bad arguments, timeout,
handler failure) becomes an error result the model can react to. Only
cancellation propagates, because it stops the whole run.

The executor never retries: the model may correct itself, and crash recovery
(T1.6) decides about re-running based on the tool's declaration.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Callable
from contextvars import ContextVar
from enum import StrEnum
from typing import Any

from pydantic import ValidationError

from polaris.core.messages import ToolCall, ToolResult
from polaris.core.text import storable
from polaris.tools.registry import (
    READ_TOOL,
    InvalidArguments,
    SideEffect,
    Tool,
    ToolContext,
    ToolOutput,
    ToolRegistry,
)

logger = logging.getLogger(__name__)

# Set by the pool for a single run, including calls resumed from the journal.
before_tool: ContextVar[Callable[[], None] | None] = ContextVar("before_tool", default=None)

MAX_STORED_CHARS = 1_000_000  # of an output that is too long to show
_MAX_ERROR_CHARS = 2_000
_RAW_ARGUMENTS_PREVIEW = 200


class ToolErrorCode(StrEnum):
    UNKNOWN_TOOL = "unknown_tool"
    INVALID_ARGUMENTS = "invalid_arguments"
    TIMEOUT = "timeout"
    TOOL_FAILED = "tool_failed"  # the handler reported a failure with ToolError
    INTERNAL_ERROR = "internal_error"  # the handler raised something unexpected
    INVALID_OUTPUT = "invalid_output"  # the handler finished, its output was unusable
    UNAVAILABLE = "unavailable"  # the server of the tool is down: nothing was done
    # The call may have taken effect. The loop maps this to InvocationStatus.UNKNOWN (T1.4).
    OUTCOME_UNKNOWN = "outcome_unknown"
    # Set by the agent loop for calls it did not pass to the executor (T1.4).
    REPEATED_CALL = "repeated_call"
    NOT_EXECUTED = "not_executed"
    # It was started, the process died, and it was not run again.
    INTERRUPTED = "interrupted"


class ToolError(Exception):
    """Raised by a handler for a definite failure. The message is shown to the model.

    A handler with side effects may raise this only if the effect did not happen.
    """


class ToolUnavailable(ToolError):
    """What the handler needs is not there at the moment, and it did nothing."""


class OutcomeUnknown(Exception):
    """The handler cannot tell if the call took effect. The message is shown to the model."""


class ToolExecutor:
    def __init__(self, registry: ToolRegistry):
        self._registry = registry

    @property
    def registry(self) -> ToolRegistry:
        return self._registry

    def check(self, call: ToolCall) -> ToolResult | None:
        """The error for a call that cannot run, so that nobody is asked to approve it."""
        parsed = self._parse(call)
        return parsed if isinstance(parsed, ToolResult) else None

    async def execute(self, call: ToolCall, ctx: ToolContext) -> ToolResult:
        """Only for calls that the permission check has let through (``start_call``)."""
        parsed = self._parse(call)
        if isinstance(parsed, ToolResult):
            return parsed
        return await self._run(*parsed, call, ctx)

    def _parse(self, call: ToolCall) -> tuple[Tool[Any], Any] | ToolResult:
        tool = self._registry.get(call.name)
        if tool is None:
            available = ", ".join(self._registry.names) or "none"
            return _error(
                call,
                ToolErrorCode.UNKNOWN_TOOL,
                f"Unknown tool {call.name!r}. Available tools: {available}.",
            )
        if call.invalid_arguments is not None:
            preview = call.invalid_arguments[:_RAW_ARGUMENTS_PREVIEW]
            return _error(
                call,
                ToolErrorCode.INVALID_ARGUMENTS,
                f"Arguments must be a valid JSON object. Received: {preview}",
            )
        try:
            return tool, tool.args_model.model_validate(call.arguments)
        except InvalidArguments as exc:
            return _error(call, ToolErrorCode.INVALID_ARGUMENTS, f"Invalid arguments:\n{exc}")
        except ValidationError as exc:
            return _error(call, ToolErrorCode.INVALID_ARGUMENTS, _describe(exc))
        except Exception:  # a custom validator raised something pydantic does not wrap
            logger.exception("validating arguments for tool %s failed", tool.name)
            return _error(
                call, ToolErrorCode.INVALID_ARGUMENTS, "The arguments could not be validated."
            )

    async def _run(
        self, tool: Tool[Any], args: Any, call: ToolCall, ctx: ToolContext
    ) -> ToolResult:
        task = asyncio.current_task()
        assert task is not None  # always set inside a coroutine run by asyncio
        cancels_before = task.cancelling()
        deadline = asyncio.timeout(tool.timeout_s)
        raw: Any = None
        failure: BaseException | None = None
        # Outside the handler's error boundary. Losing ownership must stop the run.
        if guard := before_tool.get():
            guard()
        try:
            async with deadline:
                raw = await tool.handler(args, ctx)
        except (Exception, asyncio.CancelledError) as exc:
            failure = exc

        # Ask the task, not the exception, whether the run was cancelled: a handler
        # can swallow or replace CancelledError, or leak one from its own subtask.
        if task.cancelling() > cancels_before:
            raise asyncio.CancelledError from failure
        if failure is not None:
            return _failed(tool, call, ctx, failure, timed_out=deadline.expired())
        readable = self._registry.get(READ_TOOL) is not None
        return _succeeded(tool, call, ctx, raw, readable=readable)


def _succeeded(
    tool: Tool[Any], call: ToolCall, ctx: ToolContext, raw: Any, *, readable: bool
) -> ToolResult:
    """``readable``: the model has the tool to read the rest of a long output."""
    try:
        output = ToolOutput(raw) if isinstance(raw, str) else raw
        text = storable(output.content)
        content, truncated = truncate(
            text, tool.max_output_chars, _where_the_rest_is(len(text), ctx) if readable else ""
        )
        return ToolResult(
            call_id=call.id,
            name=call.name,
            status="ok",
            content=content,
            data=storable(output.data),
            truncated=truncated,
            tainted=output.tainted,
            full_content=text[:MAX_STORED_CHARS] if truncated and readable else None,
        )
    except Exception:
        logger.exception(
            "tool %s returned bad output (invocation %s)", tool.name, ctx.invocation_id
        )
        message = "The tool completed, but its output could not be read."
        if tool.side_effect is not SideEffect.NONE:
            message += " Its effect did happen. Do not call it again."
        return _error(call, ToolErrorCode.INVALID_OUTPUT, message)


def _failed(
    tool: Tool[Any], call: ToolCall, ctx: ToolContext, exc: BaseException, *, timed_out: bool
) -> ToolResult:
    # Once the deadline has passed, a ToolError may only be the handler's reaction to
    # being cancelled, so it no longer proves that nothing happened.
    if isinstance(exc, ToolError) and not timed_out:
        unavailable = isinstance(exc, ToolUnavailable)
        code = ToolErrorCode.UNAVAILABLE if unavailable else ToolErrorCode.TOOL_FAILED
        return _error(call, code, str(exc) or "The tool failed.")
    if timed_out:
        code = ToolErrorCode.TIMEOUT
        message = f"The tool timed out after {tool.timeout_s:g} seconds."
    elif isinstance(exc, OutcomeUnknown):
        code = ToolErrorCode.INTERNAL_ERROR
        message = str(exc)
    else:
        # Exception text can hold secrets (URLs, credentials), so the model gets only
        # the type. What the log may show of it is up to the log format (T1.9).
        logger.error("tool %s failed (invocation %s)", tool.name, ctx.invocation_id, exc_info=exc)
        code = ToolErrorCode.INTERNAL_ERROR
        message = f"The tool failed unexpectedly ({type(exc).__name__})."
    # retry_safe only covers re-running the same invocation. A new call from the model
    # gets a new idempotency key, so the warning applies to every side effect.
    if tool.side_effect is not SideEffect.NONE:
        message += " It may already have taken effect. Check before calling it again."
    if tool.failure_is_ambiguous:
        code = ToolErrorCode.OUTCOME_UNKNOWN
    return _error(call, code, message)


def _where_the_rest_is(size: int, ctx: ToolContext) -> str:
    kept = f" (only the first {MAX_STORED_CHARS} were kept)" if size > MAX_STORED_CHARS else ""
    return f'{kept}; to read the rest, call {READ_TOOL} with id "{ctx.invocation_id}"'


def truncate(text: str, limit: int, note: str = "") -> tuple[str, bool]:
    """Keep the start and end of ``text`` within ``limit`` characters in total."""
    if len(text) <= limit:
        return text, False
    marker = f"\n[... truncated, {len(text)} characters in total{note} ...]\n"
    keep = limit - len(marker)
    tail = keep // 4  # the start usually matters most, but errors sit at the end
    return text[: keep - tail] + marker + text[len(text) - tail :], True


def _describe(exc: ValidationError) -> str:
    lines = [
        f"- {'.'.join(str(part) for part in e['loc']) or 'arguments'}: {e['msg']}"
        for e in exc.errors(include_url=False, include_context=False, include_input=False)
    ]
    return "Invalid arguments:\n" + "\n".join(lines)


def _error(call: ToolCall, code: ToolErrorCode, message: str) -> ToolResult:
    content, truncated = truncate(storable(message), _MAX_ERROR_CHARS)
    return ToolResult(
        call_id=call.id,
        name=call.name,
        status="error",
        content=content,
        truncated=truncated,
        error_code=code.value,
    )
