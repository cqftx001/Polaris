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
from enum import StrEnum
from typing import Any

from pydantic import ValidationError

from polaris.core.messages import ToolCall, ToolResult
from polaris.tools.registry import Tool, ToolContext, ToolOutput, ToolRegistry

logger = logging.getLogger(__name__)

_MAX_ERROR_CHARS = 2_000
_RAW_ARGUMENTS_PREVIEW = 200


class ToolErrorCode(StrEnum):
    UNKNOWN_TOOL = "unknown_tool"
    INVALID_ARGUMENTS = "invalid_arguments"
    TIMEOUT = "timeout"
    TOOL_FAILED = "tool_failed"  # the handler reported a failure with ToolError
    INTERNAL_ERROR = "internal_error"  # the handler raised something unexpected
    # The call may have taken effect. The store maps this to InvocationStatus.UNKNOWN (T1.5).
    OUTCOME_UNKNOWN = "outcome_unknown"


class ToolError(Exception):
    """Raised by a handler for a definite failure. The message is shown to the model.

    A handler with side effects may raise this only if the effect did not happen.
    """


class ToolExecutor:
    def __init__(self, registry: ToolRegistry):
        self._registry = registry

    async def execute(self, call: ToolCall, ctx: ToolContext) -> ToolResult:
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
            args = tool.args_model.model_validate(call.arguments)
        except ValidationError as exc:
            return _error(call, ToolErrorCode.INVALID_ARGUMENTS, _describe(exc))
        return await self._run(tool, args, call, ctx)

    async def _run(
        self, tool: Tool[Any], args: Any, call: ToolCall, ctx: ToolContext
    ) -> ToolResult:
        deadline = asyncio.timeout(tool.timeout_s)
        try:
            async with deadline:
                raw = await tool.handler(args, ctx)
            output = ToolOutput(raw) if isinstance(raw, str) else raw
            content, truncated = truncate(output.content, tool.max_output_chars)
            return ToolResult(
                call_id=call.id,
                name=call.name,
                status="ok",
                content=content,
                data=output.data,
                truncated=truncated,
            )
        except ToolError as exc:
            return _error(call, ToolErrorCode.TOOL_FAILED, str(exc) or "The tool failed.")
        except Exception as exc:
            timed_out = isinstance(exc, TimeoutError) and deadline.expired()
            if timed_out:
                code = ToolErrorCode.TIMEOUT
                message = f"The tool timed out after {tool.timeout_s:g} seconds."
            else:
                # Exception text can hold secrets (URLs, credentials), so the model
                # gets only the type. The full error goes to the log.
                logger.exception("tool %s failed (invocation %s)", tool.name, ctx.invocation_id)
                code = ToolErrorCode.INTERNAL_ERROR
                message = f"The tool failed unexpectedly ({type(exc).__name__})."
            if tool.failure_is_ambiguous:
                code = ToolErrorCode.OUTCOME_UNKNOWN
                message += " It may or may not have taken effect. Do not call it again."
            return _error(call, code, message)


def truncate(text: str, limit: int) -> tuple[str, bool]:
    """Keep the start and end of ``text`` within ``limit`` characters in total."""
    if len(text) <= limit:
        return text, False
    marker = f"\n[... truncated, {len(text)} characters in total ...]\n"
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
    content, truncated = truncate(message, _MAX_ERROR_CHARS)
    return ToolResult(
        call_id=call.id,
        name=call.name,
        status="error",
        content=content,
        truncated=truncated,
        error_code=code.value,
    )
