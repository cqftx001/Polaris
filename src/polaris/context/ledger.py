"""The task ledger: what was asked and done in the part that was compacted (Plan.md §6.4).

The program writes it from the recorded messages. No model does, so it cannot leave out or
make up a call. It only covers messages that the model no longer sees.
"""

from __future__ import annotations

import json
from collections.abc import Iterable

from polaris.context.entries import Entry
from polaris.core._base import DomainModel
from polaris.core.messages import AssistantMessage, ToolCall, ToolMessage, UserMessage
from polaris.tools.registry import SKILL_TOOL

MAX_LINES = 60
_QUESTION_CHARS = 200
_ARGUMENTS_CHARS = 120
_ERROR_CHARS = 120  # of the start, and as many of the end


class Ledger(DomainModel):
    lines: tuple[str, ...] = ()
    dropped: int = 0  # older lines that were left out to keep it short

    def extended(self, entries: Iterable[Entry]) -> Ledger:
        lines = [*self.lines, *_lines(entries)]
        extra = max(0, len(lines) - MAX_LINES)
        return Ledger(lines=tuple(lines[extra:]), dropped=self.dropped + extra)

    def text(self) -> str:
        before = [f"({self.dropped} earlier entries are left out)"] if self.dropped else []
        return "\n".join([*before, *self.lines])


def _lines(entries: Iterable[Entry]) -> list[str]:
    lines: list[str] = []
    calls: dict[str, ToolCall] = {}
    for entry in entries:
        match entry.message:
            case UserMessage(content=content):
                lines.append(f"- User: {_short(content, _QUESTION_CHARS)}")
            case AssistantMessage(tool_calls=asked):
                calls = {call.id: call for call in asked}
            case ToolMessage() as result:
                call = calls.get(result.tool_call_id)
                arguments = json.dumps(call.arguments, ensure_ascii=False) if call else ""
                outcome = "ok"
                if result.is_error:  # it may have run, or not: only the text says so
                    outcome = f"failed: {_ends(result.content)}"
                known = f" (result id {entry.handle})" if entry.handle else ""
                if result.name == SKILL_TOOL:  # to be loaded again, see builder._placeholder
                    known = ""
                shown = _short(arguments, _ARGUMENTS_CHARS)
                lines.append(f"- Tool {result.name} {shown}{known}: {outcome}")
    return lines


def _short(text: str, limit: int) -> str:
    text = " ".join(text.split())
    return text if len(text) <= limit else text[: limit - 3] + "..."


def _ends(text: str) -> str:
    """An error begins with what went wrong and ends with whether it may have had an effect."""
    text = " ".join(text.split())
    if len(text) <= 2 * _ERROR_CHARS:
        return text
    return f"{text[:_ERROR_CHARS]} [...] {text[-_ERROR_CHARS:]}"
