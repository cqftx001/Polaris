"""Messages with their place in the conversation, and how far a compaction reaches."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from functools import cached_property
from uuid import UUID

from pydantic import NonNegativeInt

from polaris.context.tokens import estimate_message
from polaris.core._base import DomainModel
from polaris.core.ids import invocation_id
from polaris.core.messages import Message, ToolMessage


@dataclass(frozen=True)
class Entry:
    message: Message
    msg_id: int | None = None  # its place in the session. None: the current run added it
    run_id: UUID | None = None
    step_no: int | None = None  # None: not from a step of a run, or stored before T2.3
    call_index: int | None = None  # of a tool result, within its step

    @cached_property
    def tokens(self) -> int:
        return estimate_message(self.message)

    @property
    def handle(self) -> UUID | None:
        """What ``read_tool_result`` finds this result by."""
        if self.run_id is None or self.step_no is None or self.call_index is None:
            return None
        return invocation_id(self.run_id, self.step_no, self.call_index)


class Position(DomainModel):
    """Everything up to a message of the session, and up to a step of one run.

    A run's messages only get their ids when it ends, so a compaction in the middle of a run
    can only name its steps. Later they are found by these too.
    """

    msg_id: NonNegativeInt = 0
    run_id: UUID | None = None
    step_no: NonNegativeInt = 0

    def covers(self, entry: Entry) -> bool:
        if entry.msg_id is not None and entry.msg_id <= self.msg_id:
            return True
        return (
            self.run_id is not None
            and entry.run_id == self.run_id
            and entry.step_no is not None
            and entry.step_no <= self.step_no
        )

    def after(self, entries: Iterable[Entry]) -> Position:
        """Moved on over these entries, which come next."""
        msg_id, run_id, step_no = self.msg_id, self.run_id, self.step_no
        for entry in entries:
            if entry.msg_id is not None:
                msg_id = max(msg_id, entry.msg_id)
            elif entry.step_no is not None:
                run_id, step_no = entry.run_id, entry.step_no
        return Position(msg_id=msg_id, run_id=run_id, step_no=step_no)


def with_call_indexes(entries: Iterable[Entry]) -> list[Entry]:
    """Number the tool results within each step: they are stored in the order of the calls."""
    numbered: list[Entry] = []
    index = 0
    for entry in entries:
        if isinstance(entry.message, ToolMessage):
            entry = Entry(entry.message, entry.msg_id, entry.run_id, entry.step_no, index)
            index += 1
        else:
            index = 0
        numbered.append(entry)
    return numbered


def units(entries: Sequence[Entry]) -> list[Sequence[Entry]]:
    """Groups that must stay together: an assistant message with the answers to its calls,
    and whatever else belongs to the same step."""
    groups: list[list[Entry]] = []
    for entry in entries:
        last = groups[-1][-1] if groups else None
        same_step = (
            last is not None
            and entry.step_no is not None
            and (last.run_id, last.step_no) == (entry.run_id, entry.step_no)
        )
        if last is not None and (same_step or isinstance(entry.message, ToolMessage)):
            groups[-1].append(entry)
        else:
            groups.append([entry])
    return [tuple(group) for group in groups]
