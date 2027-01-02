from __future__ import annotations

from enum import StrEnum


class WorkflowStatus(StrEnum):
    RUNNING = "running"
    WAITING = "waiting"  # for an answer or a decision of the user
    COMPLETED = "completed"
    COMPLETED_WITH_SKIPS = "completed_with_skips"  # something was left out
    ABORTED = "aborted"  # by the user
    FAILED = "failed"

    @property
    def ended(self) -> bool:
        return self not in {WorkflowStatus.RUNNING, WorkflowStatus.WAITING}


class WorkflowEnded(Exception):
    """A node raises it to end the whole workflow at once."""

    def __init__(self, status: WorkflowStatus, reason: str):
        super().__init__(reason)
        self.status = status
        self.reason = reason  # a code
