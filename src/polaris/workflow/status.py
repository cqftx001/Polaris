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
