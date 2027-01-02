from enum import StrEnum


class DocumentStatus(StrEnum):
    PENDING = "pending"  # waits, is being processed, or waits for the next attempt
    READY = "ready"  # all its chunks can be found
    FAILED = "failed"  # none can; uploading the file again starts over
