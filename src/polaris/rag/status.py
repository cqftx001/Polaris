from enum import StrEnum


class DocumentStatus(StrEnum):
    PENDING = "pending"  # waits, is being processed, or waits for the next attempt
    READY = "ready"  # all its chunks can be found
    FAILED = "failed"  # none can; uploading the file again starts over


class Collection(StrEnum):
    """What a document is for. A search has to say in which ones it may look."""

    GENERAL = "general"
    INTERVIEW = "interview"  # questions, notes and mistakes for job interviews
    RESUME = "resume"


type Scope = frozenset[Collection]

ALL: Scope = frozenset(Collection)
