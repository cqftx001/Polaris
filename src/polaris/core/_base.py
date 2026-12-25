from pydantic import BaseModel, ConfigDict


class DomainModel(BaseModel):
    """Base for domain types: immutable, and unknown fields are rejected.

    Rejecting unknown fields matters for data read back from the execution
    journal: a typo or a stale field should fail loudly, not be dropped.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")
