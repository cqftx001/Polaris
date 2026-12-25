from __future__ import annotations

from uuid import UUID, uuid5

# Fixed forever: changing it changes the idempotency keys of stored invocations.
INVOCATION_NAMESPACE = UUID("5b0f0c5e-3f0e-4d0c-9a53-6f1f5a4c7d21")


def invocation_id(run_id: UUID, step_no: int, call_index: int) -> UUID:
    """Deterministic, so recovery finds the same invocation again (§6.1)."""
    return uuid5(INVOCATION_NAMESPACE, f"{run_id}:{step_no}:{call_index}")
