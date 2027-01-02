"""Apart from the rest because ``db`` needs it (Plan.md §5.1)."""

from __future__ import annotations

from enum import StrEnum


class FactKind(StrEnum):
    PREFERENCE = "preference"
    MASTERED = "mastered"  # a topic the user knows well
    WEAK = "weak"  # a topic the user has trouble with
    PROFILE = "profile"  # anything else about the user
