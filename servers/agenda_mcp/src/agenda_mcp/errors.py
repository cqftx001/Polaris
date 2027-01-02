from __future__ import annotations

from typing import Any


class NotApplied(Exception):
    """The call changed nothing, for certain. The message is for the caller."""

    def __init__(self, code: str, message: str, **details: Any):
        super().__init__(message)
        self.code = code
        self.details = details


class MaybeApplied(Exception):
    """The connection broke during the commit, so nobody here knows."""
