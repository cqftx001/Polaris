from __future__ import annotations

from typing import Any


class NotApplied(Exception):
    """The call changed nothing, for certain. The message is for the caller.

    It must not quote a title: the result of ``record_attempt`` counts as trusted text, and a
    title can come from anywhere.
    """

    def __init__(self, code: str, message: str, **details: Any):
        super().__init__(message)
        self.code = code
        self.details = details


class MaybeApplied(Exception):
    """The connection broke during the commit, so nobody here knows."""
