"""Text cleaning shared by everything that produces stored content."""

from __future__ import annotations

import re
from typing import Any

_UNSTORABLE = re.compile(r"[\x00\ud800-\udfff]")


def storable(value: Any) -> Any:
    """Replace characters that JSON or PostgreSQL cannot store: NUL and lone surrogates.

    Works through nested lists and dicts, keys included; other values are returned as is.
    """
    if isinstance(value, str):
        return _UNSTORABLE.sub("\ufffd", value)
    if isinstance(value, list):
        return [storable(item) for item in value]
    if isinstance(value, dict):
        return {storable(key): storable(item) for key, item in value.items()}
    return value
