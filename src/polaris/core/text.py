"""Cleaning of everything that gets stored: model output, tool output, run input."""

from __future__ import annotations

import math
import re
from decimal import Decimal
from typing import Any

_UNSTORABLE = re.compile(r"[\x00\ud800-\udfff]")
_FENCE = re.compile(r"^```\w*\s*\n(.*)\n\s*```$", re.DOTALL)


def storable(value: Any) -> Any:
    """Turn JSON-like data into what PostgreSQL returns after storing it as JSONB.

    Clean values before using them, so that the executed, stored and hashed value
    are the same one:

    - NUL and lone surrogates, which cannot be stored, become U+FFFD.
    - JSONB keeps numbers as decimals. Floats that Python writes with a positive
      exponent (from 1e16) come back as integers, and -0.0 comes back as 0.0.
    - NaN and infinity do not exist in JSON and become None.

    Works through nested lists and dicts, keys included.
    """
    if isinstance(value, str):
        return _UNSTORABLE.sub("\ufffd", value)
    if isinstance(value, float):
        if not math.isfinite(value):
            return None
        if "e+" in repr(value):
            return int(Decimal(repr(value)))
        return value + 0.0  # turns -0.0 into 0.0
    if isinstance(value, list):
        return [storable(item) for item in value]
    if isinstance(value, dict):
        return {storable(key): storable(item) for key, item in value.items()}
    return value


def unfenced(text: str) -> str:
    """The JSON in an answer of a model that has put it into a code block all the same."""
    text = text.strip()
    return fenced[1] if (fenced := _FENCE.match(text)) else text
