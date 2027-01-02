"""Cleaning of everything that gets stored: model output, tool output, run input."""

from __future__ import annotations

import json
import math
import re
from decimal import Decimal
from typing import Any

_UNSTORABLE = re.compile(r"[\x00\ud800-\udfff]")
# How an object or a list of JSON begins, unlike "{name}", "[c12]", "[[c12]]" or "[2024]" in a
# sentence.
_VALUE = r'[{"\]]|-?[0-9.eE+-]+\s*,|(?:true|false|null)\s*[,\]]'
_JSON = re.compile(rf'\{{\s*(?:["}}]|$)|\[\s*(?:{_VALUE}|\[\s*(?:\[|{_VALUE}))')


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


def json_in(text: str) -> str:
    """The JSON object or list in an answer of a model. Asked for nothing else, some models still
    put a sentence before it, or a fence around it.

    Returns the text as it is if there is none, more than one, or one that is broken: a part of
    it must not pass for the whole. So whoever parses it says what is wrong.
    """
    decoder = json.JSONDecoder()
    found: list[str] = []
    at = 0
    while begin := _JSON.search(text, at):
        try:
            value, at = decoder.raw_decode(text, begin.start())
        except (ValueError, RecursionError):
            return text
        if not (isinstance(value, list) and value and all(type(n) in (int, float) for n in value)):
            found.append(text[begin.start() : at])  # "[1, 2]" are marks in a sentence
    return found[0] if len(found) == 1 else text
