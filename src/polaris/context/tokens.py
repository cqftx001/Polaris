"""How many tokens something will take. There is no public tokenizer for the models."""

from __future__ import annotations

import json
import re
from collections.abc import Iterable
from typing import Any

from polaris.core.messages import AssistantMessage, Message

# Runs of these take about a token per three characters; anything else one per character.
_CHEAP = re.compile(r"[A-Za-z ]+")
_PER_MESSAGE = 6  # the role and the separators


def estimate_tokens(text: str) -> int:
    """Rather too many than too few."""
    cheap = sum(len(run) for run in _CHEAP.findall(text))
    return len(text) - cheap + (cheap + 2) // 3


def estimate_message(message: Message) -> int:
    size = _PER_MESSAGE + estimate_tokens(message.content)
    if isinstance(message, AssistantMessage):
        for call in message.tool_calls:
            size += _PER_MESSAGE + estimate_tokens(call.name)
            size += estimate_tokens(json.dumps(call.arguments, ensure_ascii=False))
    return size


def estimate_tools(definitions: Iterable[dict[str, Any]]) -> int:
    return sum(estimate_tokens(json.dumps(item, ensure_ascii=False)) for item in definitions)
