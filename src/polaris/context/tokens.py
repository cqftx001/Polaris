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


class TokenCount:
    """The estimate for a text that arrives in pieces: the same wherever it is cut. The estimates
    of the pieces would each be rounded up, and so be up to three times as many together."""

    def __init__(self) -> None:
        self._cheap = self._others = 0

    def add(self, text: str) -> None:
        cheap = sum(len(run) for run in _CHEAP.findall(text))
        self._cheap += cheap
        self._others += len(text) - cheap

    @property
    def tokens(self) -> int:
        return self._others + (self._cheap + 2) // 3


def estimate_tokens(text: str) -> int:
    """Rather too many than too few."""
    count = TokenCount()
    count.add(text)
    return count.tokens


def estimate_message(message: Message) -> int:
    size = _PER_MESSAGE + estimate_tokens(message.content)
    if isinstance(message, AssistantMessage):
        for call in message.tool_calls:
            size += _PER_MESSAGE + estimate_tokens(call.name)
            size += estimate_tokens(json.dumps(call.arguments, ensure_ascii=False))
    return size


def estimate_tools(definitions: Iterable[dict[str, Any]]) -> int:
    return sum(estimate_tokens(json.dumps(item, ensure_ascii=False)) for item in definitions)
