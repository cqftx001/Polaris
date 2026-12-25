"""The interface every model provider implements."""

from __future__ import annotations

from collections.abc import AsyncIterator
from typing import Protocol

from polaris.model.types import ModelEvent, ModelRequest


class ModelProvider(Protocol):
    def stream(self, request: ModelRequest) -> AsyncIterator[ModelEvent]:
        """Stream events for one model call.

        Errors are raised as ``ModelProviderError``, possibly after some events
        have already been yielded (for example a dropped stream).
        """
        ...
