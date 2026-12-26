"""Asks the model about earlier conversations: for an episode, a daily note or facts.

These calls do not belong to a run, so they are not in the budget of one. The log has their
tokens.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Callable

from polaris.context.compaction import THINKING_TOKENS, usable_text
from polaris.core.messages import SystemMessage, UserMessage
from polaris.core.text import storable
from polaris.model.gateway import ModelGateway
from polaris.model.types import ModelErrorKind, ModelProviderError, ModelRequest
from polaris.observability import tracing
from polaris.security.untrusted import untrusted

logger = logging.getLogger(__name__)

_ATTEMPTS = 2
# With the retries of the gateway. An answer that never ends must not hold up everything else.
_DEADLINE_S = 180.0
# The same request would fail again, however long we wait.
_ABOUT_THE_CONTENT = {ModelErrorKind.REJECTED, ModelErrorKind.CONTEXT_TOO_LONG}


class Writer:
    def __init__(self, gateway: ModelGateway):
        self._gateway = gateway

    async def write(self, instructions: str, text: str, source: str, *, tokens: int) -> str | None:
        """At most about ``tokens`` of text. None if the model cannot write about this."""
        return await self.ask(instructions, text, source, tokens=tokens, read=str)

    async def ask[Answer](
        self,
        instructions: str,
        text: str,
        source: str,
        *,
        tokens: int,
        read: Callable[[str], Answer],
    ) -> Answer | None:
        """``read`` raises ValueError if the text is not what was asked for.

        Raises ModelProviderError, IncompleteResponse and TimeoutError if it may work later.
        """
        request = ModelRequest(
            [
                SystemMessage(content=instructions),
                UserMessage(content=untrusted(text, source)),
            ],
            max_output_tokens=tokens + THINKING_TOKENS,
        )
        for _ in range(_ATTEMPTS):
            with tracing.model_call(self._gateway.provider_name, self._gateway.model):
                try:
                    async with asyncio.timeout(_DEADLINE_S):
                        response = await self._gateway.complete(request)
                except ModelProviderError as error:
                    tracing.model_gave_no_answer("model_error", error.kind)
                    if error.kind not in _ABOUT_THE_CONTENT:
                        raise
                    logger.warning("the model gives no answer about the %s: %s", source, error.kind)
                    return None
                tracing.model_answered(
                    usage=response.usage, finish_reason=response.finish_reason, cost_usd=None
                )
            logger.info(
                "answer about the %s with %d input and %d output tokens",
                source,
                response.usage.input_tokens,
                response.usage.output_tokens,
            )
            written = str(storable(response.content)).strip()
            if not response.tool_calls and usable_text(written, response.finish_reason, tokens):
                try:
                    return read(written)
                except ValueError:
                    pass  # the message could quote the text
            logger.warning("the answer about the %s cannot be used", source)
            if response.finish_reason == "content_filter":
                return None
        return None
