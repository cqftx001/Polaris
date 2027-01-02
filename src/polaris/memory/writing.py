"""Asks the model about earlier conversations: for an episode, a daily note, facts or a skill.

These calls do not belong to a run, so they are not in the budget of one. But they take from the
daily tokens of the user, see ``core.quota``.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Callable

from polaris.context.compaction import THINKING_TOKENS, usable_text
from polaris.core.messages import SystemMessage, UserMessage
from polaris.core.text import storable
from polaris.model.gateway import ModelGateway
from polaris.model.types import (
    CallPurpose,
    ModelErrorKind,
    ModelProviderError,
    ModelRequest,
    Payer,
    QuotaExceeded,
)
from polaris.observability import tracing
from polaris.security.untrusted import untrusted

logger = logging.getLogger(__name__)

_ATTEMPTS = 2
# With the retries of the gateway. An answer that never ends must not hold up everything else.
_DEADLINE_S = 180.0
# The same request would fail again, however long we wait.
_ABOUT_THE_CONTENT = {ModelErrorKind.REJECTED, ModelErrorKind.CONTEXT_TOO_LONG}


class NoAnswer(RuntimeError):
    """The model was asked and gave nothing that can be used. Asking the same again at once will
    not help. ``kind`` is a ModelErrorKind, "content_filter" or "unusable"."""

    def __init__(self, kind: str):
        super().__init__(f"the model gave no usable answer: {kind}")
        self.kind = kind


class NoSecondAnswer(QuotaExceeded):
    """The first answer could not be used, and the tokens of the day do not allow another one."""


class Writer:
    def __init__(
        self,
        gateway: ModelGateway,
        purpose: CallPurpose = CallPurpose.MEMORY,
        share: float = 1.0,
        context_tokens: int | None = None,
    ):
        """``share``: of the daily tokens, see ``Payer``. ``context_tokens``: what the model can
        take, with its answer. Only for ``fits``."""
        self._gateway = gateway
        self._purpose = purpose
        self._share = share
        self._context = context_tokens

    def fits(self, instructions: str, text: str, source: str, *, tokens: int, user_id: str) -> bool:
        """Whether ``answer`` with the same would ask for no more than the model can take, and than
        each day has on which it may ask. By the estimate that the ledger uses."""
        request = self._request(instructions, text, source, tokens, user_id)
        if self._context and self._gateway.expected(request).total > self._context:
            return False
        return self._gateway.fits(request)

    def _request(
        self, instructions: str, text: str, source: str, tokens: int, user_id: str
    ) -> ModelRequest:
        return ModelRequest(
            [
                SystemMessage(content=instructions),
                UserMessage(content=untrusted(text, source)),
            ],
            max_output_tokens=tokens + THINKING_TOKENS,
            payer=Payer(user_id, self._purpose, share=self._share),
        )

    async def write(
        self, instructions: str, text: str, source: str, *, tokens: int, user_id: str
    ) -> str | None:
        """At most about ``tokens`` of text. None if the model cannot write about this."""
        return await self.ask(instructions, text, source, tokens=tokens, user_id=user_id, read=str)

    async def ask[Answer](
        self,
        instructions: str,
        text: str,
        source: str,
        *,
        tokens: int,
        user_id: str,
        read: Callable[[str], Answer],
    ) -> Answer | None:
        """As ``answer``, but None if there is no usable one."""
        try:
            return await self.answer(
                instructions, text, source, tokens=tokens, user_id=user_id, read=read
            )
        except NoAnswer:
            return None

    async def answer[Answer](
        self,
        instructions: str,
        text: str,
        source: str,
        *,
        tokens: int,
        user_id: str,
        read: Callable[[str], Answer],
    ) -> Answer:
        """``read`` raises ValueError if the text is not what was asked for.

        ``user_id``: who pays for it. Raises NoAnswer, and ModelProviderError, IncompleteResponse,
        QuotaExceeded and TimeoutError if it may work later.
        """
        request = self._request(instructions, text, source, tokens, user_id)
        for number in range(_ATTEMPTS):
            with tracing.model_call(self._gateway.provider_name, self._gateway.model):
                try:
                    async with asyncio.timeout(_DEADLINE_S):
                        response = await self._gateway.complete(request)
                except ModelProviderError as error:
                    tracing.model_gave_no_answer("model_error", error.kind)
                    if error.kind not in _ABOUT_THE_CONTENT:
                        raise
                    logger.warning("the model gives no answer about the %s: %s", source, error.kind)
                    raise NoAnswer(error.kind) from error
                except QuotaExceeded as error:
                    if number == 0:
                        raise
                    raise NoSecondAnswer(str(error)) from error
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
                raise NoAnswer("content_filter")
        raise NoAnswer("unusable")
