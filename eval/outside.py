"""What an evaluation does when something outside is not there: the model service, the embeddings.

Such a failure says nothing about what is evaluated, so it must not become a result.
"""

from __future__ import annotations

from collections.abc import AsyncGenerator, Awaitable, Callable, Sequence
from contextlib import aclosing
from dataclasses import asdict, replace
from typing import Any

from polaris.model.embedding import EmbeddingGateway
from polaris.model.gateway import IncompleteResponse, ModelGateway, ModelResponse, Spent
from polaris.model.provider import ModelProvider
from polaris.model.types import (
    GatewayEvent,
    ModelErrorKind,
    ModelEvent,
    ModelProviderError,
    ModelRequest,
    Usage,
)


class Interrupted(RuntimeError):
    """Something outside was not there. That says nothing about the group, so there is no result,
    and the task has to be done again."""


class Outside:
    """The first thing outside that was not there, and the log of the requests to the model."""

    def __init__(self, log: Callable[[dict[str, Any]], None]) -> None:
        self.error: Exception | None = None
        self.log = log
        self.sees: Callable[[ModelRequest], None] = lambda request: None  # what the model gets

    def failed(self, error: Exception) -> None:
        self.error = self.error or error

    def check(self) -> None:
        if isinstance(self.error, ModelProviderError):
            raise self.error
        if self.error:
            raise Interrupted(str(self.error))


class OutsideProvider:
    """Every single request passes here, also a second try and the summary of a long run.
    Temperature 0. Nothing is asked any more once the service has refused for good: a used up
    quota would only be asked many more times."""

    def __init__(self, provider: ModelProvider, outside: Outside):
        self._provider, self._outside = provider, outside
        self.name = getattr(provider, "name", None)
        self.model = getattr(provider, "model", None)

    async def stream(self, request: ModelRequest) -> AsyncGenerator[ModelEvent, None]:
        if self._outside.error:
            raise ModelProviderError(ModelErrorKind.FATAL, "it has refused before")
        self._outside.sees(request)
        used = {"input_tokens": 0, "output_tokens": 0}
        try:
            async with aclosing(self._provider.stream(replace(request, temperature=0))) as events:
                async for event in events:
                    if isinstance(event, Usage):
                        used = asdict(event)
                    yield event
        except ModelProviderError as error:
            # At once: until the gateway has counted the tokens, others would go on asking.
            if error.kind is ModelErrorKind.FATAL:
                self._outside.failed(error)
            raise
        finally:
            self._outside.log(used)


class OutsideModel(ModelGateway):
    async def complete(
        self,
        request: ModelRequest,
        on_event: Callable[[GatewayEvent], Awaitable[None]] | None = None,
        spent: Spent | None = None,
    ) -> ModelResponse:
        try:
            return await super().complete(request, on_event, spent)
        except ModelProviderError as error:  # after all tries
            if error.kind not in {ModelErrorKind.REJECTED, ModelErrorKind.CONTEXT_TOO_LONG}:
                self._outside.failed(error)
            raise
        except IncompleteResponse as error:
            self._outside.failed(error)
            raise

    def __init__(self, gateway: ModelGateway, outside: Outside):
        super().__init__(OutsideProvider(gateway._provider, outside), gateway._policy)
        self._outside = outside


class OutsideEmbeddings(EmbeddingGateway):
    def __init__(self, gateway: EmbeddingGateway, outside: Outside):
        self.__dict__.update(gateway.__dict__)
        self._gateway, self._outside = gateway, outside
        # Not how fast the vectors come is compared here. With the usual limit a slow one would
        # mean that one group searches by words only.
        self.query_timeout_s = 25.0

    async def embed(self, texts: Sequence[str], tokens: Sequence[int]) -> Any:
        return await self._asked(self._gateway.embed, texts, tokens)

    async def embed_query(self, query: str) -> Any:  # the search would go on with words only
        return await self._asked(self._gateway.embed_query, query)

    async def _asked(self, ask: Callable[..., Awaitable[Any]], *given: Any) -> Any:
        if self._outside.error:
            raise ModelProviderError(ModelErrorKind.FATAL, "something has refused before")
        try:
            return await ask(*given)
        except ModelProviderError as error:
            if error.kind is not ModelErrorKind.REJECTED:
                self._outside.failed(error)
            raise
