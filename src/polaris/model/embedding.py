"""Embeddings: texts to vectors (Plan.md §3, T2.1).

``Embedder`` is to embeddings what ``ModelProvider`` is to answers: it makes one request and
classifies its errors. ``EmbeddingGateway`` forms the requests, retries them and keeps the
vectors in Redis. A text costs money only once, also when a document is tried again.
"""

from __future__ import annotations

import asyncio
import hashlib
import logging
import math
import os
import random
import time
from array import array
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Protocol

import httpx2
from openai import AsyncOpenAI
from pydantic import BaseModel, ConfigDict, NonNegativeInt
from redis.asyncio import Redis
from redis.asyncio.retry import Retry
from redis.backoff import NoBackoff
from redis.exceptions import RedisError

from polaris.model.gateway import RetryPolicy
from polaris.model.openai_compat import ProviderConfig, classify
from polaris.model.types import ModelErrorKind, ModelProviderError
from polaris.observability import tracing

logger = logging.getLogger(__name__)

DIMENSIONS = 1024  # as in the database
DEFAULT_MODEL = "text-embedding-v4"

# Limits of text-embedding-v4. Alibaba's pages do not agree on whether the 8,192 tokens are
# for one text or for the whole request, so the request stays below it.
_MAX_TEXTS = 10
_MAX_REQUEST_TOKENS = 7000  # by an estimate, see rag.chunking

_CACHE_TTL_S = 30 * 24 * 3600
_CACHE_PAUSE_S = 30.0


class Embedder(Protocol):
    name: str
    model: str

    async def embed(self, texts: Sequence[str]) -> Embedded:
        """One request. Raises ModelProviderError."""
        ...


@dataclass(frozen=True)
class Embedded:
    vectors: list[array[float]]  # 32-bit, as in the database
    tokens: int


def load_embedding_config(env: Mapping[str, str] | None = None) -> ProviderConfig | None:
    """None if there is no DashScope key. Everything but documents works without."""
    source = os.environ if env is None else env
    api_key, base_url = source.get("DASHSCOPE_API_KEY"), source.get("DASHSCOPE_BASE_URL")
    if not api_key or not base_url:
        return None
    model = source.get("POLARIS_EMBEDDING_MODEL") or DEFAULT_MODEL
    return ProviderConfig("dashscope", base_url, api_key, model, timeout_s=30.0)


class _Vector(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    index: NonNegativeInt
    embedding: list[float]


class _Usage(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    total_tokens: NonNegativeInt = 0


class _Answer(BaseModel):
    """The SDK does not check what it gets."""

    model_config = ConfigDict(from_attributes=True)
    data: list[_Vector]
    usage: _Usage | None = None


class OpenAICompatEmbedder:
    def __init__(self, config: ProviderConfig, *, http_client: httpx2.AsyncClient | None = None):
        self.name = config.name
        self.model = config.model
        self._client = AsyncOpenAI(
            api_key=config.api_key,
            base_url=config.base_url,
            timeout=config.timeout_s,
            max_retries=0,  # the gateway retries
            http_client=http_client,
        )

    async def aclose(self) -> None:
        await self._client.close()

    async def embed(self, texts: Sequence[str]) -> Embedded:
        try:
            raw = await self._client.embeddings.create(
                model=self.model,
                input=list(texts),
                dimensions=DIMENSIONS,
                encoding_format="float",
            )
            answer = _Answer.model_validate(raw)
        except Exception as error:
            raise classify(error, started=False) from error
        found = sorted(answer.data, key=lambda item: item.index)
        if [item.index for item in found] != list(range(len(texts))):
            raise _unusable("not one vector per text")
        vectors = [array("f", item.embedding) for item in found]
        if not all(map(_usable, vectors)):
            raise _unusable("a bad vector")
        return Embedded(vectors, answer.usage.total_tokens if answer.usage else 0)


def _unusable(what: str) -> ModelProviderError:
    return ModelProviderError(ModelErrorKind.RETRYABLE, f"malformed response data ({what})")


def _usable(vector: array[float]) -> bool:
    """Has a direction. The index leaves out zero vectors, and NaN is an error."""
    return len(vector) == DIMENSIONS and all(map(math.isfinite, vector)) and any(vector)


class EmbeddingGateway:
    def __init__(
        self,
        embedder: Embedder,
        cache: Redis | None = None,
        policy: RetryPolicy | None = None,
        *,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
        rng: Callable[[], float] = random.random,
    ):
        self._embedder = embedder
        self._cache = cache
        self._policy = policy or RetryPolicy(max_attempts=4)
        self._sleep = sleep
        self._rng = rng
        self._no_cache_until = 0.0
        self.model = f"{embedder.model}@{DIMENSIONS}"

    async def embed(self, texts: Sequence[str], tokens: Sequence[int]) -> list[array[float]]:
        """One vector per text. ``tokens`` are estimates. Raises ModelProviderError."""
        keys = [self._key(text) for text in texts]
        known: dict[str, array[float]] = {}
        for start in range(0, len(keys), 100):
            known |= await self._read(keys[start : start + 100])
        missing = {
            key: (text, count)
            for key, text, count in zip(keys, texts, tokens, strict=True)
            if key not in known
        }
        tracing.embedding_cache(hits=len(set(keys)) - len(missing), misses=len(missing))
        for batch in _batches(missing):
            vectors = await self._request([missing[key][0] for key in batch])
            new = dict(zip(batch, vectors, strict=True))
            await self._write(new)  # each time, so that a crash loses little
            known |= new
        return [known[key] for key in keys]

    async def _request(self, texts: list[str]) -> list[array[float]]:
        with tracing.embedding_call(self._embedder.name, self._embedder.model, len(texts)):
            for attempt in range(1, self._policy.max_attempts + 1):
                tracing.model_attempt(attempt)
                try:
                    answer = await self._embedder.embed(texts)
                except ModelProviderError as error:
                    delay = None
                    if error.retryable and attempt < self._policy.max_attempts:
                        delay = self._policy.delay(attempt, error, self._rng)
                    tracing.model_attempt_failed(
                        attempt, error.kind, streamed=False, retry_in_s=delay
                    )
                    if delay is None:
                        raise
                    await self._sleep(delay)
                else:
                    tracing.embedded(answer.tokens)
                    return answer.vectors
        raise AssertionError("unreachable")

    # --- cache: without Redis everything works, and costs more ---

    def _key(self, text: str) -> str:
        return f"polaris:embedding:{self.model}:{hashlib.sha256(text.encode()).hexdigest()}"

    async def _read(self, keys: list[str]) -> dict[str, array[float]]:
        values = await self._try(lambda cache: cache.mget(keys))
        found = {}
        for key, value in zip(keys, values or [], strict=False):
            if value is not None and len(value) == 4 * DIMENSIONS:
                vector = array("f", value)
                if _usable(vector):
                    found[key] = vector
        return found

    async def _write(self, vectors: dict[str, array[float]]) -> None:
        async def store(cache: Redis) -> None:
            async with cache.pipeline(transaction=False) as pipe:
                for key, vector in vectors.items():
                    pipe.set(key, vector.tobytes(), ex=_CACHE_TTL_S)
                await pipe.execute()

        await self._try(store)

    async def _try(self, action: Callable[[Redis], Awaitable[Any]]) -> Any:
        if self._cache is None or time.monotonic() < self._no_cache_until:
            return None
        try:
            return await action(self._cache)
        except (RedisError, OSError, TimeoutError) as error:
            # Not again for each request: every attempt may take until its timeout.
            self._no_cache_until = time.monotonic() + _CACHE_PAUSE_S
            logger.warning("the embedding cache does not answer", exc_info=error)
            return None


def connect_cache(redis_url: str) -> Redis:
    """Connects on first use."""
    client: Redis = Redis.from_url(
        redis_url,
        socket_connect_timeout=1.0,
        socket_timeout=2.0,
        retry=Retry(NoBackoff(), 0),
    )
    return client


def _batches(texts: Mapping[str, tuple[str, int]]) -> list[list[str]]:
    batches: list[list[str]] = []
    size = 0
    for key, (_, tokens) in texts.items():
        if not batches or len(batches[-1]) == _MAX_TEXTS or size + tokens > _MAX_REQUEST_TOKENS:
            batches.append([])
            size = 0
        batches[-1].append(key)
        size += tokens
    return batches
