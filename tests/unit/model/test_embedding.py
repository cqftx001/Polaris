from __future__ import annotations

import json
import logging
from array import array
from collections.abc import Callable
from typing import Any

import httpx2
import pytest
from redis.exceptions import ConnectionError as RedisConnectionError

from polaris.model.embedding import (
    DIMENSIONS,
    EmbeddingGateway,
    OpenAICompatEmbedder,
    load_embedding_config,
)
from polaris.model.gateway import RetryPolicy
from polaris.model.mock import MockEmbedder
from polaris.model.openai_compat import ProviderConfig
from polaris.model.types import ModelErrorKind, ModelProviderError

VECTOR = [1.0] + [0.0] * (DIMENSIONS - 1)
CONFIG = ProviderConfig("dashscope", "http://x/v1", "tell-nobody", "text-embedding-v4")


def embedder(handler: Callable[[httpx2.Request], httpx2.Response]) -> OpenAICompatEmbedder:
    client = httpx2.AsyncClient(transport=httpx2.MockTransport(handler))
    return OpenAICompatEmbedder(CONFIG, http_client=client)


def body(*vectors: list[Any]) -> dict[str, Any]:
    data = [{"object": "embedding", "index": i, "embedding": v} for i, v in enumerate(vectors)]
    return {"object": "list", "data": data, "model": "m", "usage": {"total_tokens": 7}}


async def test_the_request() -> None:
    seen: list[Any] = []

    def answer(request: httpx2.Request) -> httpx2.Response:
        seen.append((request.url.path, json.loads(request.content)))
        reply = body(VECTOR, [2.0] * DIMENSIONS)
        reply["data"].reverse()  # the order is given by the index
        return httpx2.Response(200, json=reply)

    found = await embedder(answer).embed(["a", "b"])
    assert [vector[1] for vector in found.vectors] == [0.0, 2.0]
    assert found.tokens == 7
    assert seen == [
        (
            "/v1/embeddings",
            {
                "model": "text-embedding-v4",
                "input": ["a", "b"],
                "dimensions": 1024,
                "encoding_format": "float",
            },
        )
    ]


@pytest.mark.parametrize(
    ("response", "kind"),
    [
        (httpx2.Response(429, headers={"retry-after": "3"}), ModelErrorKind.RATE_LIMIT),
        (httpx2.Response(503), ModelErrorKind.RETRYABLE),
        (httpx2.Response(401), ModelErrorKind.FATAL),
        (httpx2.Response(200, json=body()), ModelErrorKind.RETRYABLE),
        (httpx2.Response(200, json=body(VECTOR, VECTOR)), ModelErrorKind.RETRYABLE),
        (httpx2.Response(200, json=body(VECTOR[:-1])), ModelErrorKind.RETRYABLE),
        (httpx2.Response(200, json=body([0.0] * DIMENSIONS)), ModelErrorKind.RETRYABLE),
        (httpx2.Response(200, json=body([1e300] * DIMENSIONS)), ModelErrorKind.RETRYABLE),
        (httpx2.Response(200, json=body(["x"] * DIMENSIONS)), ModelErrorKind.RETRYABLE),
        (httpx2.Response(200, text="{"), ModelErrorKind.RETRYABLE),
    ],
)
async def test_errors(response: httpx2.Response, kind: ModelErrorKind) -> None:
    with pytest.raises(ModelProviderError) as error:
        await embedder(lambda request: response).embed(["a"])
    assert error.value.kind is kind


def failure(kind: ModelErrorKind) -> ModelProviderError:
    return ModelProviderError(kind, "x")


async def test_batches_and_repeated_texts() -> None:
    mock = MockEmbedder()
    texts = [f"text {i % 20}" for i in range(25)]
    vectors = await EmbeddingGateway(mock).embed(texts, [10] * 25)
    assert [len(request) for request in mock.requests] == [10, 10]
    assert vectors == [mock.vector(text) for text in texts]

    mock = MockEmbedder()
    await EmbeddingGateway(mock).embed(["a", "b", "c"], [4000, 3000, 1])
    assert mock.requests == [["a", "b"], ["c"]]


async def test_retries() -> None:
    waits: list[float] = []

    async def sleep(seconds: float) -> None:
        waits.append(seconds)

    policy = RetryPolicy(max_attempts=3, base_delay_s=1)
    mock = MockEmbedder(failure(ModelErrorKind.RETRYABLE), failure(ModelErrorKind.RATE_LIMIT))
    gateway = EmbeddingGateway(mock, policy=policy, sleep=sleep, rng=lambda: 1.0)
    assert len(await gateway.embed(["a"], [1])) == 1
    assert waits == [1.0, 2.0]

    mock = MockEmbedder(*[failure(ModelErrorKind.RETRYABLE)] * 4)
    with pytest.raises(ModelProviderError):
        await EmbeddingGateway(mock, policy=policy, sleep=sleep).embed(["a"], [1])
    assert len(mock.requests) == 3

    mock = MockEmbedder(failure(ModelErrorKind.FATAL))
    with pytest.raises(ModelProviderError):
        await EmbeddingGateway(mock, policy=policy, sleep=sleep).embed(["a"], [1])
    assert len(mock.requests) == 1


class DeadRedis:
    def __init__(self) -> None:
        self.calls = 0

    async def mget(self, keys: list[str]) -> list[bytes]:
        self.calls += 1
        raise RedisConnectionError("redis://:tell-nobody@host")


async def test_without_redis_it_only_costs_more(caplog: pytest.LogCaptureFixture) -> None:
    redis, mock = DeadRedis(), MockEmbedder()
    gateway = EmbeddingGateway(mock, redis)  # type: ignore[arg-type]
    with caplog.at_level(logging.WARNING):
        for _ in range(2):
            assert await gateway.embed(["a"], [1]) == [mock.vector("a")]
    assert (redis.calls, len(mock.requests), len(caplog.records)) == (1, 2, 1)


def test_mock_vectors_show_what_is_similar() -> None:
    def similarity(a: str, b: str) -> float:
        x, y = MockEmbedder.vector(a), MockEmbedder.vector(b)
        return sum(p * q for p, q in zip(x, y, strict=True))

    assert isinstance(MockEmbedder.vector(""), array)
    assert similarity("数据库索引", "数据库的索引") > similarity("数据库索引", "red fox") + 0.5


def test_config() -> None:
    keys = {"DASHSCOPE_API_KEY": "k", "DASHSCOPE_BASE_URL": "u"}
    config = load_embedding_config(keys)
    assert config
    assert (config.base_url, config.model) == ("u", "text-embedding-v4")
    assert load_embedding_config({"DASHSCOPE_BASE_URL": "u"}) is None
    other = load_embedding_config({**keys, "POLARIS_EMBEDDING_MODEL": "m"})
    assert other
    assert other.model == "m"
    with pytest.raises(ValueError, match="POLARIS_EMBEDDING_PROVIDER"):
        load_embedding_config({**keys, "POLARIS_EMBEDDING_PROVIDER": "openai"})


def test_embeddings_from_ollama_need_no_key_and_ignore_the_others() -> None:
    env = {"POLARIS_EMBEDDING_PROVIDER": "ollama", "DASHSCOPE_API_KEY": "tell-nobody"}
    config = load_embedding_config(env)
    assert config
    assert (config.name, config.base_url) == ("ollama", "http://127.0.0.1:11434")
    assert (config.model, config.api_key) == ("qwen3-embedding:8b", "")


async def test_queries_and_documents_are_told_apart() -> None:
    class Instructed(MockEmbedder):
        query_prefix = "Query:"
        max_texts = 2

    mock = Instructed()
    gateway = EmbeddingGateway(mock)
    assert await gateway.embed_query("a") == mock.vector("Query:a")
    await gateway.embed(["a", "b", "c"], [1] * 3)
    assert mock.requests == [["Query:a"], ["a", "b"], ["c"]]
