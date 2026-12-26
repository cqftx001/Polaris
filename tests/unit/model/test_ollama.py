from __future__ import annotations

import json
from collections.abc import Callable
from typing import Any

import httpx2
import pytest

from polaris.model.embedding import DIMENSIONS, load_embedding_config
from polaris.model.ollama import OllamaEmbedder, ollama_client, ollama_problem
from polaris.model.types import ModelErrorKind, ModelProviderError

VECTOR = [1.0] + [0.0] * (DIMENSIONS - 1)
URL = "http://127.0.0.1:11434"


def embedder(
    handler: Callable[[httpx2.Request], httpx2.Response], model: str = "qwen3-embedding:8b"
) -> OllamaEmbedder:
    config = load_embedding_config(
        {"POLARIS_EMBEDDING_PROVIDER": "ollama", "POLARIS_EMBEDDING_MODEL": model}
    )
    assert config
    client = httpx2.AsyncClient(transport=httpx2.MockTransport(handler))
    return OllamaEmbedder(config, http_client=client)


def body(*vectors: Any) -> dict[str, Any]:
    return {"model": "m", "embeddings": list(vectors), "total_duration": 1, "prompt_eval_count": 9}


async def test_the_request() -> None:
    seen: list[Any] = []

    def answer(request: httpx2.Request) -> httpx2.Response:
        seen.append((str(request.url), json.loads(request.content)))
        return httpx2.Response(200, json=body(VECTOR, [2.0] * DIMENSIONS))

    found = await embedder(answer).embed(["a", "b"])
    assert [vector[1] for vector in found.vectors] == [0.0, 2.0]
    assert found.tokens == 9
    expected = {
        "model": "qwen3-embedding:8b",
        "input": ["a", "b"],
        "dimensions": 1024,
        "truncate": False,
        "options": {"num_ctx": 8192},
    }
    assert seen == [(f"{URL}/api/embed", expected)]


@pytest.mark.parametrize(
    ("response", "kind"),
    [
        (httpx2.Response(400, json={"error": "input length ..."}), ModelErrorKind.REJECTED),
        (httpx2.Response(403), ModelErrorKind.FATAL),
        (httpx2.Response(404, json={"error": "model not found"}), ModelErrorKind.FATAL),
        (httpx2.Response(429), ModelErrorKind.RATE_LIMIT),
        (httpx2.Response(500), ModelErrorKind.RETRYABLE),
        (httpx2.Response(200, text="{"), ModelErrorKind.RETRYABLE),
        (httpx2.Response(200, json=body()), ModelErrorKind.RETRYABLE),
        (httpx2.Response(200, json=body(VECTOR, VECTOR)), ModelErrorKind.RETRYABLE),
        (httpx2.Response(200, json=body([0.0] * DIMENSIONS)), ModelErrorKind.RETRYABLE),
        (httpx2.Response(200, json=body(VECTOR[:768])), ModelErrorKind.FATAL),
    ],
)
async def test_errors(response: httpx2.Response, kind: ModelErrorKind) -> None:
    with pytest.raises(ModelProviderError) as error:
        await embedder(lambda request: response).embed(["a"])
    assert error.value.kind is kind


async def test_what_the_log_says(caplog: pytest.LogCaptureFixture) -> None:
    def off(request: httpx2.Request) -> httpx2.Response:
        raise httpx2.ConnectError("refused")

    def slow(request: httpx2.Request) -> httpx2.Response:
        raise httpx2.ReadTimeout("slow")

    for handler in (off, slow):
        with pytest.raises(ModelProviderError) as error:
            await embedder(handler).embed(["my secret notes"])
        assert error.value.kind is ModelErrorKind.RETRYABLE
    with pytest.raises(ModelProviderError):
        await embedder(lambda request: httpx2.Response(404)).embed(["my secret notes"])
    assert [record.getMessage() for record in caplog.records] == [
        f"Ollama does not answer at {URL}. Start it with: ollama serve",
        "Ollama does not have the model qwen3-embedding:8b. "
        "Get it with: ollama pull qwen3-embedding:8b",
    ]


def test_models_are_told_apart() -> None:
    qwen = embedder(lambda request: httpx2.Response(200))
    assert qwen.model == "ollama/qwen3-embedding:8b"
    assert qwen.query_prefix.startswith("Instruct: ")
    assert qwen.query_prefix.endswith("\nQuery:")
    for name in ("Qwen3-Embedding:8b", "hf.co/Qwen/Qwen3-Embedding-8B-GGUF:Q4_K_M"):
        same = embedder(lambda request: httpx2.Response(200), name)
        assert same.query_prefix == qwen.query_prefix
    assert embedder(lambda request: httpx2.Response(200), "bge-m3").query_prefix == ""


async def test_no_proxy_is_used(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ALL_PROXY", "http://proxy.test:1")
    async with ollama_client(1.0) as client:
        assert not client.trust_env


def test_the_check_at_the_start() -> None:
    def problem(response: httpx2.Response, model: str = "bge-m3") -> str | None:
        transport = httpx2.MockTransport(lambda request: response)
        return ollama_problem(URL, model, client=httpx2.Client(transport=transport))

    models = {"models": [{"name": "bge-m3:latest"}, {"name": "qwen3:8b"}]}
    assert problem(httpx2.Response(200, json=models)) is None
    assert problem(httpx2.Response(200, json=models), "qwen3:8b") is None
    assert "ollama pull qwen3:4b" in (problem(httpx2.Response(200, json=models), "qwen3:4b") or "")
    for other in (httpx2.Response(500), httpx2.Response(200, text="<html>")):
        assert "does not answer" in (problem(other) or "")
