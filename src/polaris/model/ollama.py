"""Models on this computer, through Ollama (T2.8).

Answers go through Ollama's OpenAI-compatible API, see ``load_provider_config``. Embeddings
use its own API: the compatible one cuts texts that are too long without a word, and loads
the model with the largest context, which takes far more memory.
"""

from __future__ import annotations

import logging
from array import array
from collections.abc import Sequence

import httpx2
from pydantic import BaseModel, NonNegativeInt, ValidationError

from polaris.model.embedding import DIMENSIONS, Embedded, unusable, usable
from polaris.model.openai_compat import ProviderConfig
from polaris.model.types import ModelErrorKind, ModelProviderError

logger = logging.getLogger(__name__)

# The largest passage has 4,000 characters. More would only take memory.
_CONTEXT_TOKENS = 8192

# From the model card of Qwen3-Embedding: queries get an instruction, in English also for other
# languages, and documents none.
_QWEN3_QUERY = (
    "Instruct: Given a question, retrieve passages from the user's notes that answer it\nQuery:"
)


class _Answer(BaseModel):
    embeddings: list[list[float]]
    prompt_eval_count: NonNegativeInt = 0


class _Model(BaseModel):
    name: str


class _Models(BaseModel):
    models: list[_Model]


def ollama_client(timeout_s: float) -> httpx2.AsyncClient:
    """Ignores proxies: one that is set for the internet cannot reach this computer."""
    return httpx2.AsyncClient(timeout=timeout_s, trust_env=False)


class OllamaEmbedder:
    max_texts = 2  # Ollama does one request after another, and a search should not wait long
    query_timeout_s = 20.0  # the model may have to be loaded first
    # Measured with qwen3-embedding:8b on 26 pairs of short statements about a user (task.md,
    # T3.3): the same in other words 0.74 to 0.96, different ones 0.72 to 0.96. "First the
    # result, then the reasons" and the reverse have 0.956. So no number can tell them apart.
    related_meaning = 0.7
    # 20 questions with 9 facts and 3 summaries (task.md, T3.4): about the subject 0.60 to 0.77,
    # about something else up to 0.46. Only "hello" and "go on" are near to everything: 0.56.
    related_question = 0.58
    # 11 facts with 4 summaries: about the user's words 0.37 to 0.65, about others up to 0.48.
    related_mention = 0.45

    def __init__(self, config: ProviderConfig, *, http_client: httpx2.AsyncClient | None = None):
        self.name = config.name
        # Not only the name of the model: a service may offer the same one, but not quantized.
        self.model = f"ollama/{config.model}"
        self.query_prefix = _QWEN3_QUERY if "qwen3-embedding" in config.model.lower() else ""
        self._config = config
        self._client = http_client or ollama_client(config.timeout_s)

    async def aclose(self) -> None:
        await self._client.aclose()

    async def embed(self, texts: Sequence[str]) -> Embedded:
        body = {
            "model": self._config.model,
            "input": list(texts),
            "dimensions": DIMENSIONS,
            "truncate": False,  # an error instead
            "options": {"num_ctx": _CONTEXT_TOKENS},
        }
        try:
            response = await self._client.post(f"{self._config.base_url}/api/embed", json=body)
        except httpx2.TransportError as error:
            if isinstance(error, httpx2.ConnectError):
                logger.warning(_not_running(self._config.base_url))
            raise ModelProviderError(ModelErrorKind.RETRYABLE, type(error).__name__) from error
        if response.status_code != 200:
            raise self._refused(response.status_code)
        try:
            answer = _Answer.model_validate_json(response.content)
        except ValidationError:
            raise unusable("not the expected fields") from None
        if len(answer.embeddings) != len(texts):
            raise unusable("not one vector per text")
        vectors = [array("f", vector) for vector in answer.embeddings]
        if any(len(vector) != DIMENSIONS for vector in vectors):
            logger.warning("%s cannot make vectors of %d numbers", self.model, DIMENSIONS)
            raise ModelProviderError(ModelErrorKind.FATAL, "vectors of another size")
        if not all(map(usable, vectors)):
            raise unusable("a bad vector")
        return Embedded(vectors, answer.prompt_eval_count)

    def _refused(self, status: int) -> ModelProviderError:
        if status == 404:
            logger.warning(_missing(self._config.model))
            kind = ModelErrorKind.FATAL
        elif status == 429:
            kind = ModelErrorKind.RATE_LIMIT
        elif status == 400:  # e.g. a text that is too long
            kind = ModelErrorKind.REJECTED
        else:
            kind = ModelErrorKind.RETRYABLE if status >= 500 else ModelErrorKind.FATAL
        return ModelProviderError(kind, f"HTTP {status} from Ollama")


def ollama_problem(url: str, model: str, *, client: httpx2.Client | None = None) -> str | None:
    """What the user has to do before this model can answer. For a message at the start only:
    Ollama may be started later."""
    try:
        with client or httpx2.Client(timeout=2.0, trust_env=False) as http:
            response = http.get(f"{url}/api/tags")
            response.raise_for_status()
            names = {item.name for item in _Models.model_validate_json(response.content).models}
    except (httpx2.HTTPError, ValidationError):
        return _not_running(url)
    return None if {model, f"{model}:latest"} & names else _missing(model)


def _not_running(url: str) -> str:
    return f"Ollama does not answer at {url}. Start it with: ollama serve"


def _missing(model: str) -> str:
    return f"Ollama does not have the model {model}. Get it with: ollama pull {model}"
