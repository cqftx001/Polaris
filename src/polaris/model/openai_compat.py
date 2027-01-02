"""Provider for OpenAI-compatible chat completion APIs (Qwen via DashScope, DeepSeek, Ollama).

Responsibilities: translate domain messages to the wire format, stream the
response, assemble tool-call fragments, report usage, and classify failures
into ``ModelProviderError`` kinds. Retrying is the gateway's job, so the SDK's
own retries are turned off (``max_retries=0``) to avoid retrying twice.
"""

from __future__ import annotations

import json
import math
import os
from collections.abc import AsyncGenerator, Mapping
from dataclasses import dataclass, field
from typing import Any

import httpx2
import openai
from openai import AsyncOpenAI
from pydantic import BaseModel, ConfigDict, InstanceOf, NonNegativeInt, ValidationError

from polaris.core.messages import (
    AssistantMessage,
    Message,
    SystemMessage,
    ToolMessage,
    UserMessage,
)
from polaris.model.types import (
    Finish,
    ModelErrorKind,
    ModelEvent,
    ModelProviderError,
    ModelRequest,
    TextDelta,
    ToolCallComplete,
    Usage,
)

DEEPSEEK_BASE_URL = "https://api.deepseek.com"  # api-docs.deepseek.com, checked 2026-12-24

OLLAMA_URL = "http://127.0.0.1:11434"


@dataclass(frozen=True)
class ProviderConfig:
    name: str
    base_url: str
    api_key: str = field(repr=False)
    model: str
    timeout_s: float = 60.0
    thinking: bool | None = None  # only DashScope. None: the default of the model


def ollama_url(env: Mapping[str, str]) -> str:
    url = (env.get("POLARIS_OLLAMA_URL") or OLLAMA_URL).rstrip("/")
    try:
        parts = httpx2.URL(url)
        valid = parts.scheme in {"http", "https"} and bool(parts.host) and parts.path == "/"
        valid = valid and not parts.query and not parts.fragment
    except httpx2.InvalidURL:
        valid = False
    if not valid or parts.userinfo:  # a password would get into the log
        raise ValueError(f"POLARIS_OLLAMA_URL must look like {OLLAMA_URL}")
    return url


def _on_or_off(env: Mapping[str, str], key: str) -> bool | None:
    value = env.get(key, "")
    if value not in {"", "on", "off"}:
        raise ValueError(f"{key} must be on, off or empty")
    return value == "on" if value else None


def load_provider_config(name: str, env: Mapping[str, str] | None = None) -> ProviderConfig:
    """Build a config from environment variables.

    Model names are never defaulted: they change often, so they must be set
    explicitly. DashScope base URLs are workspace-specific, so that one must be
    set too.
    """
    source = os.environ if env is None else env

    def need(key: str) -> str:
        value = source.get(key)
        if not value:
            raise ValueError(f"environment variable {key} is required for provider {name!r}")
        return value

    if name == "qwen":
        return ProviderConfig(
            name="qwen",
            base_url=need("DASHSCOPE_BASE_URL"),
            api_key=need("DASHSCOPE_API_KEY"),
            model=need("POLARIS_QWEN_MODEL"),
            thinking=_on_or_off(source, "POLARIS_QWEN_THINKING"),
        )
    if name == "deepseek":
        return ProviderConfig(
            name="deepseek",
            base_url=source.get("DEEPSEEK_BASE_URL", DEEPSEEK_BASE_URL),
            api_key=need("DEEPSEEK_API_KEY"),
            model=need("POLARIS_DEEPSEEK_MODEL"),
        )
    if name == "ollama":
        return ProviderConfig(
            name="ollama",
            base_url=f"{ollama_url(source)}/v1",
            api_key="ollama",  # the SDK wants one, Ollama ignores it
            model=need("POLARIS_OLLAMA_MODEL"),
            timeout_s=300.0,  # until the first token: loading the model, reading the prompt
        )
    raise ValueError(f"unknown provider {name!r}")


def to_wire_messages(messages: list[Message]) -> list[dict[str, Any]]:
    wire: list[dict[str, Any]] = []
    for m in messages:
        match m:
            case SystemMessage() | UserMessage():
                wire.append({"role": m.role, "content": m.content})
            case AssistantMessage():
                item: dict[str, Any] = {"role": "assistant", "content": m.content or None}
                if m.tool_calls:
                    item["tool_calls"] = [
                        {
                            "id": c.id,
                            "type": "function",
                            "function": {
                                "name": c.name,
                                # Sorted, because the database does not keep the order, and
                                # the provider's cache needs the same text each time.
                                "arguments": json.dumps(
                                    c.arguments, ensure_ascii=False, sort_keys=True
                                ),
                            },
                        }
                        for c in m.tool_calls
                    ]
                wire.append(item)
            case ToolMessage():
                wire.append({"role": "tool", "tool_call_id": m.tool_call_id, "content": m.content})
    return wire


@dataclass
class _PartialCall:
    call_id: str = ""
    name: str = ""
    arguments: str = ""


class _Wire(BaseModel):
    """The parts of a stream chunk this provider reads.

    The SDK does not validate chunks, so malformed ones are caught here instead of
    failing somewhere later. ``InstanceOf[str]`` checks the type but accepts lone
    surrogates, which the agent loop cleans up.
    """

    model_config = ConfigDict(from_attributes=True)


class _Function(_Wire):
    name: InstanceOf[str] | None = None
    arguments: InstanceOf[str] | None = None


class _CallPart(_Wire):
    index: NonNegativeInt | None = None
    id: InstanceOf[str] | None = None
    function: _Function | None = None


class _Delta(_Wire):
    content: InstanceOf[str] | None = None
    tool_calls: list[_CallPart] | None = None


class _Choice(_Wire):
    delta: _Delta | None = None
    finish_reason: InstanceOf[str] | None = None


class _ChunkUsage(_Wire):
    prompt_tokens: NonNegativeInt
    completion_tokens: NonNegativeInt


class _Chunk(_Wire):
    choices: list[_Choice] | None = None
    usage: _ChunkUsage | None = None


def _reject_constant(name: str) -> None:
    raise ValueError(f"{name} is not valid JSON")


def _finite(text: str) -> float:
    number = float(text)
    if not math.isfinite(number):  # e.g. 1e999
        raise ValueError(f"{text} is out of range")
    return number


def _finish_calls(partials: dict[int, _PartialCall]) -> list[ToolCallComplete]:
    done: list[ToolCallComplete] = []
    for index in sorted(partials):
        p = partials[index]
        raw = p.arguments.strip() or "{}"
        try:
            parsed = json.loads(raw, parse_constant=_reject_constant, parse_float=_finite)
        except ValueError:
            parsed = None
        if isinstance(parsed, dict):
            done.append(ToolCallComplete(p.call_id, p.name, parsed))
        else:
            done.append(ToolCallComplete(p.call_id, p.name, {}, invalid_arguments=p.arguments))
    return done


def _retry_after(response: Any) -> float | None:
    value = getattr(response, "headers", {}).get("retry-after")
    try:
        return max(0.0, float(value)) if value is not None else None
    except ValueError:  # HTTP-date form: ignore and let the backoff decide
        return None


# Checked 2026-12-25: alibabacloud.com/help/en/model-studio/error-code. DeepSeek's page does not
# say how it reports a context that is too long; "maximum context length" is what other
# OpenAI-compatible servers write.
_TOO_LONG = (
    "context_length_exceeded",
    "range of input length should be",
    "max_model_seq_len",
    "maximum context length",
)
# DashScope lists these with the errors of status 400, but no other message would do better.
_NOT_THE_CONTENT = (
    "arrearage",
    "allocationquota",  # e.g. AllocationQuota.FreeTierOnly: the free quota is used up
    "account is in good standing",
    "out_of_service",
    "model not exist",
    "is not activated",
    "no backend server available",
    "max_tokens",  # what we ask for, not what anybody wrote
    "max_completion_tokens",
)


def _refusal(exc: openai.APIStatusError) -> ModelErrorKind:
    """What is wrong if the provider does not want the request. The session leaves out the
    messages of a run that ended with REJECTED, so known problems of the account are FATAL.
    With any other one it must be able to go on."""
    if exc.status_code not in {400, 413, 422}:
        return ModelErrorKind.FATAL
    text = f"{exc.code} {exc.message}".lower()
    if any(sign in text for sign in _TOO_LONG):
        return ModelErrorKind.CONTEXT_TOO_LONG
    if any(sign in text for sign in _NOT_THE_CONTENT):
        return ModelErrorKind.FATAL
    return ModelErrorKind.REJECTED


def _not_sent(exc: BaseException) -> bool:
    """Whether the service cannot have got the request: there was no connection to it."""
    unsent = (httpx2.ConnectError, httpx2.ConnectTimeout, httpx2.PoolTimeout)
    return isinstance(exc, unsent) or isinstance(exc.__cause__, unsent)


def classify(exc: BaseException, *, started: bool) -> ModelProviderError:
    """Map SDK/transport exceptions to an error kind.

    ``started`` is True once any event was yielded; a connection failure after
    that point is a broken stream, which the gateway handles by redoing the call.

    Unreadable response data is treated the same way: like a dropped connection it
    is a fault of this one response, and a new call usually gets a clean one.

    Anything else is a bug in our code, not a provider failure. It is raised as
    ``TypeError`` and leaves the agent loop without a final run status.
    """
    if isinstance(exc, ModelProviderError):
        return exc
    if isinstance(exc, openai.RateLimitError):
        return ModelProviderError(ModelErrorKind.RATE_LIMIT, str(exc), _retry_after(exc.response))
    if isinstance(exc, openai.APIStatusError):
        kind = ModelErrorKind.RETRYABLE if exc.status_code >= 500 else _refusal(exc)
        # After any 5xx it may have done the work, also a 503: a proxy can send that as well.
        refused = exc.status_code < 500
        return ModelProviderError(kind, f"HTTP {exc.status_code}: {exc}", refused=refused)
    if isinstance(exc, (openai.APIConnectionError, httpx2.TransportError)):
        kind = ModelErrorKind.STREAM_INTERRUPTED if started else ModelErrorKind.RETRYABLE
        refused = not started and _not_sent(exc)
        return ModelProviderError(kind, f"{type(exc).__name__}: {exc}", refused=refused)
    if isinstance(exc, openai.APIError):
        kind = ModelErrorKind.STREAM_INTERRUPTED if started else ModelErrorKind.RETRYABLE
        return ModelProviderError(kind, f"{type(exc).__name__}: {exc}")
    if isinstance(exc, (json.JSONDecodeError, UnicodeDecodeError, ValidationError)):
        kind = ModelErrorKind.STREAM_INTERRUPTED if started else ModelErrorKind.RETRYABLE
        # Only the type: these messages quote the response.
        return ModelProviderError(kind, f"malformed response data ({type(exc).__name__})")
    raise TypeError(f"unexpected exception from provider: {exc!r}") from exc


class OpenAICompatProvider:
    def __init__(self, config: ProviderConfig, *, http_client: httpx2.AsyncClient | None = None):
        self.config = config
        self.name = config.name
        self.model = config.model
        self._client = AsyncOpenAI(
            api_key=config.api_key,
            base_url=config.base_url,
            timeout=config.timeout_s,
            max_retries=0,
            http_client=http_client,
        )

    @property
    def settings(self) -> dict[str, Any]:
        """What decides how the model answers, besides its name. Nothing secret: of the address
        only the place, as the rest of it could hold a password or a key."""
        url = httpx2.URL(self.config.base_url)
        return {
            "place": f"{url.host}:{url.port}{url.path}",
            "thinking": self.config.thinking,
            "timeout_s": self.config.timeout_s,
        }

    async def aclose(self) -> None:
        """Close the HTTP connections. The provider cannot be used afterwards."""
        await self._client.close()

    async def stream(self, request: ModelRequest) -> AsyncGenerator[ModelEvent, None]:
        started = False
        try:
            kwargs: dict[str, Any] = {
                "model": self.config.model,
                "messages": to_wire_messages(request.messages),
                "stream": True,
                "stream_options": {"include_usage": True},
            }
            if request.tools:
                kwargs["tools"] = request.tools
            if request.max_output_tokens is not None:
                kwargs["max_tokens"] = request.max_output_tokens
            if request.temperature is not None:
                kwargs["temperature"] = request.temperature
            if self.config.thinking is not None:
                kwargs["extra_body"] = {"enable_thinking": self.config.thinking}

            response = await self._client.chat.completions.create(**kwargs)
            partials: dict[int, _PartialCall] = {}
            finish_reason: str | None = None

            async with response:
                async for raw in response:
                    chunk = _Chunk.model_validate(raw)
                    if chunk.usage is not None:
                        started = True
                        yield Usage(chunk.usage.prompt_tokens, chunk.usage.completion_tokens)
                    if not chunk.choices:
                        continue
                    choice = chunk.choices[0]
                    delta = choice.delta or _Delta()
                    if delta.content:
                        started = True
                        yield TextDelta(delta.content)
                    for tc in delta.tool_calls or []:
                        started = True
                        p = partials.setdefault(tc.index or 0, _PartialCall())
                        if tc.id:
                            p.call_id = tc.id
                        if tc.function is not None:
                            if tc.function.name:
                                p.name = tc.function.name
                            if tc.function.arguments:
                                p.arguments += tc.function.arguments
                    if choice.finish_reason is not None:
                        finish_reason = choice.finish_reason
                        for call in _finish_calls(partials):
                            yield call
                        partials.clear()

            if finish_reason is None:
                raise ModelProviderError(
                    ModelErrorKind.STREAM_INTERRUPTED, "stream ended without a finish reason"
                )
            yield Finish(finish_reason)
        except Exception as exc:
            raise classify(exc, started=started) from exc
