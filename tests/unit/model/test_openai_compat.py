from __future__ import annotations

import json
import sys
from typing import Any

import httpx2
import pytest

from polaris.core.messages import (
    AssistantMessage,
    SystemMessage,
    ToolCall,
    ToolMessage,
    UserMessage,
)
from polaris.model.mock import collect
from polaris.model.openai_compat import (
    DEEPSEEK_BASE_URL,
    OpenAICompatProvider,
    ProviderConfig,
    classify,
    load_provider_config,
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
from tests.unit.model.sse import (
    Handler,
    broken_response,
    chunk,
    client_for,
    sse_body,
    sse_response,
    usage_chunk,
)

CONFIG = ProviderConfig(name="test", base_url="http://llm.test/v1", api_key="sk-test", model="m-1")
OLLAMA = load_provider_config("ollama", {"POLARIS_OLLAMA_MODEL": "m-1"})
REQ = ModelRequest(messages=[UserMessage(content="讲讲 B+ 树")])


@pytest.fixture(autouse=True, params=[CONFIG, OLLAMA], ids=["hosted", "ollama"])
def _each_provider(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> None:
    """All of them keep the same contract."""
    monkeypatch.setattr(sys.modules[__name__], "CONFIG", request.param)


def provider(handler: Handler) -> OpenAICompatProvider:
    return OpenAICompatProvider(CONFIG, http_client=client_for(handler))


async def drain(p: OpenAICompatProvider, req: ModelRequest = REQ) -> list[ModelEvent]:
    return await collect(p.stream(req))


async def test_text_stream_with_usage_and_request_shape() -> None:
    seen: list[dict[str, Any]] = []

    def handler(request: httpx2.Request) -> httpx2.Response:
        seen.append(json.loads(request.content))
        return sse_response(
            [
                chunk(content="B+ "),
                chunk(content="树"),
                chunk(finish_reason="stop"),
                usage_chunk(9, 2),
            ]
        )

    tool_def = {"type": "function", "function": {"name": "search", "parameters": {}}}
    req = ModelRequest(
        messages=[
            SystemMessage(content="sys"),
            UserMessage(content="q"),
            AssistantMessage(tool_calls=(ToolCall(id="c1", name="search", arguments={"q": "树"}),)),
            ToolMessage(tool_call_id="c1", name="search", content="hit"),
        ],
        tools=[tool_def],
        max_output_tokens=256,
        temperature=0,
    )

    events = await drain(provider(handler), req)

    assert events == [TextDelta("B+ "), TextDelta("树"), Usage(9, 2), Finish("stop")]
    body = seen[0]
    assert body["model"] == "m-1"
    assert body["stream"] is True
    assert body["stream_options"] == {"include_usage": True}
    assert body["max_tokens"] == 256
    assert body["temperature"] == 0
    assert body["tools"] == [tool_def]
    assert body["messages"] == [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "q"},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "c1",
                    "type": "function",
                    "function": {"name": "search", "arguments": '{"q": "树"}'},
                }
            ],
        },
        {"role": "tool", "tool_call_id": "c1", "content": "hit"},
    ]


async def test_interleaved_tool_call_fragments_are_assembled_in_index_order() -> None:
    def tc(index: int, **fields: Any) -> dict[str, Any]:
        item: dict[str, Any] = {"index": index}
        if "id" in fields:
            item["id"] = fields["id"]
            item["type"] = "function"
        item["function"] = {k: v for k, v in fields.items() if k in ("name", "arguments")}
        return item

    chunks = [
        chunk(tool_calls=[tc(0, id="a", name="search", arguments='{"q": "B')]),
        chunk(tool_calls=[tc(1, id="b", name="read_file", arguments='{"pa')]),
        chunk(tool_calls=[tc(0, arguments='+ 树"}')]),
        chunk(tool_calls=[tc(1, arguments='th": "x.md"}')]),
        chunk(finish_reason="tool_calls"),
        usage_chunk(20, 8),
    ]

    events = await drain(provider(lambda r: sse_response(chunks)))

    assert events == [
        ToolCallComplete("a", "search", {"q": "B+ 树"}),
        ToolCallComplete("b", "read_file", {"path": "x.md"}),
        Usage(20, 8),
        Finish("tool_calls"),
    ]


async def test_invalid_json_arguments_are_flagged_not_raised() -> None:
    chunks = [
        chunk(
            tool_calls=[
                {
                    "index": 0,
                    "id": "a",
                    "type": "function",
                    "function": {"name": "s", "arguments": '{"q": '},
                }
            ]
        ),
        chunk(finish_reason="length"),
    ]

    events = await drain(provider(lambda r: sse_response(chunks)))

    assert events[0] == ToolCallComplete("a", "s", {}, invalid_arguments='{"q": ')
    assert events[-1] == Finish("length")


async def test_non_object_json_arguments_are_flagged() -> None:
    chunks = [
        chunk(
            tool_calls=[
                {
                    "index": 0,
                    "id": "a",
                    "type": "function",
                    "function": {"name": "s", "arguments": "[1]"},
                }
            ]
        ),
        chunk(finish_reason="tool_calls"),
    ]
    events = await drain(provider(lambda r: sse_response(chunks)))
    assert events[0] == ToolCallComplete("a", "s", {}, invalid_arguments="[1]")


async def _error_kind(handler: Handler) -> ModelProviderError:
    with pytest.raises(ModelProviderError) as info:
        await drain(provider(handler))
    return info.value


async def test_429_is_rate_limit_with_retry_after() -> None:
    err = await _error_kind(
        lambda r: httpx2.Response(
            429, headers={"retry-after": "2"}, json={"error": {"message": "slow down"}}
        )
    )
    assert err.kind is ModelErrorKind.RATE_LIMIT
    assert err.retry_after == 2.0


async def test_429_with_http_date_retry_after_falls_back_to_backoff() -> None:
    err = await _error_kind(
        lambda r: httpx2.Response(
            429, headers={"retry-after": "Wed, 21 Oct 2026 07:28:00 GMT"}, json={"error": {}}
        )
    )
    assert err.kind is ModelErrorKind.RATE_LIMIT
    assert err.retry_after is None


@pytest.mark.parametrize(
    ("status", "kind", "refused"),
    [
        (500, ModelErrorKind.RETRYABLE, False),  # it may have done the work before
        (502, ModelErrorKind.RETRYABLE, False),
        (504, ModelErrorKind.RETRYABLE, False),
        (503, ModelErrorKind.RETRYABLE, False),
        (429, ModelErrorKind.RATE_LIMIT, True),
        (400, ModelErrorKind.REJECTED, True),
        (413, ModelErrorKind.REJECTED, True),
        (422, ModelErrorKind.REJECTED, True),
        (401, ModelErrorKind.FATAL, True),
        (402, ModelErrorKind.FATAL, True),
        (403, ModelErrorKind.FATAL, True),
        (404, ModelErrorKind.FATAL, True),
    ],
)
async def test_status_codes_are_classified(
    status: int, kind: ModelErrorKind, refused: bool
) -> None:
    err = await _error_kind(lambda r: httpx2.Response(status, json={"error": {"message": "x"}}))
    assert (err.kind, err.refused) == (kind, refused)


@pytest.mark.parametrize(
    ("code", "message", "kind"),
    [
        ("invalid_parameter_error", "Range of input length should be [1, 9]", "context_too_long"),
        ("context_length_exceeded", "x", "context_too_long"),
        ("Arrearage", "Access denied", "fatal"),  # no message of the user is to blame
        ("AllocationQuota.FreeTierOnly", "Free quota exhausted. To continue ...", "fatal"),
        ("invalid_parameter_error", "Range of max_tokens should be [1, 4096]", "fatal"),
        ("data_inspection_failed", "Input data may be inappropriate", "rejected"),
    ],
)
async def test_errors_with_status_400_are_told_apart(code: str, message: str, kind: str) -> None:
    body = {"error": {"code": code, "message": message}}
    err = await _error_kind(lambda r: httpx2.Response(400, json=body))
    assert err.kind == kind


@pytest.mark.parametrize(
    ("error", "refused"),
    [
        (httpx2.ReadTimeout, False),  # it has the request, and may still work on it
        (httpx2.ReadError, False),
        (httpx2.ConnectTimeout, True),  # it never got it
        (httpx2.ConnectError, True),
    ],
)
async def test_no_answer_at_all_is_retryable(
    error: type[httpx2.TransportError], refused: bool
) -> None:
    def handler(request: httpx2.Request) -> httpx2.Response:
        raise error("no answer", request=request)

    err = await _error_kind(handler)
    assert (err.kind, err.refused) == (ModelErrorKind.RETRYABLE, refused)


async def test_connection_drop_mid_stream_is_stream_interrupted() -> None:
    p = provider(lambda r: broken_response([chunk(content="部分")]))
    seen: list[ModelEvent] = []

    with pytest.raises(ModelProviderError) as info:
        async for event in p.stream(REQ):
            seen.append(event)

    assert seen == [TextDelta("部分")]
    assert info.value.kind is ModelErrorKind.STREAM_INTERRUPTED


async def test_stream_without_finish_reason_is_stream_interrupted() -> None:
    err = await _error_kind(lambda r: sse_response([chunk(content="half")]))
    assert err.kind is ModelErrorKind.STREAM_INTERRUPTED


OK_CHUNK = sse_body([chunk(content="a")], done=False)


@pytest.mark.parametrize(
    "data",
    [
        b'{"id":',
        b'{"id":"\xff"}',
        b"null",
        b"[1]",
        b'{"choices": [null]}',
        b'{"choices": [{"delta": {"content": 5}}]}',
        b'{"choices": [], "usage": {"prompt_tokens": null, "completion_tokens": 1}}',
    ],
)
@pytest.mark.parametrize(
    ("before", "kind"),
    [(b"", ModelErrorKind.RETRYABLE), (OK_CHUNK, ModelErrorKind.STREAM_INTERRUPTED)],
)
async def test_malformed_response_data_is_a_retryable_provider_error(
    data: bytes, before: bytes, kind: ModelErrorKind
) -> None:
    def handler(request: httpx2.Request) -> httpx2.Response:
        body = before + b"data: " + data + b"\n\ndata: [DONE]\n\n"
        return httpx2.Response(200, headers={"content-type": "text/event-stream"}, content=body)

    config = ProviderConfig(name="t", base_url="http://test/v1", api_key="k", model="m")
    provider = OpenAICompatProvider(config, http_client=client_for(handler))
    with pytest.raises(ModelProviderError) as info:
        async for _ in provider.stream(ModelRequest([UserMessage(content="hi")])):
            pass
    assert info.value.kind is kind
    assert "malformed" in str(info.value)


def test_unknown_exceptions_are_not_swallowed() -> None:
    with pytest.raises(TypeError):
        classify(KeyError("bug"), started=False)


def test_load_provider_config() -> None:
    ds = load_provider_config(
        "deepseek", {"DEEPSEEK_API_KEY": "sk-secret-123", "POLARIS_DEEPSEEK_MODEL": "m"}
    )
    assert ds.base_url == DEEPSEEK_BASE_URL
    assert "sk-secret-123" not in repr(ds)

    qwen = load_provider_config(
        "qwen",
        {
            "DASHSCOPE_BASE_URL": "https://ws.example/compatible-mode/v1",
            "DASHSCOPE_API_KEY": "k",
            "POLARIS_QWEN_MODEL": "q",
        },
    )
    assert qwen.model == "q"
    assert qwen.thinking is None

    assert (OLLAMA.name, OLLAMA.base_url) == ("ollama", "http://127.0.0.1:11434/v1")
    env = {"POLARIS_OLLAMA_MODEL": "m", "POLARIS_OLLAMA_URL": "http://box:1/"}
    assert load_provider_config("ollama", env).base_url == "http://box:1/v1"
    for url in (
        "box:11434",
        "http://",
        "http://box:11434x",
        "http://box:port",
        "http://box:11434/v1",
        "http://box:11434/api",
        "http://me:tell-nobody@box:11434",
    ):
        with pytest.raises(ValueError, match="POLARIS_OLLAMA_URL") as error:
            load_provider_config("ollama", {**env, "POLARIS_OLLAMA_URL": url})
        assert "tell-nobody" not in str(error.value)
    with pytest.raises(ValueError, match="POLARIS_OLLAMA_MODEL"):
        load_provider_config("ollama", {})

    with pytest.raises(ValueError, match="DASHSCOPE_BASE_URL"):
        load_provider_config("qwen", {"DASHSCOPE_API_KEY": "k", "POLARIS_QWEN_MODEL": "q"})
    with pytest.raises(ValueError, match="POLARIS_DEEPSEEK_MODEL"):
        load_provider_config("deepseek", {"DEEPSEEK_API_KEY": "k"})
    with pytest.raises(ValueError, match="unknown provider"):
        load_provider_config("other", {})


@pytest.mark.parametrize("number", ["NaN", "-Infinity", "1e999", "-1e999"])
async def test_arguments_with_unusable_numbers_are_flagged_as_invalid(number: str) -> None:
    raw = f'{{"x": [{number}]}}'
    call = {
        "index": 0,
        "id": "a",
        "type": "function",
        "function": {"name": "s", "arguments": raw},
    }
    chunks = [chunk(tool_calls=[call]), chunk(finish_reason="tool_calls")]
    events = await drain(provider(lambda r: sse_response(chunks)))
    assert events[0] == ToolCallComplete("a", "s", {}, invalid_arguments=raw)


async def test_closing_the_provider_closes_its_http_client() -> None:
    client = client_for(lambda request: httpx2.Response(200))
    await OpenAICompatProvider(CONFIG, http_client=client).aclose()
    assert client.is_closed


async def test_the_thoughts_of_a_model_are_left_out() -> None:
    """As Ollama 0.40 and DashScope send them."""
    thought = chunk(content="")
    thought["choices"][0]["delta"] |= {"reasoning": "Okay", "reasoning_content": "Okay"}
    chunks = [thought, chunk(content="Yes"), chunk(finish_reason="stop"), usage_chunk(11, 3)]
    events = await drain(provider(lambda request: sse_response(chunks)))
    assert events == [TextDelta("Yes"), Usage(11, 3), Finish("stop")]


@pytest.mark.parametrize("pieces", [1, 4])
async def test_thoughts_before_and_between_tool_calls(pieces: int) -> None:
    """In the form that DashScope documents for GLM: the arguments of a call come in one piece, or
    with ``tool_stream`` in several. Written from the documentation, not recorded."""

    def delta(**fields: Any) -> dict[str, Any]:
        made = chunk()
        made["choices"][0]["delta"] = {"content": None, "reasoning_content": None, **fields}
        return made

    chunks = []
    for index, (name, arguments) in enumerate([("search", '{"q": "B+ 树"}'), ("now", "{}")]):
        chunks.append(delta(reasoning_content="Let me see"))
        size = -(-len(arguments) // pieces)
        for start in range(0, len(arguments), size):
            function: dict[str, Any] = {"arguments": arguments[start : start + size]}
            call: dict[str, Any] = {"index": index, "type": "function", "function": function}
            if start == 0:
                call["id"], function["name"] = f"call_{index}", name
            else:
                call["id"], function["name"] = "", None
            chunks.append(delta(tool_calls=[call]))
    chunks += [chunk(finish_reason="tool_calls"), usage_chunk(30, 12)]
    assert await drain(provider(lambda request: sse_response(chunks))) == [
        ToolCallComplete("call_0", "search", {"q": "B+ 树"}),
        ToolCallComplete("call_1", "now", {}),
        Usage(30, 12),
        Finish("tool_calls"),
    ]


@pytest.mark.parametrize(("setting", "sent"), [("on", True), ("off", False), ("", None)])
async def test_thinking_is_sent_only_if_it_is_set(setting: str, sent: bool | None) -> None:
    seen: list[dict[str, Any]] = []

    def handler(request: httpx2.Request) -> httpx2.Response:
        seen.append(json.loads(request.content))
        return sse_response([chunk(content="Yes"), chunk(finish_reason="stop")])

    env = {"DASHSCOPE_BASE_URL": "https://ws.example/v1", "DASHSCOPE_API_KEY": "k"}
    env |= {"POLARIS_QWEN_MODEL": "q", "POLARIS_QWEN_THINKING": setting}
    config = load_provider_config("qwen", env)
    await drain(OpenAICompatProvider(config, http_client=client_for(handler)))
    assert seen[0].get("enable_thinking") is sent
    assert ("enable_thinking" in seen[0]) is (sent is not None)

    with pytest.raises(ValueError, match="POLARIS_QWEN_THINKING"):
        load_provider_config("qwen", {**env, "POLARIS_QWEN_THINKING": "false"})
