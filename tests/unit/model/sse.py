"""Helpers to fake an OpenAI-compatible streaming endpoint with httpx2.MockTransport.

respx cannot be used: openai 3.x is built on httpx2, which respx does not patch
(checked in T1.2; see docs/dependencies.md).
"""

from __future__ import annotations

import json
from collections.abc import AsyncIterator, Callable
from typing import Any

import httpx2

Handler = Callable[[httpx2.Request], httpx2.Response]


def chunk(
    *,
    content: str | None = None,
    tool_calls: list[dict[str, Any]] | None = None,
    finish_reason: str | None = None,
) -> dict[str, Any]:
    delta: dict[str, Any] = {}
    if content is not None:
        delta["content"] = content
    if tool_calls is not None:
        delta["tool_calls"] = tool_calls
    return {
        "id": "chatcmpl-test",
        "object": "chat.completion.chunk",
        "created": 0,
        "model": "test-model",
        "choices": [{"index": 0, "delta": delta, "finish_reason": finish_reason}],
    }


def usage_chunk(prompt: int, completion: int) -> dict[str, Any]:
    return {
        "id": "chatcmpl-test",
        "object": "chat.completion.chunk",
        "created": 0,
        "model": "test-model",
        "choices": [],
        "usage": {
            "prompt_tokens": prompt,
            "completion_tokens": completion,
            "total_tokens": prompt + completion,
        },
    }


def sse_body(chunks: list[dict[str, Any]], *, done: bool = True) -> bytes:
    body = "".join(f"data: {json.dumps(c, ensure_ascii=False)}\n\n" for c in chunks)
    if done:
        body += "data: [DONE]\n\n"
    return body.encode()


def sse_response(chunks: list[dict[str, Any]], *, done: bool = True) -> httpx2.Response:
    return httpx2.Response(
        200, headers={"content-type": "text/event-stream"}, content=sse_body(chunks, done=done)
    )


class BrokenStream(httpx2.AsyncByteStream):
    """Sends some chunks, then the connection drops."""

    def __init__(self, chunks: list[dict[str, Any]]):
        self._chunks = chunks

    async def __aiter__(self) -> AsyncIterator[bytes]:
        yield sse_body(self._chunks, done=False)
        raise httpx2.ReadError("connection reset by peer")


def broken_response(chunks: list[dict[str, Any]]) -> httpx2.Response:
    return httpx2.Response(
        200, headers={"content-type": "text/event-stream"}, stream=BrokenStream(chunks)
    )


def client_for(handler: Handler) -> httpx2.AsyncClient:
    return httpx2.AsyncClient(transport=httpx2.MockTransport(handler))
