"""Opt-in hybrid refinements. No document text leaves the process by default."""

from __future__ import annotations

import asyncio
import json
import logging
import math
import os
import re
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING
from urllib.parse import urlsplit

import httpx2

if TYPE_CHECKING:
    from polaris.rag.retrieve import Hit

logger = logging.getLogger(__name__)
_MAX_REPLY_BYTES = 64 * 1024
_MAX_HISTORY = 180
MAX_PARENT_RADIUS = 2
# A bare prefix can be part of a noun (搜索引擎, 查找表). Only strip an
# unambiguous request or an explicitly delimited command.
_FILLER = re.compile(
    r"^(?:请问|请帮我|帮我|麻烦你|请你|请)?"
    r"(?:(?:查一下|搜索一下|查找一下|介绍一下|解释一下)[，,：:\s]*|(?:查找|搜索)[：:]\s*)"
)
# Match a leading reference, not a substring like 其他 or a relative clause
# such as "the policy that ...". Ambiguous queries stay independent.
_FOLLOW = re.compile(
    r"^(?:那[，,\s]*)?(?:它(?!山之石)|(?:前者|后者)(?=的|呢|[？?]|怎么|如何|为什么|是|能|会|有|$)"
    r"|(?:这个|这种|上述)(?=的|呢|[？?]|怎么|如何|为什么|是否|$))"
    r"|^(?:(?:how|why|when|where|what)\s+)?"
    # Keep short references like "what is it used for?" but avoid longer ambiguous clauses.
    r"(?!(?:is\s+it|(?:(?:can|will|would)\s+)?it(?:\s+(?:is|be)|['’]s))(?:\s+\S+){3,})"
    r"(?:(?:does|do|is|are|can|will|would)\s+)?"
    # Exclude IT topics and impersonal uses such as "is it safe to ...".
    r"(?!it\s*[\u3400-\u9fff])"
    r"(?!it(?:\s+[\w'-]+){1,4}?\s+(?:to|that|when|whether|if|which)\b)"
    r"(?!(?-i:IT)\b)(?:it|its|they|their)\b",
    re.I,
)


@dataclass(frozen=True)
class Refinements:
    rewrite: bool = False
    rerank: bool = False
    parents: bool = False
    endpoint: str = ""
    model: str = ""
    api_key: str = field(default="", repr=False)
    parent_radius: int = 1

    def __post_init__(self) -> None:
        if not 1 <= self.parent_radius <= MAX_PARENT_RADIUS:
            raise ValueError(f"POLARIS_RAG_PARENT_RADIUS must be between 1 and {MAX_PARENT_RADIUS}")
        if self.api_key and (not self.endpoint or not re.fullmatch(r"[!-~]+", self.api_key)):
            raise ValueError("configure a reranker URL and a valid bearer token")
        if not self.endpoint:
            return
        if any(c.isspace() or ord(c) < 32 or c == "\u200b" for c in self.endpoint):
            raise ValueError("invalid reranker endpoint")
        try:
            url = httpx2.URL(self.endpoint)
        except httpx2.InvalidURL:
            raise ValueError("invalid reranker endpoint") from None
        # urlsplit also checks the port range and detects empty userinfo.
        parts = urlsplit(self.endpoint)
        if (
            url.scheme not in {"http", "https"}
            or not url.host
            or not parts.hostname
            or parts.username is not None
            or parts.query
            or parts.fragment
            or parts.port == 0
            or not self.model.strip()
        ):
            raise ValueError("configure an HTTP reranker endpoint and model")
        if url.scheme != "https" and url.host not in {"localhost", "127.0.0.1", "::1"}:
            raise ValueError("use HTTPS for remote reranking")

    @classmethod
    def configured(cls) -> Refinements:
        names = {x.strip() for x in os.getenv("POLARIS_RAG", "").split(",") if x.strip()}
        if names - {"rewrite", "rerank", "parents"}:
            raise ValueError("unknown POLARIS_RAG option")
        url = os.getenv("POLARIS_RERANK_URL", "")
        model = os.getenv("POLARIS_RERANK_MODEL", "")
        key = os.getenv("POLARIS_RERANK_API_KEY", "")
        try:
            radius = int(os.getenv("POLARIS_RAG_PARENT_RADIUS", "").strip() or "1")
        except ValueError:
            raise ValueError("POLARIS_RAG_PARENT_RADIUS must be an integer") from None
        return cls(
            "rewrite" in names, "rerank" in names, "parents" in names, url, model, key, radius
        )


def _core(query: str) -> str:
    trimmed = query.strip()
    return _FILLER.sub("", trimmed).strip() or trimmed or query


def follow_up(query: str) -> bool:
    return bool(_FOLLOW.match(_core(query)))


def rewrite(query: str, previous: str = "", *, max_chars: int = 1000) -> str:
    """Preserve the complete current query. Never splice in a fragment of history."""
    core = _core(query)
    subject = previous.strip()
    if (
        subject
        and len(subject) <= _MAX_HISTORY
        and len(subject.splitlines()) == 1
        and len(subject) + 1 + len(core) <= max_chars
        and subject not in core
        and _FOLLOW.match(core)
    ):
        return f"{subject} {core}"
    return core


def local_rank(hits: list[Hit], words: list[str]) -> list[Hit]:
    """A bounded second pass. Reward term coverage, section matches and dense rank."""
    if not words:
        return hits
    ranked = []
    for hit in hits:
        heading = " ".join(hit.headings).casefold()
        body = hit.text.casefold()
        cover = sum(w in body or w in heading for w in words) / len(words)
        title = sum(w in heading for w in words) / len(words)
        dense = 1 / math.sqrt(hit.vector_rank) if hit.vector_rank else 0.0
        score = 0.30 * min(1.0, hit.score * 30) + 0.35 * dense + 0.25 * cover + 0.10 * title
        ranked.append(replace(hit, score=score))
    return sorted(ranked, key=lambda h: -h.score)


def ranked_results(hits: list[Hit], payload: object) -> list[Hit]:
    if not isinstance(payload, dict) or not isinstance(payload.get("results"), list):
        raise ValueError("invalid reranker response")
    scores: dict[int, float] = {}
    for row in payload["results"]:
        if not isinstance(row, dict):
            raise ValueError("invalid result")
        i, score = row.get("index"), row.get("relevance_score")
        if (
            type(i) is not int
            or not 0 <= i < len(hits)
            or i in scores
            or isinstance(score, bool)
            or not isinstance(score, (int, float))
            or not math.isfinite(score)
        ):
            raise ValueError("invalid ranking")
        scores[i] = score
    if len(scores) != len(hits):
        raise ValueError("partial ranking")
    return [
        replace(hits[i], score=scores[i])
        for i in sorted(range(len(hits)), key=lambda i: -scores[i])
    ]


async def _remote(query: str, hits: list[Hit], options: Refinements) -> list[Hit]:
    headers = {"Authorization": f"Bearer {options.api_key}"} if options.api_key else {}
    body = {
        "query": query,
        "model": options.model,
        "top_n": len(hits),
        "documents": [" ".join((*h.headings, h.text)) for h in hits],
    }
    async with (
        asyncio.timeout(2),
        httpx2.AsyncClient(trust_env=False, follow_redirects=False) as client,
        client.stream("POST", options.endpoint, headers=headers, json=body) as reply,
    ):
        reply.raise_for_status()
        data = bytearray()
        async for block in reply.aiter_bytes():
            if len(data) + len(block) > _MAX_REPLY_BYTES:
                raise ValueError("reranker response too large")
            data.extend(block)
    return ranked_results(hits, json.loads(data))


async def rerank(query: str, words: list[str], hits: list[Hit], options: Refinements) -> list[Hit]:
    if not hits:
        return hits
    if options.endpoint:
        try:
            return await _remote(query, hits, options)
        except (TimeoutError, httpx2.HTTPError, ValueError, OverflowError, RecursionError) as error:
            # Never log the request, credentials, server response or document text.
            logger.warning("using local reranking: %s", type(error).__name__)
    return await asyncio.to_thread(local_rank, hits, words)
