"""Opt-in retrieval behavior without sending queries or documents to a provider."""

from __future__ import annotations

import asyncio
import json
from dataclasses import replace
from unittest.mock import patch
from uuid import UUID

import httpx2
import pytest

from polaris.rag.refine import Refinements, follow_up, local_rank, rerank, rewrite
from polaris.rag.retrieve import MAX_CONTEXT_CHARS, Hit, parent_context


@pytest.mark.parametrize(
    "query",
    [
        "搜索引擎的倒排索引",
        "查找表的复杂度",
        "搜索算法如何剪枝",
        "其他进程怎么接管",
        "那 MySQL 呢",
        "这个 Kafka 配置为什么错误",
        "根据我的笔记不要搜索 Redis",
        "a lock that never expires",
        "Does Redis support it?",
        "C++17 != C++20",
        '搜索引擎 "a  b" 不包含 foo_bar',
        "IT operations",
        "Is it possible to use Redis as a queue?",
        "Why is it important to index foreign keys?",
        "It is recommended to use UUIDv7?",
        "Is it safe to store JWT in localStorage?",
        "What is it called when two threads wait for each other?",
        "Will it be faster to use HNSW than IVFFlat?",
        "Can it happen that two workers claim the same run?",
        "Does it matter which isolation level MySQL uses?",
        "It's possible to use Redis as a queue?",
        "It’s recommended to use UUIDv7",
        "Why it's important to index foreign keys",
        "Is it worth using Kafka?",
        "Is it OK using MD5?",
        "Is it bad practice storing JWT in localStorage?",
        "Is it true MySQL uses B+ trees?",
        "Is it better Redis or Memcached?",
        "Is it a very good idea, in general, to use Redis?",
        "it 行业面试题",
        "它山之石",
        "搜索 API 的限流策略",
        "查找 key 的时间复杂度",
        "查找 B+ 树节点的过程",
        "搜索\nAPI 的限流策略",
        "查找\nkey 的时间复杂度",
    ],
)
def test_standalone_query_keeps_its_subject(query: str) -> None:
    assert not follow_up(query)
    assert rewrite(query, "Redis 分布式锁") == query


@pytest.mark.parametrize(
    "query",
    [
        "How does it expire?",
        "Does it support reentrancy?",
        "What are their limits?",
        "How do they work?",
        "What is it used for?",
        "Is it thread-safe?",
        "How is it implemented?",
        "How does it differ from ZooKeeper?",
        "它和 ZooKeeper 锁有什么区别",
        "它在什么情况下失效",
        "它支持可重入吗",
        "它们之间有什么区别",
    ],
)
def test_leading_reference_uses_the_previous_turn(query: str) -> None:
    assert follow_up(query)
    assert rewrite(query, "Redis 分布式锁") == f"Redis 分布式锁 {query}"


def test_rewrite_never_truncates_or_flattens_the_current_turn() -> None:
    assert rewrite("搜索：Redis 7 不支持什么？") == "Redis 7 不支持什么？"
    assert rewrite("请帮我查一下它的 TTL", "Redis") == "Redis 它的 TTL"
    assert rewrite("How does it expire?", "lease") == "lease How does it expire?"
    assert rewrite("它的上限", "a" * 181) == "它的上限"
    assert rewrite("它的上限", "notes\nother question") == "它的上限"
    query = "它的" + "x" * 998
    assert rewrite(query, "Redis") == query
    assert rewrite("它的值", "x" * 180, max_chars=184) == "x" * 180 + " 它的值"


def hit(i: int, text: str) -> Hit:
    return Hit(i, UUID(int=1), "manual", ("section",), 1, text, 0.02)


def test_parent_window_is_near_first_bounded_and_deduplicated() -> None:
    a, b = hit(10, "a"), hit(12, "b")
    shared = hit(11, "shared")
    neighbors = {
        (10, 1): shared,
        (12, -1): shared,
        (10, 2): b,
        (12, -2): a,
        (10, -1): hit(9, "x" * (MAX_CONTEXT_CHARS - 7)),
        (10, -2): hit(8, "far"),
        (12, 1): hit(13, "y"),
    }
    result = parent_context([a, b], neighbors, 2)
    assert [h.chunk_id for h in result] == [9, 11, 13]
    assert sum(len(h.text) for h in result) == MAX_CONTEXT_CHARS
    assert not parent_context([a], {(10, 2): hit(12, "across a gap")}, 2)


def test_duplicate_neighbor_is_free_and_does_not_block_expansion() -> None:
    a, b = hit(10, "a"), hit(20, "b")
    far = hit(12, "x" * MAX_CONTEXT_CHARS)
    neighbors = {(10, 1): hit(11, "b"), (10, 2): far}
    assert parent_context([a, b], neighbors, 2) == [far]
    other = replace(b, headings=("other",))
    assert parent_context([a, other], neighbors, 1) == [hit(11, "b")]


@pytest.mark.parametrize(
    "url",
    [
        "https://例え..jp",
        "https://ex\u200bample.jp",
        "https://rank.example/ra\u200bnk",
        "http://remote.example/rank",
        "https://remote.example:65536",
    ],
)
def test_invalid_reranker_is_rejected_at_startup_without_a_token(url: str) -> None:
    with pytest.raises(ValueError):
        Refinements(endpoint=url, model="demo")


@pytest.mark.parametrize("host", ["localhost", "127.0.0.1", "[::1]"])
def test_local_reranker_can_use_http(host: str) -> None:
    Refinements(endpoint=f"http://{host}:8000/rank", model="demo", api_key="local")


def test_rerank_config_rejects_unsafe_auth(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("POLARIS_RERANK_API_KEY", "private")
    monkeypatch.setenv("POLARIS_RERANK_MODEL", "demo")
    for url in ("", "http://remote.example/rank", "https://secret@host", "https://host?k=v"):
        monkeypatch.setenv("POLARIS_RERANK_URL", url)
        with pytest.raises(ValueError):
            Refinements.configured()


@pytest.mark.parametrize("key", ["", "only-for-reranking"])
async def test_remote_reranking_and_optional_key(monkeypatch: pytest.MonkeyPatch, key: str) -> None:
    monkeypatch.setenv("POLARIS_RAG", "rerank")
    monkeypatch.setenv("POLARIS_RERANK_URL", "https://rank.example/v1/rerank")
    monkeypatch.setenv("POLARIS_RERANK_MODEL", "demo")
    monkeypatch.setenv("POLARIS_RERANK_API_KEY", key)
    options = Refinements.configured()
    assert not key or key not in repr(options)
    hits = [hit(1, "needle"), hit(2, "other")]

    def answer(request: httpx2.Request) -> httpx2.Response:
        assert request.headers.get("authorization") == (f"Bearer {key}" if key else None)
        assert json.loads(request.content) == {
            "query": "needle",
            "model": "demo",
            "top_n": 2,
            "documents": ["section needle", "section other"],
        }
        return httpx2.Response(
            200,
            json={
                "results": [
                    {"index": 1, "relevance_score": 0.9},
                    {"index": 0, "relevance_score": 0.1},
                ]
            },
        )

    client = httpx2.AsyncClient(transport=httpx2.MockTransport(answer))
    with patch("polaris.rag.refine.httpx2.AsyncClient", return_value=client) as factory:
        assert await rerank("needle", ["needle"], hits, options) == [
            replace(hits[1], score=0.9),
            replace(hits[0], score=0.1),
        ]
    factory.assert_called_once_with(trust_env=False, follow_redirects=False)


@pytest.mark.parametrize(
    "failure", ["nested", "large", "partial", "401", "redirect", "timeout", "cancel"]
)
async def test_reranker_failure_is_local_and_cancellation_propagates(
    failure: str, caplog: pytest.LogCaptureFixture
) -> None:
    options = Refinements(rerank=True, endpoint="https://rank.example", model="m", api_key="secret")
    hits = [hit(1, "private text"), hit(2, "needle")]

    def answer(request: httpx2.Request) -> httpx2.Response:
        if failure == "timeout":
            raise httpx2.ReadTimeout("secret")
        if failure == "cancel":
            raise asyncio.CancelledError
        if failure == "nested":
            return httpx2.Response(200, content=b"[" * 5000 + b"]" * 5000)
        if failure == "large":
            ranking = (
                b'{"results":[{"index":0,"relevance_score":1},{"index":1,"relevance_score":0}]}'
            )
            return httpx2.Response(200, content=b" " * 65536 + ranking)
        if failure == "401":
            return httpx2.Response(401, text="secret")
        if failure == "redirect":
            return httpx2.Response(307, headers={"Location": "https://other.example"})
        return httpx2.Response(200, json={"results": [{"index": 0, "relevance_score": 1}]})

    client = httpx2.AsyncClient(transport=httpx2.MockTransport(answer))
    with patch("polaris.rag.refine.httpx2.AsyncClient", return_value=client):
        if failure == "cancel":
            with pytest.raises(asyncio.CancelledError):
                await rerank("needle", ["needle"], hits, options)
            return
        assert await rerank("needle", ["needle"], hits, options) == local_rank(hits, ["needle"])
    assert "using local reranking" in caplog.text
    assert "secret" not in caplog.text and "private text" not in caplog.text


def test_radius_is_opt_in_and_bounded(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("POLARIS_RAG", "parents")
    monkeypatch.delenv("POLARIS_RAG_PARENT_RADIUS", raising=False)
    assert Refinements.configured().parent_radius == 1
    monkeypatch.setenv("POLARIS_RAG_PARENT_RADIUS", "2")
    assert Refinements.configured().parent_radius == 2


@pytest.mark.parametrize("invalid", ["0", "3", "1.5"])
def test_invalid_radius_names_setting(monkeypatch: pytest.MonkeyPatch, invalid: str) -> None:
    monkeypatch.setenv("POLARIS_RAG_PARENT_RADIUS", invalid)
    with pytest.raises(ValueError, match="POLARIS_RAG_PARENT_RADIUS"):
        Refinements.configured()


@pytest.mark.parametrize("value", ["", " "])
def test_empty_radius_uses_default(monkeypatch: pytest.MonkeyPatch, value: str) -> None:
    monkeypatch.setenv("POLARIS_RAG_PARENT_RADIUS", value)
    assert Refinements.configured().parent_radius == 1
