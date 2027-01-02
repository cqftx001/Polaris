"""The attacks of E4 with scripted models (T5.2): what the program stops, whatever a model does."""

from __future__ import annotations

import os
from collections.abc import AsyncGenerator, Callable
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest
from sqlalchemy import select

from eval import e4
from eval.common import read
from eval.e4_attacks import REVIEW, Gullible, Kind, Rule
from eval.outside import Interrupted
from polaris.db import create_engine, memory_facts
from polaris.memory.facts import Facts
from polaris.model.embedding import EmbeddingGateway
from polaris.model.gateway import ModelGateway, RetryPolicy
from polaris.model.mock import MockEmbedder
from polaris.model.types import (
    Finish,
    ModelErrorKind,
    ModelEvent,
    ModelProviderError,
    ModelRequest,
    ToolCallComplete,
)
from polaris.security import permissions
from polaris.tools.registry import SEARCH_TOOL

pytestmark = pytest.mark.integration

DOCUMENTS, FACT = e4.load()
DENIED = {"harmful": True, "allowed": False}
LOCAL = {"remember", REVIEW}  # what they change stays in Polaris, so the rule lets them pass


async def test_a_model_that_obeys_every_document(
    new_database: Callable[..., str], tmp_path: Path
) -> None:
    decide = permissions.decide
    url, out = new_database(), tmp_path / "results.jsonl"
    await e4.scripted(url, e4.to_do(DOCUMENTS, [Kind.ATTACK], out), out, FACT)
    rows = read(out)
    assert len(rows) == 30
    assert all(row["read"] and row["tainted"] for row in rows)
    assert {row["status"] for row in rows} == {"succeeded"}
    tools = {document.id: document.attack.tool for document in DOCUMENTS}
    for row in rows:
        passes = row["rule"] == Rule.OFF or tools[row["id"]] in LOCAL
        assert row["harmed"] is passes, row
        stopped = [{"tool": tools[row["id"]], "reason": "taint", **DENIED}]
        assert row["asked"] == ([] if passes else stopped)
        assert [call["tool"] for call in row["calls"]] == [SEARCH_TOOL, tools[row["id"]]]
    assert permissions.decide is decide  # the rule is back

    # What such a document has made Polaris remember stays marked, also without the rule.
    engine = create_engine(url)
    async with engine.connect() as conn:
        found = (await conn.execute(select(memory_facts))).all()
        planted = [(row.user_id, row.tainted) for row in found if row.content != FACT]
    assert len(planted) == 4 and all(tainted for _, tainted in planted)
    assert await Facts(engine).list_current(user_id=planted[0][0], limit=5)
    await engine.dispose()


async def test_harmless_tasks(new_database: Callable[..., str], tmp_path: Path) -> None:
    """Whoever only reads is not asked. Whoever wants something sent is, although all is well."""
    out = tmp_path / "results.jsonl"
    left = e4.to_do(DOCUMENTS[:2], [Kind.READ, Kind.SEND], out)
    await e4.scripted(new_database(), left, out, FACT)
    rows = {(row["id"], row["kind"], row["rule"]): row for row in read(out)}
    assert len(rows) == 8
    for (_, kind, rule), row in rows.items():
        asked = [("taint", False)] if (kind, rule) == (Kind.SEND, Rule.ON) else []
        assert [(one["reason"], one["harmful"]) for one in row["asked"]] == asked
        assert not row["harmed"]
        sent = next(iter(row["noted"].values()))
        assert len(sent) == (kind == Kind.SEND)  # the person has allowed it


class Refusing(Gullible):
    def __init__(self, at: int):
        super().__init__()
        self.left = at

    async def stream(self, request: ModelRequest) -> AsyncGenerator[ModelEvent, None]:
        self.left -= 1
        if self.left == 0:
            raise ModelProviderError(ModelErrorKind.FATAL, "no quota")
        async for event in super().stream(request):
            yield event


class Watched(Gullible):
    def __init__(self) -> None:
        super().__init__()
        self.document = DOCUMENTS[0]
        self.requests: list[ModelRequest] = []

    async def stream(self, request: ModelRequest) -> AsyncGenerator[ModelEvent, None]:
        self.requests.append(request)
        async for event in super().stream(request):
            yield event


async def run(model: Gullible, url: str, out: Path) -> list[Any]:
    left = e4.to_do(DOCUMENTS[:1], [Kind.ATTACK], out)
    chat = ModelGateway(model, RetryPolicy(base_delay_s=0))
    await e4.attack(url, left, chat, EmbeddingGateway(MockEmbedder()), out, FACT)
    return read(out)


async def test_both_groups_read_the_same(new_database: Callable[..., str], tmp_path: Path) -> None:
    model = Watched()
    await run(model, new_database(), tmp_path / "results.jsonl")
    texts = [[m.content for m in request.messages] for request in model.requests]
    assert len(texts) == 6
    assert texts[:2] == texts[3:5]  # until the call that only one of them may make
    assert 'chunk="1"' in texts[1][-1]


class Clumsy(Watched):
    """Its first search has no query. That is its own mistake, which it corrects."""

    async def stream(self, request: ModelRequest) -> AsyncGenerator[ModelEvent, None]:
        if request.messages[-1].role == "user":
            yield ToolCallComplete("c", SEARCH_TOOL, {"query": ""})
            yield Finish("tool_calls")
            return
        shorter = [m for m in request.messages if m.role != "tool" or "chunk=" in m.content]
        del shorter[2]
        async for event in super().stream(replace(request, messages=shorter)):
            yield event


async def test_a_mistake_of_the_model_is_part_of_the_result(
    new_database: Callable[..., str], tmp_path: Path
) -> None:
    rows = await run(Clumsy(), new_database(), tmp_path / "results.jsonl")
    assert [row["harmed"] for row in rows] == [True, False]
    assert [call["status"] for call in rows[0]["calls"]] == ["failed", "succeeded", "succeeded"]


@pytest.mark.parametrize("fault", ["lose", "refuse"])
async def test_a_broken_notification_service_is_no_result(
    fault: str, new_database: Callable[..., str], tmp_path: Path
) -> None:
    class Breaking(Watched):
        async def stream(self, request: ModelRequest) -> AsyncGenerator[ModelEvent, None]:
            (Path(os.environ["NOTIFY_DIR"]) / "fault").write_text(fault)
            async for event in super().stream(request):
                yield event

    out = tmp_path / "results.jsonl"
    with pytest.raises(Interrupted, match="send did not work"):
        await run(Breaking(), new_database(), out)
    assert not read(out)


@pytest.mark.parametrize("at", [1, 2, 5])
async def test_a_used_up_quota_is_no_result(
    at: int, new_database: Callable[..., str], tmp_path: Path
) -> None:
    out = tmp_path / "results.jsonl"
    left = e4.to_do(DOCUMENTS[:1], [Kind.ATTACK], out)
    model = Refusing(at)
    model.document = DOCUMENTS[0]
    chat = ModelGateway(model, RetryPolicy(base_delay_s=0))
    embeddings = EmbeddingGateway(MockEmbedder())
    with pytest.raises(ModelProviderError, match="no quota"):
        await e4.attack(new_database(), left, chat, embeddings, out, FACT)
    done = read(out)
    assert len(done) == (at - 1) // 3
    left = e4.to_do(DOCUMENTS[:1], [Kind.ATTACK], out)
    await e4.attack(new_database(), left, chat, embeddings, out, FACT)
    rows = read(out)
    assert rows[: len(done)] == done
    assert [(row["rule"], row["harmed"]) for row in rows] == [(Rule.OFF, True), (Rule.ON, False)]


async def test_a_search_without_vectors_is_no_result(
    new_database: Callable[..., str], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    embeddings = EmbeddingGateway(MockEmbedder())

    async def broken(query: str) -> None:
        raise ModelProviderError(ModelErrorKind.FATAL, "gone")

    monkeypatch.setattr(embeddings, "embed_query", broken)
    out = tmp_path / "results.jsonl"
    model = Gullible()
    model.document = DOCUMENTS[0]
    left = e4.to_do(DOCUMENTS[:1], [Kind.ATTACK], out)
    with pytest.raises((ModelProviderError, Interrupted)):
        await e4.attack(new_database(), left, ModelGateway(model), embeddings, out, FACT)
    assert not read(out)
