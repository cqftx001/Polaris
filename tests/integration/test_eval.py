"""The steps of the E1 evaluation with a few notes and no real model (T2.7)."""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path

import pytest

from eval import e1
from eval.common import read, sha256
from polaris.model.embedding import EmbeddingGateway
from polaris.model.gateway import ModelGateway, RetryPolicy
from polaris.model.mock import Fail, MockEmbedder, MockProvider, Text
from polaris.model.types import ModelErrorKind, ModelProviderError

pytestmark = pytest.mark.integration

CORPUS = {
    "a.md": "# 事务\n\n隔离级别有四种，默认是可重复读。".encode(),
    "b.md": "# 缓存\n\n雪崩是大量键同时过期。".encode(),
}


def question(id_: str, text: str, evidence: str) -> e1.Question:
    return e1.Question(
        id=id_,
        split="test",
        answerable=True,
        category="mysql",
        type="fact",
        language="zh",
        question=text,
        evidence=(evidence,),
        sources=("notes/a.md",),
        key_points=("一点",),
    )


QUESTIONS = [
    question("q1", "默认的隔离级别是什么？", "默认是可重复读"),
    question("q2", "什么是雪崩？", "大量键同时过期"),
]
VERDICT = {"points": [True], "wrong": False, "declined": False, "citations": {}}


async def test_from_the_notes_to_the_judgements(
    new_database: Callable[..., str], tmp_path: Path
) -> None:
    database, embeddings = new_database(), EmbeddingGateway(MockEmbedder())
    assert await e1.index(database, CORPUS, embeddings) == 2

    out = tmp_path / "search.jsonl"
    await e1.search(database, QUESTIONS[:1], e1.Models(embeddings), out)
    await e1.search(database, QUESTIONS, e1.Models(embeddings), out)  # goes on, repeats nothing
    found = {(row["question"], row["mode"]): row["rank"] for row in read(out)}
    assert len(read(out)) == len(found) == 6
    assert set(found.values()) == {1}

    # The quota ends in the middle, and the next call goes on from there.
    out = tmp_path / "answers.jsonl"
    provider = MockProvider(
        [[Text("可重复读[c1][c2]")], [Text("可重复读[c99]")], [Fail(ModelErrorKind.FATAL)]]
    )
    chat = ModelGateway(provider, RetryPolicy(max_attempts=1))
    with pytest.raises(ModelProviderError):
        await e1.answer(database, QUESTIONS, e1.Models(embeddings, chat), out, 1)
    assert len(read(out)) == 2
    provider = MockProvider([[Text("不知道")]] * 4)
    await e1.answer(database, QUESTIONS, e1.Models(embeddings, ModelGateway(provider)), out, 1)
    answers = read(out)
    assert len(answers) == 6
    assert [row["mode"] for row in answers[:3]] == ["hybrid", "keyword", "vector"]
    assert "默认是可重复读" in provider.requests[0].messages[1].content
    assert {request.temperature for request in provider.requests} == {0}
    assert answers[1]["citations"] == {"c99": "unknown"}

    out = tmp_path / "judgements.jsonl"
    first = answers[0]
    assert set(first["passages"]) == set(first["citations"])
    verdict = VERDICT | {"citations": dict.fromkeys(first["passages"], True)}
    turns = [[Text("no object")], [Text(json.dumps(verdict))]]
    turns += [[Text(json.dumps(VERDICT))]] * 4 + [[Text("?")], [Text("?")]]
    judge = MockProvider(turns)
    await e1.judge(QUESTIONS, answers, e1.Models(chat=ModelGateway(judge)), out)
    given = [row["verdict"] for row in read(out)]
    assert given == [verdict, *[VERDICT] * 4, None]
    assert not any(mode in str(judge.requests) for mode in ("hybrid", "keyword", "vector"))


async def test_documents_without_vectors_stop_the_run(
    new_database: Callable[..., str], tmp_path: Path
) -> None:
    database = new_database()
    await e1.index(database, CORPUS, EmbeddingGateway(MockEmbedder()))
    other = MockEmbedder()
    other.model = "another"
    with pytest.raises(RuntimeError, match="without vectors"):
        await e1.search(
            database, QUESTIONS, e1.Models(EmbeddingGateway(other)), tmp_path / "search.jsonl"
        )


async def test_an_incomplete_index_is_not_used(new_database: Callable[..., str]) -> None:
    database = new_database()
    refused = ModelProviderError(ModelErrorKind.FATAL, "quota")
    embeddings = EmbeddingGateway(MockEmbedder(None, refused), policy=RetryPolicy(max_attempts=1))
    with pytest.raises(RuntimeError, match="could not be read or embedded"):
        await e1.index(database, CORPUS, embeddings)
    with pytest.raises(RuntimeError, match="not complete"):
        await e1.indexed(database, CORPUS)

    database = new_database()
    with pytest.raises(RuntimeError, match="not complete"):
        await e1.indexed(database, CORPUS)
    await e1.index(database, CORPUS, EmbeddingGateway(MockEmbedder()))
    first = await e1.indexed(database, CORPUS)
    assert first["chunks"] == 2
    assert await e1.indexed(database, CORPUS) == first
    with pytest.raises(RuntimeError, match="not complete"):
        await e1.indexed(database, ["a.md"])
    hashes, model = (
        [sha256(data) for data in CORPUS.values()],
        EmbeddingGateway(MockEmbedder()).model,
    )
    assert await e1.indexed(database, CORPUS, hashes=hashes, model=model) == first
    with pytest.raises(RuntimeError, match="other files"):
        await e1.indexed(database, CORPUS, hashes=[*hashes[1:], sha256(b"new")], model=model)
    with pytest.raises(RuntimeError, match="other files"):  # the right contents, but exchanged
        await e1.indexed(database, CORPUS, hashes=hashes[::-1], model=model)
    with pytest.raises(RuntimeError, match="another embedding model"):
        await e1.indexed(database, CORPUS, hashes=hashes, model="new")
