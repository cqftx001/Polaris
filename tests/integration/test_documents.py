"""Uploading documents: deduplication, isolation, retries, crashes and the API (T2.1)."""

from __future__ import annotations

import asyncio
import json
import logging
import os
import signal
import sys
from collections.abc import AsyncIterator, Callable, Iterator
from contextlib import asynccontextmanager
from typing import Any
from uuid import UUID, uuid4

import httpx2
import pytest
import redis.asyncio as redis
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from sqlalchemy import text
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncEngine

from polaris.api.app import MAX_BODY_BYTES
from polaris.config import load_settings
from polaris.db import create_engine
from polaris.model.embedding import EmbeddingGateway
from polaris.model.gateway import RetryPolicy
from polaris.model.mock import MockEmbedder
from polaris.model.types import ModelErrorKind, ModelProviderError
from polaris.observability import logs, tracing
from polaris.rag.documents import MAX_ATTEMPTS, DocumentNotFound, DocumentRecord, Documents
from polaris.rag.extraction import extract
from polaris.rag.ingest import Ingester
from polaris.rag.parsing import MAX_FILE_BYTES, DocumentError, Format
from polaris.rag.status import Collection
from polaris.rag.terms import terms
from tests.files import MARKDOWN, pdf, slides
from tests.integration.api_server import ALICE, BOB, Api, running_server

pytestmark = pytest.mark.integration

DATA = MARKDOWN.encode()
SECRET = "tell-nobody"


@pytest.fixture
async def own_engine(new_database: Callable[..., str]) -> AsyncIterator[AsyncEngine]:
    """An ingester takes every document it finds."""
    engine = create_engine(new_database())
    yield engine
    await engine.dispose()


@pytest.fixture
def documents(own_engine: AsyncEngine) -> Documents:
    return Documents(own_engine)


@asynccontextmanager
async def ingesting(
    documents: Documents, embedder: MockEmbedder, cache: Any = None, retry_delay_s: float = 0.01
) -> AsyncIterator[Ingester]:
    gateway = EmbeddingGateway(embedder, cache, RetryPolicy(max_attempts=1))
    ingester = Ingester(documents, gateway, retry_delay_s=retry_delay_s, scan_s=0.05)
    task = asyncio.create_task(ingester.run())
    try:
        yield ingester
    finally:
        task.cancel()
        await asyncio.wait({task})


async def add(
    documents: Documents, data: bytes = DATA, user: str = ALICE, format: Format = Format.MARKDOWN
) -> tuple[DocumentRecord, bool]:
    return await documents.add(data, user_id=user, title="notes.md", format=format)


async def ended(documents: Documents, record: DocumentRecord, user: str = ALICE) -> DocumentRecord:
    async with asyncio.timeout(20):
        while (now := await documents.get(record.id, user_id=user)).status == "pending":
            await asyncio.sleep(0.02)
    return now


async def rows(engine: AsyncEngine, query: str, **values: Any) -> list[Any]:
    async with engine.connect() as conn:
        return list((await conn.execute(text(query), values)).all())


async def count(engine: AsyncEngine, table: str) -> int:
    [(number,)] = await rows(engine, f"SELECT count(*) FROM {table}")
    return int(number)


def lost(kind: ModelErrorKind = ModelErrorKind.RETRYABLE) -> ModelProviderError:
    return ModelProviderError(kind, SECRET)


# --- processing ---


async def test_a_document_becomes_searchable(own_engine: AsyncEngine, documents: Documents) -> None:
    async with ingesting(documents, MockEmbedder()):
        record = await ended(documents, (await add(documents))[0])
    assert (record.status, record.chunks, record.error) == ("ready", 2, None)
    assert await count(own_engine, "document_files") == 0
    found = await rows(
        own_engine,
        "SELECT ord, headings, text, tokens, user_id FROM chunks ORDER BY ord",
    )
    assert [(r.ord, r.headings, r.user_id) for r in found] == [
        (0, ["索引"], ALICE),
        (1, ["索引", "Hash 索引"], ALICE),
    ]
    assert found[0].text == "B+树索引适合范围查询。"
    # By word, through the function that T2.2 will use, and by meaning.
    query = " & ".join(f"'{term}'" for term in terms("gethashindex 等值"))
    [hit] = await rows(
        own_engine,
        "SELECT ord, ts_rank_cd(tsv, CAST(:q AS tsquery)) AS rank FROM chunks "
        "WHERE tsv @@ CAST(:q AS tsquery)",
        q=query,
    )
    assert hit.ord == 1
    assert hit.rank > 0
    nearest = await rows(
        own_engine,
        "SELECT ord FROM chunks ORDER BY embedding <=> CAST(:q AS vector)",
        q=str(list(MockEmbedder.vector("B+树索引的范围查询"))),
    )
    assert nearest[0].ord == 0
    assert await rows(own_engine, "SELECT embedding_model FROM documents") == [
        ("mock-embedding@1024",)
    ]


@pytest.mark.parametrize(
    ("data", "format", "pages"),
    [(pdf(["第一页"], ["第二页"]), Format.PDF, 2), (slides(), Format.PPTX, 3)],
)
async def test_pages(
    own_engine: AsyncEngine, documents: Documents, data: bytes, format: Format, pages: int
) -> None:
    async with ingesting(documents, MockEmbedder()):
        record = await ended(documents, (await add(documents, data, format=format))[0])
    assert (record.status, record.pages) == ("ready", pages)
    found = await rows(own_engine, "SELECT page FROM chunks ORDER BY ord")
    assert [page for (page,) in found] == list(range(1, pages + 1))


async def test_the_same_file_is_stored_once(own_engine: AsyncEngine, documents: Documents) -> None:
    results = await asyncio.gather(*(add(documents) for _ in range(8)))
    assert len({record.id for record, _ in results}) == 1
    embedder = MockEmbedder()
    async with ingesting(documents, embedder):
        await ended(documents, results[0][0])
        again, working = await add(documents)
        assert (again.id, again.status, working) == (results[0][0].id, "ready", False)
        assert (await add(documents, DATA + b"\n"))[0].id != again.id
    assert await count(own_engine, "document_files") <= 1
    assert (
        sum(
            b"notes" in name.encode()
            for (name,) in await rows(own_engine, "SELECT title FROM documents")
        )
        == 2
    )


async def test_uploading_again_keeps_the_collection(documents: Documents) -> None:
    first, _ = await add(documents)
    assert first.collection is Collection.GENERAL
    await documents.move(first.id, Collection.RESUME, user_id=ALICE)
    assert (await add(documents))[0].collection is Collection.RESUME  # still to be processed
    async with ingesting(documents, MockEmbedder()):
        await ended(documents, first)
        again, _ = await documents.add(
            DATA,
            user_id=ALICE,
            title="a.md",
            format=Format.MARKDOWN,
            collection=Collection.INTERVIEW,
        )
    assert (again.id, again.collection) == (first.id, Collection.RESUME)


async def test_uploading_a_file_while_it_is_deleted(
    documents: Documents, monkeypatch: pytest.MonkeyPatch
) -> None:
    async with ingesting(documents, MockEmbedder()):
        old = await ended(documents, (await add(documents))[0])
    look = documents._one

    async def deleted_just_before(*args: Any) -> DocumentRecord:
        monkeypatch.undo()
        await documents.delete(old.id, user_id=ALICE)
        return await look(*args)

    monkeypatch.setattr(documents, "_one", deleted_just_before)
    new, working = await add(documents)
    assert (new.id != old.id, new.status, working) == (True, "pending", True)


async def test_users_do_not_see_each_other(own_engine: AsyncEngine, documents: Documents) -> None:
    mine, _ = await add(documents)
    theirs, working = await add(documents, user=BOB)
    assert mine.id != theirs.id
    assert working
    async with ingesting(documents, MockEmbedder()):
        await ended(documents, mine)
        await ended(documents, theirs, BOB)
    assert [r.id for r in await documents.list_recent(user_id=ALICE, limit=9)] == [mine.id]
    for action in (documents.get, documents.delete):
        with pytest.raises(DocumentNotFound):
            await action(theirs.id, user_id=ALICE)
    await documents.delete(mine.id, user_id=ALICE)
    assert await rows(own_engine, "SELECT DISTINCT user_id FROM chunks") == [(BOB,)]


async def test_a_chunk_cannot_belong_to_another_user(
    own_engine: AsyncEngine, documents: Documents
) -> None:
    record, _ = await add(documents)
    with pytest.raises(IntegrityError):
        async with own_engine.begin() as conn:
            await conn.execute(
                text(
                    "INSERT INTO chunks (document_id, user_id, ord, text, headings, tokens, tsv, "
                    "embedding) VALUES (:id, 'bob', 0, 'x', '[]', 1, '', CAST(:v AS vector))"
                ),
                {"id": record.id, "v": str(list(MockEmbedder.vector("x")))},
            )


# --- failures ---


async def test_an_unusable_file_fails_and_can_be_uploaded_again(
    own_engine: AsyncEngine, documents: Documents
) -> None:
    data = pdf(["x"], password="pw")
    async with ingesting(documents, MockEmbedder()):
        first = await ended(documents, (await add(documents, data, format=Format.PDF))[0])
        assert (first.status, first.error) == ("failed", DocumentError.ENCRYPTED)
        assert await count(own_engine, "document_files") == 0
        again, working = await add(documents, data, format=Format.PDF)
        assert (again.id, again.status, again.error, working) == (first.id, "pending", None, True)
        assert (await ended(documents, again)).status == "failed"


async def test_embeddings_are_tried_again(own_engine: AsyncEngine, documents: Documents) -> None:
    embedder = MockEmbedder(lost(), lost(ModelErrorKind.RATE_LIMIT))
    async with ingesting(documents, embedder):
        record = await ended(documents, (await add(documents))[0])
    assert (record.status, record.chunks, len(embedder.requests)) == ("ready", 2, 3)


async def test_a_failure_leaves_nothing_behind(
    own_engine: AsyncEngine, documents: Documents
) -> None:
    record, _ = await add(documents)
    async with ingesting(documents, MockEmbedder(lost()), retry_delay_s=60):
        async with asyncio.timeout(10):
            while (await rows(own_engine, "SELECT attempts FROM documents"))[0][0] == 0:
                await asyncio.sleep(0.01)
            while not (
                await rows(
                    own_engine,
                    "SELECT 1 FROM documents WHERE next_attempt_at < now() + interval '2 minutes'",
                )
            ):
                await asyncio.sleep(0.01)
        assert (await documents.get(record.id, user_id=ALICE)).status == "pending"
        assert (await count(own_engine, "chunks"), await count(own_engine, "document_files")) == (
            0,
            1,
        )
    # A restart does not wait for the time of the next attempt.
    async with ingesting(documents, MockEmbedder()):
        assert (await ended(documents, record)).status == "ready"


@pytest.mark.parametrize(
    ("errors", "expected", "requests"),
    [
        ([lost()] * MAX_ATTEMPTS, DocumentError.EMBEDDING_UNAVAILABLE, MAX_ATTEMPTS),
        ([lost(ModelErrorKind.FATAL)], DocumentError.EMBEDDING_REFUSED, 1),
    ],
)
async def test_embeddings_that_never_work(
    documents: Documents,
    errors: list[ModelProviderError],
    expected: DocumentError,
    requests: int,
) -> None:
    embedder = MockEmbedder(*errors)
    async with ingesting(documents, embedder, retry_delay_s=0.0):
        record = await ended(documents, (await add(documents))[0])
        assert (record.error, len(embedder.requests)) == (expected, requests)
        assert (await ended(documents, (await add(documents))[0])).status == "ready"


async def test_an_overtaken_attempt_writes_nothing(
    own_engine: AsyncEngine, documents: Documents
) -> None:
    record, _ = await add(documents)
    old = await documents.claim()
    assert old
    assert await documents.claim() is None  # it is taken
    await documents.release_all()
    new = await documents.claim()
    assert new
    found = await extract(new.content, new.format)
    vectors = [MockEmbedder.vector("x")] * len(found.chunks)
    assert not await documents.finish(old, found, vectors, model="m")
    assert not await documents.fail(old, DocumentError.BROKEN)
    assert await count(own_engine, "chunks") == 0
    assert await documents.finish(new, found, vectors, model="m")
    assert not await documents.finish(new, found, vectors, model="m")
    assert (await documents.get(record.id, user_id=ALICE)).chunks == 2


async def test_deleting_while_it_is_processed(
    own_engine: AsyncEngine, documents: Documents
) -> None:
    record, _ = await add(documents)
    claim = await documents.claim()
    assert claim
    await documents.delete(record.id, user_id=ALICE)
    found = await extract(claim.content, claim.format)
    vectors = [MockEmbedder.vector("x")] * len(found.chunks)
    assert not await documents.finish(claim, found, vectors, model="m")
    assert (await count(own_engine, "documents"), await count(own_engine, "chunks")) == (0, 0)


async def test_chunks_and_status_appear_together(
    own_engine: AsyncEngine, documents: Documents
) -> None:
    record, _ = await add(documents)
    claim = await documents.claim()
    assert claim
    found = await extract(claim.content, claim.format)
    bad = [MockEmbedder.vector("x"), MockEmbedder.vector("x")[:5]]
    with pytest.raises(Exception, match="dimensions"):
        await documents.finish(claim, found, bad, model="m")
    assert (await documents.get(record.id, user_id=ALICE)).status == "pending"
    assert (await count(own_engine, "chunks"), await count(own_engine, "document_files")) == (0, 1)


# --- crashes and the cache ---

LONG = "\n\n".join(f"# T{i}\n\n第{i}节的内容。" for i in range(25)).encode()


@pytest.fixture
async def cache() -> AsyncIterator[redis.Redis]:
    client = redis.from_url(load_settings().redis_url)
    yield client
    await client.aclose()


@pytest.fixture
async def model(cache: redis.Redis) -> AsyncIterator[str]:
    """Its own, so that nothing is in the cache."""
    name = f"test-{uuid4().hex}"
    yield name
    async for key in cache.scan_iter(f"polaris:embedding:{name}@*"):
        await cache.delete(key)


@pytest.mark.parametrize(
    ("when", "attempts", "requests"),
    [("claimed", 2, 3), ("embedding", 2, 2), ("before", 2, 0), ("after", 1, 0)],
)
async def test_a_killed_process(
    own_engine: AsyncEngine,
    documents: Documents,
    cache: redis.Redis,
    model: str,
    when: str,
    attempts: int,
    requests: int,
) -> None:
    record, _ = await add(documents, LONG)
    child = await asyncio.create_subprocess_exec(
        *(sys.executable, "-m", "tests.integration.ingest_child"),
        *(own_engine.url.render_as_string(hide_password=False), load_settings().redis_url, when),
        env={**os.environ, "MODEL": model},
    )
    assert await asyncio.wait_for(child.wait(), 30) == -signal.SIGKILL
    survived = await documents.get(record.id, user_id=ALICE)
    assert (survived.status, survived.chunks) == (
        ("ready", 25) if when == "after" else ("pending", 0)
    )

    embedder = MockEmbedder()
    embedder.model = model
    async with ingesting(documents, embedder, cache):
        done = await ended(documents, record)
    assert (done.status, done.chunks) == ("ready", 25)
    assert await rows(own_engine, "SELECT attempts FROM documents") == [(attempts,)]
    assert len(embedder.requests) == requests  # what the dead one paid for is not lost
    assert await count(own_engine, "document_files") == 0


async def test_a_file_that_always_brings_the_process_down(
    own_engine: AsyncEngine, documents: Documents
) -> None:
    record, _ = await add(documents)
    for _ in range(MAX_ATTEMPTS):
        assert await documents.claim()
        await documents.release_all()
    embedder = MockEmbedder()
    async with ingesting(documents, embedder):
        done = await ended(documents, record)
    assert (done.error, embedder.requests) == (DocumentError.GAVE_UP, [])


async def test_the_cache(cache: redis.Redis, model: str) -> None:
    embedder = MockEmbedder()
    embedder.model = model
    gateway = EmbeddingGateway(embedder, cache)
    first = await gateway.embed(["a", "b"], [1, 1])
    assert await gateway.embed(["b", "a"], [1, 1]) == first[::-1]
    assert len(embedder.requests) == 1
    keys = [key async for key in cache.scan_iter(f"polaris:embedding:{model}@1024:*")]
    assert len(keys) == 2
    assert 0 < await cache.ttl(keys[0]) <= 30 * 24 * 3600
    await cache.set(keys[0], b"damaged")
    await cache.set(keys[1], b"\x00" * 4096)
    assert await gateway.embed(["a", "b"], [1, 1]) == first
    assert len(embedder.requests) == 2


# --- the API ---


@pytest.fixture
async def server(new_database: Callable[..., str]) -> AsyncIterator[Any]:
    gateway = EmbeddingGateway(MockEmbedder())
    async with running_server(new_database(), embeddings=gateway) as running:
        yield running


async def upload(api: Api, data: bytes = DATA, name: str = "notes.md", status: int = 202) -> Any:
    return await api.call("POST", "/v1/documents", status, files={"file": (name, data)})


async def wait(api: Api, document_id: str) -> Any:
    async with asyncio.timeout(20):
        while (now := await api.call("GET", f"/v1/documents/{document_id}"))["status"] == "pending":
            await asyncio.sleep(0.02)
    return now


async def test_the_api(server: Any) -> None:
    api: Api = server.api
    added = await upload(api, name="C:\\dir\\笔记.md")
    assert (added["status"], added["title"], added["problem"]) == ("pending", "笔记.md", None)
    done = await wait(api, added["id"])
    assert (done["status"], done["chunks"], done["format"]) == ("ready", 2, "markdown")
    assert (await upload(api, status=200))["id"] == added["id"]
    listed = await api.call("GET", "/v1/documents")
    assert [document["id"] for document in listed["documents"]] == [added["id"]]

    assert await server.bob.call("GET", "/v1/documents") == {"documents": []}
    assert added["collection"] == "general"
    where = f"/v1/documents/{added['id']}"
    moved = await api.call("PATCH", where, json={"collection": "resume"})
    assert (moved["collection"], moved["status"]) == ("resume", "ready")
    assert (await api.call("GET", where))["collection"] == "resume"
    await api.call("PATCH", where, 422, json={"collection": "secret"})
    await server.bob.call("PATCH", where, 404, json={"collection": "general"})
    for method in ("GET", "DELETE"):
        error = await server.bob.call(method, f"/v1/documents/{added['id']}", 404)
        assert error["error"]["code"] == "not_found"
    await api.call("DELETE", f"/v1/documents/{added['id']}", 204)
    await api.call("DELETE", f"/v1/documents/{added['id']}", 404)
    assert (await upload(api))["id"] != added["id"]


async def test_a_quotation_mark_in_the_name(server: Any) -> None:
    """Browsers send it as %22."""
    added = await upload(server.api, name="on %22isolation%22.md")
    assert added["title"] == 'on "isolation".md'


async def test_refused_uploads(server: Any) -> None:
    api: Api = server.api
    for data, name, status, code in (
        (b"", "a.md", 422, "empty_file"),
        (b"x", "a.exe", 415, "unsupported_format"),
        (b"x" * (MAX_FILE_BYTES + 1), "a.md", 413, "content_too_large"),
        (b"x" * (MAX_FILE_BYTES + 10_000), "a.md", 413, "content_too_large"),
    ):
        assert (await upload(api, data, name, status))["error"]["code"] == code
    await api.call("POST", "/v1/documents", 422, data={})
    await api.call("POST", "/v1/documents", 400, files=[("file", ("a.md", b"x"))] * 2)
    await api.call("POST", "/v1/documents", 422, json={})
    # Only this path takes large bodies.
    large = {"title": "x" * MAX_BODY_BYTES}
    await api.call("POST", "/v1/sessions", 413, json=large)
    failed = await wait(api, (await upload(api, pdf([]), "scan.pdf"))["id"])
    assert failed["problem"]["code"] == "no_text"
    assert "text recognition" in failed["problem"]["message"]


async def test_the_token_is_checked_before_the_file_is_read(server: Any) -> None:
    url = httpx2.URL(server.base_url)
    reader, writer = await asyncio.open_connection(url.host, url.port)
    writer.write(
        b"POST /v1/documents HTTP/1.1\r\nHost: x\r\nContent-Length: 1000000\r\n"
        b"Content-Type: multipart/form-data; boundary=x\r\n\r\n--x\r\n"
    )
    assert b"401" in await asyncio.wait_for(reader.readline(), 5)
    writer.close()


async def test_a_server_without_embeddings(new_database: Callable[..., str]) -> None:
    async with running_server(new_database()) as running:
        error = await upload(running.api, status=503)
        assert error["error"]["code"] == "documents_unavailable"
        assert await running.api.call("GET", "/v1/documents") == {"documents": []}


async def test_a_large_file_goes_through_and_shutdown_does_not_wait(
    new_database: Callable[..., str],
) -> None:
    class Slow(MockEmbedder):
        async def embed(self, texts: Any) -> Any:
            await super().embed(texts)
            await asyncio.sleep(60)

    embedder = Slow()
    gateway = EmbeddingGateway(embedder)
    async with running_server(new_database(), embeddings=gateway) as running:
        data = b"![x](data:image/png;base64," + b"A" * (MAX_FILE_BYTES - 100) + b") text"
        await upload(running.api, data)
        async with asyncio.timeout(20):
            while not embedder.requests:
                await asyncio.sleep(0.02)
    assert embedder.requests == [["![x](data:image/png;base64,...) text"]]
    assert running.stopped_in_s < 2


# --- traces and logs ---


@pytest.fixture
def spans() -> Iterator[InMemorySpanExporter]:
    exporter = InMemorySpanExporter()
    provider = tracing.create_provider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    tracing.use(provider)
    yield exporter
    tracing.use(None)


async def test_traces_and_logs_hold_no_contents(
    documents: Documents,
    spans: InMemorySpanExporter,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    root = logging.getLogger()
    monkeypatch.setattr(root, "handlers", [])
    monkeypatch.setattr(root, "level", root.level)
    logs.configure("json", "INFO")
    handler = root.handlers[0]
    assert isinstance(handler, logging.StreamHandler)
    lines: list[str] = []
    monkeypatch.setattr(handler, "emit", lambda record: lines.append(handler.format(record)))

    data = f"# {SECRET}\n\n{SECRET} text".encode()
    async with ingesting(documents, MockEmbedder(lost(), None)):
        record, _ = await documents.add(
            data, user_id=ALICE, title=f"{SECRET}.md", format=Format.MARKDOWN
        )
        await ended(documents, record)
        broken, _ = await documents.add(
            b"%PDF-" + SECRET.encode(), user_id=ALICE, title=SECRET, format=Format.PDF
        )
        await ended(documents, broken)

    finished = spans.get_finished_spans()
    dumped = "".join(span.to_json() for span in finished)
    assert SECRET not in dumped + "".join(lines)
    assert {json.loads(line)["document_id"] for line in lines} == {str(record.id), str(broken.id)}
    mine = [s for s in finished if s.context and UUID(int=s.context.trace_id) == record.id]
    assert [(s.name, s.attributes and s.attributes.get("error.type")) for s in mine] == [
        ("extract_text", None),
        ("embeddings mock-embedding", "ModelProviderError"),
        ("ingest_document", "retryable"),
        ("extract_text", None),
        ("embeddings mock-embedding", None),
        ("ingest_document", None),
    ]
    last = mine[-1].attributes
    assert last
    assert last["polaris.document.status"] == "ready"
    assert last["polaris.document.attempt"] == 2
    assert "polaris.run.id" not in last
    [root_span] = [s for s in finished if s.name == "ingest_document" and s not in mine]
    assert root_span.attributes
    assert root_span.attributes["error.type"] == "broken_file"
