"""A user's documents in the database.

An upload stores the file and a PENDING document in one transaction, so it survives a restart.
``Ingester`` takes it from there. The chunks appear in the transaction that makes the document
READY, and the file goes away in the one that ends the work.

Every method for users takes the ``user_id``. Another user's document looks as if it did not
exist, also if both uploaded the same file.
"""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
from array import array
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import timedelta
from typing import Any
from uuid import UUID, uuid4

from pydantic import AwareDatetime
from sqlalchemy import case, delete, func, insert, select, update
from sqlalchemy.dialects.postgresql import insert as upsert
from sqlalchemy.ext.asyncio import AsyncConnection, AsyncEngine

from polaris.core._base import DomainModel
from polaris.core.text import storable
from polaris.db import chunks, document_files, documents
from polaris.rag.extraction import Extracted
from polaris.rag.parsing import DocumentError, Format
from polaris.rag.status import Collection, DocumentStatus

MAX_ATTEMPTS = 5
MAX_TITLE_CHARS = 200

# An attempt that gave no result, because the database was gone, is repeated after this.
_LEASE = timedelta(minutes=10)
_ROWS = 100  # per INSERT


class DocumentNotFound(LookupError):
    pass


class DocumentRecord(DomainModel):
    id: UUID
    title: str
    format: Format
    collection: Collection
    sha256: str
    size_bytes: int
    status: DocumentStatus
    error: DocumentError | None
    pages: int | None
    chunks: int
    embedding_model: str | None
    created_at: AwareDatetime


@dataclass(frozen=True)
class Passage:
    headings: tuple[str, ...]  # from the top level down
    page: int | None
    text: str


@dataclass(frozen=True)
class Claim:
    """The right to finish a document, until someone else claims it."""

    document_id: UUID
    user_id: str
    format: Format
    size_bytes: int
    attempt: int
    content: bytes


class Documents:
    def __init__(self, engine: AsyncEngine):
        self._engine = engine

    # --- for users ---

    async def add(
        self,
        data: bytes,
        *,
        user_id: str,
        title: str,
        format: Format,
        collection: Collection | None = None,
    ) -> tuple[DocumentRecord, bool]:
        """The flag says if there is work to do: the file is new, or failed the last time.

        A file that is READY stays in its collection, see ``move``. None: no wish, so GENERAL if
        it is new.
        """
        sha256 = (await asyncio.to_thread(hashlib.sha256, data)).hexdigest()
        while True:
            if document_id := await self._store(data, sha256, user_id, title, format, collection):
                return await self.get(document_id, user_id=user_id), True
            with contextlib.suppress(DocumentNotFound):  # deleted since, so store it after all
                return await self._one(user_id, documents.c.sha256 == sha256), False

    async def _store(
        self,
        data: bytes,
        sha256: str,
        user_id: str,
        title: str,
        format: Format,
        collection: Collection | None,
    ) -> UUID | None:
        """None if it is there and READY."""
        new_id = uuid4()
        failed = documents.c.status == DocumentStatus.FAILED
        statement = upsert(documents).values(
            id=new_id,
            user_id=user_id,
            title=storable(title)[:MAX_TITLE_CHARS],
            format=format,
            collection=collection or Collection.GENERAL,
            sha256=sha256,
            size_bytes=len(data),
            status=DocumentStatus.PENDING,
        )
        async with self._engine.begin() as conn:
            # Waits for a simultaneous upload of the same file, and then finds it.
            stored = await conn.execute(
                statement.on_conflict_do_update(
                    index_elements=["user_id", "sha256"],
                    set_={
                        # The bytes are the same, but the first name may have been wrong.
                        "title": case((failed, statement.excluded.title), else_=documents.c.title),
                        "format": case(
                            (failed, statement.excluded.format), else_=documents.c.format
                        ),
                        "attempts": case((failed, 0), else_=documents.c.attempts),
                        "next_attempt_at": case(
                            (failed, func.now()), else_=documents.c.next_attempt_at
                        ),
                        "status": case(
                            (failed, DocumentStatus.PENDING.value), else_=documents.c.status
                        ),
                        "error": None,
                        "collection": collection or documents.c.collection,
                    },
                    # A READY one is not touched, and gives no row.
                    where=documents.c.status != DocumentStatus.READY,
                ).returning(documents.c.id)
            )
            document_id = stored.scalar_one_or_none()
            if document_id is not None:
                await conn.execute(
                    upsert(document_files)
                    .values(document_id=document_id, content=data)
                    .on_conflict_do_nothing()
                )
        return document_id

    async def get(self, document_id: UUID, *, user_id: str) -> DocumentRecord:
        return await self._one(user_id, documents.c.id == document_id)

    async def passages(self, document_id: UUID, *, user_id: str) -> list[Passage]:
        """In their order. None if it is not ready. Neighbours can overlap by a sentence."""
        query = (
            select(chunks.c.headings, chunks.c.page, chunks.c.text)
            .where(chunks.c.document_id == document_id, chunks.c.user_id == user_id)
            .order_by(chunks.c.ord)
        )
        async with self._engine.connect() as conn:
            rows = (await conn.execute(query)).all()
        return [Passage(tuple(row.headings), row.page, row.text) for row in rows]

    async def list_recent(
        self, *, user_id: str, limit: int, offset: int = 0
    ) -> list[DocumentRecord]:
        """Newest first."""
        query = _records(user_id).order_by(documents.c.created_at.desc(), documents.c.id)
        async with self._engine.connect() as conn:
            rows = (await conn.execute(query.limit(limit).offset(offset))).mappings().all()
        return [DocumentRecord(**row) for row in rows]

    async def move(
        self, document_id: UUID, collection: Collection, *, user_id: str
    ) -> DocumentRecord:
        """Into another collection. Searches that begin from now on go by it."""
        async with self._engine.begin() as conn:
            moved = await conn.execute(
                update(documents)
                .where(documents.c.id == document_id, documents.c.user_id == user_id)
                .values(collection=collection, updated_at=func.now())
                .returning(documents.c.id)
            )
            if moved.first() is None:
                raise DocumentNotFound(f"document {document_id} does not exist")
        return await self.get(document_id, user_id=user_id)

    async def delete(self, document_id: UUID, *, user_id: str) -> None:
        """With its chunks. Work on it that is in progress comes to nothing."""
        async with self._engine.begin() as conn:
            deleted = await conn.execute(
                delete(documents)
                .where(documents.c.id == document_id, documents.c.user_id == user_id)
                .returning(documents.c.id)
            )
            if deleted.first() is None:
                raise DocumentNotFound(f"document {document_id} does not exist")

    async def _one(self, user_id: str, condition: Any) -> DocumentRecord:
        async with self._engine.connect() as conn:
            row = (await conn.execute(_records(user_id).where(condition))).mappings().first()
        if row is None:
            raise DocumentNotFound("the document does not exist")
        return DocumentRecord(**row)

    # --- for the ingester ---

    async def release_all(self) -> None:
        """At startup: whoever worked on a document before is gone, or will be ignored."""
        async with self._engine.begin() as conn:
            await conn.execute(
                update(documents)
                .where(documents.c.status == DocumentStatus.PENDING)
                .values(next_attempt_at=func.now())
            )

    async def claim(self) -> Claim | None:
        """The document that has waited longest. Counts as an attempt even if we crash."""
        due = (
            select(documents.c.id)
            .where(
                documents.c.status == DocumentStatus.PENDING,
                documents.c.next_attempt_at <= func.now(),
            )
            .order_by(documents.c.next_attempt_at, documents.c.id)
            .limit(1)
            .with_for_update(skip_locked=True)
        )
        async with self._engine.begin() as conn:
            row = (
                await conn.execute(
                    update(documents)
                    .where(documents.c.id == due.scalar_subquery())
                    .values(
                        attempts=documents.c.attempts + 1,
                        next_attempt_at=func.now() + _LEASE,
                    )
                    .returning(documents)
                )
            ).first()
            if row is None:
                return None
            content = await conn.execute(
                select(document_files.c.content).where(document_files.c.document_id == row.id)
            )
            return Claim(
                document_id=row.id,
                user_id=row.user_id,
                format=Format(row.format),
                size_bytes=row.size_bytes,
                attempt=row.attempts,
                content=content.scalar_one(),
            )

    async def finish(
        self, claim: Claim, found: Extracted, vectors: Sequence[array[float]], *, model: str
    ) -> bool:
        """False if the document was deleted or claimed by someone else meanwhile."""
        async with self._engine.begin() as conn:
            values = {
                "status": DocumentStatus.READY,
                "error": None,
                "pages": found.pages,
                "embedding_model": model,
            }
            if not await _end(conn, claim, values):
                return False
            rows = [
                {
                    "document_id": claim.document_id,
                    "user_id": claim.user_id,
                    "ord": ord,
                    "text": item.chunk.text,
                    "headings": list(item.chunk.headings),
                    "page": item.chunk.page,
                    "tokens": item.tokens,
                    "tsv": item.tsv,
                    "embedding": list(vector),
                }
                for ord, (item, vector) in enumerate(zip(found.chunks, vectors, strict=True))
            ]
            for start in range(0, len(rows), _ROWS):
                await conn.execute(insert(chunks), rows[start : start + _ROWS])
        return True

    async def fail(self, claim: Claim, error: DocumentError) -> bool:
        async with self._engine.begin() as conn:
            return await _end(conn, claim, {"status": DocumentStatus.FAILED, "error": error})

    async def retry_later(self, claim: Claim, delay: timedelta) -> bool:
        async with self._engine.begin() as conn:
            changed = await conn.execute(_claimed(claim).values(next_attempt_at=func.now() + delay))
            return bool(changed.rowcount)


def _records(user_id: str) -> Any:
    count = (
        select(func.count())
        .select_from(chunks)
        .where(chunks.c.document_id == documents.c.id)
        .scalar_subquery()
    )
    columns = [documents.c[name] for name in DocumentRecord.model_fields if name != "chunks"]
    return select(*columns, count.label("chunks")).where(documents.c.user_id == user_id)


def _claimed(claim: Claim) -> Any:
    return update(documents).where(
        documents.c.id == claim.document_id,
        documents.c.status == DocumentStatus.PENDING,
        documents.c.attempts == claim.attempt,
    )


async def _end(conn: AsyncConnection, claim: Claim, values: dict[str, Any]) -> bool:
    ended = await conn.execute(_claimed(claim).values(updated_at=func.now(), **values))
    if not ended.rowcount:
        return False
    await conn.execute(
        delete(document_files).where(document_files.c.document_id == claim.document_id)
    )
    return True
