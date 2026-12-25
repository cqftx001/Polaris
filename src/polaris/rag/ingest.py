"""Processes uploaded documents in the background, one at a time (T2.1).

All state is in the database (see ``documents``), so a crash or restart only costs the attempt
that was in progress, and the embeddings made so far come from the cache. If two servers
should ever work on the same document, only the later claim counts.
"""

from __future__ import annotations

import asyncio
import logging
from datetime import timedelta

from polaris.model.embedding import EmbeddingGateway
from polaris.model.types import ModelErrorKind, ModelProviderError
from polaris.observability import logs, tracing
from polaris.rag.documents import MAX_ATTEMPTS, Claim, Documents
from polaris.rag.extraction import ExtractionFailed, extract
from polaris.rag.parsing import DocumentError, UnusableDocument

logger = logging.getLogger(__name__)


class Ingester:
    """``await ingester.run()`` until cancelled."""

    def __init__(
        self,
        documents: Documents,
        embeddings: EmbeddingGateway,
        *,
        retry_delay_s: float = 30.0,
        scan_s: float = 10.0,
    ):
        self._documents = documents
        self._embeddings = embeddings
        self._retry_delay_s = retry_delay_s
        self._scan_s = scan_s
        self._new = asyncio.Event()

    def wake(self) -> None:
        """There is a new document."""
        self._new.set()

    async def run(self) -> None:
        released = False
        while True:
            self._new.clear()
            try:
                if not released:
                    await self._documents.release_all()
                    released = True
                while claim := await self._documents.claim():
                    await self._process(claim)
            except Exception:  # most likely the database; the claim will be repeated
                logger.exception("could not process documents, will try again")
            try:
                async with asyncio.timeout(self._scan_s):
                    await self._new.wait()
            except TimeoutError:
                pass  # look for documents whose next attempt is due

    async def _process(self, claim: Claim) -> None:
        with (
            logs.bind(document_id=claim.document_id),
            tracing.ingestion(
                claim.document_id, claim.format, claim.size_bytes, attempt=claim.attempt
            ),
        ):
            if claim.attempt > MAX_ATTEMPTS:  # the last one never came to an end
                return await self._fail(claim, DocumentError.GAVE_UP)
            try:
                with tracing.extraction():
                    found = await extract(claim.content, claim.format)
                    tracing.extracted(pages=found.pages, chunks=len(found.chunks))
                vectors = await self._embeddings.embed(
                    [item.chunk.search_text for item in found.chunks],
                    [item.tokens for item in found.chunks],
                )
            except UnusableDocument as error:
                if isinstance(error, ExtractionFailed):
                    logger.warning("the parser process failed: %s", error.cause)
                return await self._fail(claim, error.reason)
            except ModelProviderError as error:
                return await self._embedding_failed(claim, error)
            if await self._documents.finish(claim, found, vectors, model=self._embeddings.model):
                tracing.ingested("ready", None)
                logger.info("document ready: %d chunks", len(found.chunks))
            else:
                tracing.ingested("dropped", None)
                logger.info("the document was deleted or taken over meanwhile")

    async def _embedding_failed(self, claim: Claim, error: ModelProviderError) -> None:
        if error.kind is ModelErrorKind.FATAL:
            return await self._fail(claim, DocumentError.EMBEDDING_REFUSED)
        if claim.attempt >= MAX_ATTEMPTS:
            return await self._fail(claim, DocumentError.EMBEDDING_UNAVAILABLE)
        delay = self._retry_delay_s * 2 ** (claim.attempt - 1)
        if await self._documents.retry_later(claim, timedelta(seconds=delay)):
            tracing.ingested("pending", error.kind)
            logger.warning("no embeddings (%s), next attempt in %d s", error.kind, delay)

    async def _fail(self, claim: Claim, reason: DocumentError) -> None:
        if await self._documents.fail(claim, reason):
            tracing.ingested("failed", reason)
            logger.warning("document failed: %s", reason)
