"""An ingester that kills itself by SIGKILL (see test_documents.py).

``when``: "claimed", in the second embedding request ("embedding"), or right before or after
the commit that makes the document ready ("before", "after").
"""

from __future__ import annotations

import asyncio
import os
import signal
import sys
from collections.abc import Sequence
from typing import Any

import redis.asyncio as redis
from sqlalchemy import event

from polaris.db import create_engine
from polaris.model.embedding import Embedded, EmbeddingGateway
from polaris.model.mock import MockEmbedder
from polaris.rag import ingest
from polaris.rag.documents import Documents
from polaris.rag.ingest import Ingester


def die(*args: Any) -> None:
    os.kill(os.getpid(), signal.SIGKILL)


class Mortal(MockEmbedder):
    model = os.environ.get("MODEL", "mock")

    async def embed(self, texts: Sequence[str]) -> Embedded:
        if self.requests:
            die()
        return await super().embed(texts)


async def main(database_url: str, redis_url: str, when: str) -> None:
    engine = create_engine(database_url)
    if when == "claimed":
        ingest.extract = die  # type: ignore[assignment, attr-defined]
    documents = Documents(engine)
    finish = documents.finish

    async def finish_and_die(*args: Any, **kwargs: Any) -> bool:
        if when == "before":
            event.listen(engine.sync_engine, "commit", die)
        result = await finish(*args, **kwargs)
        die()
        return result

    documents.finish = finish_and_die  # type: ignore[method-assign]
    embedder = Mortal() if when == "embedding" else MockEmbedder()
    embedder.model = Mortal.model
    await Ingester(documents, EmbeddingGateway(embedder, redis.from_url(redis_url))).run()


if __name__ == "__main__":
    asyncio.run(main(*sys.argv[1:]))
