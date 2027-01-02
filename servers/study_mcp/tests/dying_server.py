"""The real server, except that it dies once, after a commit and before its answer."""

from __future__ import annotations

import os
from pathlib import Path

import psycopg
from psycopg.rows import DictRow

from study_mcp.server import create_server
from study_mcp.store import Store

DIED = Path(os.environ["DIED_FILE"])


class DyingStore(Store):
    async def _commit(self, conn: psycopg.AsyncConnection[DictRow]) -> None:
        await super()._commit(conn)
        if not DIED.exists():  # noqa: ASYNC240
            DIED.touch()  # noqa: ASYNC240
            os._exit(1)


create_server(DyingStore(os.environ["STUDY_DATABASE_URL"]), "u").run(transport="stdio")
