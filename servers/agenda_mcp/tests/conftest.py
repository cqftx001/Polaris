"""Each test session gets a database and an account of its own, and removes both.

Accounts belong to the whole PostgreSQL server, so the name is random: an account ``agenda`` that
is really used is never touched.
"""

from __future__ import annotations

import os
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from uuid import uuid4

import psycopg
import pytest
from psycopg import sql
from psycopg.conninfo import conninfo_to_dict

from agenda_mcp.setup import create_account, migrate
from agenda_mcp.store import driver_url

ADMIN_URL = driver_url(
    os.environ.get("POLARIS_DATABASE_URL", "postgresql://polaris:polaris@localhost:5432/polaris")
)


@dataclass(frozen=True)
class Database:
    admin_url: str
    url: str
    role: str


@contextmanager
def new_database() -> Iterator[Database]:
    """An empty database, and an URL with an account that does not exist yet."""
    name = f"agenda_test_{uuid4().hex}"
    server = conninfo_to_dict(ADMIN_URL)
    place = f"{server.get('host', 'localhost')}:{server.get('port', 5432)}/{name}"
    with psycopg.connect(ADMIN_URL, autocommit=True) as conn:
        conn.execute(sql.SQL("CREATE DATABASE {}").format(sql.Identifier(name)))
        try:
            yield Database(
                f"postgresql://{server['user']}:{server['password']}@{place}",
                f"postgresql://{name}:PASSWORD-1@{place}",
                name,
            )
        finally:
            conn.execute(sql.SQL("DROP DATABASE {} WITH (FORCE)").format(sql.Identifier(name)))
            conn.execute(sql.SQL("DROP ROLE IF EXISTS {}").format(sql.Identifier(name)))


@pytest.fixture
def empty() -> Iterator[Database]:
    with new_database() as database:
        yield database


@pytest.fixture(scope="session")
def database() -> Iterator[Database]:
    with new_database() as database:
        create_account(database.admin_url, database.url)
        migrate(database.url)
        yield database


@pytest.fixture
def rows(database: Database) -> Callable[..., list[tuple[object, ...]]]:
    """Look into the tables, past the server."""

    def select(query: str, *values: object) -> list[tuple[object, ...]]:
        with psycopg.connect(database.admin_url) as conn:
            return conn.execute(query.encode(), values).fetchall()

    return select
