from __future__ import annotations

import time
from collections.abc import AsyncIterator, Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from threading import Lock
from uuid import uuid4

import psycopg
import pytest
from alembic import command
from alembic.config import Config
from sqlalchemy.engine import URL, make_url
from sqlalchemy.ext.asyncio import AsyncEngine, create_async_engine

from polaris.config import Settings, load_settings

PYPROJECT = Path(__file__).parents[2] / "pyproject.toml"


def _server(configured: Settings) -> URL:
    """Without a name as a parameter, which would win over the one in the path. Then the tests
    would use the configured database after all."""
    return make_url(configured.database_url).difference_update_query(["dbname"])


def alembic_config(database_url: str) -> Config:
    config = Config(toml_file=PYPROJECT)
    config.attributes["database_url"] = database_url
    return config


@pytest.fixture(scope="session")
def empty_database() -> Iterator[Settings]:
    """A new database on the configured server, dropped afterwards.

    Tests never use the configured database itself, which may hold real data.
    """
    configured = load_settings()
    name = f"polaris_test_{uuid4().hex}"
    with psycopg.connect(configured.libpq_database_url, autocommit=True) as conn:
        conn.execute(f'CREATE DATABASE "{name}"')
        try:
            url = _server(configured).set(database=name)
            yield replace(configured, database_url=url.render_as_string(hide_password=False))
        finally:
            conn.execute(f'DROP DATABASE "{name}" WITH (FORCE)')


@pytest.fixture(scope="session")
def settings(empty_database: Settings) -> Settings:
    """Settings for the temporary database, with all migrations applied."""
    command.upgrade(alembic_config(empty_database.database_url), "head")
    return empty_database


@pytest.fixture(scope="session")
def new_database() -> Iterator[Callable[..., str]]:
    """Creates migrated databases on demand, for tests that need one of their own.

    Pass the URL of an earlier one to get a copy of it.

    A worker takes every run it finds, and only one may use a database.
    """
    configured = load_settings()
    server = _server(configured)
    prefix = f"polaris_test_{uuid4().hex}"
    names: list[str] = []
    lock = Lock()  # PostgreSQL copies a template for one session at a time

    def url(name: str) -> str:
        return server.set(database=name).render_as_string(hide_password=False)

    with psycopg.connect(configured.libpq_database_url, autocommit=True) as conn:

        def create(template: str | None = None) -> str:
            with lock:
                name = f"{prefix}_{len(names)}"
                conn.execute(
                    f'CREATE DATABASE "{name}"' + (f' TEMPLATE "{template}"' if template else "")
                )
                names.append(name)
            return name

        try:
            template = create()
            command.upgrade(alembic_config(url(template)), "head")

            def copy(source: str | None = None) -> str:
                if source is None:
                    return url(create(template))
                deadline = time.monotonic() + 10
                while True:
                    try:
                        return url(create(make_url(source).database))
                    except psycopg.errors.ObjectInUse:
                        # PostgreSQL has not noticed yet that a killed process is gone.
                        if time.monotonic() > deadline:
                            raise
                        time.sleep(0.02)

            yield copy
        finally:

            def drop(name: str) -> None:
                with psycopg.connect(configured.libpq_database_url, autocommit=True) as own:
                    own.execute(f'DROP DATABASE "{name}" WITH (FORCE)')

            with ThreadPoolExecutor(8) as pool:
                list(pool.map(drop, names))


@pytest.fixture
def empty_schema() -> Iterator[str]:
    """The URL of a database without tables."""
    configured = load_settings()
    name = f"polaris_test_{uuid4().hex}"
    with psycopg.connect(configured.libpq_database_url, autocommit=True) as conn:
        conn.execute(f'CREATE DATABASE "{name}"')
        try:
            url = _server(configured).set(database=name)
            yield url.render_as_string(hide_password=False)
        finally:
            conn.execute(f'DROP DATABASE "{name}" WITH (FORCE)')


@pytest.fixture
async def engine(settings: Settings) -> AsyncIterator[AsyncEngine]:
    engine = create_async_engine(settings.database_url, pool_size=10)
    yield engine
    await engine.dispose()
