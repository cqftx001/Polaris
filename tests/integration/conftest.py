from __future__ import annotations

from collections.abc import AsyncIterator, Iterator
from dataclasses import replace
from pathlib import Path
from uuid import uuid4

import psycopg
import pytest
from alembic import command
from alembic.config import Config
from sqlalchemy.engine import make_url
from sqlalchemy.ext.asyncio import AsyncEngine, create_async_engine

from polaris.config import Settings, load_settings

PYPROJECT = Path(__file__).parents[2] / "pyproject.toml"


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
            url = make_url(configured.database_url).set(database=name)
            yield replace(configured, database_url=url.render_as_string(hide_password=False))
        finally:
            conn.execute(f'DROP DATABASE "{name}" WITH (FORCE)')


@pytest.fixture(scope="session")
def settings(empty_database: Settings) -> Settings:
    """Settings for the temporary database, with all migrations applied."""
    command.upgrade(alembic_config(empty_database.database_url), "head")
    return empty_database


@pytest.fixture
async def engine(settings: Settings) -> AsyncIterator[AsyncEngine]:
    engine = create_async_engine(settings.database_url, pool_size=10)
    yield engine
    await engine.dispose()
