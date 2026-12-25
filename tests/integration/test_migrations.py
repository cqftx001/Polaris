from __future__ import annotations

import pytest
from alembic import command
from alembic.autogenerate import compare_metadata
from alembic.migration import MigrationContext
from alembic.script import ScriptDirectory
from sqlalchemy import CheckConstraint, Connection, create_engine, inspect, text
from sqlalchemy.engine import make_url

from polaris.config import Settings
from polaris.db import SCHEMA_REVISION, metadata
from tests.integration.conftest import alembic_config

pytestmark = pytest.mark.integration


def checks(conn: Connection) -> dict[str, str]:
    """Check constraints by name. Alembic does not compare these."""
    rows = conn.execute(
        text(
            "SELECT conname, pg_get_constraintdef(oid) FROM pg_constraint "
            "WHERE contype = 'c' AND connamespace = 'public'::regnamespace"
        )
    )
    return {name: definition for name, definition in rows}


def test_upgrade_matches_the_models_and_downgrade_removes_everything(settings: Settings) -> None:
    # A second database: other tests need the tables of the first one.
    server = create_engine(settings.database_url, isolation_level="AUTOCOMMIT")
    name = make_url(settings.database_url).database + "_migrations"  # type: ignore[operator]
    url = make_url(settings.database_url).set(database=name)
    config = alembic_config(url.render_as_string(hide_password=False))
    with server.connect() as admin:
        admin.execute(text(f'CREATE DATABASE "{name}"'))
        try:
            command.upgrade(config, "head")
            engine = create_engine(url)
            with engine.connect() as conn:
                assert compare_metadata(MigrationContext.configure(conn), metadata) == []
                migrated = checks(conn)
                conn.rollback()
                # Let PostgreSQL normalise the models' checks the same way.
                metadata.drop_all(conn)
                metadata.create_all(conn)
                assert checks(conn) == migrated
                conn.rollback()
            command.downgrade(config, "base")
            with engine.connect() as conn:
                assert inspect(conn).get_table_names() == ["alembic_version"]
            engine.dispose()
        finally:
            admin.execute(text(f'DROP DATABASE "{name}" WITH (FORCE)'))
    server.dispose()
    named = [c for t in metadata.tables.values() for c in t.constraints]
    assert len(migrated) == sum(isinstance(c, CheckConstraint) for c in named) == 6


def test_the_code_knows_the_newest_migration() -> None:
    scripts = ScriptDirectory.from_config(alembic_config("unused"))
    assert scripts.get_current_head() == SCHEMA_REVISION
