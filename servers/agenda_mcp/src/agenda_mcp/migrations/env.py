"""Alembic environment. It is only run by ``agenda_mcp.setup``."""

from alembic import context
from sqlalchemy import create_engine, pool

engine = create_engine(
    context.config.attributes["url"],
    poolclass=pool.NullPool,
    connect_args={"options": "-c search_path=agenda", "connect_timeout": 5},
)
with engine.connect() as connection:
    # Beside the tables, so that it never meets the version table of Polaris.
    context.configure(connection=connection, version_table_schema="agenda")
    with context.begin_transaction():
        context.run_migrations()
