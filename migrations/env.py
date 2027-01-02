"""Alembic environment. The URL comes from the settings, or from a test's Config."""

from alembic import context
from sqlalchemy import create_engine, pool

from polaris.config import load_settings
from polaris.db import include_object, metadata

url = context.config.attributes.get("database_url") or load_settings().database_url

if context.is_offline_mode():
    context.configure(
        url=url, target_metadata=metadata, include_object=include_object, literal_binds=True
    )
    with context.begin_transaction():
        context.run_migrations()
else:
    engine = create_engine(url, poolclass=pool.NullPool)
    with engine.connect() as connection:
        context.configure(
            connection=connection, target_metadata=metadata, include_object=include_object
        )
        with context.begin_transaction():
            context.run_migrations()
