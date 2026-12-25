"""Runtime settings read from environment variables.

Kept deliberately small: later tasks add fields as they need them.
"""

from __future__ import annotations

import os
from dataclasses import dataclass

DEFAULT_DATABASE_URL = "postgresql+psycopg://polaris:polaris@localhost:5432/polaris"
DEFAULT_REDIS_URL = "redis://localhost:6379/0"


@dataclass(frozen=True)
class Settings:
    database_url: str
    redis_url: str

    @property
    def libpq_database_url(self) -> str:
        """The database URL without the SQLAlchemy driver suffix.

        psycopg and the LangGraph Postgres checkpointer expect a plain
        ``postgresql://`` URL, while SQLAlchemy needs ``postgresql+psycopg://``.
        """
        return self.database_url.replace("postgresql+psycopg://", "postgresql://", 1)


def load_settings(env: dict[str, str] | None = None) -> Settings:
    source = os.environ if env is None else env
    return Settings(
        database_url=source.get("POLARIS_DATABASE_URL", DEFAULT_DATABASE_URL),
        redis_url=source.get("POLARIS_REDIS_URL", DEFAULT_REDIS_URL),
    )
