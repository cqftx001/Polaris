"""Database tables (Plan.md §7). Later tasks add theirs to the same ``metadata``.

Change a table here and in a new Alembic migration; an integration test compares
the two.
"""

from __future__ import annotations

from enum import StrEnum

from sqlalchemy import (
    Boolean,
    CheckConstraint,
    Column,
    DateTime,
    ForeignKey,
    ForeignKeyConstraint,
    Index,
    Integer,
    MetaData,
    Table,
    Text,
    UniqueConstraint,
    Uuid,
    false,
    func,
    text,
)
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.ext.asyncio import AsyncEngine, create_async_engine

from polaris.core.events import InvocationStatus, RunStatus

metadata = MetaData(
    naming_convention={
        "pk": "pk_%(table_name)s",
        "fk": "fk_%(table_name)s_%(referred_table_name)s",
        "uq": "uq_%(table_name)s_%(column_0_N_name)s",
        "ck": "ck_%(table_name)s_%(constraint_name)s",
        "ix": "ix_%(table_name)s_%(column_0_N_name)s",
    }
)


def create_engine(database_url: str) -> AsyncEngine:
    """The engine for the application. A stuck lock or query fails instead of hanging."""
    return create_async_engine(
        database_url,
        pool_pre_ping=True,  # replaces connections that a database restart has broken
        connect_args={"options": "-c lock_timeout=5000 -c statement_timeout=30000"},
    )


def _one_of(column: str, values: type[StrEnum]) -> CheckConstraint:
    listed = ", ".join(f"'{value}'" for value in values)
    return CheckConstraint(f"{column} IN ({listed})", name=column)


def _timestamp(name: str) -> Column[object]:
    return Column(name, DateTime(timezone=True), nullable=False, server_default=func.now())


runs = Table(
    "runs",
    metadata,
    Column("id", Uuid, primary_key=True),
    Column("session_id", Uuid),  # foreign key added with the sessions table (T1.7)
    Column("user_id", Text, nullable=False),
    Column("parent_ref", Text),
    Column("input_hash", Text, nullable=False),
    Column("input_json", JSONB, nullable=False),  # messages the run started with
    Column("status", Text, nullable=False),
    Column("status_reason", Text),
    Column("version", Integer, nullable=False, server_default=text("1")),
    Column("cancel_requested", Boolean, nullable=False, server_default=false()),
    Column("budget_json", JSONB, nullable=False),
    Column("usage_json", JSONB, nullable=False),
    Column("tainted", Boolean, nullable=False, server_default=false()),
    # Crashes since the run last stored a model response or a tool result.
    Column("resume_count", Integer, nullable=False, server_default=text("0")),
    # The epoch of the worker that claimed the run last. Only that one may write to it.
    Column("worker_epoch", Integer, nullable=False, server_default=text("0")),
    _timestamp("created_at"),
    _timestamp("updated_at"),
    _one_of("status", RunStatus),
    Index(None, "status", "created_at"),  # the startup scan (§14.2)
)

# One row. Whoever takes the worker lock increases the epoch.
worker_state = Table(
    "worker_state",
    metadata,
    Column("id", Integer, primary_key=True, autoincrement=False),
    Column("epoch", Integer, nullable=False),
    # That worker stopped its runs and shut down properly, so none can still be active.
    Column("released", Boolean, nullable=False),
    CheckConstraint("id = 1", name="single_row"),
)

run_events = Table(
    "run_events",
    metadata,
    Column("run_id", ForeignKey("runs.id", ondelete="CASCADE"), primary_key=True),
    Column("seq", Integer, primary_key=True, autoincrement=False),
    Column("type", Text, nullable=False),
    Column("payload_json", JSONB, nullable=False),
    _timestamp("created_at"),
)

steps = Table(
    "steps",
    metadata,
    Column("run_id", ForeignKey("runs.id", ondelete="CASCADE"), primary_key=True),
    Column("step_no", Integer, primary_key=True, autoincrement=False),
    Column("model_response_json", JSONB, nullable=False),
    Column("usage_json", JSONB, nullable=False),
    _timestamp("created_at"),
)

tool_invocations = Table(
    "tool_invocations",
    metadata,
    Column("id", Uuid, primary_key=True),
    Column("run_id", Uuid, nullable=False),
    Column("step_no", Integer, nullable=False),
    Column("call_index", Integer, nullable=False),
    Column("tool_name", Text, nullable=False),
    # As declared when the call was recorded. NULL if no such tool was registered.
    Column("side_effect", Text),
    Column("data_egress", Boolean),
    Column("retry_safe", Boolean),
    Column("args_json", JSONB, nullable=False),
    Column("args_hash", Text, nullable=False),
    Column("status", Text, nullable=False),
    Column("attempts", Integer, nullable=False, server_default=text("0")),
    Column("result_json", JSONB),
    Column("started_at", DateTime(timezone=True)),
    Column("finished_at", DateTime(timezone=True)),
    ForeignKeyConstraint(
        ["run_id", "step_no"], ["steps.run_id", "steps.step_no"], ondelete="CASCADE"
    ),
    UniqueConstraint("run_id", "step_no", "call_index"),
    _one_of("status", InvocationStatus),
)
