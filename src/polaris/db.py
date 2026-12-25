"""Database tables (Plan.md §7). Later tasks add theirs to the same ``metadata``.

Change a table here and in a new Alembic migration; an integration test compares
the two.
"""

from __future__ import annotations

from enum import StrEnum

from sqlalchemy import (
    BigInteger,
    Boolean,
    CheckConstraint,
    Column,
    DateTime,
    ForeignKey,
    ForeignKeyConstraint,
    Identity,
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
from sqlalchemy.exc import ProgrammingError
from sqlalchemy.ext.asyncio import AsyncEngine, create_async_engine

from polaris.core.events import InvocationStatus, RunStatus
from polaris.security.permissions import ApprovalStatus, AskReason, Permission

metadata = MetaData(
    naming_convention={
        "pk": "pk_%(table_name)s",
        "fk": "fk_%(table_name)s_%(referred_table_name)s",
        "uq": "uq_%(table_name)s_%(column_0_N_name)s",
        "ck": "ck_%(table_name)s_%(constraint_name)s",
        "ix": "ix_%(table_name)s_%(column_0_N_name)s",
    }
)


# The newest migration, which this code needs. A test compares it with migrations/.
SCHEMA_REVISION = "0004"


def create_engine(database_url: str) -> AsyncEngine:
    """The engine for the application. A stuck lock or query fails instead of hanging."""
    return create_async_engine(
        database_url,
        pool_pre_ping=True,  # replaces connections that a database restart has broken
        hide_parameters=True,  # errors are logged, and parameters contain messages
        connect_args={
            "connect_timeout": 5,
            "options": "-c lock_timeout=5000 -c statement_timeout=30000",
        },
    )


async def schema_problem(engine: AsyncEngine) -> str | None:
    """What to do if the database does not have the tables this code expects."""
    try:
        async with engine.connect() as conn:
            found = (await conn.execute(text("SELECT version_num FROM alembic_version"))).scalar()
    except ProgrammingError:
        found = None
    if found == SCHEMA_REVISION:
        return None
    if found is None:
        return "the database tables are missing: run `make migrate`"
    problem = f"the database is at migration {found}, but this code needs {SCHEMA_REVISION}"
    return f"{problem}: " + ("update Polaris" if found > SCHEMA_REVISION else "run `make migrate`")


def _one_of(column: str, values: type[StrEnum]) -> CheckConstraint:
    listed = ", ".join(f"'{value}'" for value in values)
    return CheckConstraint(f"{column} IN ({listed})", name=column)


def _timestamp(name: str) -> Column[object]:
    return Column(name, DateTime(timezone=True), nullable=False, server_default=func.now())


sessions = Table(
    "sessions",
    metadata,
    Column("id", Uuid, primary_key=True),
    Column("user_id", Text, nullable=False),
    Column("title", Text),
    Column("archived_upto_msg_id", BigInteger),  # memory archiving (§14.3)
    _timestamp("last_active_at"),
    Column("closed_at", DateTime(timezone=True)),
    _timestamp("created_at"),
    Index(None, "user_id", "last_active_at"),
)

runs = Table(
    "runs",
    metadata,
    Column("id", Uuid, primary_key=True),
    Column("session_id", ForeignKey("sessions.id", ondelete="CASCADE")),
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
    # One conversation turn at a time. Subtasks of a workflow (parent_ref) may overlap.
    Index(
        "uq_runs_active_session",
        "session_id",
        unique=True,
        postgresql_where=text(
            "parent_ref IS NULL AND status NOT IN ('succeeded', 'failed', 'cancelled')"
        ),
    ),
)

# The conversation. The user's message is added with the run, the rest when it ends.
messages = Table(
    "messages",
    metadata,
    Column("id", BigInteger, Identity(always=True), primary_key=True),
    Column("session_id", ForeignKey("sessions.id", ondelete="CASCADE"), nullable=False),
    Column("run_id", ForeignKey("runs.id", ondelete="CASCADE"), nullable=False),
    Column("role", Text, nullable=False),
    Column("content_json", JSONB, nullable=False),  # the whole message
    _timestamp("created_at"),
    Index(None, "session_id", "id"),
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
    Column("continue_message", Text),  # a Stop hook did not accept this answer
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

# One per invocation: what the user was asked, and what came of it.
approvals = Table(
    "approvals",
    metadata,
    Column(
        "invocation_id", ForeignKey("tool_invocations.id", ondelete="CASCADE"), primary_key=True
    ),
    Column("args_hash", Text, nullable=False),  # it holds for these arguments only
    Column("reason", Text, nullable=False),
    Column("status", Text, nullable=False),
    # While pending: until when the user can decide. Once approved: until when it can start.
    Column("expires_at", DateTime(timezone=True), nullable=False),
    _timestamp("created_at"),
    Column("decided_at", DateTime(timezone=True)),
    _one_of("status", ApprovalStatus),
    _one_of("reason", AskReason),
    Index("ix_approvals_pending", "expires_at", postgresql_where=text("status = 'pending'")),
)

permission_rules = Table(
    "permission_rules",
    metadata,
    Column("user_id", Text, primary_key=True),
    Column("tool_name", Text, primary_key=True),
    Column("permission", Text, nullable=False),
    _timestamp("updated_at"),
    _one_of("permission", Permission),
)
