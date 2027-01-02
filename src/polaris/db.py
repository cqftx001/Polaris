"""Database tables. Later tasks add theirs to the same ``metadata``.

Change a table here and in a new Alembic migration; an integration test compares
the two.
"""

from __future__ import annotations

from enum import StrEnum
from typing import Any

from pgvector.sqlalchemy import Vector
from sqlalchemy import (
    BigInteger,
    Boolean,
    CheckConstraint,
    Column,
    Date,
    DateTime,
    ForeignKey,
    ForeignKeyConstraint,
    Identity,
    Index,
    Integer,
    LargeBinary,
    MetaData,
    Numeric,
    Table,
    Text,
    UniqueConstraint,
    Uuid,
    false,
    func,
    text,
    true,
)
from sqlalchemy.dialects.postgresql import ARRAY, JSONB, TSVECTOR
from sqlalchemy.exc import ProgrammingError
from sqlalchemy.ext.asyncio import AsyncEngine, create_async_engine

from polaris.core.events import InvocationStatus, RunStatus
from polaris.memory.kinds import FactKind
from polaris.model.types import CallPurpose, CallStatus
from polaris.rag.parsing import Format
from polaris.rag.status import Collection, DocumentStatus
from polaris.security.permissions import ApprovalStatus, AskReason, Permission
from polaris.skills.status import SkillStatus
from polaris.workflow.status import WorkflowStatus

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
SCHEMA_REVISION = "0024"

# Made by a migration, but not in the models below: only the code of LangGraph uses them.
_LANGGRAPH_TABLES = {
    "checkpoints",
    "checkpoint_blobs",
    "checkpoint_writes",
    "checkpoint_migrations",
}


def include_object(thing: Any, name: str | None, kind: str, *rest: Any) -> bool:
    """For Alembic, which would drop what it does not find in the models."""
    return (name if kind == "table" else thing.table.name) not in _LANGGRAPH_TABLES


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
    Column("archived_upto_msg_id", BigInteger),  # memory archiving
    _timestamp("last_active_at"),
    Column("closed_at", DateTime(timezone=True)),
    _timestamp("created_at"),
    UniqueConstraint("id", "user_id"),  # for the foreign key of the episodes
    Index(None, "user_id", "last_active_at"),
)

ask_requests = Table(
    "ask_requests",
    metadata,
    Column("session_id", Uuid, primary_key=True),
    Column("user_id", Text, primary_key=True),
    Column("key_hash", Text, primary_key=True),
    Column("question_hash", Text, nullable=False),
    Column("mode", Text, nullable=False),
    Column("route", Text, nullable=False),
    Column("target_id", Uuid, nullable=False),
    ForeignKeyConstraint(
        ["session_id", "user_id"], ["sessions.id", "sessions.user_id"], ondelete="CASCADE"
    ),
)

runs = Table(
    "runs",
    metadata,
    Column("id", Uuid, primary_key=True),
    Column("session_id", ForeignKey("sessions.id", ondelete="CASCADE")),
    Column("user_id", Text, nullable=False),
    Column("parent_ref", Text),
    # Which model, instructions and tools it has, also after a crash.
    Column("profile", Text, nullable=False, server_default=text("'chat'")),
    Column("input_hash", Text, nullable=False),
    # What the run starts with. One of the two: a run of a session names its question, and
    # reads the messages up to that one. Any other run has its messages here.
    Column("input_msg_id", BigInteger),  # no foreign key: messages refer to runs already
    Column("input_json", JSONB(none_as_null=True)),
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
    Column("lease_until", DateTime(timezone=True)),
    Index("ix_runs_leases", "status", "lease_until", "user_id"),
    _timestamp("created_at"),
    _timestamp("updated_at"),
    _one_of("status", RunStatus),
    Index(None, "status", "created_at"),  # the startup scan
    Index(None, "session_id", "input_msg_id"),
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
    # The step of the run that made it. NULL: the question, a note, or stored before T2.3.
    Column("step_no", Integer),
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
    Column("retries", Integer, nullable=False, server_default=text("0")),  # that the user chose
    Column("result_json", JSONB),
    _timestamp("created_at"),  # when the model asked for it
    Column("started_at", DateTime(timezone=True)),
    Column("finished_at", DateTime(timezone=True)),
    ForeignKeyConstraint(
        ["run_id", "step_no"], ["steps.run_id", "steps.step_no"], ondelete="CASCADE"
    ),
    UniqueConstraint("run_id", "step_no", "call_index"),
    _one_of("status", InvocationStatus),
)

# The whole output, if the result only has a part of it (T2.3). Events never hold it.
tool_outputs = Table(
    "tool_outputs",
    metadata,
    Column(
        "invocation_id", ForeignKey("tool_invocations.id", ondelete="CASCADE"), primary_key=True
    ),
    Column("content", Text, nullable=False),
)

# What a run was told from the memory. There is a row also if that was nothing.
run_memories = Table(
    "run_memories",
    metadata,
    Column("run_id", ForeignKey("runs.id", ondelete="CASCADE"), primary_key=True),
    Column("block", Text, nullable=False),  # as the model sees it
    Column("items_json", JSONB, nullable=False),  # memory.recall.Memory
    _timestamp("created_at"),
)

# What the model sees in place of older messages, from the step ``step_no`` of the run on.
# Each row holds all of it, so only the latest one counts. The messages stay as they are.
compactions = Table(
    "compactions",
    metadata,
    Column("id", BigInteger, Identity(always=True), primary_key=True),
    Column("run_id", ForeignKey("runs.id", ondelete="CASCADE"), nullable=False),
    Column("step_no", Integer, nullable=False),
    Column("state_json", JSONB, nullable=False),  # context.builder.Compacted
    _timestamp("created_at"),
    Index(None, "run_id"),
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

# One per call that was handed over to another agent: see core.agents.
agent_calls = Table(
    "agent_calls",
    metadata,
    Column(
        "invocation_id", ForeignKey("tool_invocations.id", ondelete="CASCADE"), primary_key=True
    ),
    Column("run_id", ForeignKey("runs.id", ondelete="CASCADE"), nullable=False),
    Column("agent", Text, nullable=False),
    Column(
        "child_run_id",
        ForeignKey("runs.id", name="fk_agent_calls_child_runs", ondelete="CASCADE"),
        nullable=False,
        unique=True,
    ),
    # Reserved for it until ``settled_at``, then what it has really used.
    Column("tokens", BigInteger, nullable=False),
    Column("cost_usd", Numeric, nullable=False),
    Column("deadline_at", DateTime(timezone=True), nullable=False),
    _timestamp("created_at"),
    Column("settled_at", DateTime(timezone=True)),  # NULL: there is something left to do
    Index(None, "run_id"),
    Index("ix_agent_calls_open", "deadline_at", postgresql_where=text("settled_at IS NULL")),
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

EMBEDDING_DIMENSIONS = 1024

documents = Table(
    "documents",
    metadata,
    Column("id", Uuid, primary_key=True),
    Column("user_id", Text, nullable=False),
    Column("title", Text, nullable=False),
    Column("format", Text, nullable=False),
    Column("collection", Text, nullable=False, server_default=text("'general'")),
    Column("sha256", Text, nullable=False),
    Column("size_bytes", Integer, nullable=False),
    Column("status", Text, nullable=False),
    Column("error", Text),  # why it failed
    # Times it was taken up. Also tells the current attempt from one that was overtaken.
    Column("attempts", Integer, nullable=False, server_default=text("0")),
    Column("next_attempt_at", DateTime(timezone=True), nullable=False, server_default=func.now()),
    Column("pages", Integer),
    Column("embedding_model", Text),  # vectors of different models cannot be compared
    _timestamp("created_at"),
    _timestamp("updated_at"),
    _one_of("status", DocumentStatus),
    _one_of("format", Format),
    _one_of("collection", Collection),
    UniqueConstraint("user_id", "sha256"),
    UniqueConstraint("id", "user_id"),  # for the foreign key of the chunks
    Index("ix_documents_pending", "next_attempt_at", postgresql_where=text("status = 'pending'")),
)

# The uploaded file, until it has been processed.
document_files = Table(
    "document_files",
    metadata,
    Column("document_id", ForeignKey("documents.id", ondelete="CASCADE"), primary_key=True),
    Column("content", LargeBinary, nullable=False),
)

chunks = Table(
    "chunks",
    metadata,
    Column("id", BigInteger, Identity(always=True), primary_key=True),
    Column("document_id", Uuid, nullable=False),
    Column("user_id", Text, nullable=False),  # so that a search can filter by it
    Column("ord", Integer, nullable=False),  # from 0
    Column("text", Text, nullable=False),
    Column("headings", JSONB, nullable=False),  # from the top level down
    Column("page", Integer),  # of a PDF, or slide of a PPTX, from 1
    Column("tokens", Integer, nullable=False),  # an estimate
    Column("tsv", TSVECTOR, nullable=False),  # from rag.terms, not to_tsvector
    Column("embedding", Vector(EMBEDDING_DIMENSIONS), nullable=False),
    # The user cannot be another one than that of the document.
    ForeignKeyConstraint(
        ["document_id", "user_id"], ["documents.id", "documents.user_id"], ondelete="CASCADE"
    ),
    UniqueConstraint("document_id", "ord"),
    Index(None, "user_id"),
    Index("ix_chunks_tsv", "tsv", postgresql_using="gin"),
    Index(
        "ix_chunks_embedding",
        "embedding",
        postgresql_using="hnsw",
        postgresql_ops={"embedding": "vector_cosine_ops"},
    ),
)

# What the user asked to keep (T2.7).
notes = Table(
    "notes",
    metadata,
    Column("id", Uuid, primary_key=True),
    Column("user_id", Text, nullable=False),
    # The invocation that saved it, which may run again after a crash. No foreign key: the
    # note stays when its session is deleted.
    Column("idempotency_key", Uuid, nullable=False),
    Column("title", Text, nullable=False),
    Column("body", Text, nullable=False),
    _timestamp("created_at"),
    UniqueConstraint("user_id", "idempotency_key"),
    Index(None, "user_id", "created_at"),
)

# --- memory ---


def _optional_embedding() -> tuple[Column[object], Column[object], CheckConstraint]:
    """Memories are also stored while the embedding service does not answer, and get their
    vector later. No HNSW index: a user has few enough of them to compare all."""
    return (
        Column("embedding", Vector(EMBEDDING_DIMENSIONS)),
        Column("embedding_model", Text),
        CheckConstraint("(embedding IS NULL) = (embedding_model IS NULL)", name="embedding"),
    )


episodes = Table(
    "episodes",
    metadata,
    Column("id", Uuid, primary_key=True),
    Column("user_id", Text, nullable=False),
    Column("session_id", Uuid, nullable=False),
    Column("day", Date, nullable=False),  # in the time zone that the caller chose
    Column("summary", Text, nullable=False),
    # The messages it is about, both included.
    Column("first_msg_id", BigInteger, nullable=False),
    Column("last_msg_id", BigInteger, nullable=False),
    Column("tsv", TSVECTOR, nullable=False),  # from rag.terms, not to_tsvector
    *_optional_embedding(),
    _timestamp("created_at"),
    Column("learned_at", DateTime(timezone=True)),  # when facts were learned from it
    # One of its runs had read untrusted content, or nobody knows.
    Column("tainted", Boolean, nullable=False, server_default=true()),
    # The user has forgotten something that it mentions, so it is not recalled. That ends when
    # it was written again without that; if the model could not, it stays like this.
    Column("hidden_at", DateTime(timezone=True)),
    Column("rewrite_due", Boolean, nullable=False, server_default=false()),
    CheckConstraint("first_msg_id <= last_msg_id", name="messages"),
    # The user cannot be another one than that of the session.
    ForeignKeyConstraint(
        ["session_id", "user_id"], ["sessions.id", "sessions.user_id"], ondelete="CASCADE"
    ),
    Index(None, "user_id", "created_at"),
    Index(None, "user_id", "day"),
    Index(None, "session_id"),
    Index(
        "ix_episodes_not_learned",
        "user_id",
        "day",
        "last_msg_id",
        postgresql_where=text("learned_at IS NULL"),
    ),
    Index("ix_episodes_tsv", "tsv", postgresql_using="gin"),
)

daily_notes = Table(
    "daily_notes",
    metadata,
    Column("user_id", Text, primary_key=True),
    Column("day", Date, primary_key=True),
    Column("body", Text, nullable=False),
    # How many episodes of the day it was made from. With another number it is out of date.
    Column("episodes", Integer, nullable=False, server_default=text("0")),
    _timestamp("updated_at"),
)

# One row per version. Current is the one that is neither superseded nor deleted.
memory_facts = Table(
    "memory_facts",
    metadata,
    Column("id", Uuid, primary_key=True),
    Column("user_id", Text, nullable=False),
    Column("kind", Text, nullable=False),
    Column("content", Text, nullable=False),
    Column("content_hash", Text, nullable=False),  # see memory.facts.content_hash
    # No foreign keys: a fact stays when the session it came from is deleted.
    Column("source_episode_ids", ARRAY(Uuid), nullable=False),
    Column("version", Integer, nullable=False),
    Column("superseded_by", Uuid),
    Column("tsv", TSVECTOR, nullable=False),
    *_optional_embedding(),
    _timestamp("created_at"),
    _timestamp("confirmed_at"),
    Column("retired_at", DateTime(timezone=True)),  # it no longer holds, but stays traceable
    Column("deleted_at", DateTime(timezone=True)),  # the user wants it to be forgotten
    # It comes from a run that had read untrusted content, or nobody knows.
    Column("tainted", Boolean, nullable=False, server_default=true()),
    # Runs in which the user asked to remember or forget it. Their episodes will mention it.
    Column("run_ids", ARRAY(Uuid), nullable=False, server_default="{}"),
    # Every run is told of it, whatever the question is. Only the user can pin something, outside
    # of any conversation, so it never is what someone else wrote.
    Column("pinned_at", DateTime(timezone=True)),
    # When the user last wrote or confirmed these words themselves, outside of any conversation.
    # What they had said before that does not change it any more.
    Column("reviewed_at", DateTime(timezone=True)),
    CheckConstraint("pinned_at IS NULL OR NOT tainted", name="pinned"),
    _one_of("kind", FactKind),
    UniqueConstraint("id", "user_id"),  # for the foreign keys to this table
    # Checked at the end of the transaction: the old version has to make way before a new one
    # with the same content can be added.
    ForeignKeyConstraint(
        ["superseded_by", "user_id"],
        ["memory_facts.id", "memory_facts.user_id"],
        deferrable=True,
        initially="DEFERRED",
    ),
    Index(None, "superseded_by"),
    Index(
        "uq_memory_facts_current",
        "user_id",
        "content_hash",
        unique=True,
        postgresql_where=text(
            "superseded_by IS NULL AND deleted_at IS NULL AND retired_at IS NULL"
        ),
    ),
    Index("ix_memory_facts_tsv", "tsv", postgresql_using="gin"),
)

# What the user wanted to be forgotten, so that it is not learned again from old episodes.
memory_tombstones = Table(
    "memory_tombstones",
    metadata,
    Column("id", Uuid, primary_key=True),
    Column("user_id", Text, nullable=False),
    Column("fact_id", Uuid, nullable=False),
    Column("content_norm_hash", Text, nullable=False),
    *_optional_embedding(),
    _timestamp("deleted_at"),
    ForeignKeyConstraint(["fact_id", "user_id"], ["memory_facts.id", "memory_facts.user_id"]),
    Index(None, "user_id", "content_norm_hash"),
)

workflows = Table(
    "workflows",
    metadata,
    Column("id", Uuid, primary_key=True),  # also the thread of LangGraph
    Column("user_id", Text, nullable=False),
    Column("name", Text, nullable=False),
    Column("input", JSONB, nullable=False),
    Column("status", Text, nullable=False, server_default="running"),
    Column("reason", Text),
    Column("cancel_requested", Boolean, nullable=False, server_default=text("false")),
    Column("questions", JSONB, nullable=False, server_default=text("'[]'")),
    Column("answers", JSONB, nullable=False, server_default=text("'{}'")),  # by question
    Column("result", JSONB),  # once it has ended: the state of LangGraph is deleted then
    _timestamp("created_at"),
    _timestamp("updated_at"),
    _one_of("status", WorkflowStatus),
    Index(None, "user_id", "created_at"),
)

# --- the daily tokens (core.quota) ---

# The sums of ``model_calls``, so that the limit can be checked in one statement.
token_days = Table(
    "token_days",
    metadata,
    Column("user_id", Text, primary_key=True),
    Column("day", Date, primary_key=True),  # in the time zone that the server is set to
    Column("used", BigInteger, nullable=False, server_default=text("0")),
    Column("held", BigInteger, nullable=False, server_default=text("0")),
    CheckConstraint("used >= 0 AND held >= 0", name="sums"),
)

# One row per request to the model, also for one that failed.
model_calls = Table(
    "model_calls",
    metadata,
    Column("id", Uuid, primary_key=True),
    Column("user_id", Text, nullable=False),
    Column("day", Date, nullable=False),
    Column("purpose", Text, nullable=False),
    # No foreign key: what was used stays used when the session is deleted.
    Column("run_id", Uuid),
    Column("model", Text),
    Column("status", Text, nullable=False),
    Column("reserved", Integer, nullable=False),
    Column("input_tokens", Integer),
    Column("output_tokens", Integer),
    Column("charged", Integer),  # what counts. NULL while it is held
    Column("estimated", Boolean, nullable=False, server_default=false()),
    Column("cost_usd", Numeric),  # NULL if no prices were configured
    Column("holder", Uuid, nullable=False),  # the process that sent it
    _timestamp("created_at"),
    Column("settled_at", DateTime(timezone=True)),
    _one_of("purpose", CallPurpose),
    _one_of("status", CallStatus),
    CheckConstraint("(status = 'held') = (charged IS NULL)", name="charged"),
    ForeignKeyConstraint(["user_id", "day"], ["token_days.user_id", "token_days.day"]),
    Index(None, "user_id", "day"),
    Index("ix_model_calls_held", "holder", postgresql_where=text("status = 'held'")),
)

# --- skills that were learned (polaris.skills) ---

# One row per version, also for a draft. Its text never changes, so the user enables what they read.
skill_versions = Table(
    "skill_versions",
    metadata,
    Column("id", Uuid, primary_key=True),
    Column("user_id", Text, nullable=False),
    Column("name", Text, nullable=False),
    Column("description", Text, nullable=False),
    Column("text", Text, nullable=False),
    Column("version", Integer),  # from 1, once the user has enabled it for the first time
    Column("status", Text, nullable=False),
    Column("reason", Text),  # why a check has discarded it
    Column("base_id", ForeignKey("skill_versions.id")),  # the version that it is to improve
    Column("tools", ARRAY(Text), nullable=False),  # that it may name
    Column("source_run_ids", ARRAY(Uuid), nullable=False),
    Column("tasks_json", JSONB),  # skills.trial.Task
    Column("results_json", JSONB, nullable=False, server_default=text("'{}'")),  # skills.trial
    Column("conditions_json", JSONB),  # under which these results were made: skills.store
    # The days in a row on which its trial ran out of tokens without getting any further.
    Column("stalled_on", ARRAY(Date), nullable=False, server_default=text("'{}'")),
    Column(
        "progressed_on", Date
    ),  # the last day on which it did, and the steps of its runs by then
    Column("steps_seen", Integer, nullable=False, server_default=text("0")),
    _timestamp("created_at"),
    Column("decided_at", DateTime(timezone=True)),  # when the user has enabled or rejected it
    Column("activated_at", DateTime(timezone=True)),  # the last time
    _one_of("status", SkillStatus),
    UniqueConstraint("user_id", "name", "version"),
    Index(None, "user_id", "created_at"),
    Index(
        "uq_skill_versions_active",
        "user_id",
        "name",
        unique=True,
        postgresql_where=text("status = 'active'"),
    ),
)

# Runs that a model has looked at already to find a skill. With ``retry_at``, it was asked but gave
# no answer that could be used, so they have their turn again from then on.
skill_scans = Table(
    "skill_scans",
    metadata,
    Column("run_id", ForeignKey("runs.id", ondelete="CASCADE"), primary_key=True),
    _timestamp("created_at"),
    Column("failures", Integer, nullable=False, server_default=text("0")),
    Column("retry_at", DateTime(timezone=True)),
)

# Each time that a conversation has loaded a learned skill.
skill_uses = Table(
    "skill_uses",
    metadata,
    Column(
        "invocation_id", ForeignKey("tool_invocations.id", ondelete="CASCADE"), primary_key=True
    ),
    Column("run_id", ForeignKey("runs.id", ondelete="CASCADE"), nullable=False),
    Column("version_id", ForeignKey("skill_versions.id"), nullable=False),
    _timestamp("created_at"),
    Index(None, "version_id"),
    Index(None, "run_id"),
)
