"""the profile of a run, the tables in which LangGraph keeps the state of workflows, and how
often the user has retried a call"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "0012"
down_revision: str | None = "0011"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

# What ``AsyncPostgresSaver.setup`` of langgraph-checkpoint-postgres 3.3.0 makes. Here, so that
# `make migrate` stays the only step, and the server needs no right to create tables. A test
# compares the two: if a new version of the package wants more, it needs a migration of ours.
_CHECKPOINTS = """
CREATE TABLE checkpoint_migrations (v INTEGER PRIMARY KEY);
CREATE TABLE checkpoints (
    thread_id TEXT NOT NULL,
    checkpoint_ns TEXT NOT NULL DEFAULT '',
    checkpoint_id TEXT NOT NULL,
    parent_checkpoint_id TEXT,
    type TEXT,
    checkpoint JSONB NOT NULL,
    metadata JSONB NOT NULL DEFAULT '{}',
    PRIMARY KEY (thread_id, checkpoint_ns, checkpoint_id)
);
CREATE TABLE checkpoint_blobs (
    thread_id TEXT NOT NULL,
    checkpoint_ns TEXT NOT NULL DEFAULT '',
    channel TEXT NOT NULL,
    version TEXT NOT NULL,
    type TEXT NOT NULL,
    blob BYTEA,
    PRIMARY KEY (thread_id, checkpoint_ns, channel, version)
);
CREATE TABLE checkpoint_writes (
    thread_id TEXT NOT NULL,
    checkpoint_ns TEXT NOT NULL DEFAULT '',
    checkpoint_id TEXT NOT NULL,
    task_id TEXT NOT NULL,
    idx INTEGER NOT NULL,
    channel TEXT NOT NULL,
    type TEXT,
    blob BYTEA NOT NULL,
    task_path TEXT NOT NULL DEFAULT '',
    PRIMARY KEY (thread_id, checkpoint_ns, checkpoint_id, task_id, idx)
);
CREATE INDEX checkpoints_thread_id_idx ON checkpoints (thread_id);
CREATE INDEX checkpoint_blobs_thread_id_idx ON checkpoint_blobs (thread_id);
CREATE INDEX checkpoint_writes_thread_id_idx ON checkpoint_writes (thread_id);
INSERT INTO checkpoint_migrations (v) SELECT generate_series(0, 9);
"""
_TABLES = ("checkpoint_writes", "checkpoint_blobs", "checkpoints", "checkpoint_migrations")


def upgrade() -> None:
    op.add_column(
        "runs", sa.Column("profile", sa.Text(), server_default=sa.text("'chat'"), nullable=False)
    )
    op.add_column(
        "tool_invocations",
        sa.Column("retries", sa.Integer(), server_default=sa.text("0"), nullable=False),
    )
    for statement in _CHECKPOINTS.split(";\n"):
        if statement.strip():
            op.execute(statement)


def downgrade() -> None:
    # The code before would give them every tool of a conversation. The lock is for runs that
    # begin meanwhile.
    op.execute("LOCK TABLE runs IN ACCESS EXCLUSIVE MODE")
    op.execute(
        """
        DO $$ BEGIN
            IF EXISTS (SELECT FROM runs WHERE profile <> 'chat'
                       AND status NOT IN ('succeeded', 'failed', 'cancelled')) THEN
                RAISE EXCEPTION 'runs of workflows have not ended: cancel them first';
            END IF;
        END $$
        """
    )
    for table in _TABLES:
        op.drop_table(table)
    op.drop_column("tool_invocations", "retries")
    op.drop_column("runs", "profile")
