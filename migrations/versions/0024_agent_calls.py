"""calls that are handed over to another agent, and runs that wait for one"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "0024"
down_revision: str | None = "0023"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

_RUNS = ["queued", "running", "waiting", "paused", "succeeded", "failed", "cancelled"]
_RUNS += ["needs_attention"]
_CALLS = ["pending", "awaiting_approval", "running", "waiting", "succeeded", "failed", "denied"]
_CALLS += ["unknown"]


def _allow(table: str, statuses: list[str]) -> None:
    name = op.f(f"ck_{table}_status")
    op.drop_constraint(name, table)
    listed = ", ".join(f"'{status}'" for status in statuses)
    op.create_check_constraint(name, table, f"status IN ({listed})")


def upgrade() -> None:
    _allow("runs", _RUNS)
    _allow("tool_invocations", _CALLS)
    op.create_table(
        "agent_calls",
        sa.Column("invocation_id", sa.Uuid(), nullable=False),
        sa.Column("run_id", sa.Uuid(), nullable=False),
        sa.Column("agent", sa.Text(), nullable=False),
        sa.Column("child_run_id", sa.Uuid(), nullable=False),
        sa.Column("tokens", sa.BigInteger(), nullable=False),
        sa.Column("cost_usd", sa.Numeric(), nullable=False),
        sa.Column("deadline_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.Column("settled_at", sa.DateTime(timezone=True), nullable=True),
        sa.ForeignKeyConstraint(
            ["invocation_id"],
            ["tool_invocations.id"],
            name=op.f("fk_agent_calls_tool_invocations"),
            ondelete="CASCADE",
        ),
        sa.ForeignKeyConstraint(
            ["run_id"], ["runs.id"], name=op.f("fk_agent_calls_runs"), ondelete="CASCADE"
        ),
        sa.ForeignKeyConstraint(
            ["child_run_id"],
            ["runs.id"],
            name=op.f("fk_agent_calls_child_runs"),
            ondelete="CASCADE",
        ),
        sa.PrimaryKeyConstraint("invocation_id", name=op.f("pk_agent_calls")),
        sa.UniqueConstraint("child_run_id", name=op.f("uq_agent_calls_child_run_id")),
    )
    op.create_index(op.f("ix_agent_calls_run_id"), "agent_calls", ["run_id"])
    op.create_index(
        "ix_agent_calls_open",
        "agent_calls",
        ["deadline_at"],
        postgresql_where=sa.text("settled_at IS NULL"),
    )


def downgrade() -> None:
    # A run that goes on without its rows here would forget what the agent took and has shown.
    open_ = sa.text(
        "SELECT (SELECT count(*) FROM runs WHERE status = 'waiting') + ("
        "SELECT count(*) FROM agent_calls JOIN runs ON runs.id = agent_calls.run_id "
        "WHERE settled_at IS NULL OR status NOT IN ('succeeded', 'failed', 'cancelled')) + ("
        # Also one that was only asked for: the older version would not hold back what follows it.
        "SELECT count(*) FROM tool_invocations JOIN runs ON runs.id = tool_invocations.run_id "
        "WHERE tool_name = 'research_agent' "
        "AND runs.status NOT IN ('succeeded', 'failed', 'cancelled'))"
    )
    if op.get_bind().execute(open_).scalar_one():
        raise RuntimeError(
            "A run works with another agent, which the older version does not know. Let it end, "
            "or cancel it, and try again."
        )
    # The older version has to be able to read what has happened. Which passages came from an agent
    # is lost, also after another upgrade: old answers then show those citations as unknown.
    for key, name in (("to_status", "paused"), ("from_status", "paused"), ("status", "running")):
        op.execute(
            f"UPDATE run_events SET payload_json = jsonb_set(payload_json, '{{{key}}}', "
            f"'\"{name}\"') WHERE type IN ('run_status_changed', 'tool_invocation') "
            f"AND payload_json ->> '{key}' = 'waiting'"
        )
    op.drop_table("agent_calls")
    _allow("tool_invocations", [status for status in _CALLS if status != "waiting"])
    _allow("runs", [status for status in _RUNS if status != "waiting"])
