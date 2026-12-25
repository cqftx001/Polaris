"""compactions, tool outputs, and runs that refer to their question"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision: str = "0006"
down_revision: str | None = "0005"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

# The messages of a session up to the run's question: what input_json held.
_INPUT = """
    SELECT jsonb_agg(m.content_json ORDER BY m.id) FROM messages m
    WHERE m.session_id = runs.session_id AND m.id <= {question}
"""


def upgrade() -> None:
    op.create_table(
        "compactions",
        sa.Column("id", sa.BigInteger(), sa.Identity(always=True), nullable=False),
        sa.Column("run_id", sa.Uuid(), nullable=False),
        sa.Column("step_no", sa.Integer(), nullable=False),
        sa.Column("state_json", postgresql.JSONB(), nullable=False),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.ForeignKeyConstraint(
            ["run_id"], ["runs.id"], name=op.f("fk_compactions_runs"), ondelete="CASCADE"
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_compactions")),
    )
    op.create_index(op.f("ix_compactions_run_id"), "compactions", ["run_id"])
    op.create_table(
        "tool_outputs",
        sa.Column("invocation_id", sa.Uuid(), nullable=False),
        sa.Column("content", sa.Text(), nullable=False),
        sa.ForeignKeyConstraint(
            ["invocation_id"],
            ["tool_invocations.id"],
            name=op.f("fk_tool_outputs_tool_invocations"),
            ondelete="CASCADE",
        ),
        sa.PrimaryKeyConstraint("invocation_id", name=op.f("pk_tool_outputs")),
    )
    op.add_column("messages", sa.Column("step_no", sa.Integer(), nullable=True))
    op.add_column("runs", sa.Column("input_msg_id", sa.BigInteger(), nullable=True))
    op.alter_column("runs", "input_json", nullable=True)
    op.create_index(op.f("ix_runs_session_id_input_msg_id"), "runs", ["session_id", "input_msg_id"])

    # The question is the first message of a run. The copy of the history goes only where it
    # is the same as the messages; any other run keeps it and goes on using it.
    op.execute(
        """
        UPDATE runs SET input_msg_id = question.id
        FROM (SELECT run_id, min(id) AS id FROM messages WHERE role = 'user' GROUP BY run_id)
            AS question
        WHERE question.run_id = runs.id AND runs.parent_ref IS NULL
            AND runs.input_json = ("""
        + _INPUT.format(question="question.id")
        + ")"
    )
    op.execute("UPDATE runs SET input_json = NULL WHERE input_msg_id IS NOT NULL")


def downgrade() -> None:
    op.execute(
        "UPDATE runs SET input_json = ("
        + _INPUT.format(question="runs.input_msg_id")
        + ") WHERE input_msg_id IS NOT NULL"
    )
    op.execute("DELETE FROM run_events WHERE type = 'context_compacted'")  # unknown to 0005
    op.drop_index(op.f("ix_runs_session_id_input_msg_id"), table_name="runs")
    op.alter_column("runs", "input_json", nullable=False)
    op.drop_column("runs", "input_msg_id")
    op.drop_column("messages", "step_no")
    op.drop_table("tool_outputs")
    op.drop_index(op.f("ix_compactions_run_id"), table_name="compactions")
    op.drop_table("compactions")
