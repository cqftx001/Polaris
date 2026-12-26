"""what runs were told from the memory, where memories are from, and forgotten words"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision: str = "0011"
down_revision: str | None = "0010"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.create_table(
        "run_memories",
        sa.Column("run_id", sa.Uuid(), nullable=False),
        sa.Column("block", sa.Text(), nullable=False),
        sa.Column("items_json", postgresql.JSONB(), nullable=False),
        sa.Column(
            "created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False
        ),
        sa.ForeignKeyConstraint(
            ["run_id"], ["runs.id"], name="fk_run_memories_run_id_runs", ondelete="CASCADE"
        ),
        sa.PrimaryKeyConstraint("run_id", name="pk_run_memories"),
    )
    # For the calls until now this is too late, which does no harm: none is about the memory.
    op.add_column(
        "tool_invocations",
        sa.Column(
            "created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False
        ),
    )
    for table in ("episodes", "memory_facts"):
        # Whatever nobody knows about counts as tainted.
        op.add_column(
            table, sa.Column("tainted", sa.Boolean(), server_default=sa.true(), nullable=False)
        )
    op.add_column("episodes", sa.Column("hidden_at", sa.DateTime(timezone=True)))
    op.add_column(
        "episodes",
        sa.Column("rewrite_due", sa.Boolean(), server_default=sa.false(), nullable=False),
    )
    op.add_column(
        "memory_facts",
        sa.Column("run_ids", postgresql.ARRAY(sa.Uuid()), server_default="{}", nullable=False),
    )
    op.execute(
        """
        UPDATE episodes SET tainted = coalesce(
            (SELECT bool_or(runs.tainted) FROM messages JOIN runs ON runs.id = messages.run_id
             WHERE messages.session_id = episodes.session_id
             AND messages.id BETWEEN episodes.first_msg_id AND episodes.last_msg_id),
            true)
        """
    )
    # An episode may be gone, with its session.
    op.execute(
        """
        UPDATE memory_facts SET tainted = cardinality(source_episode_ids) = 0 OR EXISTS (
            SELECT 1 FROM unnest(source_episode_ids) AS source
            LEFT JOIN episodes ON episodes.id = source WHERE coalesce(episodes.tainted, true))
        """
    )
    # The words of what was forgotten until now are still in these.
    op.execute(
        """
        UPDATE episodes SET hidden_at = now(), rewrite_due = true WHERE EXISTS (
            SELECT 1 FROM memory_facts JOIN memory_tombstones
            ON memory_tombstones.fact_id = memory_facts.id
            WHERE memory_facts.user_id = episodes.user_id
            AND episodes.id = ANY (memory_facts.source_episode_ids))
        """
    )
    op.execute(
        """
        DELETE FROM daily_notes USING episodes WHERE episodes.hidden_at IS NOT NULL
        AND episodes.user_id = daily_notes.user_id AND episodes.day = daily_notes.day
        """
    )


def downgrade() -> None:
    # The code before does not know this field.
    op.execute("UPDATE tool_invocations SET result_json = result_json - 'tainted'")
    op.execute(
        """
        UPDATE run_events SET payload_json = payload_json #- '{result,tainted}'
        WHERE payload_json #> '{result,tainted}' IS NOT NULL
        """
    )
    op.drop_column("tool_invocations", "created_at")
    op.drop_column("memory_facts", "run_ids")
    op.drop_column("episodes", "rewrite_due")
    op.drop_column("episodes", "hidden_at")
    op.drop_column("memory_facts", "tainted")
    op.drop_column("episodes", "tainted")
    op.drop_table("run_memories")
