"""skills that were learned from runs, and where they were used"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision: str = "0015"
down_revision: str | None = "0014"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

_PURPOSE = "ck_model_calls_purpose"


def upgrade() -> None:
    now = sa.text("now()")
    time = sa.DateTime(timezone=True)
    op.create_table(
        "skill_versions",
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column("user_id", sa.Text(), nullable=False),
        sa.Column("name", sa.Text(), nullable=False),
        sa.Column("description", sa.Text(), nullable=False),
        sa.Column("text", sa.Text(), nullable=False),
        sa.Column("version", sa.Integer(), nullable=True),
        sa.Column("status", sa.Text(), nullable=False),
        sa.Column("reason", sa.Text(), nullable=True),
        sa.Column("base_id", sa.Uuid(), nullable=True),
        sa.Column("tools", postgresql.ARRAY(sa.Text()), nullable=False),
        sa.Column("source_run_ids", postgresql.ARRAY(sa.Uuid()), nullable=False),
        sa.Column("tasks_json", postgresql.JSONB(), nullable=True),
        sa.Column(
            "results_json", postgresql.JSONB(), server_default=sa.text("'{}'"), nullable=False
        ),
        sa.Column("created_at", time, server_default=now, nullable=False),
        sa.Column("decided_at", time, nullable=True),
        sa.Column("activated_at", time, nullable=True),
        sa.CheckConstraint(
            "status IN ('testing', 'ready', 'active', 'inactive', 'rejected', 'discarded')",
            name=op.f("ck_skill_versions_status"),
        ),
        sa.ForeignKeyConstraint(
            ["base_id"], ["skill_versions.id"], name=op.f("fk_skill_versions_skill_versions")
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_skill_versions")),
        sa.UniqueConstraint(
            "user_id", "name", "version", name=op.f("uq_skill_versions_user_id_name_version")
        ),
    )
    op.create_index(
        op.f("ix_skill_versions_user_id_created_at"), "skill_versions", ["user_id", "created_at"]
    )
    op.create_index(
        "uq_skill_versions_active",
        "skill_versions",
        ["user_id", "name"],
        unique=True,
        postgresql_where=sa.text("status = 'active'"),
    )
    op.create_table(
        "skill_scans",
        sa.Column("run_id", sa.Uuid(), nullable=False),
        sa.Column("created_at", time, server_default=now, nullable=False),
        sa.ForeignKeyConstraint(
            ["run_id"], ["runs.id"], name=op.f("fk_skill_scans_runs"), ondelete="CASCADE"
        ),
        sa.PrimaryKeyConstraint("run_id", name=op.f("pk_skill_scans")),
    )
    op.create_table(
        "skill_uses",
        sa.Column("invocation_id", sa.Uuid(), nullable=False),
        sa.Column("run_id", sa.Uuid(), nullable=False),
        sa.Column("version_id", sa.Uuid(), nullable=False),
        sa.Column("created_at", time, server_default=now, nullable=False),
        sa.ForeignKeyConstraint(
            ["invocation_id"],
            ["tool_invocations.id"],
            name=op.f("fk_skill_uses_tool_invocations"),
            ondelete="CASCADE",
        ),
        sa.ForeignKeyConstraint(
            ["run_id"], ["runs.id"], name=op.f("fk_skill_uses_runs"), ondelete="CASCADE"
        ),
        sa.ForeignKeyConstraint(
            ["version_id"], ["skill_versions.id"], name=op.f("fk_skill_uses_skill_versions")
        ),
        sa.PrimaryKeyConstraint("invocation_id", name=op.f("pk_skill_uses")),
    )
    op.create_index(op.f("ix_skill_uses_version_id"), "skill_uses", ["version_id"])
    op.create_index(op.f("ix_skill_uses_run_id"), "skill_uses", ["run_id"])
    op.drop_constraint(op.f(_PURPOSE), "model_calls", type_="check")
    op.create_check_constraint(
        op.f(_PURPOSE), "model_calls", "purpose IN ('answer', 'compaction', 'memory', 'skill')"
    )


def downgrade() -> None:
    # What was used stays used.
    op.execute("UPDATE model_calls SET purpose = 'memory' WHERE purpose = 'skill'")
    op.drop_constraint(op.f(_PURPOSE), "model_calls", type_="check")
    op.create_check_constraint(
        op.f(_PURPOSE), "model_calls", "purpose IN ('answer', 'compaction', 'memory')"
    )
    op.drop_table("skill_uses")
    op.drop_table("skill_scans")
    op.drop_table("skill_versions")
