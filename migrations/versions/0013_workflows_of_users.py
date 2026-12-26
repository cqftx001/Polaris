"""the workflows of users: whose they are, what they ask, and the answers"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects.postgresql import JSONB

revision: str = "0013"
down_revision: str | None = "0012"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.create_table(
        "workflows",
        sa.Column("id", sa.Uuid(), primary_key=True),
        sa.Column("user_id", sa.Text(), nullable=False),
        sa.Column("name", sa.Text(), nullable=False),
        sa.Column("input", JSONB(), nullable=False),
        sa.Column("status", sa.Text(), server_default="running", nullable=False),
        sa.Column("reason", sa.Text()),
        sa.Column("cancel_requested", sa.Boolean(), server_default=sa.false(), nullable=False),
        sa.Column("questions", JSONB(), server_default=sa.text("'[]'"), nullable=False),
        sa.Column("answers", JSONB(), server_default=sa.text("'{}'"), nullable=False),
        sa.Column("result", JSONB()),
        sa.Column(
            "created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False
        ),
        sa.Column(
            "updated_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False
        ),
        sa.CheckConstraint(
            "status IN ('running', 'waiting', 'completed', 'completed_with_skips', 'aborted',"
            " 'failed')",
            name=op.f("ck_workflows_status"),
        ),
    )
    op.create_index("ix_workflows_user_id_created_at", "workflows", ["user_id", "created_at"])


def downgrade() -> None:
    op.drop_table("workflows")
