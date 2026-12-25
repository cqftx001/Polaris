"""worker epoch, resume count and retry safety"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "0002"
down_revision: str | None = "0001"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.add_column(
        "runs", sa.Column("resume_count", sa.Integer(), server_default=sa.text("0"), nullable=False)
    )
    op.add_column(
        "runs", sa.Column("worker_epoch", sa.Integer(), server_default=sa.text("0"), nullable=False)
    )
    worker_state = op.create_table(
        "worker_state",
        sa.Column("id", sa.Integer(), autoincrement=False, nullable=False),
        sa.Column("epoch", sa.Integer(), nullable=False),
        sa.Column("released", sa.Boolean(), nullable=False),
        sa.CheckConstraint("id = 1", name=op.f("ck_worker_state_single_row")),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_worker_state")),
    )
    op.bulk_insert(worker_state, [{"id": 1, "epoch": 0, "released": True}])
    op.add_column("tool_invocations", sa.Column("retry_safe", sa.Boolean(), nullable=True))


def downgrade() -> None:
    op.drop_column("tool_invocations", "retry_safe")
    op.drop_table("worker_state")
    op.drop_column("runs", "worker_epoch")
    op.drop_column("runs", "resume_count")
