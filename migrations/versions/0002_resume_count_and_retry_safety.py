"""resume count and retry safety"""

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
    op.add_column("tool_invocations", sa.Column("retry_safe", sa.Boolean(), nullable=True))


def downgrade() -> None:
    op.drop_column("tool_invocations", "retry_safe")
    op.drop_column("runs", "resume_count")
