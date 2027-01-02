"""what the learning of skills could not finish

Nothing changes for what is there: its runs count as looked at, and no trial has stalled yet.
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision: str = "0017"
down_revision: str | None = "0016"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    days = postgresql.ARRAY(sa.Date())
    op.add_column(
        "skill_versions",
        sa.Column("stalled_on", days, server_default=sa.text("'{}'"), nullable=False),
    )
    op.add_column(
        "skill_scans",
        sa.Column("failures", sa.Integer(), server_default=sa.text("0"), nullable=False),
    )
    op.add_column("skill_scans", sa.Column("retry_at", sa.DateTime(timezone=True), nullable=True))


def downgrade() -> None:
    # Those that wait for another try were not looked at, which was a missing row before.
    op.execute("DELETE FROM skill_scans WHERE retry_at IS NOT NULL")
    op.drop_column("skill_scans", "retry_at")
    op.drop_column("skill_scans", "failures")
    op.drop_column("skill_versions", "stalled_on")
