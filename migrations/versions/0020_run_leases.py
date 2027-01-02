"""Database-clock leases for runs. Stop workers before changing scheduling modes."""

import sqlalchemy as sa
from alembic import op

revision = "0020"
down_revision = "0019"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column("runs", sa.Column("lease_until", sa.DateTime(timezone=True)))
    op.create_index("ix_runs_leases", "runs", ["status", "lease_until", "user_id"])


def downgrade() -> None:
    op.drop_index("ix_runs_leases", table_name="runs")
    op.drop_column("runs", "lease_until")
