"""facts that the user has pinned, and those that they have edited or confirmed by hand"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "0022"
down_revision: str | None = "0021"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.add_column("memory_facts", sa.Column("pinned_at", sa.DateTime(timezone=True)))
    op.add_column("memory_facts", sa.Column("reviewed_at", sa.DateTime(timezone=True)))
    op.create_check_constraint(
        op.f("ck_memory_facts_pinned"), "memory_facts", "pinned_at IS NULL OR NOT tainted"
    )


def downgrade() -> None:
    op.drop_constraint(op.f("ck_memory_facts_pinned"), "memory_facts")
    op.drop_column("memory_facts", "reviewed_at")
    op.drop_column("memory_facts", "pinned_at")
