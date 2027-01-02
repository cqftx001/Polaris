"""when a trial got further

Before, a trial counted the days without tokens, also with others in between. Those that are stored
stay: only days in a row count from now on.
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "0018"
down_revision: str | None = "0017"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.add_column("skill_versions", sa.Column("progressed_on", sa.Date(), nullable=True))
    op.add_column(
        "skill_versions",
        sa.Column("steps_seen", sa.Integer(), server_default=sa.text("0"), nullable=False),
    )


def downgrade() -> None:
    op.drop_column("skill_versions", "steps_seen")
    op.drop_column("skill_versions", "progressed_on")
