"""under which conditions a skill was tried

A trial that is not over yet has no conditions then, so it begins again with the same tasks.
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision: str = "0016"
down_revision: str | None = "0015"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.add_column("skill_versions", sa.Column("conditions_json", postgresql.JSONB(), nullable=True))


def downgrade() -> None:
    op.drop_column("skill_versions", "conditions_json")
