"""which episodes facts were learned from, and facts that no longer hold"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "0010"
down_revision: str | None = "0009"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

_CURRENT = "superseded_by IS NULL AND deleted_at IS NULL"


def _unique(where: str) -> None:
    op.drop_index("uq_memory_facts_current", table_name="memory_facts")
    op.create_index(
        "uq_memory_facts_current",
        "memory_facts",
        ["user_id", "content_hash"],
        unique=True,
        postgresql_where=sa.text(where),
    )


def upgrade() -> None:
    op.add_column("episodes", sa.Column("learned_at", sa.DateTime(timezone=True)))
    op.create_index(
        "ix_episodes_not_learned",
        "episodes",
        ["user_id", "day", "last_msg_id"],
        postgresql_where=sa.text("learned_at IS NULL"),
    )
    op.add_column("memory_facts", sa.Column("retired_at", sa.DateTime(timezone=True)))
    _unique(f"{_CURRENT} AND retired_at IS NULL")


def downgrade() -> None:
    # Without the column a retired fact would be current again. It goes with all its versions.
    op.execute(
        """
        WITH RECURSIVE family AS (
            SELECT id, retired_at FROM memory_facts WHERE retired_at IS NOT NULL
            UNION ALL
            SELECT old.id, family.retired_at
            FROM memory_facts AS old JOIN family ON old.superseded_by = family.id
        )
        UPDATE memory_facts SET deleted_at = coalesce(deleted_at, family.retired_at)
        FROM family WHERE memory_facts.id = family.id
        """
    )
    op.drop_index("uq_memory_facts_current", table_name="memory_facts")
    op.drop_column("memory_facts", "retired_at")
    op.create_index(
        "uq_memory_facts_current",
        "memory_facts",
        ["user_id", "content_hash"],
        unique=True,
        postgresql_where=sa.text(_CURRENT),
    )
    op.drop_index("ix_episodes_not_learned", table_name="episodes")
    op.drop_column("episodes", "learned_at")
