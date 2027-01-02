"""collections of documents, so that a search can be kept to some of them"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "0023"
down_revision: str | None = "0022"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.add_column(
        "documents",
        sa.Column("collection", sa.Text(), nullable=False, server_default=sa.text("'general'")),
    )
    op.create_check_constraint(
        op.f("ck_documents_collection"),
        "documents",
        "collection IN ('general', 'interview', 'resume')",
    )


def downgrade() -> None:
    op.drop_constraint(op.f("ck_documents_collection"), "documents")
    op.drop_column("documents", "collection")
