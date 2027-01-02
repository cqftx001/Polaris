"""Each request to the model that reads mail, for the limit of a day."""

from alembic import op

revision = "0003"
down_revision = "0002"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute("""
        CREATE TABLE agenda.model_requests (
            user_id text NOT NULL,
            sent_at timestamptz NOT NULL  -- counted just before that
        )""")
    op.execute("CREATE INDEX model_requests_time ON agenda.model_requests (user_id, sent_at)")


def downgrade() -> None:
    op.execute("DROP TABLE agenda.model_requests")
