"""A category for mails about the security of an account."""

from alembic import op

revision = "0002"
down_revision = "0001"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute("ALTER TABLE agenda.mails DROP CONSTRAINT mails_category_check")
    op.execute("""
        ALTER TABLE agenda.mails ADD CONSTRAINT mails_category_check CHECK (
            category IN ('job', 'bill', 'security', 'notice', 'ad', 'code', 'other'))""")


def downgrade() -> None:
    op.execute("ALTER TABLE agenda.mails DROP CONSTRAINT mails_category_check")
    op.execute("UPDATE agenda.mails SET category = 'notice' WHERE category = 'security'")
    op.execute("""
        ALTER TABLE agenda.mails ADD CONSTRAINT mails_category_check CHECK (
            category IN ('job', 'bill', 'notice', 'ad', 'code', 'other'))""")
