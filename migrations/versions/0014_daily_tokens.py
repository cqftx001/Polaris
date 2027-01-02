"""the tokens that each user has used in a day, and the calls that used them"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "0014"
down_revision: str | None = "0013"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    zero, now = sa.text("0"), sa.text("now()")
    op.create_table(
        "token_days",
        sa.Column("user_id", sa.Text(), nullable=False),
        sa.Column("day", sa.Date(), nullable=False),
        sa.Column("used", sa.BigInteger(), server_default=zero, nullable=False),
        sa.Column("held", sa.BigInteger(), server_default=zero, nullable=False),
        sa.CheckConstraint("used >= 0 AND held >= 0", name=op.f("ck_token_days_sums")),
        sa.PrimaryKeyConstraint("user_id", "day", name=op.f("pk_token_days")),
    )
    op.create_table(
        "model_calls",
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column("user_id", sa.Text(), nullable=False),
        sa.Column("day", sa.Date(), nullable=False),
        sa.Column("purpose", sa.Text(), nullable=False),
        sa.Column("run_id", sa.Uuid(), nullable=True),
        sa.Column("model", sa.Text(), nullable=True),
        sa.Column("status", sa.Text(), nullable=False),
        sa.Column("reserved", sa.Integer(), nullable=False),
        sa.Column("input_tokens", sa.Integer(), nullable=True),
        sa.Column("output_tokens", sa.Integer(), nullable=True),
        sa.Column("charged", sa.Integer(), nullable=True),
        sa.Column("estimated", sa.Boolean(), server_default=sa.text("false"), nullable=False),
        sa.Column("cost_usd", sa.Numeric(), nullable=True),
        sa.Column("holder", sa.Uuid(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=now, nullable=False),
        sa.Column("settled_at", sa.DateTime(timezone=True), nullable=True),
        sa.CheckConstraint(
            "purpose IN ('answer', 'compaction', 'memory')", name=op.f("ck_model_calls_purpose")
        ),
        sa.CheckConstraint(
            "status IN ('held', 'settled', 'released', 'lost')",
            name=op.f("ck_model_calls_status"),
        ),
        sa.CheckConstraint(
            "(status = 'held') = (charged IS NULL)", name=op.f("ck_model_calls_charged")
        ),
        sa.ForeignKeyConstraint(
            ["user_id", "day"],
            ["token_days.user_id", "token_days.day"],
            name=op.f("fk_model_calls_token_days"),
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_model_calls")),
    )
    op.create_index(op.f("ix_model_calls_user_id_day"), "model_calls", ["user_id", "day"])
    op.create_index(
        "ix_model_calls_held",
        "model_calls",
        ["holder"],
        postgresql_where=sa.text("status = 'held'"),
    )


def downgrade() -> None:
    op.drop_table("model_calls")
    op.drop_table("token_days")
