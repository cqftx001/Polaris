"""episodes, daily notes, facts and tombstones"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from pgvector.sqlalchemy import Vector
from sqlalchemy.dialects import postgresql

revision: str = "0008"
down_revision: str | None = "0007"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.create_unique_constraint(op.f("uq_sessions_id_user_id"), "sessions", ["id", "user_id"])
    op.create_table(
        "daily_notes",
        sa.Column("user_id", sa.Text(), nullable=False),
        sa.Column("day", sa.Date(), nullable=False),
        sa.Column("body", sa.Text(), nullable=False),
        sa.Column(
            "updated_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.PrimaryKeyConstraint("user_id", "day", name=op.f("pk_daily_notes")),
    )
    op.create_table(
        "memory_facts",
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column("user_id", sa.Text(), nullable=False),
        sa.Column("kind", sa.Text(), nullable=False),
        sa.Column("content", sa.Text(), nullable=False),
        sa.Column("content_hash", sa.Text(), nullable=False),
        sa.Column("source_episode_ids", postgresql.ARRAY(sa.Uuid()), nullable=False),
        sa.Column("version", sa.Integer(), nullable=False),
        sa.Column("superseded_by", sa.Uuid(), nullable=True),
        sa.Column("tsv", postgresql.TSVECTOR(), nullable=False),
        sa.Column("embedding", Vector(1024), nullable=True),
        sa.Column("embedding_model", sa.Text(), nullable=True),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.Column(
            "confirmed_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.Column("deleted_at", sa.DateTime(timezone=True), nullable=True),
        sa.CheckConstraint(
            "kind IN ('preference', 'mastered', 'weak', 'profile')",
            name=op.f("ck_memory_facts_kind"),
        ),
        sa.CheckConstraint(
            "(embedding IS NULL) = (embedding_model IS NULL)",
            name=op.f("ck_memory_facts_embedding"),
        ),
        sa.ForeignKeyConstraint(
            ["superseded_by", "user_id"],
            ["memory_facts.id", "memory_facts.user_id"],
            name=op.f("fk_memory_facts_memory_facts"),
            initially="DEFERRED",
            deferrable=True,
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_memory_facts")),
        sa.UniqueConstraint("id", "user_id", name=op.f("uq_memory_facts_id_user_id")),
    )
    op.create_index(op.f("ix_memory_facts_superseded_by"), "memory_facts", ["superseded_by"])
    op.create_index("ix_memory_facts_tsv", "memory_facts", ["tsv"], postgresql_using="gin")
    op.create_index(
        "uq_memory_facts_current",
        "memory_facts",
        ["user_id", "content_hash"],
        unique=True,
        postgresql_where=sa.text("superseded_by IS NULL AND deleted_at IS NULL"),
    )
    op.create_table(
        "episodes",
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column("user_id", sa.Text(), nullable=False),
        sa.Column("session_id", sa.Uuid(), nullable=False),
        sa.Column("day", sa.Date(), nullable=False),
        sa.Column("summary", sa.Text(), nullable=False),
        sa.Column("first_msg_id", sa.BigInteger(), nullable=False),
        sa.Column("last_msg_id", sa.BigInteger(), nullable=False),
        sa.Column("tsv", postgresql.TSVECTOR(), nullable=False),
        sa.Column("embedding", Vector(1024), nullable=True),
        sa.Column("embedding_model", sa.Text(), nullable=True),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.CheckConstraint(
            "(embedding IS NULL) = (embedding_model IS NULL)", name=op.f("ck_episodes_embedding")
        ),
        sa.CheckConstraint("first_msg_id <= last_msg_id", name=op.f("ck_episodes_messages")),
        sa.ForeignKeyConstraint(
            ["session_id", "user_id"],
            ["sessions.id", "sessions.user_id"],
            name=op.f("fk_episodes_sessions"),
            ondelete="CASCADE",
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_episodes")),
    )
    op.create_index(op.f("ix_episodes_session_id"), "episodes", ["session_id"])
    op.create_index("ix_episodes_tsv", "episodes", ["tsv"], postgresql_using="gin")
    op.create_index(op.f("ix_episodes_user_id_created_at"), "episodes", ["user_id", "created_at"])
    op.create_index(op.f("ix_episodes_user_id_day"), "episodes", ["user_id", "day"])
    op.create_table(
        "memory_tombstones",
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column("user_id", sa.Text(), nullable=False),
        sa.Column("fact_id", sa.Uuid(), nullable=False),
        sa.Column("content_norm_hash", sa.Text(), nullable=False),
        sa.Column("embedding", Vector(1024), nullable=True),
        sa.Column("embedding_model", sa.Text(), nullable=True),
        sa.Column(
            "deleted_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.CheckConstraint(
            "(embedding IS NULL) = (embedding_model IS NULL)",
            name=op.f("ck_memory_tombstones_embedding"),
        ),
        sa.ForeignKeyConstraint(
            ["fact_id", "user_id"],
            ["memory_facts.id", "memory_facts.user_id"],
            name=op.f("fk_memory_tombstones_memory_facts"),
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_memory_tombstones")),
    )
    op.create_index(
        op.f("ix_memory_tombstones_user_id_content_norm_hash"),
        "memory_tombstones",
        ["user_id", "content_norm_hash"],
    )


def downgrade() -> None:
    op.drop_table("memory_tombstones")
    op.drop_table("episodes")
    op.drop_table("memory_facts")
    op.drop_table("daily_notes")
    op.drop_constraint(op.f("uq_sessions_id_user_id"), "sessions", type_="unique")
