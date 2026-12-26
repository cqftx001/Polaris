"""Items, events and the review schedule."""

from alembic import op

revision = "0001"
down_revision = None
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute("""
        CREATE TABLE study.knowledge_items (
            user_id text NOT NULL,
            knowledge_id uuid NOT NULL,
            title text NOT NULL,
            title_key text NOT NULL,  -- to look it up: see titles.title_key
            source_ref text,
            created_at timestamptz NOT NULL,
            PRIMARY KEY (user_id, knowledge_id)
        )""")
    op.execute("CREATE INDEX knowledge_items_title ON study.knowledge_items (user_id, title_key)")
    op.execute("""
        CREATE TABLE study.review_schedule (
            user_id text NOT NULL,
            knowledge_id uuid NOT NULL,
            mastery double precision NOT NULL CHECK (mastery BETWEEN 0 AND 1),
            streak integer NOT NULL CHECK (streak >= 0),
            next_review_at timestamptz NOT NULL,
            updated_at timestamptz NOT NULL,
            PRIMARY KEY (user_id, knowledge_id),
            FOREIGN KEY (user_id, knowledge_id) REFERENCES study.knowledge_items
        )""")
    op.execute(
        "CREATE INDEX review_schedule_due ON study.review_schedule (user_id, next_review_at)"
    )
    op.execute("""
        CREATE TABLE study.mastery_events (
            user_id text NOT NULL,
            event_id uuid NOT NULL,
            knowledge_id uuid NOT NULL,
            source text NOT NULL CHECK (source IN ('quiz', 'self')),
            score double precision NOT NULL CHECK (score BETWEEN 0 AND 1),
            payload_hash text NOT NULL,
            result_json jsonb NOT NULL,
            created_at timestamptz NOT NULL,
            PRIMARY KEY (user_id, event_id),
            FOREIGN KEY (user_id, knowledge_id) REFERENCES study.knowledge_items
        )""")


def downgrade() -> None:
    op.execute("DROP TABLE study.mastery_events, study.review_schedule, study.knowledge_items")
