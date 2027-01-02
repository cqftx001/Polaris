"""Items, the mail that was read, and the daily briefings."""

from alembic import op

revision = "0001"
down_revision = None
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute("""
        CREATE TABLE agenda.mails (
            user_id text NOT NULL,
            mail_key text NOT NULL,  -- its id in the mailbox
            sender text NOT NULL,
            sender_id text NOT NULL,  -- a hash of the address
            subject text NOT NULL,   -- never the body
            received_at timestamptz NOT NULL,  -- as the mail server says
            category text CHECK (
                category IN ('job', 'bill', 'notice', 'ad', 'code', 'other')),
            summary text,
            status text NOT NULL CHECK (status IN ('done', 'failed')),
            attempts integer NOT NULL CHECK (attempts > 0),
            model text,              -- NULL: no model saw it
            input_tokens integer NOT NULL DEFAULT 0,
            output_tokens integer NOT NULL DEFAULT 0,
            error text,
            updated_at timestamptz NOT NULL,
            PRIMARY KEY (user_id, mail_key)
        )""")
    op.execute("CREATE INDEX mails_received ON agenda.mails (user_id, received_at)")
    op.execute("""
        CREATE TABLE agenda.items (
            user_id text NOT NULL,
            item_id uuid NOT NULL,
            kind text NOT NULL CHECK (kind IN ('event', 'todo')),
            title text NOT NULL,
            title_key text NOT NULL,  -- to compare it: see titles.title_key
            starts_at timestamptz,    -- of a todo: when it is due
            ends_at timestamptz,
            all_day boolean NOT NULL,
            location text,
            status text NOT NULL
                CHECK (status IN ('suggested', 'active', 'done', 'cancelled', 'dismissed')),
            mail_key text,            -- NULL: the user said it
            quote text,               -- the words of the mail that it is based on
            created_at timestamptz NOT NULL,
            updated_at timestamptz NOT NULL,
            PRIMARY KEY (user_id, item_id),
            FOREIGN KEY (user_id, mail_key) REFERENCES agenda.mails,
            CHECK (kind = 'todo' OR starts_at IS NOT NULL),
            CHECK (ends_at IS NULL OR (ends_at > starts_at AND NOT all_day))
        )""")
    op.execute("CREATE INDEX items_time ON agenda.items (user_id, status, starts_at)")
    op.execute("""
        CREATE TABLE agenda.mail_checks (  -- the last one
            user_id text PRIMARY KEY,
            checked_at timestamptz,        -- all mail before it is dealt with
            error text                     -- why the last one did not
        )""")
    op.execute("""
        CREATE TABLE agenda.briefings (
            user_id text NOT NULL,
            day date NOT NULL,
            body text NOT NULL,
            created_at timestamptz NOT NULL,
            PRIMARY KEY (user_id, day)
        )""")


def downgrade() -> None:
    op.execute("DROP TABLE agenda.briefings, agenda.mail_checks, agenda.items, agenda.mails")
