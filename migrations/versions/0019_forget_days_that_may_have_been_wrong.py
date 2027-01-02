"""forget days that may have been wrong

0017 also counted a day as one without progress on which the trial got its tasks or an answer, and
0018 kept those days. Nobody can tell them from the others any more. So for the trials in progress
the count begins again, after the last of these days. Their tasks and results stay.

A migration of its own, as 0018 may have been applied already.
"""

from collections.abc import Sequence

from alembic import op

revision: str = "0019"
down_revision: str | None = "0018"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    # GREATEST leaves out what is NULL.
    op.execute(
        "UPDATE skill_versions SET stalled_on = '{}', progressed_on = GREATEST(progressed_on, "
        "(SELECT max(day) FROM unnest(stalled_on) AS day)) "
        "WHERE status = 'testing' AND cardinality(stalled_on) > 0"
    )


def downgrade() -> None:
    pass  # what was forgotten cannot come back, and the code before does not need it
