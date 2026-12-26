"""How a score changes the mastery, and when the next review is due (Plan.md §15.5).

All numbers are here, so that another algorithm can take their place.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta

PASS_SCORE = 0.6
KEEP = 0.6  # of the old mastery; the rest comes from the new score
INTERVAL_DAYS = (1, 3, 7, 15, 30, 60)  # after 1, 2, 3 ... passes in a row
RATINGS = {"forgot": 0.0, "fuzzy": 0.5, "remembered": 1.0}


@dataclass(frozen=True)
class Progress:
    mastery: float  # 0 to 1
    streak: int  # passes in a row


def after(old: Progress | None, score: float) -> Progress:
    """``old`` is None for the first score of an item."""
    mastery = score if old is None else KEEP * old.mastery + (1 - KEEP) * score
    streak = (old.streak if old else 0) + 1 if score >= PASS_SCORE else 0
    return Progress(round(mastery, 6), streak)


def next_review(streak: int, now: datetime) -> datetime:
    """A day is 24 hours: the server does not know the user's time zone."""
    days = INTERVAL_DAYS[min(max(streak, 1), len(INTERVAL_DAYS)) - 1]
    return now + timedelta(days=days)
