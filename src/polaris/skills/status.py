"""What can become of a skill that was learned. Without imports: the tables need it."""

from __future__ import annotations

from enum import StrEnum


class SkillStatus(StrEnum):
    TESTING = "testing"  # a draft that has passed the checks and is being tried
    READY = "ready"  # it waits for the user
    ACTIVE = "active"  # the model can load it. One version of a name at most
    INACTIVE = "inactive"  # it was active, and can be again
    REJECTED = "rejected"  # by the user
    DISCARDED = "discarded"  # by a check, see ``Problem``


class Problem(StrEnum):
    """Why a draft never got to the user."""

    FEW_EXAMPLES = "few_examples"  # the runs do not show the same procedure often enough
    DUPLICATE = "duplicate"  # there is such a skill, or the user has rejected this one
    TOOLS = "tools"  # it names a tool that does not exist or was not used in these runs
    NO_TASKS = "no_tasks"  # the model could not write usable tasks to try it with
    TOKENS = "tokens"  # the daily tokens did not get its trial any further, several days in a row
    NO_ROOM = "no_room"  # the list of the skills has no room for it, even without the learned ones
