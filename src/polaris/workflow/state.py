"""The parts of a workflow's state that every workflow has: taint and budget (Plan.md §14.4,
§14.6).

Whatever a node gets back from a run or a tool, it must return ``result.state`` as well. The
reducers add it up, also for branches that ran at the same time.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from decimal import Decimal
from operator import or_
from typing import Annotated, TypedDict

from polaris.core.budget import Budget, BudgetUsage

FAN_OUT_SHARE = 0.8  # the rest is for putting the results together
MAX_PARALLEL = 3

# With less than this a run could not do anything useful.
LEAST = Budget(
    max_steps=2,
    max_total_tokens=4_000,
    max_cost_usd=Decimal("0.005"),
    max_wall_seconds=20,
    max_tool_calls=1,
)


class WorkflowState(TypedDict):
    tainted: Annotated[bool, or_]  # never goes back to False
    # By run, so that one counts once, however often a node returns it.
    used: Annotated[dict[str, BudgetUsage], or_]


def total_usage(used: Mapping[str, BudgetUsage]) -> BudgetUsage:
    total = BudgetUsage()
    for usage in used.values():
        total = total.add(**{name: getattr(usage, name) for name in BudgetUsage.model_fields})
    return total


def share(
    total: Budget, used: Mapping[str, BudgetUsage], runs: int, *, part: float = FAN_OUT_SHARE
) -> Budget | None:
    """The budget of each of ``runs`` runs that start now, together ``part`` of what is left.

    None if that is too little: then the workflow should not split up its work any further.
    A run can use somewhat more than its budget, which is checked before each step.
    The time is the working time of all runs added up, not that on the clock.
    """
    if runs < 1 or not 0 < part <= 1:
        raise ValueError("need runs >= 1 and 0 < part <= 1")
    spent = total_usage(used)

    def each(left: Decimal | int) -> Decimal:
        return left * Decimal(str(part)) / runs  # in this order, or 30,000 * 0.8 / 6 is 3,999

    steps = math.floor(each(total.max_steps - spent.steps))
    tokens = math.floor(each(total.max_total_tokens - spent.tokens.total))
    cost = each(total.max_cost_usd - spent.cost_usd)
    seconds = (total.max_wall_seconds - spent.wall_seconds) * part / runs
    calls = math.floor(each(total.max_tool_calls - spent.tool_calls))
    if (
        steps < LEAST.max_steps
        or tokens < LEAST.max_total_tokens
        or cost < LEAST.max_cost_usd
        or seconds < LEAST.max_wall_seconds
        or calls < LEAST.max_tool_calls
    ):
        return None
    return Budget(
        max_steps=steps,
        max_total_tokens=tokens,
        max_cost_usd=cost,
        max_wall_seconds=seconds,
        max_tool_calls=calls,
    )
