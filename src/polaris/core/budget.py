"""Per-run budgets and usage accounting (T1.1; enforced by the agent loop in T1.4).

Money is a ``Decimal`` so repeated small additions do not drift.
"""

from __future__ import annotations

from decimal import Decimal
from enum import StrEnum

from pydantic import Field, NonNegativeFloat, NonNegativeInt, PositiveFloat, PositiveInt

from polaris.core._base import DomainModel


class TokenUsage(DomainModel):
    input_tokens: NonNegativeInt = 0
    output_tokens: NonNegativeInt = 0

    @property
    def total(self) -> int:
        return self.input_tokens + self.output_tokens

    def __add__(self, other: TokenUsage) -> TokenUsage:
        return TokenUsage(
            input_tokens=self.input_tokens + other.input_tokens,
            output_tokens=self.output_tokens + other.output_tokens,
        )


class BudgetLimit(StrEnum):
    STEPS = "steps"
    TOKENS = "tokens"
    COST = "cost"
    WALL_TIME = "wall_time"
    TOOL_CALLS = "tool_calls"
    DAILY_TOKENS = "daily_tokens"  # not of the run, but of its user: see core.quota


class Budget(DomainModel):
    """Upper limits for one run. The defaults suit one interactive question."""

    max_steps: PositiveInt = 20
    max_total_tokens: PositiveInt = 200_000
    max_cost_usd: Decimal = Field(default=Decimal("1.00"), gt=0)
    max_wall_seconds: PositiveFloat = 300.0
    max_tool_calls: PositiveInt = 50


class Pricing(DomainModel):
    """What the configured model charges. Supplied by the caller, never guessed."""

    usd_per_million_input: Decimal = Field(ge=0)
    usd_per_million_output: Decimal = Field(ge=0)

    def cost(self, tokens: TokenUsage) -> Decimal:
        return (
            self.usd_per_million_input * tokens.input_tokens
            + self.usd_per_million_output * tokens.output_tokens
        ) / 1_000_000


class BudgetUsage(DomainModel):
    steps: NonNegativeInt = 0
    tokens: TokenUsage = TokenUsage()
    cost_usd: Decimal = Field(default=Decimal("0"), ge=0)
    wall_seconds: NonNegativeFloat = 0.0
    tool_calls: NonNegativeInt = 0

    def add(
        self,
        *,
        steps: int = 0,
        tokens: TokenUsage | None = None,
        cost_usd: Decimal = Decimal("0"),
        wall_seconds: float = 0.0,
        tool_calls: int = 0,
    ) -> BudgetUsage:
        """Return a new usage with the amounts added (models are immutable)."""
        return BudgetUsage(
            steps=self.steps + steps,
            tokens=self.tokens + (tokens or TokenUsage()),
            cost_usd=self.cost_usd + cost_usd,
            wall_seconds=self.wall_seconds + wall_seconds,
            tool_calls=self.tool_calls + tool_calls,
        )


def exhausted_limit(budget: Budget, usage: BudgetUsage) -> BudgetLimit | None:
    """The first limit that has been reached, or None if there is room left.

    "Reached" means used >= limit: the loop checks this before starting a new
    step, so a run that has used exactly its limit does not start another one.
    Limits are checked in a fixed order so the reported reason is stable.
    """
    checks = (
        (BudgetLimit.STEPS, usage.steps >= budget.max_steps),
        (BudgetLimit.TOOL_CALLS, usage.tool_calls >= budget.max_tool_calls),
        (BudgetLimit.TOKENS, usage.tokens.total >= budget.max_total_tokens),
        (BudgetLimit.COST, usage.cost_usd >= budget.max_cost_usd),
        (BudgetLimit.WALL_TIME, usage.wall_seconds >= budget.max_wall_seconds),
    )
    for limit, reached in checks:
        if reached:
            return limit
    return None
