from __future__ import annotations

from decimal import Decimal

import pytest
from pydantic import ValidationError

from polaris.core.budget import (
    Budget,
    BudgetLimit,
    BudgetUsage,
    Pricing,
    TokenUsage,
    exhausted_limit,
)


def test_budget_and_usage_round_trip_through_json() -> None:
    budget = Budget(max_cost_usd=Decimal("0.25"))
    usage = BudgetUsage(steps=2, tokens=TokenUsage(input_tokens=10, output_tokens=5))

    assert Budget.model_validate_json(budget.model_dump_json()) == budget
    assert BudgetUsage.model_validate_json(usage.model_dump_json()) == usage
    assert '"0.25"' in budget.model_dump_json()  # Decimal is kept as an exact string


def test_add_returns_new_usage_and_sums_exactly() -> None:
    usage = BudgetUsage()
    for _ in range(10):
        usage = usage.add(cost_usd=Decimal("0.1"), tokens=TokenUsage(input_tokens=3))

    assert usage.cost_usd == Decimal("1.0")  # 0.1 * 10 with floats would be 0.9999999999999999
    assert usage.tokens.total == 30
    assert BudgetUsage().cost_usd == 0  # original untouched


def test_nothing_exhausted_below_limits() -> None:
    assert exhausted_limit(Budget(), BudgetUsage(steps=19)) is None


@pytest.mark.parametrize(
    ("usage", "expected"),
    [
        (BudgetUsage(steps=20), BudgetLimit.STEPS),
        (BudgetUsage(tool_calls=50), BudgetLimit.TOOL_CALLS),
        (
            BudgetUsage(tokens=TokenUsage(input_tokens=150_000, output_tokens=50_000)),
            BudgetLimit.TOKENS,
        ),
        (BudgetUsage(cost_usd=Decimal("1.00")), BudgetLimit.COST),
        (BudgetUsage(wall_seconds=300.0), BudgetLimit.WALL_TIME),
    ],
)
def test_each_limit_is_reached_at_equality(usage: BudgetUsage, expected: BudgetLimit) -> None:
    assert exhausted_limit(Budget(), usage) is expected


def test_reported_limit_follows_a_fixed_order() -> None:
    usage = BudgetUsage(steps=20, cost_usd=Decimal("5"))
    assert exhausted_limit(Budget(), usage) is BudgetLimit.STEPS


def test_invalid_budget_values_are_rejected() -> None:
    with pytest.raises(ValidationError):
        Budget(max_steps=0)
    with pytest.raises(ValidationError):
        Budget(max_cost_usd=Decimal("0"))
    with pytest.raises(ValidationError):
        BudgetUsage(steps=-1)


def test_pricing_charges_input_and_output_separately() -> None:
    pricing = Pricing(usd_per_million_input=Decimal("0.5"), usd_per_million_output=Decimal("2"))
    tokens = TokenUsage(input_tokens=1_000, output_tokens=100)
    assert pricing.cost(tokens) == Decimal("0.0007")
