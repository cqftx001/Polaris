from __future__ import annotations

from itertools import product
from typing import Any

import pytest

from polaris.security.permissions import AskReason, Permission, Verdict, decide
from polaris.tools.registry import ServerPolicy, SideEffect, Tool, ToolArgs, ToolContext

NONE, LOCAL, EXTERNAL = SideEffect.NONE, SideEffect.LOCAL, SideEffect.EXTERNAL
ALLOW, ASK, DENY = Permission.ALLOW, Permission.ASK, Permission.DENY
FREE = Verdict(ALLOW)
DEFAULT, RULE, TAINT = (Verdict(ASK, reason) for reason in list(AskReason)[:3])


async def nothing(args: ToolArgs, ctx: ToolContext) -> str:
    return ""


# (side effect, sends data out): verdicts for no rule, allow; each untainted, then tainted
TABLE = {
    (NONE, False): ((FREE, FREE), (FREE, FREE)),
    (NONE, True): ((FREE, TAINT), (FREE, TAINT)),
    (LOCAL, False): ((FREE, FREE), (FREE, FREE)),
    (LOCAL, True): ((FREE, TAINT), (FREE, TAINT)),
    (EXTERNAL, False): ((DEFAULT, DEFAULT), (FREE, TAINT)),
    (EXTERNAL, True): ((DEFAULT, DEFAULT), (FREE, TAINT)),
}


@pytest.mark.parametrize(
    ("effect", "egress", "rule", "tainted"),
    list(product(SideEffect, (False, True), (None, *Permission), (False, True))),
)
def test_every_combination(
    effect: SideEffect, egress: bool, rule: Permission | None, tainted: bool
) -> None:
    tool = Tool("t", "T.", ToolArgs, nothing, side_effect=effect, data_egress=egress)
    if rule is DENY:
        expected = Verdict(DENY)
    elif rule is ASK:
        expected = RULE
    else:
        expected = TABLE[effect, egress][rule is ALLOW][tainted]
    assert decide(tool, rule, tainted=tainted) == expected


def test_a_tool_that_declares_nothing_gets_the_strictest_treatment() -> None:
    tool = Tool("t", "T.", ToolArgs, nothing)
    assert decide(tool, None, tainted=False) == DEFAULT
    assert decide(tool, ALLOW, tainted=True) == TAINT
    assert tool.untrusted_output


RULES = (None, *Permission)


@pytest.mark.parametrize("tainted", [False, True])
@pytest.mark.parametrize("egress", [False, True])
@pytest.mark.parametrize("effect", [None, *SideEffect])  # None: not declared
def test_every_combination_for_a_tool_of_a_server(
    effect: SideEffect | None, egress: bool, tainted: bool
) -> None:
    """Exact rule, rule for the server, and the server's default (Plan.md §6.3)."""
    for exact, prefix, default in product(RULES, RULES, RULES):
        policy = ServerPolicy("s", default, declared=effect is not None)
        tool = Tool(
            "mcp__s__t",
            "T.",
            ToolArgs,
            nothing,
            side_effect=effect or EXTERNAL,
            data_egress=egress,
            server=policy,
        )
        found = decide(tool, exact, prefix=prefix, tainted=tainted)
        case = (exact, prefix, default)
        usable = None if default is ALLOW and effect is None else default
        rule = exact or prefix or usable
        if DENY in case:
            assert found == Verdict(DENY), case
        elif rule is ASK:
            assert found == (RULE if exact or prefix else DEFAULT), case
        else:
            assert found == TABLE[effect or EXTERNAL, egress][rule is ALLOW][tainted], case


def test_the_default_of_a_server_does_not_free_what_nobody_declared() -> None:
    policy = ServerPolicy("s", ALLOW, declared=False)
    tool = Tool("mcp__s__t", "T.", ToolArgs, nothing, server=policy)
    assert decide(tool, None, tainted=False) == DEFAULT
    assert decide(tool, None, prefix=ALLOW, tainted=False) == FREE
    assert decide(tool, None, prefix=ALLOW, tainted=True) == TAINT


def test_forgetting_is_not_for_a_document_to_ask() -> None:
    kind: dict[str, Any] = {"side_effect": SideEffect.LOCAL, "data_egress": False}
    tool = Tool("t", "T.", ToolArgs, nothing, asks_if_tainted=True, **kind)
    assert decide(tool, None, tainted=False) == FREE
    for rule in (None, ALLOW):
        assert decide(tool, rule, tainted=True) == TAINT
