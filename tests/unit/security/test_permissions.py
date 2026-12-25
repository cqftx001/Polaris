from __future__ import annotations

from itertools import product

import pytest

from polaris.security.permissions import AskReason, Permission, Verdict, decide
from polaris.tools.registry import SideEffect, Tool, ToolArgs, ToolContext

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
