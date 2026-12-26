"""May this tool call run? (Plan.md §6.3, §14.4, T1.8)

``decide`` is a pure function. The journal calls it in the transaction that marks a call
RUNNING, with the rules and the taint of that moment, so nothing can change in between.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from typing import Any

from polaris.tools.registry import Permission, SideEffect, Tool

__all__ = ["ApprovalStatus", "AskReason", "Permission", "Verdict", "decide"]


class AskReason(StrEnum):
    """Why the user has to approve a call."""

    # The tool changes something outside and has no rule, or its server is set to ask.
    DEFAULT = "default"
    USER_RULE = "user_rule"
    TAINT = "taint"  # it would be allowed, had the run not read untrusted content
    RETRY = "retry"  # the user chose to run a call with an unknown outcome again


class ApprovalStatus(StrEnum):
    PENDING = "pending"
    APPROVED = "approved"
    DENIED = "denied"
    EXPIRED = "expired"  # nobody decided in time, or it was not used in time
    CANCELLED = "cancelled"  # the run was cancelled first


@dataclass(frozen=True)
class Verdict:
    permission: Permission
    reason: AskReason | None = None  # only for ASK


def decide(
    tool: Tool[Any], rule: Permission | None, *, prefix: Permission | None = None, tainted: bool
) -> Verdict:
    """``rule`` is the user's own rule for this tool, ``prefix`` the one for all tools of its
    MCP server. The configuration of the server has a default too. A denial holds wherever it
    comes from. Otherwise the most specific one counts.

    A tool that declares nothing counts as external and as sending data out, because
    those are the defaults of ``Tool``.
    """
    default = tool.server.default_permission if tool.server else None
    if Permission.DENY in (rule, prefix, default):
        return Verdict(Permission.DENY)
    rule = rule or prefix
    if rule is Permission.ASK:
        return Verdict(Permission.ASK, AskReason.USER_RULE)
    if rule is None and default is Permission.ASK:
        return Verdict(Permission.ASK, AskReason.DEFAULT)
    # Whoever configured the server cannot have meant a tool that they did not declare.
    if rule is None and tool.server and tool.server.declared:
        rule = default
    external = tool.side_effect is SideEffect.EXTERNAL
    if rule is None and external:
        return Verdict(Permission.ASK, AskReason.DEFAULT)
    # Untrusted content could have caused the call. Reading can leak data too, e.g. in a URL.
    if tainted and (external or tool.data_egress or tool.asks_if_tainted):
        return Verdict(Permission.ASK, AskReason.TAINT)
    return Verdict(Permission.ALLOW)
