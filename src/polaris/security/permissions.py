"""May this tool call run? (Plan.md §6.3, §14.4, T1.8)

``decide`` is a pure function. The journal calls it in the transaction that marks a call
RUNNING, with the rules and the taint of that moment, so nothing can change in between.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from typing import Any

from polaris.tools.registry import SideEffect, Tool


class Permission(StrEnum):
    ALLOW = "allow"
    ASK = "ask"
    DENY = "deny"


class AskReason(StrEnum):
    """Why the user has to approve a call."""

    DEFAULT = "default"  # the tool changes something outside and has no rule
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


def decide(tool: Tool[Any], rule: Permission | None, *, tainted: bool) -> Verdict:
    """``rule`` is the user's own rule for this tool, if there is one.

    A tool that declares nothing counts as external and as sending data out, because
    those are the defaults of ``Tool``.
    """
    if rule is Permission.DENY:
        return Verdict(Permission.DENY)
    if rule is Permission.ASK:
        return Verdict(Permission.ASK, AskReason.USER_RULE)
    external = tool.side_effect is SideEffect.EXTERNAL
    if rule is None and external:
        return Verdict(Permission.ASK, AskReason.DEFAULT)
    # Untrusted content could have caused the call. Reading can leak data too, e.g. in a URL.
    if tainted and (external or tool.data_egress):
        return Verdict(Permission.ASK, AskReason.TAINT)
    return Verdict(Permission.ALLOW)
