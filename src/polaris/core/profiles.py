"""What a run works with: the model, the instructions and the tools.

The name of the profile is stored with the run. The worker looks it up whenever it takes the
run, so a run that is continued after a crash has the same limits as before.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from polaris.context.builder import RunInput
    from polaris.core.loop import AgentLoop

CHAT = "chat"  # conversations, with everything the model may use
AGENT_PREFIX = "agent:"  # those that a conversation hands a task to: see core/agents.py
PROGRAM = "program"  # one tool call of a program: see workflow/program.py

type Profile = Callable[[RunInput], AgentLoop]
"""Gets the input of the run, which can say more about what the run may do."""
