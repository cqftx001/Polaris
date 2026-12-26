"""What a workflow brings along (Plan.md §4.1, T4.2).

The base brings one along, the research in the user's documents (``research.py``). All others are
in packs, and the configuration says which there are. So nothing in ``polaris`` imports a pack.
"""

from __future__ import annotations

import importlib
import tomllib
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

from langgraph.graph import StateGraph
from pydantic import JsonValue

from polaris.core.loop import AgentLoop
from polaris.core.profiles import Profile
from polaris.rag.citations import Citations
from polaris.rag.documents import Documents
from polaris.tools.sandbox import Sandbox
from polaris.workflow.runs import Runs
from polaris.workflow.status import WorkflowStatus as WorkflowStatus


class WorkflowEnded(Exception):
    """A node raises it to end the whole workflow at once."""

    def __init__(self, status: WorkflowStatus, reason: str):
        super().__init__(reason)
        self.status = status
        self.reason = reason  # a code


class InvalidInput(ValueError):
    """The text is shown to the user, so it must not quote anything."""


@dataclass(frozen=True)
class Kit:
    """What the base lends to the nodes. Whatever costs money or has an effect goes through
    ``runs``; the others only read."""

    runs: Runs
    documents: Documents
    citations: Citations
    sandbox: Sandbox | None
    by_meaning: bool  # whether documents can be searched by it, or only by words


class Workflow(Protocol):
    @property
    def name(self) -> str: ...

    def profiles(self, loop: AgentLoop) -> Mapping[str, Profile]:
        """What its runs work with. ``loop`` is the one of conversations, with all its tools."""

    def graph(self, kit: Kit) -> StateGraph[Any, Any, Any, Any]:
        """Its state has the parts of ``WorkflowState`` and, at the end, an ``outcome``: the
        ``WorkflowStatus``, if need be with a ``reason``. Questions are asked with
        ``runs.ask``."""

    async def begin(
        self, given: Mapping[str, JsonValue], *, thread: str, user_id: str, kit: Kit
    ) -> dict[str, Any]:
        """The state to start with. Raises InvalidInput. May be called again after a crash."""

    def check(self, question: Mapping[str, JsonValue], answer: JsonValue) -> JsonValue:
        """The answer to a question that ``ask`` has asked, as the node expects it. Raises
        InvalidInput."""

    def view(self, state: Mapping[str, Any]) -> dict[str, JsonValue]:
        """What the user gets to see of a state, which may be an early one or empty."""


def load_workflows(path: Path) -> list[Workflow]:
    """``[workflows]`` with lines like ``name = "module:Class"``. Raises ValueError."""
    try:
        entries = tomllib.loads(path.read_text()).get("workflows", {})
    except tomllib.TOMLDecodeError as error:
        raise ValueError(f"{path} is not valid TOML: {error}") from None
    found: list[Workflow] = []
    for name, target in entries.items():
        module, separator, attribute = str(target).partition(":")
        if not separator:
            raise ValueError(f'{path}: {name} must be "module:Class"')
        try:
            workflow: Workflow = getattr(importlib.import_module(module), attribute)()
        except (ImportError, AttributeError) as error:
            raise ValueError(f"{path}: {name} cannot be loaded: {error}") from error
        if workflow.name != name:
            raise ValueError(f"{path}: {target} calls itself {workflow.name}, not {name}")
        found.append(workflow)
    return found
