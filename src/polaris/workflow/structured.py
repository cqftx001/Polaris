"""Answers of a model that a program goes on with, as JSON (T4.2)."""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace

from pydantic import BaseModel, ValidationError

from polaris.core.budget import Budget, BudgetUsage
from polaris.core.events import RunStatus
from polaris.core.loop import StopReason
from polaris.core.messages import UserMessage
from polaris.core.text import storable
from polaris.workflow.definition import WorkflowEnded, WorkflowStatus
from polaris.workflow.runs import RunResult, Runs, Subtask, ask
from polaris.workflow.state import WorkflowState, share

TRIES = 3
RUN_SHARE = 0.4  # of what is left, for one run


class Unusable(Exception):
    """The model did not give what was asked for, also after its mistakes were named."""

    def __init__(self, state: WorkflowState):
        super().__init__("the answers of the model could not be used")
        self.state = state


@dataclass(frozen=True)
class Client:
    """``total``: the budget for everything that is asked with it. A node makes a new one, with
    ``used`` from its state, and returns ``state`` with its result."""

    runs: Runs
    total: Budget
    used: Mapping[str, BudgetUsage]
    part: float = RUN_SHARE

    async def text(self, task: Subtask, prompt: str, *, profile: str) -> RunResult:
        """If the model does not answer, the user chooses: again, or stop the workflow."""
        used: dict[str, BudgetUsage] = {}
        while True:
            budget = share(self.total, {**self.used, **used}, 1, part=self.part)
            if budget is None:
                raise WorkflowEnded(WorkflowStatus.FAILED, "budget_exhausted")
            run = await self.runs.run(
                task, [UserMessage(content=prompt)], profile=profile, budget=budget
            )
            used |= run.used
            if run.status is RunStatus.SUCCEEDED:
                return replace(run, used=used)
            reason = run.reason or ""
            if run.status is RunStatus.CANCELLED:
                raise WorkflowEnded(WorkflowStatus.ABORTED, "cancelled")
            if reason.startswith(StopReason.BUDGET):
                raise WorkflowEnded(WorkflowStatus.FAILED, "budget_exhausted")
            answer = ask(
                f"failed:{task.node}:{task.item}:{task.attempt}",
                kind="trouble",
                problem=reason,
                options=["retry", "stop"],
            )
            if answer != "retry":
                raise WorkflowEnded(WorkflowStatus.ABORTED, "stopped")
            task = replace(task, attempt=task.attempt + 1, tainted=task.tainted or run.tainted)

    async def json[T: BaseModel](
        self,
        task: Subtask,
        prompt: str,
        kind: type[T],
        *,
        profile: str,
        check: Callable[[T], str | None] = lambda answer: None,
    ) -> tuple[T, WorkflowState]:
        """``check`` returns what is wrong, in words of our own: the model is told. Raises
        Unusable after some tries."""
        state: WorkflowState = {"tainted": task.tainted, "used": {}}
        asked = prompt
        for number in range(1, TRIES + 1):
            client = replace(self, used={**self.used, **state["used"]})
            run = await client.text(
                replace(task, item=f"{task.item}:{number}", tainted=state["tainted"]),
                asked,
                profile=profile,
            )
            state = {
                "tainted": state["tainted"] or run.tainted,
                "used": {**state["used"], **run.used},
            }
            found = parse(run.text, kind)
            problem = found if isinstance(found, str) else check(found)
            if not isinstance(found, str) and problem is None:
                return found, state
            asked = f"{prompt}\n\nAn earlier answer could not be used: {problem}"
        raise Unusable(state)


def parse[T: BaseModel](text: str, kind: type[T]) -> T | str:
    """The object in it, or what is wrong. Models like to put a sentence or a fence around it."""
    begin, end = text.find("{"), text.rfind("}")
    if begin < 0 or end < begin:
        return "it had no JSON object."
    try:
        found = json.loads(text[begin : end + 1])
    except (ValueError, RecursionError):
        return "it was not valid JSON."
    try:
        return kind.model_validate(storable(found))
    except ValidationError as error:
        # Without the values: they are the text of a model that has read untrusted things.
        first = error.errors(include_url=False, include_context=False, include_input=False)[0]
        return f"{'.'.join(map(str, first['loc'])) or 'the object'}: {first['type']}."
