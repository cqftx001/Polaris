"""The server that the fault scenarios of E4 kill and disturb (see test_faults.py).

A file ``model_fault`` in the folder makes the model go wrong, once: "break 1" ends its first
answer in the middle, "hold 2" lets it hang before the second one. With a file ``hold_node`` the
workflow hangs between the end of its run and the moment when it stores what came out. With
``hold_result`` the whole process stands still just before it stores that the notification was
sent, until there is a file ``go``.
"""

from __future__ import annotations

import asyncio
import os
import time
from collections.abc import AsyncGenerator, Mapping
from pathlib import Path
from typing import Any
from uuid import UUID

from langchain_core.runnables import RunnableConfig
from langgraph.graph import END, START, StateGraph
from pydantic import JsonValue

from polaris.api.app import Server
from polaris.api.service import Service
from polaris.api.sse import StreamOptions
from polaris.core.budget import Budget
from polaris.core.events import InvocationStatus, RunStatus, ToolInvocationUpdated
from polaris.core.journal import Journal
from polaris.core.loop import AgentLoop
from polaris.core.messages import UserMessage
from polaris.core.profiles import Profile
from polaris.ext.mcp_host.host import load_host
from polaris.model.mock import Fail, MockProvider, Text, ToolCall, Turn
from polaris.model.types import ModelErrorKind, ModelEvent, ModelRequest
from polaris.workflow.definition import Kit, WorkflowStatus
from polaris.workflow.runs import Subtask
from polaris.workflow.state import WorkflowState
from tests.integration.api_server import ScriptedProvider, build_app

SEND = "mcp__notify__send"
CALL = ToolCall(SEND, {"to": "ann", "text": "The lecture is on Friday."})
DRAFT = ToolCall(SEND, {"to": "ann", "text": "The lecture is on"})  # when the stream breaks
TURNS: list[Turn] = [[Text("I will tell Ann."), CALL], [Text("Ann knows.")]]


class Model(ScriptedProvider):
    def __init__(self, folder: Path):
        super().__init__()
        self._folder = folder

    async def stream(self, request: ModelRequest) -> AsyncGenerator[ModelEvent, None]:
        step = sum(message.role == "assistant" for message in request.messages) + 1
        with (self._folder / "model_calls").open("a") as file:
            file.write(f"{step}\n")
        turn = TURNS[step - 1]
        fault = self._folder / "model_fault"
        if fault.exists() and fault.read_text().split()[1] == str(step):
            kind = fault.read_text().split()[0]
            fault.unlink()
            if kind == "hold":
                (self._folder / "held").touch()
                await asyncio.sleep(600)
            turn = [Text("I will"), DRAFT, Fail(ModelErrorKind.STREAM_INTERRUPTED)]
        async for event in MockProvider([turn]).stream(request):
            yield event


class _State(WorkflowState):
    user_id: str
    outcome: str


class Tell:
    """One node, whose run tells Ann."""

    name = "tell"

    def __init__(self, folder: Path):
        self._folder = folder

    def profiles(self, loop: AgentLoop) -> Mapping[str, Profile]:
        return {"tell": lambda given: loop}

    async def begin(
        self, given: Mapping[str, JsonValue], *, thread: str, user_id: str, kit: Kit
    ) -> dict[str, Any]:
        return {"user_id": user_id, "tainted": False, "used": {}}

    def check(self, question: Mapping[str, JsonValue], answer: JsonValue) -> JsonValue:
        raise AssertionError("it asks nothing")

    def view(self, state: Mapping[str, Any]) -> dict[str, JsonValue]:
        return {}

    def graph(self, kit: Kit) -> StateGraph[Any, Any, Any, Any]:
        async def tell(state: _State, config: RunnableConfig) -> dict[str, Any]:
            with (self._folder / "node_begins").open("a") as file:
                file.write("x\n")
            thread = config["configurable"]["thread_id"]
            done = await kit.runs.run(
                Subtask(thread, "tell", "", state["user_id"], state["tainted"]),
                [UserMessage(content="Tell Ann.")],
                profile="tell",
                budget=Budget(),
            )
            if (self._folder / "hold_node").exists():
                (self._folder / "hold_node").unlink()
                (self._folder / "held").touch()
                await asyncio.sleep(600)
            well = done.status is RunStatus.SUCCEEDED
            outcome = WorkflowStatus.COMPLETED if well else WorkflowStatus.FAILED
            return {"outcome": outcome.value, **done.state}

        builder = StateGraph(_State)
        builder.add_node("tell", tell)
        builder.add_edge(START, "tell")
        builder.add_edge("tell", END)
        return builder


def hold_result(folder: Path) -> None:
    store = Journal._append

    async def held(journal: Journal, run_id: UUID, payloads: Any, *rest: Any) -> None:
        stored = any(
            isinstance(one, ToolInvocationUpdated) and one.status is InvocationStatus.SUCCEEDED
            for one in payloads
        )
        if stored and (folder / "hold_result").exists():
            (folder / "hold_result").unlink()
            (folder / "held").touch()
            # Nothing else goes on meanwhile, so nobody can notice first that the database is gone.
            while not (folder / "go").exists():
                time.sleep(0.01)  # noqa: ASYNC251
            (folder / "stores").touch()
        await store(journal, run_id, payloads, *rest)
        if stored:
            (folder / "stored").touch()

    Journal._append = held  # type: ignore[method-assign, assignment]


def start(database_url: str, port: int, folder: Path) -> None:
    """Entry point of the process."""
    os.environ["NOTIFY_DIR"] = str(folder)  # it has the environment of the first test
    hold_result(folder)
    app = build_app(
        database_url,
        Model(folder),
        StreamOptions(),
        mcp=load_host(folder / "mcp_servers.toml"),
        workflows=[Tell(folder)],
    )
    begin = Service.start

    async def at_once(service: Service) -> None:
        # A test starts one server after the other, so the last one is really gone.
        service.worker._takeover_delay_s = 0
        await begin(service)

    Service.start = at_once  # type: ignore[method-assign, assignment]
    Server(app, "127.0.0.1", port).run()
