"""Contract tests for the LangGraph APIs Polaris relies on (no database needed).

They pin down behaviour the design in Plan.md depends on:
- ``Send`` fans out to parallel branches and a reducer merges their results (§4.2, §4.3).
- ``interrupt`` pauses a run and ``Command(resume=...)`` continues it (§4.2).
- On resume, the interrupted node runs again from its first line (§4.4), which is
  why Harness calls from nodes must be idempotent.
"""

from __future__ import annotations

import operator
from typing import Annotated, Any, TypedDict

from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, Send, interrupt


class FanOutState(TypedDict):
    items: list[str]
    results: Annotated[list[str], operator.add]


class WorkerInput(TypedDict):
    item: str


def _fan_out(state: FanOutState) -> list[Send]:
    return [Send("work", {"item": item}) for item in state["items"]]


def _work(state: WorkerInput) -> dict[str, Any]:
    return {"results": [state["item"].upper()]}


def test_send_fans_out_and_reducer_merges() -> None:
    builder = StateGraph(FanOutState)
    builder.add_node("work", _work)
    builder.add_conditional_edges(START, _fan_out, ["work"])
    builder.add_edge("work", END)
    graph = builder.compile()

    out = graph.invoke({"items": ["a", "b", "c"], "results": []})

    assert sorted(out["results"]) == ["A", "B", "C"]


class GateState(TypedDict):
    plan: str
    approved_plan: str


def test_interrupt_resume_reruns_node_from_the_top() -> None:
    calls: list[str] = []

    def gate(state: GateState) -> dict[str, Any]:
        calls.append("gate")  # runs again on resume
        answer = interrupt({"question": "confirm plan?", "plan": state["plan"]})
        return {"approved_plan": answer}

    builder = StateGraph(GateState)
    builder.add_node("gate", gate)
    builder.add_edge(START, "gate")
    builder.add_edge("gate", END)
    graph = builder.compile(checkpointer=InMemorySaver())
    config: RunnableConfig = {"configurable": {"thread_id": "t-1"}}

    first = graph.invoke({"plan": "p1", "approved_plan": ""}, config, durability="sync")
    assert "__interrupt__" in first
    assert first["__interrupt__"][0].value == {"question": "confirm plan?", "plan": "p1"}
    assert graph.get_state(config).next == ("gate",)

    final = graph.invoke(Command(resume="p1-edited"), config, durability="sync")

    assert final["approved_plan"] == "p1-edited"
    assert calls == ["gate", "gate"]
