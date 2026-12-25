"""Rebuilds a run from its spans alone (T1.9)."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any
from uuid import UUID

from opentelemetry.sdk.trace import ReadableSpan

from polaris.core.events import (
    InvocationStatus,
    ModelResponseRecorded,
    RunContinued,
    RunEvent,
    RunStatus,
    RunStatusChanged,
    ToolInvocationUpdated,
)

type Dumped = dict[str, Any]


def dump(span: ReadableSpan) -> Dumped:
    """Everything an exporter could send."""
    assert span.context
    return {
        "name": span.name,
        "trace_id": f"{span.context.trace_id:032x}",
        "span_id": f"{span.context.span_id:016x}",
        "parent": f"{span.parent.span_id:016x}" if span.parent else None,
        "start": span.start_time,
        "end": span.end_time,
        "status": [span.status.status_code.name, span.status.description],
        "attributes": dict(span.attributes or {}),
        "events": [
            {"name": e.name, "time": e.timestamp, "attributes": dict(e.attributes or {})}
            for e in span.events
        ],
        "resource": dict(span.resource.attributes),
    }


class Trace:
    def __init__(self, run_id: UUID, spans: Sequence[Dumped]):
        self.spans = sorted(
            (span for span in spans if span["trace_id"] == run_id.hex), key=lambda s: s["end"]
        )
        self.steps: dict[int, tuple[int, int, str]] = {}  # input and output tokens, finish reason
        self.calls: dict[str, tuple[str, int]] = {}  # status and how often it was started
        self.timeline: list[tuple[Any, ...]] = []
        self.status: tuple[str, str | None] | None = None
        self.tainted = False
        self.continued: set[int] = set()  # steps whose answer a Stop hook did not accept
        self.usage: tuple[int, int, int, int] | None = None
        self._read()

    @property
    def roots(self) -> list[Dumped]:
        return [span for span in self.spans if span["parent"] is None]

    def named(self, name: str) -> list[Dumped]:
        return [span for span in self.spans if span["name"].split()[0] == name]

    def children(self, parent: Dumped) -> list[Dumped]:
        return [span for span in self.spans if span["parent"] == parent["span_id"]]

    def events(self, name: str) -> list[dict[str, Any]]:
        return [e["attributes"] for s in self.spans for e in s["events"] if e["name"] == name]

    def executed(self, tool: str) -> int:
        return sum(
            span["attributes"].get("polaris.invocation.executed", False)
            for span in self.named("execute_tool")
            if span["attributes"]["gen_ai.tool.name"] == tool
        )

    def _read(self) -> None:
        by_id = {span["span_id"]: span for span in self.spans}
        facts: list[tuple[int, str, Dumped]] = []
        for span in self.spans:
            attributes = {**span["attributes"]}
            if span["name"].startswith("chat"):
                parent = by_id.get(span["parent"])  # lost if the process was killed
                if parent is None:
                    continue
                attributes["polaris.step"] = parent["attributes"]["polaris.step"]
            facts.append((span["end"], span["name"].split()[0], attributes))
            facts += [(e["time"], e["name"], e["attributes"]) for e in span["events"]]
        for _, name, found in sorted(facts, key=lambda fact: fact[0]):
            self._add(name, found)

    def _add(self, name: str, found: Dumped) -> None:
        replayed = name.startswith("polaris.replayed.")
        if "gen_ai.usage.input_tokens" in found:
            step = found["polaris.step"]
            [reason] = found["gen_ai.response.finish_reasons"]
            tokens = found["gen_ai.usage.input_tokens"], found["gen_ai.usage.output_tokens"]
            self.steps[step] = (*tokens, reason)
            if not replayed:
                self.timeline.append(("model", step))
        if status := found.get("polaris.invocation.status"):
            call = found["polaris.invocation.id"]
            starts = found.get("polaris.invocation.starts", self.calls.get(call, ("", 0))[1])
            self.calls[call] = status, starts
            if not replayed:
                self.timeline.append(("call", call, status))
        if status := found.get("polaris.run.status"):
            reason, detail = (found.get(f"polaris.run.{n}") for n in ("reason", "reason_detail"))
            self.status = status, f"{reason}:{detail}" if detail else reason
            if status not in {"queued", "running"}:
                self.timeline.append(("run", status))
        if name == "polaris.continued":
            self.timeline.append(("continued", found["polaris.step"]))
        if name in {"polaris.continued", "polaris.replayed.continued"}:
            self.continued.add(found["polaris.step"])
        if name == "polaris.taint" or found.get("polaris.run.tainted"):
            self.tainted = True
        if "polaris.run.steps" in found:
            names = ("steps", "tool_calls", "input_tokens", "output_tokens")
            a, b, c, d = (found[f"polaris.run.{n}"] for n in names)
            self.usage = a, b, c, d


def journal_timeline(events: Sequence[RunEvent]) -> list[tuple[Any, ...]]:
    """The same from the journal."""
    timeline: list[tuple[Any, ...]] = []
    asked = set()
    for payload in (event.payload for event in events):
        match payload:
            case ModelResponseRecorded():
                timeline.append(("model", payload.step_no))
            case RunContinued():
                timeline.append(("continued", payload.step_no))
            case ToolInvocationUpdated(status=InvocationStatus.RUNNING):
                pass
            case ToolInvocationUpdated():
                call = str(payload.invocation_id)
                if call in asked:  # the first one only says that the model asked for the call
                    timeline.append(("call", call, payload.status.value))
                asked.add(call)
            case RunStatusChanged() if payload.to_status not in {
                RunStatus.QUEUED,
                RunStatus.RUNNING,
            }:
                timeline.append(("run", payload.to_status.value))
            case _:
                pass
    return timeline
