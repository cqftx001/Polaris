"""One trace per run (Plan.md §3, T1.9).

The trace id is the run id, so nothing has to be stored or looked up to find a run, and all
its executions are in one trace, whichever process they ran in: before and after a pause, a
restart or a crash. Each execution is a root span:

    invoke_agent polaris            one execution of the run by a worker
      step                          one model call and the tool calls it asked for
        chat MODEL                  failed attempts are events
        execute_tool NAME
    decision, expiry, cancel_request    what happened while nobody was working on the run

Processing an uploaded document leaves a trace of its own, with the document's id: an
``ingest_document`` span for each attempt. So does archiving a session outside of a run,
with the id of the session, and learning facts, with that of the episode. Daily notes, and the
vectors of memories, have traces with random ids.

A step or call that is only read back from the journal gets no span, but a ``replayed`` event
in the execution that reads it. So the trace is complete even though a crash loses the spans
that were open, or not exported yet. That execution also says how many crashes there were.

Spans must not hold any content of a conversation. So the rest of the code cannot set
attributes: it calls the functions below, which take ids, states, names and numbers. Of an
exception only the type is kept.

The tracer provider is not OpenTelemetry's global one, and the current span is not in its
context. Otherwise libraries would add spans of their own, with contents we do not control,
or send the trace id to other servers.
"""

from __future__ import annotations

import asyncio
import contextlib
import os
from collections.abc import Iterable, Iterator, Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from decimal import Decimal
from uuid import UUID, uuid4

from opentelemetry import trace
from opentelemetry.context import Context
from opentelemetry.sdk.resources import SERVICE_NAME, Resource
from opentelemetry.sdk.trace import SpanLimits, TracerProvider
from opentelemetry.sdk.trace.id_generator import RandomIdGenerator
from opentelemetry.trace import Span, SpanKind, StatusCode

from polaris.core.budget import BudgetUsage, TokenUsage
from polaris.core.events import EventPayload, InvocationStatus, RunStatus, ToolInvocationUpdated
from polaris.observability import logs

type Attribute = str | int | float | bool | list[str] | None

# Anything else is text from the provider.
_FINISH_REASONS = {"stop", "tool_calls", "length", "content_filter"}
_UNKNOWN_TOOL = "unknown"

_NO_TRACER = trace.NoOpTracerProvider().get_tracer("polaris")
_tracer: trace.Tracer = _NO_TRACER
_current: ContextVar[Span] = ContextVar("span", default=trace.INVALID_SPAN)
_trace_id: ContextVar[int] = ContextVar("trace_id", default=0)
_run_id: ContextVar[UUID | None] = ContextVar("run_id", default=None)


# --- setup ---


class _RunIds(RandomIdGenerator):
    def generate_trace_id(self) -> int:
        return _trace_id.get() or super().generate_trace_id()

    def is_trace_id_random(self) -> bool:
        return False


def create_provider() -> TracerProvider:
    name = os.environ.get("OTEL_SERVICE_NAME") or "polaris"
    return TracerProvider(
        resource=Resource.create({SERVICE_NAME: name}),
        id_generator=_RunIds(),
        span_limits=SpanLimits(max_events=1024),  # for the replayed steps of a long run
        shutdown_on_exit=False,  # see export.start
    )


def use(provider: trace.TracerProvider | None) -> None:
    """Send the spans to this provider from now on, or nowhere."""
    global _tracer
    _tracer = provider.get_tracer("polaris") if provider else _NO_TRACER


# --- spans ---


@contextmanager
def execution(run_id: UUID, *, epoch: int, crashes: int) -> Iterator[None]:
    """A worker executes the run, from the start or from where the last one got to."""
    attributes: dict[str, Attribute] = {
        "gen_ai.operation.name": "invoke_agent",
        "gen_ai.agent.name": "polaris",
        "polaris.worker.epoch": epoch,
        "polaris.execution.crashes": crashes,
    }
    with _root(run_id), _span("invoke_agent polaris", attributes) as span:
        if crashes:
            _event(span, "polaris.recovery", {"polaris.execution.crashes": crashes})
        yield


def loaded(*, resumed: bool, replayed_steps: int, tainted: bool) -> None:
    """What the current execution starts from."""
    _set(
        _current.get(),
        {
            "polaris.execution.resumed": resumed,
            "polaris.execution.replayed_steps": replayed_steps,
            "polaris.run.tainted": tainted,
        },
    )


def replayed_step(step_no: int, usage: TokenUsage, finish_reason: str | None) -> None:
    """The response of an earlier execution, which is not asked for again."""
    _event(
        _current.get(),
        "polaris.replayed.step",
        {
            "polaris.step": step_no,
            "gen_ai.usage.input_tokens": usage.input_tokens,
            "gen_ai.usage.output_tokens": usage.output_tokens,
            "gen_ai.response.finish_reasons": [_known_reason(finish_reason)],
        },
    )


def replayed_continuation(step_no: int) -> None:
    """A Stop hook of an earlier execution did not accept the answer of this step."""
    _event(_current.get(), "polaris.replayed.continued", {"polaris.step": step_no})


def replayed_call(
    tool: str | None, step_no: int, invocation_id: UUID, status: InvocationStatus, *, starts: int
) -> None:
    """How a call stood when this execution began."""
    _event(
        _current.get(),
        "polaris.replayed.call",
        {
            "polaris.step": step_no,
            "gen_ai.tool.name": tool or _UNKNOWN_TOOL,
            "polaris.invocation.id": str(invocation_id),
            "polaris.invocation.status": status.value,
            "polaris.invocation.starts": starts,
        },
    )


def stopped(
    status: RunStatus, reason: str | None, detail: str | None, usage: BudgetUsage | None = None
) -> None:
    """How the current execution ended. ``usage`` is that of the whole run so far."""
    attributes: dict[str, Attribute] = {
        "polaris.run.status": status.value,
        "polaris.run.reason": reason,
        "polaris.run.reason_detail": detail,
    }
    if usage:
        attributes |= {
            "polaris.run.steps": usage.steps,
            "polaris.run.tool_calls": usage.tool_calls,
            "polaris.run.input_tokens": usage.tokens.input_tokens,
            "polaris.run.output_tokens": usage.tokens.output_tokens,
            "polaris.run.cost_usd": float(usage.cost_usd),
            "polaris.run.wall_seconds": usage.wall_seconds,
        }
    span = _current.get()
    _set(span, attributes)
    if status is RunStatus.FAILED:
        _fail(span, reason)


def continued(step_no: int) -> None:
    """A Stop hook did not accept the answer of this step."""
    _event(_current.get(), "polaris.continued", {"polaris.step": step_no})


@contextmanager
def step(step_no: int, *, replayed: bool) -> Iterator[None]:
    """``replayed``: the model's response is from an earlier execution."""
    attributes: dict[str, Attribute] = {
        "polaris.step": step_no,
        "polaris.step.replayed": replayed,
    }
    with logs.bind(step=step_no), _span("step", attributes):
        yield


@contextmanager
def model_call(provider: str | None, model: str | None) -> Iterator[None]:
    attributes: dict[str, Attribute] = {
        "gen_ai.operation.name": "chat",
        "gen_ai.provider.name": provider,
        "gen_ai.request.model": model,
        "gen_ai.request.stream": True,
    }
    with _span(f"chat {model}" if model else "chat", attributes, SpanKind.CLIENT):
        yield


@contextmanager
def compaction() -> Iterator[None]:
    """The context has become too large. A summary is a model call inside this span."""
    with _span("compact context", {}):
        yield


def compacted(
    *,
    done: bool,
    tokens_before: int,
    tokens_after: int | None = None,
    summarized: int | None = None,
    cleared: int | None = None,
) -> None:
    """Estimated tokens, and numbers of messages. Not ``done``: nothing could be left out."""
    _set(
        _current.get(),
        {
            "polaris.compaction.done": done,
            "polaris.compaction.tokens_before": tokens_before,
            "polaris.compaction.tokens_after": tokens_after,
            "polaris.compaction.summarized_messages": summarized,
            "polaris.compaction.cleared_results": cleared,
        },
    )


def model_attempt(attempt: int) -> None:
    _set(_current.get(), {"polaris.model.attempts": attempt})


def model_attempt_failed(
    attempt: int, kind: str, *, streamed: bool, retry_in_s: float | None
) -> None:
    """``streamed``: part of the response had arrived, which is dropped."""
    attributes: dict[str, Attribute] = {
        "polaris.model.attempt": attempt,
        "error.type": kind,
        "polaris.model.stream_reset": streamed and retry_in_s is not None,
        "polaris.model.retry_in_s": retry_in_s,
    }
    _event(_current.get(), "polaris.model.attempt_failed", attributes)


def model_answered(*, usage: TokenUsage, finish_reason: str, cost_usd: Decimal | None) -> None:
    _set(
        _current.get(),
        {
            "gen_ai.usage.input_tokens": usage.input_tokens,
            "gen_ai.usage.output_tokens": usage.output_tokens,
            "gen_ai.response.finish_reasons": [_known_reason(finish_reason)],
            "polaris.model.cost_usd": None if cost_usd is None else float(cost_usd),
        },
    )


def model_gave_no_answer(reason: str, detail: str | None) -> None:
    """The call failed for good, was cancelled, or ran out of time."""
    _fail(_current.get(), detail or reason)


@contextmanager
def tool_call(tool: str | None, invocation_id: UUID) -> Iterator[None]:
    """``tool`` is None if there is no such tool: the name is made up by the model then."""
    name = tool or _UNKNOWN_TOOL
    attributes: dict[str, Attribute] = {
        "gen_ai.operation.name": "execute_tool",
        "gen_ai.tool.name": name,
        "polaris.invocation.id": str(invocation_id),
    }
    with logs.bind(invocation_id=invocation_id), _span(f"execute_tool {name}", attributes):
        yield


def permission(verdict: str, reason: str | None, approval: str | None = None) -> None:
    """``approval``: what became of the question to the user, if there had to be one."""
    _set(
        _current.get(),
        {
            "polaris.permission.verdict": verdict,
            "polaris.permission.reason": reason,
            "polaris.permission.approval": approval,
        },
    )


def tool_stopped(
    status: InvocationStatus, *, ran: bool, starts: int, error_code: str | None = None
) -> None:
    """``ran``: the tool was called in this execution. ``starts``: how often in all."""
    span = _current.get()
    _set(
        span,
        {
            "polaris.invocation.status": status.value,
            "polaris.invocation.executed": ran,
            "polaris.invocation.starts": starts,
        },
    )
    if error_code:
        _fail(span, error_code)


def tainted(invocation_id: UUID) -> None:
    """The call returned untrusted content, which is now part of the conversation."""
    _event(_current.get(), "polaris.taint", {"polaris.invocation.id": str(invocation_id)})


def cited(*, valid: int, gone: int, unknown: int) -> None:
    """The marks in the answer of a run. ``unknown``: invented by the model."""
    _set(
        _current.get(),
        {
            "polaris.citations.valid": valid,
            "polaris.citations.gone": gone,
            "polaris.citations.unknown": unknown,
        },
    )


def calls_closed(events: Iterable[EventPayload]) -> None:
    """These calls were answered without the agent loop, because the run ended."""
    for event in events:
        if isinstance(event, ToolInvocationUpdated):
            attributes: dict[str, Attribute] = {
                "polaris.invocation.id": str(event.invocation_id),
                "polaris.invocation.status": event.status.value,
            }
            _event(_current.get(), "polaris.call_closed", attributes)


# --- between executions. Call these only after the change is stored. ---


def decided(
    run_id: UUID,
    invocation_id: UUID,
    about: InvocationStatus,
    decision: InvocationStatus,
    status: RunStatus,
) -> None:
    """The user has decided about a call. ``decision`` is the new status of the call."""
    _answered("decision", run_id, invocation_id, about, decision, status)


def expired(run_id: UUID, invocation_id: UUID, status: RunStatus) -> None:
    """The user has not answered in time."""
    about, decision = InvocationStatus.AWAITING_APPROVAL, InvocationStatus.DENIED
    _answered("expiry", run_id, invocation_id, about, decision, status)


def cancel_requested(run_id: UUID, status: RunStatus, closed: Iterable[EventPayload]) -> None:
    """``status``: RUNNING if the worker has yet to stop the run."""
    ended = status is RunStatus.CANCELLED
    attributes: dict[str, Attribute] = {
        "polaris.run.status": status.value,
        "polaris.run.reason": "cancelled" if ended else None,
    }
    with _root(run_id), _span("cancel_request", attributes):
        calls_closed(closed)


def _answered(
    name: str,
    run_id: UUID,
    invocation_id: UUID,
    about: InvocationStatus,
    decision: InvocationStatus,
    status: RunStatus,
) -> None:
    attributes: dict[str, Attribute] = {
        "polaris.invocation.id": str(invocation_id),
        "polaris.decision.about": about.value,
        "polaris.invocation.status": decision.value,
        "polaris.run.status": status.value,
    }
    with _root(run_id), _span(name, attributes):
        pass


# --- documents ---


@contextmanager
def ingestion(document_id: UUID, format: str, size_bytes: int, *, attempt: int) -> Iterator[None]:
    """One attempt to process a document. All of them are in the trace with its id."""
    attributes: dict[str, Attribute] = {
        "polaris.document.id": str(document_id),
        "polaris.document.format": format,
        "polaris.document.size_bytes": size_bytes,
        "polaris.document.attempt": attempt,
    }
    with _root(document_id, is_run=False), _span("ingest_document", attributes):
        yield


def ingested(status: str, error: str | None) -> None:
    span = _current.get()
    _set(span, {"polaris.document.status": status})
    if error:
        _fail(span, error)


@contextmanager
def extraction() -> Iterator[None]:
    with _span("extract_text", {}):
        yield


def extracted(*, pages: int | None, chunks: int) -> None:
    _set(_current.get(), {"polaris.document.pages": pages, "polaris.document.chunks": chunks})


def embedding_cache(*, hits: int, misses: int) -> None:
    attributes: dict[str, Attribute] = {
        "polaris.embedding.cache_hits": hits,
        "polaris.embedding.cache_misses": misses,
    }
    _set(_current.get(), attributes)


@contextmanager
def embedding_call(provider: str, model: str, texts: int) -> Iterator[None]:
    attributes: dict[str, Attribute] = {
        "gen_ai.operation.name": "embeddings",
        "gen_ai.provider.name": provider,
        "gen_ai.request.model": model,
        "polaris.embedding.texts": texts,
    }
    with _span(f"embeddings {model}", attributes, SpanKind.CLIENT):
        yield


def embedded(tokens: int) -> None:
    _set(_current.get(), {"gen_ai.usage.input_tokens": tokens})


@contextmanager
def search(mode: str) -> Iterator[None]:
    with _span("search_documents", {"polaris.search.mode": mode}):
        yield


def searched(
    *, keyword: int, vector: int, results: int, complete: bool, exact: bool | None
) -> None:
    """``exact``: all vectors of the user were compared, without the index."""
    _set(
        _current.get(),
        {
            "polaris.search.keyword_hits": keyword,
            "polaris.search.vector_hits": vector,
            "polaris.search.results": results,
            "polaris.search.complete": complete,
            "polaris.search.exact": exact,
        },
    )


# --- memory ---


@contextmanager
def archiving(session_id: UUID) -> Iterator[None]:
    """In the trace of the run whose context gets compacted, or else in one with the id of the
    session."""
    with contextlib.ExitStack() as stack:
        if _run_id.get() is None:
            stack.enter_context(_root(session_id, is_run=False))
        stack.enter_context(_span("archive_session", {"polaris.session.id": str(session_id)}))
        yield


def archived(*, messages: int, episodes: int, plain: int) -> None:
    """``plain``: episodes without a summary by the model."""
    _set(
        _current.get(),
        {
            "polaris.archive.messages": messages,
            "polaris.archive.episodes": episodes,
            "polaris.archive.plain_episodes": plain,
        },
    )


@contextmanager
def daily_note(episodes: int) -> Iterator[None]:
    attributes: dict[str, Attribute] = {"polaris.daily_note.episodes": episodes}
    with _root(uuid4(), is_run=False), _span("write_daily_note", attributes):
        yield


@contextmanager
def learning(episode_id: UUID) -> Iterator[None]:
    """In a trace with the id of the episode."""
    attributes: dict[str, Attribute] = {"polaris.episode.id": str(episode_id)}
    with _root(episode_id, is_run=False), _span("learn_facts", attributes):
        yield


def learned(counts: Mapping[str, int]) -> None:
    """``counts``: how many candidates had which outcome."""
    _set(_current.get(), {f"polaris.facts.{name}": count for name, count in counts.items()})


@contextmanager
def recalling() -> Iterator[None]:
    with _span("recall_memory", {}):
        yield


def recalled(*, facts: int, episodes: int, complete: bool, tainted: bool) -> None:
    """``complete``: it was also searched by meaning. ``tainted``: so the run is now, too."""
    _set(
        _current.get(),
        {
            "polaris.recall.facts": facts,
            "polaris.recall.episodes": episodes,
            "polaris.recall.complete": complete,
            "polaris.recall.tainted": tainted,
        },
    )


@contextmanager
def rewriting(episode_id: UUID) -> Iterator[None]:
    """Without what was forgotten. In the trace of the episode."""
    attributes: dict[str, Attribute] = {"polaris.episode.id": str(episode_id)}
    with _root(episode_id, is_run=False), _span("rewrite_episode", attributes):
        yield


@contextmanager
def memory_vectors(texts: int) -> Iterator[None]:
    attributes: dict[str, Attribute] = {"polaris.embedding.texts": texts}
    with _root(uuid4(), is_run=False), _span("embed_memories", attributes):
        yield


@contextmanager
def skill_work(name: str, about: UUID) -> Iterator[None]:
    """``name``: draft_skill, plan_skill_trial or grade_skill_trial. ``about``: the draft, which has
    a trace of its own, or a new id if there is none yet."""
    with _root(about, is_run=False), _span(name, {"polaris.skill.id": str(about)}):
        yield


# --- the only code that touches spans ---


@contextmanager
def _root(trace_id: UUID, *, is_run: bool = True) -> Iterator[None]:
    """Spans started in here directly are roots of that trace."""
    parent = _current.set(trace.INVALID_SPAN)
    trace_token = _trace_id.set(trace_id.int)
    run_token = _run_id.set(trace_id if is_run else None)
    try:
        yield
    finally:
        _run_id.reset(run_token)
        _trace_id.reset(trace_token)
        _current.reset(parent)


@contextmanager
def _span(
    name: str, attributes: dict[str, Attribute], kind: SpanKind = SpanKind.INTERNAL
) -> Iterator[Span]:
    parent = trace.set_span_in_context(_current.get(), Context())
    span = _tracer.start_span(
        name, parent, kind, record_exception=False, set_status_on_exception=False
    )
    _set(span, attributes)
    if run_id := _run_id.get():
        _set(span, {"polaris.run.id": str(run_id)})
    context = span.get_span_context()
    ids = {}
    if context.is_valid:
        ids["trace_id"] = trace.format_trace_id(context.trace_id)
        ids["span_id"] = trace.format_span_id(context.span_id)
    token = _current.set(span)
    try:
        with logs.bind(**ids):
            yield span
    except asyncio.CancelledError:  # e.g. the server shuts down
        _set(span, {"polaris.interrupted": True})
        raise
    except BaseException as error:
        _fail(span, type(error).__name__)
        raise
    finally:
        _current.reset(token)
        span.end()


def _known_reason(finish_reason: str | None) -> str:
    return finish_reason if finish_reason in _FINISH_REASONS else "other"


def _set(span: Span, attributes: dict[str, Attribute]) -> None:
    for name, value in attributes.items():
        if value is not None:
            span.set_attribute(name, value)


def _event(span: Span, name: str, attributes: dict[str, Attribute]) -> None:
    span.add_event(name, {key: value for key, value in attributes.items() if value is not None})


def _fail(span: Span, kind: str | None) -> None:
    """Without a description: that would be the place for the text of the error."""
    _set(span, {"error.type": kind})
    span.set_status(StatusCode.ERROR)
