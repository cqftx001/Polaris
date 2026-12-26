from __future__ import annotations

from collections.abc import AsyncGenerator
from contextlib import aclosing
from dataclasses import asdict
from datetime import date
from typing import Annotated
from uuid import UUID

from fastapi import APIRouter, Depends, Header, Path, Query, Request, Response
from fastapi.responses import JSONResponse
from pydantic import JsonValue
from starlette.datastructures import UploadFile

from polaris.api.errors import ApiError
from polaris.api.schemas import (
    Approval,
    DailyNoteList,
    Decision,
    DocumentList,
    DocumentView,
    FactList,
    Health,
    McpServerList,
    McpServerView,
    MemoryList,
    MessageList,
    MessageView,
    NoteList,
    OpenCall,
    RuleList,
    RuleSet,
    RuleView,
    RunCreate,
    RunView,
    SearchHit,
    SearchRequest,
    SearchView,
    SessionCreate,
    SessionList,
    SkillList,
    SkillView,
    WorkflowAnswer,
    WorkflowList,
    WorkflowStart,
    WorkflowSummary,
    WorkflowView,
)
from polaris.api.service import Service
from polaris.api.sse import EventStream, parse_event_id, run_events, workflow_events
from polaris.core.events import InvocationStatus, RunStatus
from polaris.core.messages import TOOL_NAME_PATTERN, AssistantMessage
from polaris.core.sessions import SessionRecord
from polaris.ext.mcp_host.config import SERVER_NAME
from polaris.memory.episodes import DailyNote
from polaris.memory.facts import Fact
from polaris.memory.kinds import FactKind
from polaris.rag.parsing import MAX_FILE_BYTES, MESSAGES, DocumentError
from polaris.security.rules import Rule
from polaris.tools.notes import Note
from polaris.workflow.manager import WorkflowRecord


def get_service(request: Request) -> Service:
    service: Service = request.app.state.service
    return service


def get_user(request: Request) -> str:
    user_id: str = request.app.state.authenticate(request)
    return user_id


App = Annotated[Service, Depends(get_service)]
User = Annotated[str, Depends(get_user)]
ToolName = Annotated[str, Path(pattern=TOOL_NAME_PATTERN)]
# Or all tools of one MCP server. No other pattern: it would be unclear which rule counts.
RuleName = Annotated[str, Path(pattern=rf"{TOOL_NAME_PATTERN}|^mcp__{SERVER_NAME}__\*$")]
Limit = Annotated[int, Query(ge=1, le=200)]

public = APIRouter()
router = APIRouter(prefix="/v1", dependencies=[Depends(get_user)])
DOCUMENTS_PATH = "/v1/documents"

# Declared by hand: FastAPI would read the whole body before it checks the token.
_UPLOAD_BODY = {
    "requestBody": {
        "required": True,
        "content": {
            "multipart/form-data": {
                "schema": {
                    "type": "object",
                    "required": ["file"],
                    "properties": {"file": {"type": "string", "format": "binary"}},
                }
            }
        },
    }
}

_DECISIONS = {
    "succeeded": InvocationStatus.SUCCEEDED,
    "failed": InvocationStatus.FAILED,
    "retry": InvocationStatus.PENDING,
}


@public.get("/health")
async def health(app: App) -> JSONResponse:
    """503 if no runs are being processed.

    ``recovering``: the worker lost the database or its lock and is trying to get them
    back. ``worker_stopped``: it has given up; reading and cancelling still work.
    """
    status = app.health
    return JSONResponse(Health(status=status).model_dump(), 200 if status == "ok" else 503)


@router.post("/sessions", status_code=201)
async def create_session(body: SessionCreate, app: App, user: User) -> SessionRecord:
    return await app.sessions.create(user_id=user, title=body.title)


@router.get("/sessions")
async def list_sessions(
    app: App, user: User, limit: Limit = 50, offset: Annotated[int, Query(ge=0, le=10**6)] = 0
) -> SessionList:
    """Most recently active first."""
    found = await app.sessions.list_recent(user_id=user, limit=limit, offset=offset)
    return SessionList(sessions=found)


@router.get("/sessions/{session_id}")
async def get_session(session_id: UUID, app: App, user: User) -> SessionRecord:
    return await app.sessions.get(session_id, user_id=user)


@router.post("/sessions/{session_id}/close")
async def close_session(session_id: UUID, app: App, user: User) -> SessionRecord:
    """You are done with it, so that Polaris can remember it now and not after 30 minutes.

    409 while a run is active. A new message opens the session again.
    """
    return await app.close_session(session_id, user_id=user)


@router.get("/sessions/{session_id}/messages")
async def list_messages(
    session_id: UUID,
    app: App,
    user: User,
    after: Annotated[int, Query(ge=0, lt=2**63)] = 0,
    limit: Limit = 100,
) -> MessageList:
    """Oldest first. For the next page, pass the last id as ``after``."""
    found = await app.sessions.messages(session_id, user_id=user, after=after, limit=limit)
    texts = [
        (stored.id, stored.message.content if isinstance(stored.message, AssistantMessage) else "")
        for stored in found
    ]
    citations = await app.citations.of_messages(session_id, texts, user_id=user)
    return MessageList(
        messages=[
            MessageView(**dict(stored), citations=marks)
            for stored, marks in zip(found, citations, strict=True)
        ]
    )


@router.post("/sessions/{session_id}/runs", status_code=202)
async def start_run(
    session_id: UUID,
    body: RunCreate,
    app: App,
    user: User,
    idempotency_key: Annotated[str | None, Header(min_length=1, max_length=200)] = None,
) -> RunView:
    """Send a message. The answer comes from ``/v1/runs/{id}/events``.

    With an Idempotency-Key, repeating the request returns the same run.
    """
    app.require_worker()
    run_id = await app.start_run(session_id, body.content, user_id=user, key=idempotency_key)
    return await _view(app, run_id, user)


@router.get("/runs/{run_id}")
async def get_run(run_id: UUID, app: App, user: User) -> RunView:
    return await _view(app, run_id, user)


@router.get("/runs/{run_id}/memories")
async def get_run_memories(run_id: UUID, app: App, user: User) -> MemoryList:
    """What the run was told from the memory. Without the text of what is forgotten by now."""
    return MemoryList(memories=await app.recalled(run_id, user_id=user))


@router.post("/runs/{run_id}/cancel", status_code=202)
async def cancel_run(run_id: UUID, app: App, user: User) -> RunView:
    """Harmless if the run has ended. A running tool finishes first, so this can take a while."""
    await app.worker.cancel(run_id, user_id=user)
    return await _view(app, run_id, user)


@router.post("/runs/{run_id}/invocations/{invocation_id}/decision", status_code=202)
async def decide(
    run_id: UUID, invocation_id: UUID, body: Decision, app: App, user: User
) -> RunView:
    """Say what became of a tool call with an unknown outcome (NEEDS_ATTENTION).

    409 if it does not wait for a decision after so many ``retries``.
    """
    app.require_worker()
    await app.decide(
        run_id,
        invocation_id,
        _DECISIONS[body.decision],
        user_id=user,
        note=body.note,
        about=InvocationStatus.UNKNOWN,
        retries=body.retries,
    )
    return await _view(app, run_id, user)


@router.post("/runs/{run_id}/invocations/{invocation_id}/approval", status_code=202)
async def answer_approval(
    run_id: UUID, invocation_id: UUID, body: Approval, app: App, user: User
) -> RunView:
    """Approve or deny a tool call that waits for it (PAUSED). It counts for this call only."""
    app.require_worker()
    await app.decide(
        run_id,
        invocation_id,
        InvocationStatus.PENDING if body.decision == "approve" else InvocationStatus.DENIED,
        user_id=user,
        note=body.note,
        about=InvocationStatus.AWAITING_APPROVAL,
    )
    return await _view(app, run_id, user)


@router.get("/permissions")
async def list_rules(app: App, user: User) -> RuleList:
    """Your own rules. Tools without one follow the defaults."""
    return RuleList(rules=[_rule(app, r) for r in await app.rules.list_all(user_id=user)])


@router.put("/permissions/{tool_name}")
async def set_rule(tool_name: RuleName, body: RuleSet, app: App, user: User) -> RuleView:
    """``deny`` always holds. ``allow`` stops holding once a run has read untrusted content.

    ``mcp__{server}__*`` is a rule for all tools of an MCP server, also for those that its
    configuration does not declare, and for later ones. A rule for one tool goes before it.
    """
    return _rule(app, await app.rules.set(tool_name, body.permission, user_id=user))


@router.delete("/permissions/{tool_name}", status_code=204)
async def remove_rule(tool_name: RuleName, app: App, user: User) -> None:
    await app.rules.remove(tool_name, user_id=user)


@router.get("/mcp/servers")
async def list_mcp_servers(app: App) -> McpServerList:
    """The configured MCP servers. They are the same for every user."""
    servers = app.mcp.status if app.mcp else []
    return McpServerList(servers=[McpServerView.model_validate(asdict(s)) for s in servers])


@router.get("/skills")
async def list_skills(app: App) -> SkillList:
    """What the model can load. The skills are the same for every user."""
    return SkillList(skills=[SkillView(name=s.name, description=s.description) for s in app.skills])


@router.get(
    "/runs/{run_id}/events",
    status_code=200,
    response_class=EventStream,
    responses={204: {"description": "The run has ended and the client has every event."}},
)
async def stream_events(
    run_id: UUID,
    app: App,
    user: User,
    last_event_id: Annotated[str | None, Header()] = None,
    last_event_id_query: Annotated[str | None, Query(alias="last_event_id")] = None,
) -> Response:
    """The run's events: first those after ``Last-Event-ID``, then new ones as they happen.

    The header wins over the query parameter: a browser that reconnects sends the original
    URL with a newer header.
    """
    value = last_event_id if last_event_id is not None else last_event_id_query
    try:
        after = parse_event_id(value)
    except ValueError:
        raise ApiError(400, "invalid_event_id", "Last-Event-ID must be an event's id.") from None
    status, events = await app.journal.events_page(run_id, after, user_id=user, limit=1)
    if not events:
        if after > await app.journal.last_seq(run_id, user_id=user):
            raise ApiError(400, "invalid_event_id", "The run has no event with this id yet.")
        if status.terminal:
            return Response(status_code=204)  # also tells an EventSource to stop reconnecting
    content = run_events(
        app.journal,
        app.broadcaster,
        run_id,
        user_id=user,
        after=after,
        options=app.stream_options,
    )
    return EventStream(content)


def _rule(app: Service, rule: Rule) -> RuleView:
    # A rule holds for the tools of programs too, though the model does not have them.
    programs = app.mcp.program_tools if app.mcp else ()
    names = {*app.registry.names, *(tool.name for tool in programs)}
    if rule.tool_name.endswith("*"):
        servers = [*(app.mcp.tools if app.mcp else ()), *programs]
        names = {tool.server.prefix for tool in servers if tool.server}
    registered = rule.tool_name in names
    return RuleView(registered=registered, **rule.model_dump())


async def _view(app: Service, run_id: UUID, user_id: str) -> RunView:
    run = await app.journal.get_run(run_id, user_id=user_id)
    answer = None
    if run.status.terminal:
        responses = await app.journal.responses(run_id, user_id=user_id)
        if responses and not responses[-1].tool_calls:
            answer = responses[-1].content or None
    waiting: list[OpenCall] = []
    if run.status is RunStatus.NEEDS_ATTENTION:
        waiting = [
            OpenCall(
                invocation_id=call.id,
                tool_name=call.tool_name,
                arguments=call.arguments,
                message=call.result.content if call.result else "",
                retries=call.retries,
            )
            for call in await app.journal.invocations(run_id, user_id=user_id)
            if call.status is InvocationStatus.UNKNOWN
        ]
    return RunView(
        id=run.id,
        session_id=run.session_id,
        status=run.status,
        status_reason=run.status_reason,
        cancel_requested=run.cancel_requested,
        answer=answer,
        citations=await app.citations.of_answer(run_id, answer or "", user_id=user_id),
        needs_decision=waiting,
        needs_approval=(
            await app.journal.pending_approvals(run_id, user_id=user_id)
            if run.status is RunStatus.PAUSED
            else []
        ),
        tainted=run.tainted,
        usage=run.usage,
        created_at=run.created_at,
        updated_at=run.updated_at,
    )


@router.post("/documents", status_code=202, openapi_extra=_UPLOAD_BODY)
async def upload_document(
    request: Request, response: Response, app: App, user: User
) -> DocumentView:
    """Takes one file: Markdown, PDF or PPTX. It is processed in the background.

    200 instead of 202 means that you uploaded the same file before and it is ready. If it
    failed, uploading it again starts over.
    """
    app.require_embeddings()
    async with request.form(max_files=1, max_fields=0) as form:
        file = form.get("file")
        if not isinstance(file, UploadFile):
            raise ApiError(422, "invalid_request", "Send the file as the form field 'file'.")
        data = await file.read()
        if len(data) > MAX_FILE_BYTES:
            raise ApiError(413, "content_too_large", MESSAGES[DocumentError.TOO_LARGE])
        name = (file.filename or "").replace("\\", "/").rpartition("/")[2] or "Untitled"
    record, working = await app.add_document(data, name, user_id=user)
    if not working:
        response.status_code = 200
    return DocumentView.of(record, app.embedding_model)


@router.get("/documents")
async def list_documents(
    app: App, user: User, limit: Limit = 50, offset: Annotated[int, Query(ge=0, le=10**6)] = 0
) -> DocumentList:
    """Newest first."""
    found = await app.documents.list_recent(user_id=user, limit=limit, offset=offset)
    return DocumentList(
        documents=[DocumentView.of(record, app.embedding_model) for record in found]
    )


@router.get("/documents/{document_id}")
async def get_document(document_id: UUID, app: App, user: User) -> DocumentView:
    record = await app.documents.get(document_id, user_id=user)
    return DocumentView.of(record, app.embedding_model)


@router.delete("/documents/{document_id}", status_code=204)
async def delete_document(document_id: UUID, app: App, user: User) -> None:
    """With all its passages, except those that a conversation has already quoted."""
    await app.documents.delete(document_id, user_id=user)


@router.get("/notes")
async def list_notes(
    app: App, user: User, limit: Limit = 50, offset: Annotated[int, Query(ge=0, le=10**6)] = 0
) -> NoteList:
    """What the assistant saved for you, newest first."""
    return NoteList(notes=await app.notes.list_recent(user_id=user, limit=limit, offset=offset))


@router.get("/notes/{note_id}")
async def get_note(note_id: UUID, app: App, user: User) -> Note:
    return await app.notes.get(note_id, user_id=user)


@router.delete("/notes/{note_id}", status_code=204)
async def delete_note(note_id: UUID, app: App, user: User) -> None:
    await app.notes.delete(note_id, user_id=user)


@router.post("/search")
async def search(body: SearchRequest, app: App, user: User) -> SearchView:
    """Passages from your documents, the best first. POST keeps the query out of URLs."""
    found = await app.retriever.search(body.query, user_id=user, limit=body.limit, mode=body.mode)
    hits = [SearchHit.model_validate(asdict(hit)) for hit in found.hits]
    return SearchView(hits=hits, complete=found.complete)


@router.get("/daily-notes")
async def list_daily_notes(
    app: App, user: User, limit: Limit = 50, offset: Annotated[int, Query(ge=0, le=10**6)] = 0
) -> DailyNoteList:
    """The days that have a note, the latest first."""
    found = await app.episodes.list_daily_notes(user_id=user, limit=limit, offset=offset)
    return DailyNoteList(notes=found)


@router.get("/daily-notes/{day}")
async def get_daily_note(day: date, app: App, user: User) -> DailyNote:
    """What you studied that day, as Markdown. It is written when the day is over."""
    note = await app.episodes.daily_note(day, user_id=user)
    if note is None:
        raise ApiError(404, "not_found", "There is no note for this day.")
    return note


@router.get("/facts")
async def list_facts(
    app: App,
    user: User,
    kind: FactKind | None = None,
    limit: Limit = 50,
    offset: Annotated[int, Query(ge=0, le=10**6)] = 0,
) -> FactList:
    """What Polaris has learned about you and holds now. Those confirmed last come first."""
    found = await app.facts.list_current(user_id=user, limit=limit, offset=offset, kind=kind)
    return FactList(facts=found)


@router.get("/facts/{fact_id}/history")
async def get_fact_history(fact_id: UUID, app: App, user: User) -> FactList:
    """All versions of a fact, the latest first, whichever of them is named."""
    return FactList(facts=await app.facts.history(fact_id, user_id=user))


@router.post("/facts/{fact_id}/confirm")
async def confirm_fact(fact_id: UUID, app: App, user: User) -> Fact:
    """You have read it and it is right. It no longer counts as something that a document or a
    web page may have put there, so conversations that recall it need no extra approvals."""
    return await app.facts.confirm(fact_id, user_id=user, trusted=True)


@router.delete("/facts/{fact_id}", status_code=204)
async def forget_fact(fact_id: UUID, app: App, user: User) -> None:
    """Forgets all versions of it. Summaries of conversations that mention it are not used until
    they are written again without it. The messages themselves stay in their sessions."""
    await app.forget_fact(fact_id, user_id=user)


@router.post("/workflows", status_code=202)
async def start_workflow(
    body: WorkflowStart,
    app: App,
    user: User,
    idempotency_key: Annotated[str | None, Header(min_length=1, max_length=200)] = None,
) -> WorkflowView:
    """With an Idempotency-Key, repeating the request returns the same workflow."""
    app.require_worker()
    if body.name not in app.workflows.names:
        raise ApiError(404, "not_found", "This server has no such workflow.")
    workflow_id = await app.workflows.start(
        body.name, body.input, user_id=user, key=idempotency_key
    )
    return await _workflow(app, workflow_id, user)


@router.get("/workflows")
async def list_workflows(
    app: App, user: User, limit: Limit = 50, offset: Annotated[int, Query(ge=0, le=10**6)] = 0
) -> WorkflowList:
    """Newest first."""
    found = await app.workflows.list_recent(user_id=user, limit=limit, offset=offset)
    fields = set(WorkflowSummary.model_fields)
    return WorkflowList(
        available=app.workflows.names,
        workflows=[WorkflowSummary(**record.model_dump(include=fields)) for record in found],
    )


@router.get("/workflows/{workflow_id}")
async def get_workflow(workflow_id: UUID, app: App, user: User) -> WorkflowView:
    return await _workflow(app, workflow_id, user)


@router.post("/workflows/{workflow_id}/answers", status_code=202)
async def answer_workflow(
    workflow_id: UUID, body: WorkflowAnswer, app: App, user: User
) -> WorkflowView:
    """Answer one of its ``questions``. The same answer again changes nothing; another one, or
    one that it does not wait for, gets a 409."""
    app.require_worker()
    await app.workflows.answer(workflow_id, body.about, body.answer, user_id=user)
    return await _workflow(app, workflow_id, user)


@router.post("/workflows/{workflow_id}/cancel", status_code=202)
async def cancel_workflow(workflow_id: UUID, app: App, user: User) -> WorkflowView:
    """Harmless if it has ended. What it has done until then stays."""
    await app.workflows.cancel(workflow_id, user_id=user)
    return await _workflow(app, workflow_id, user)


@router.get("/workflows/{workflow_id}/events", status_code=200, response_class=EventStream)
async def stream_workflow(workflow_id: UUID, app: App, user: User) -> Response:
    """A ``state`` with what GET returns, now and after each change, and an ``end``. There is
    nothing to resume: a new connection begins with the present state."""
    await app.workflows.get(workflow_id, user_id=user)

    async def views() -> AsyncGenerator[WorkflowView | None, None]:
        async with aclosing(app.workflows.watch(workflow_id, user_id=user)) as changes:
            async for change in changes:
                yield _workflow_view(*change) if change else None

    return EventStream(workflow_events(views(), app.stream_options))


async def _workflow(app: Service, workflow_id: UUID, user_id: str) -> WorkflowView:
    record = await app.workflows.get(workflow_id, user_id=user_id)
    return _workflow_view(record, await app.workflows.view(record))


def _workflow_view(record: WorkflowRecord, progress: dict[str, JsonValue]) -> WorkflowView:
    fields = set(WorkflowView.model_fields) - {"progress"}
    return WorkflowView(**record.model_dump(include=fields), progress=progress)
