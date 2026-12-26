"""Request and response bodies."""

from __future__ import annotations

from typing import Annotated, Literal
from uuid import UUID

from pydantic import AwareDatetime, Field, JsonValue, StringConstraints

from polaris.core._base import DomainModel
from polaris.core.budget import BudgetUsage
from polaris.core.events import RunStatus
from polaris.core.journal import PendingApproval
from polaris.core.sessions import SessionRecord, StoredMessage
from polaris.ext.mcp_host.connection import ServerState
from polaris.memory.episodes import DailyNoteSummary
from polaris.memory.facts import Fact
from polaris.memory.recall import Memory
from polaris.rag.citations import Citation
from polaris.rag.documents import DocumentRecord
from polaris.rag.parsing import MESSAGES
from polaris.rag.retrieve import MAX_QUERY_CHARS, MAX_RESULTS, SearchMode
from polaris.security.permissions import Permission
from polaris.tools.notes import NoteSummary
from polaris.workflow.status import WorkflowStatus

MAX_MESSAGE_CHARS = 32_000

Trimmed = StringConstraints(strip_whitespace=True, min_length=1)


class SessionCreate(DomainModel):
    title: Annotated[str, Trimmed, Field(max_length=200)] | None = None


class SessionList(DomainModel):
    sessions: list[SessionRecord]


class MessageView(StoredMessage):
    citations: list[Citation]  # see RunView


class MessageList(DomainModel):
    messages: list[MessageView]


class RunCreate(DomainModel):
    content: Annotated[str, Trimmed, Field(max_length=MAX_MESSAGE_CHARS)]


class OpenCall(DomainModel):
    """A tool call that waits for a decision of the user."""

    invocation_id: UUID
    tool_name: str
    arguments: dict[str, JsonValue]
    message: str  # what is known about it
    retries: int  # how often you have chosen to retry it: send it with the decision


class Approval(DomainModel):
    decision: Literal["approve", "deny"]
    note: str = Field(default="", max_length=4_000)  # shown to the model with a denial


class RuleSet(DomainModel):
    permission: Permission


class RuleView(DomainModel):
    tool_name: str
    permission: Permission
    # False: this server has no such tool now, so the rule has no effect. Is it a typo?
    registered: bool
    updated_at: AwareDatetime


class RuleList(DomainModel):
    rules: list[RuleView]


class McpToolView(DomainModel):
    name: str
    audience: Literal["model", "program"]
    available: bool


class McpServerView(DomainModel):
    name: str
    state: ServerState
    tools: list[McpToolView]


class McpServerList(DomainModel):
    servers: list[McpServerView]


class SkillView(DomainModel):
    name: str
    description: str


class SkillList(DomainModel):
    skills: list[SkillView]


class RunView(DomainModel):
    id: UUID
    session_id: UUID | None
    status: RunStatus
    status_reason: str | None  # set if the run ended without a complete answer
    cancel_requested: bool
    answer: str | None  # set once the run has ended, if the model answered
    # The marks in the answer, such as [c41], each once. "unknown": the model made it up.
    citations: list[Citation]
    needs_decision: list[OpenCall]  # calls with an unknown outcome
    needs_approval: list[PendingApproval]
    tainted: bool  # untrusted content has entered the context, so "allow" rules are off
    usage: BudgetUsage
    created_at: AwareDatetime
    updated_at: AwareDatetime


class Decision(DomainModel):
    """``succeeded``: the call took effect. ``failed``: it did not. ``retry``: run it again."""

    decision: Literal["succeeded", "failed", "retry"]
    # As in ``needs_decision``, so that a request that arrives twice does not count twice. Without
    # it, the decision is about a call that you have not retried yet.
    retries: Annotated[int, Field(ge=0)] = 0
    note: str = Field(default="", max_length=4_000)  # shown to the model as the result


class Health(DomainModel):
    status: Literal["ok", "recovering", "worker_stopped"]


class NoteList(DomainModel):
    notes: list[NoteSummary]  # without their text


class DailyNoteList(DomainModel):
    notes: list[DailyNoteSummary]  # without their text


class FactList(DomainModel):
    facts: list[Fact]


class MemoryList(DomainModel):
    memories: list[Memory]


class DocumentProblem(DomainModel):
    code: str
    message: str


class DocumentView(DomainModel):
    id: UUID
    title: str
    format: str
    sha256: str
    size_bytes: int
    status: str
    problem: DocumentProblem | None  # why it failed
    pages: int | None  # or slides
    chunks: int
    # Only found by its words, because its vectors are from an embedding model that this server
    # no longer uses. Delete it and upload it again.
    outdated: bool
    created_at: AwareDatetime

    @classmethod
    def of(cls, record: DocumentRecord, embedding_model: str | None) -> DocumentView:
        problem = None
        if record.error:
            problem = DocumentProblem(code=record.error, message=MESSAGES[record.error])
        used = record.embedding_model
        outdated = bool(used and embedding_model and used != embedding_model)
        fields = record.model_dump(exclude={"error", "embedding_model"})
        return cls(**fields, problem=problem, outdated=outdated)


class DocumentList(DomainModel):
    documents: list[DocumentView]


class SearchRequest(DomainModel):
    query: Annotated[str, Trimmed, Field(max_length=MAX_QUERY_CHARS)]
    limit: Annotated[int, Field(ge=1, le=MAX_RESULTS)] = 5
    mode: SearchMode = SearchMode.HYBRID


class SearchHit(DomainModel):
    chunk_id: int
    document_id: UUID
    title: str
    headings: list[str]
    page: int | None
    text: str
    score: float
    keyword_rank: int | None
    vector_rank: int | None


class SearchView(DomainModel):
    hits: list[SearchHit]
    complete: bool  # False: some or all documents were only searched by their words


class WorkflowStart(DomainModel):
    name: Annotated[str, Field(max_length=100)]  # as in the configuration of the server
    input: dict[str, JsonValue]


class WorkflowAnswer(DomainModel):
    about: Annotated[str, Field(min_length=1, max_length=200)]  # of the question
    answer: JsonValue


class WorkflowSummary(DomainModel):
    id: UUID
    name: str
    status: WorkflowStatus
    reason: str | None  # why it ended early
    created_at: AwareDatetime
    updated_at: AwareDatetime


class WorkflowView(WorkflowSummary):
    # What it waits for. With a ``run_id``, that run needs your approval or decision; the others
    # take an answer here.
    questions: list[dict[str, JsonValue]]
    progress: dict[str, JsonValue]


class WorkflowList(DomainModel):
    available: list[str]  # what this server can start
    workflows: list[WorkflowSummary]
