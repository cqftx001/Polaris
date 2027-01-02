"""Request and response bodies."""

from __future__ import annotations

from collections.abc import Iterable
from typing import Annotated, Literal, Self
from uuid import UUID

from pydantic import AwareDatetime, Field, JsonValue, StringConstraints, model_validator

from polaris.core._base import DomainModel
from polaris.core.budget import BudgetUsage
from polaris.core.events import RunStatus
from polaris.core.journal import PendingApproval
from polaris.core.sessions import SessionMessage, SessionRecord
from polaris.ext.mcp_host.connection import ServerState
from polaris.memory.episodes import DailyNoteSummary
from polaris.memory.facts import MAX_CONTENT_CHARS, Fact
from polaris.memory.kinds import FactKind
from polaris.memory.recall import Memory
from polaris.rag.citations import Citation
from polaris.rag.documents import DocumentRecord
from polaris.rag.parsing import MESSAGES
from polaris.rag.retrieve import MAX_QUERY_CHARS, MAX_RESULTS, SearchMode
from polaris.rag.status import Collection
from polaris.security.permissions import Permission
from polaris.skills.material import Counted
from polaris.skills.status import Problem, SkillStatus
from polaris.skills.store import Arm, SkillVersion, Source, Uses
from polaris.skills.store import Decision as SkillChoice
from polaris.skills.trial import Comparison, compare, key
from polaris.tools.notes import NoteSummary
from polaris.workflow.status import WorkflowStatus

MAX_MESSAGE_CHARS = 32_000

Trimmed = StringConstraints(strip_whitespace=True, min_length=1)


class SessionCreate(DomainModel):
    title: Annotated[str, Trimmed, Field(max_length=200)] | None = None


class SessionList(DomainModel):
    sessions: list[SessionRecord]


class MessageView(SessionMessage):
    citations: list[Citation]  # see RunView


class MessageList(DomainModel):
    messages: list[MessageView]


class RunCreate(DomainModel):
    content: Annotated[str, Trimmed, Field(max_length=MAX_MESSAGE_CHARS)]


class Ask(DomainModel):
    content: Annotated[str, Trimmed, Field(max_length=4000)]
    mode: Literal["auto", "chat", "single", "adaptive", "classic"] = "auto"


class Dispatch(DomainModel):
    route: str
    id: UUID
    events_or_status: str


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


class TrialRun(DomainModel):
    passed: bool | None  # None: it says nothing about the skill, or has not run yet
    met: list[bool] | None  # one for each expectation
    loaded: bool
    tokens: int
    steps: int


class TrialTask(DomainModel):
    question: str
    expect: list[str]
    without: TrialRun | None  # None: not yet
    with_skill: TrialRun | None


class TrialSkill(DomainModel):
    """A learned skill that both sides of a trial had."""

    name: str
    version: int | None


class LearnedSkill(DomainModel):
    """One version. ``text`` never changes, so what you enable is what you have read."""

    id: UUID
    name: str
    description: str
    text: str
    version: int | None  # once it was enabled
    status: SkillStatus
    reason: Problem | None  # why a check has discarded it
    base_id: UUID | None  # the version that it is to improve, and that the trial compares it with
    base_version: int | None
    tools: list[str]
    sources: list[Source]
    trial: list[TrialTask]
    trial_skills: list[TrialSkill]  # besides ``base_id``. They were active when the trial began
    # Active as well, but in neither side: the list of the skills had no room for them.
    trial_left_out: list[TrialSkill]
    comparison: Comparison | None  # once the trial is over
    uses: Uses
    created_at: AwareDatetime
    activated_at: AwareDatetime | None

    @classmethod
    def of(
        cls,
        version: SkillVersion,
        sources: dict[UUID, Source],
        uses: dict[UUID, Uses],
        others: dict[UUID, SkillVersion],
    ) -> LearnedSkill:
        """``others``: at least those that ``version.compared_with`` names."""

        def run(number: int, arm: Arm) -> TrialRun | None:
            result = version.results.get(key(number, arm))
            if result is None:
                return None
            return TrialRun(
                passed=result.passed,
                met=None if result.met is None else list(result.met),
                loaded=result.loaded,
                tokens=result.tokens,
                steps=result.steps,
            )

        tried = version.status not in {SkillStatus.TESTING, SkillStatus.DISCARDED}
        fields = version.model_dump(
            include=set(cls.model_fields)
            - {"sources", "base_version", "trial", "comparison", "uses"}
            - {"trial_skills", "trial_left_out"}
        )
        base = others.get(version.base_id) if version.base_id else None
        conditions = version.conditions

        def named(ids: Iterable[UUID]) -> list[TrialSkill]:
            found = [others[id_] for id_ in ids if id_ != version.base_id and id_ in others]
            return [TrialSkill(name=other.name, version=other.version) for other in found]

        return cls(
            **fields,
            base_version=base.version if base else None,
            trial_skills=named(conditions.skills if conditions else ()),
            trial_left_out=named(conditions.left_out if conditions else ()),
            sources=[sources[id_] for id_ in version.source_run_ids if id_ in sources],
            trial=[
                TrialTask(
                    question=task.question,
                    expect=list(task.expect),
                    without=run(number, Arm.WITHOUT),
                    with_skill=run(number, Arm.WITH),
                )
                for number, task in enumerate(version.tasks or ())
            ],
            comparison=compare(version) if tried else None,
            uses=uses.get(version.id, Uses()),
        )


class LearnedSkillList(DomainModel):
    learning: bool  # this server writes drafts
    material: Counted
    skills: list[LearnedSkill]  # the newest first


class SkillDecision(DomainModel):
    decision: SkillChoice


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


FactText = Annotated[str, Trimmed, Field(max_length=MAX_CONTENT_CHARS)]


class NewFact(DomainModel):
    content: FactText
    kind: FactKind


class FactEdit(DomainModel):
    """What is left out stays as it is."""

    content: FactText | None = None
    kind: FactKind | None = None

    @model_validator(mode="after")
    def _something(self) -> Self:
        if self.content is None and self.kind is None:
            raise ValueError("give content, kind or both")
        return self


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
    collection: Collection  # a run can be limited to some of them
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


class MoveRequest(DomainModel):
    collection: Collection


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
    context: list[SearchHit] = Field(default_factory=list)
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
    title: str | None  # what it is about, e.g. the document. Not every workflow has one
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
