"""What the routes work with, and its start and stop."""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Sequence
from datetime import timedelta
from typing import Any, Literal
from uuid import UUID

from sqlalchemy.ext.asyncio import AsyncEngine

from polaris.api.errors import ApiError
from polaris.api.sse import StreamOptions
from polaris.core.broadcast import Broadcaster
from polaris.core.budget import Budget
from polaris.core.events import InvocationStatus, RunStatus
from polaris.core.journal import Journal
from polaris.core.loop import AgentLoop
from polaris.core.profiles import CHAT, PROGRAM, Profile
from polaris.core.sessions import SessionRecord, Sessions
from polaris.core.worker import Worker
from polaris.db import schema_problem
from polaris.ext.mcp_host.host import McpHost
from polaris.ext.skills import Skill, skill_index, skill_tool
from polaris.memory.archive import EPISODE_TOKENS, HOOK_TIMEOUT_S, Archiver
from polaris.memory.curator import Curator, MemoryOptions
from polaris.memory.episodes import Episodes
from polaris.memory.facts import Facts
from polaris.memory.recall import Memory, Recall, recalled_by
from polaris.memory.tools import memory_tools
from polaris.memory.writing import Writer
from polaris.model.embedding import EmbeddingGateway
from polaris.rag.citations import Citations
from polaris.rag.documents import DocumentRecord, Documents
from polaris.rag.ingest import Ingester
from polaris.rag.parsing import detect
from polaris.rag.retrieve import Retriever
from polaris.security.rules import Rules
from polaris.tools.notes import Notes, note_tool
from polaris.tools.registry import Tool
from polaris.tools.results import ToolResults, read_tool
from polaris.tools.sandbox import Sandbox, sandbox_tool
from polaris.tools.search import search_tool
from polaris.workflow.definition import Kit, Workflow
from polaris.workflow.manager import Workflows
from polaris.workflow.program import program_profile
from polaris.workflow.research import ResearchWorkflow
from polaris.workflow.runs import Runs

logger = logging.getLogger(__name__)


class CannotStart(RuntimeError):
    """The message tells the operator what to do."""


class Service:
    """One per process. The API and the worker share the journal, and so its wake-ups.

    If the worker stops for good (another one took over the database), reading and
    cancelling still work, new runs get a 503 and ``/health`` reports it.
    """

    def __init__(
        self,
        engine: AsyncEngine,
        loop: AgentLoop,
        *,
        budget: Budget | None = None,
        stream_options: StreamOptions | None = None,
        approval_ttl: timedelta = timedelta(hours=24),
        embeddings: EmbeddingGateway | None = None,
        skills: Sequence[Skill] = (),
        mcp: McpHost | None = None,
        sandbox: Sandbox | None = None,
        memory: MemoryOptions | None = None,
        workflows: Sequence[Workflow] = (),
    ):
        workflows = [ResearchWorkflow(), *workflows]
        self._engine = engine
        self.broadcaster = Broadcaster()
        self.journal = Journal(engine, self.broadcaster.notify, approval_ttl=approval_ttl)
        self.rules = Rules(engine)
        self.retriever = Retriever(engine, embeddings)
        self.embedding_model = embeddings.model if embeddings else None
        self.skills = tuple(skills)
        self.citations = Citations(engine)
        self.notes = Notes(engine)
        tools: list[Tool[Any]] = [
            search_tool(self.retriever),
            read_tool(ToolResults(engine)),
            note_tool(self.notes),
        ]
        if skills:
            tools.append(skill_tool(skills))
        if sandbox:
            tools.append(sandbox_tool(sandbox))
        self.mcp = mcp
        if mcp:
            tools.extend(mcp.tools)
        self.episodes = Episodes(engine)
        self.facts = Facts(engine, embeddings)
        self._curator: Curator | None = None
        recall: Recall | None = None
        hooks = loop.hooks.copy()
        if memory:
            writer = Writer(loop.gateway)
            archiver = Archiver(
                engine,
                self.episodes,
                writer,
                local_day=memory.local_day,
                episode_tokens=min(EPISODE_TOKENS, loop.limits.max_tokens // 2),
            )
            hooks.on_pre_compact("memory", archiver.before_compaction, timeout_s=HOOK_TIMEOUT_S)
            self._curator = Curator(engine, archiver, writer, embeddings, memory)
            tools += memory_tools(engine, self.facts, embeddings, self._curator.wake)
            recall = Recall(self.episodes, self.facts, embeddings, local_day=memory.local_day)
        self._curating: asyncio.Task[None] | None = None
        loop = loop.with_tools(*tools, skills=skill_index(skills), hooks=hooks)
        self.registry = loop.registry
        self.sessions = Sessions(engine, self.journal)
        programs = loop.registry.extended(mcp.program_tools if mcp else ())
        self.worker = Worker(
            engine,
            loop,
            journal=self.journal,
            recall=recall,
            profiles=_profiles(program_profile(programs, hooks), workflows, loop),
        )
        self.stream_options = stream_options or StreamOptions()
        self._budget = budget or Budget()
        self._task: asyncio.Task[None] | None = None
        self.documents = Documents(engine)
        kit = Kit(
            Runs(self.journal, self.broadcaster, self.worker.submit),
            self.documents,
            self.citations,
            sandbox,
        )
        self.workflows = Workflows(engine, workflows, kit, self.worker, self.broadcaster)
        self._ingester = Ingester(self.documents, embeddings) if embeddings else None
        self._ingesting: asyncio.Task[None] | None = None

    async def start(self) -> None:
        """Raises if this process cannot become the worker, so that it does not start."""
        if problem := await schema_problem(self._engine):
            raise CannotStart(problem)
        if self.mcp:
            await self.mcp.start()
        self._task = asyncio.create_task(self.worker.run())
        ready = asyncio.create_task(self.worker.ready.wait())
        try:
            await asyncio.wait({self._task, ready}, return_when=asyncio.FIRST_COMPLETED)
        finally:
            ready.cancel()
        if self._task.done():
            self._task.result()
        self._task.add_done_callback(_log_end)
        if self._ingester:
            self._ingesting = asyncio.create_task(self._ingester.run())
        if self._curator:
            self._curating = asyncio.create_task(self._curator.run())
        await self.workflows.open()

    async def stop(self) -> None:
        self.broadcaster.close()
        await self.workflows.close()  # before the runs that they wait for
        if tasks := {t for t in (self._task, self._ingesting, self._curating) if t}:
            for task in tasks:
                task.cancel()
            await asyncio.wait(tasks)
        if self.mcp:
            await self.mcp.stop()

    @property
    def worker_running(self) -> bool:
        return self._task is not None and not self._task.done()

    @property
    def health(self) -> Literal["ok", "recovering", "worker_stopped"]:
        if not self.worker_running:
            return "worker_stopped"
        return "ok" if self.worker.ready.is_set() else "recovering"

    def require_worker(self) -> None:
        if not self.worker_running:
            raise ApiError(503, "worker_stopped", "This server no longer processes runs.")

    async def start_run(
        self, session_id: UUID, content: str, *, user_id: str, key: str | None
    ) -> UUID:
        run_id, _ = await self.sessions.start_run(
            session_id, content, user_id=user_id, budget=self._budget, idempotency_key=key
        )
        self.worker.submit(run_id)  # also a run that exists already: see Sessions.start_run
        return run_id

    async def close_session(self, session_id: UUID, *, user_id: str) -> SessionRecord:
        closed = await self.sessions.close(session_id, user_id=user_id)
        if self._curator:
            self._curator.wake()
        return closed

    async def forget_fact(self, fact_id: UUID, *, user_id: str) -> None:
        await self.facts.forget(fact_id, user_id=user_id)
        if self._curator:
            self._curator.wake()

    async def recalled(self, run_id: UUID, *, user_id: str) -> list[Memory]:
        await self.journal.get_run(run_id, user_id=user_id)
        return await recalled_by(self._engine, run_id)

    def require_embeddings(self) -> None:
        if self._ingester is None:
            message = "This server has no embedding service, so it cannot take documents."
            raise ApiError(503, "documents_unavailable", message)

    async def add_document(
        self, data: bytes, name: str, *, user_id: str
    ) -> tuple[DocumentRecord, bool]:
        """``name`` as the client gave it. The flag says if there is work to do."""
        assert self._ingester
        added = await self.documents.add(
            data, user_id=user_id, title=name, format=detect(name, data)
        )
        self._ingester.wake()
        return added

    async def decide(
        self,
        run_id: UUID,
        invocation_id: UUID,
        decision: InvocationStatus,
        *,
        user_id: str,
        note: str,
        about: InvocationStatus,
        retries: int = 0,
    ) -> None:
        status = await self.journal.decide(
            run_id,
            invocation_id,
            decision,
            user_id=user_id,
            note=note,
            about=about,
            retries=retries,
        )
        if status is RunStatus.QUEUED:
            self.worker.submit(run_id)


def _profiles(
    program: Profile, workflows: Sequence[Workflow], loop: AgentLoop
) -> dict[str, Profile]:
    """A name counts once: with the profile of another workflow, a run could have tools that it
    must not have."""
    found = {PROGRAM: program}
    for workflow in workflows:
        for name, profile in workflow.profiles(loop).items():
            if name in found or name == CHAT:
                raise ValueError(f"two workflows have a profile {name!r}")
            found[name] = profile
    return found


def _log_end(task: asyncio.Task[None]) -> None:
    if not task.cancelled() and (error := task.exception()):
        logger.critical("the worker stopped; this server takes no more runs", exc_info=error)
