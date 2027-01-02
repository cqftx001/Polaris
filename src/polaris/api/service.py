"""What the routes work with, and its start and stop."""

from __future__ import annotations

import asyncio
import logging
from collections.abc import AsyncIterator, Callable, Sequence
from contextlib import asynccontextmanager
from datetime import datetime, timedelta
from typing import Any, Literal
from uuid import UUID

from sqlalchemy import insert, select
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.ext.asyncio import AsyncEngine

from polaris.agents.research import research_agent
from polaris.api.errors import ApiError, FactChanged
from polaris.api.sse import StreamOptions
from polaris.core.agents import Agents
from polaris.core.broadcast import Broadcaster
from polaris.core.budget import Budget
from polaris.core.events import InvocationStatus, RunStatus
from polaris.core.journal import IdempotencyConflict, Journal, content_hash
from polaris.core.loop import AgentLoop
from polaris.core.profiles import CHAT, PROGRAM, Profile
from polaris.core.quota import Quota, QuotaOptions
from polaris.core.scheduler import PoolOptions
from polaris.core.sessions import SessionNotFound, SessionRecord, Sessions, keyed_run_id
from polaris.core.text import storable
from polaris.core.worker import Worker
from polaris.db import ask_requests, schema_problem, sessions
from polaris.db import runs as run_rows
from polaris.db import workflows as workflow_rows
from polaris.ext.mcp_host.host import McpHost
from polaris.ext.skills import Skill, skill_index, skill_tool
from polaris.memory.archive import EPISODE_TOKENS, HOOK_TIMEOUT_S, Archiver
from polaris.memory.curator import Curator, MemoryOptions
from polaris.memory.episodes import Episodes
from polaris.memory.facts import Change, Fact, FactNotFound, Facts, Outcome
from polaris.memory.kinds import FactKind
from polaris.memory.lookup import lookup_tools
from polaris.memory.recall import Memory, Recall, quick_vector, recalled_by
from polaris.memory.tools import memory_tools
from polaris.memory.writing import Writer
from polaris.model.embedding import EmbeddingGateway
from polaris.model.types import CallPurpose
from polaris.rag.citations import Citations
from polaris.rag.documents import DocumentRecord, Documents
from polaris.rag.ingest import Ingester
from polaris.rag.parsing import detect
from polaris.rag.refine import Refinements
from polaris.rag.retrieve import Retriever
from polaris.rag.status import ALL, Collection
from polaris.security.rules import Rules
from polaris.skills.learner import SHARE, Shelf, SkillLearner, SkillOptions
from polaris.skills.material import Material
from polaris.skills.store import Decision, SkillStore, SkillVersion
from polaris.skills.trial import TRIAL, Trials, setup_of, simulated
from polaris.tools.notes import Notes, note_tool
from polaris.tools.registry import Tool
from polaris.tools.results import ToolResults, read_tool
from polaris.tools.sandbox import Sandbox, sandbox_tool
from polaris.tools.search import search_tool
from polaris.workflow.definition import Kit, Workflow
from polaris.workflow.manager import Workflows, keyed_workflow_id
from polaris.workflow.program import program_profile
from polaris.workflow.research import ResearchWorkflow, route_question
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
        refinements: Refinements | None = None,
        pool: PoolOptions | None = None,
        quota: QuotaOptions | None = None,
        skill_learning: SkillOptions | None = None,
        agents: bool = False,
        local_time: Callable[[datetime], datetime] | None = None,
    ):
        workflows = [ResearchWorkflow(), *workflows]
        self._engine = engine
        self.quota = Quota(engine, quota, loop.pricing)
        loop = loop.metered(self.quota)  # before anything takes its gateway
        self.broadcaster = Broadcaster()
        self.journal = Journal(engine, self.broadcaster.notify, approval_ttl=approval_ttl)
        self.rules = Rules(engine)
        self.retriever = Retriever(engine, embeddings, refinements=refinements)
        self.embedding_model = embeddings.model if embeddings else None
        self.skills = tuple(skills)
        self.citations = Citations(engine)
        self.notes = Notes(engine)
        tools: list[Tool[Any]] = [
            search_tool(self.retriever, ALL),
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
        self._embeddings = embeddings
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
            tools += lookup_tools(self.episodes, self.facts, embeddings, memory)
            recall = Recall(
                self.episodes, self.facts, embeddings, local_day=memory.local_day, overview=True
            )
        self._curating: asyncio.Task[None] | None = None
        loop = loop.with_tools(*tools, skills=skill_index(skills), hooks=hooks)
        self.sessions = Sessions(engine, self.journal)
        programs = loop.registry.extended(mcp.program_tools if mcp else ())
        self.learned_skills = SkillStore(engine)  # those that are active stay so without learning
        profiles = _profiles(program_profile(programs, hooks), workflows, loop)
        trial_loop = loop.for_trials(simulated, SHARE)
        profiles[TRIAL] = lambda given: trial_loop
        # Only a conversation gets the tools, so neither a trial nor a workflow was built with them.
        # The agents themselves are always there, for what was handed over before a restart.
        self.agents = Agents(engine, self.journal, [research_agent(self.retriever)])
        profiles.update(self.agents.profiles(loop))
        chat = loop.with_tools(*self.agents.tools) if agents else loop
        self.registry = chat.registry
        self._pool = pool
        self.worker = Worker(
            engine,
            chat,
            pool=pool,
            pool_lifespan=self._pool_lifespan,
            holder=self.quota.holder,
            journal=self.journal,
            recall=recall,
            profiles=profiles,
            equip=Shelf(self.learned_skills, self.skills).equip,
            agents=self.agents,
            local_time=local_time,
        )
        self.stream_options = stream_options or StreamOptions()
        self._budget = budget or Budget()
        self._task: asyncio.Task[None] | None = None
        self.documents = Documents(engine)
        runs = Runs(self.journal, self.broadcaster, self.worker.submit, poll_s=0.3 if pool else 5.0)
        kit = Kit(
            runs,
            self.documents,
            self.citations,
            sandbox,
        )
        self.workflows = Workflows(
            engine,
            workflows,
            kit,
            self.worker,
            self.broadcaster,
            backlog=pool.backlog if pool else None,
        )
        self.skill_material = Material(engine)
        self._learner: SkillLearner | None = None
        if skill_learning:
            asker = Writer(loop.gateway, CallPurpose.SKILL, SHARE, loop.limits.max_tokens)
            self.skill_material = Material(engine, skill_learning.idle_after)
            self._learner = SkillLearner(
                self.skill_material,
                self.learned_skills,
                Trials(runs, self.journal, self.learned_skills, asker, self._cancel),
                asker,
                self.quota,
                skill_learning,
                shipped=self.skills,
                tools=trial_loop.registry,
                setup=setup_of(trial_loop, self.skills),
                rules=self.rules,
            )
        self._learning: asyncio.Task[None] | None = None
        self._ingester = Ingester(self.documents, embeddings) if embeddings else None
        self._ingesting: asyncio.Task[None] | None = None
        self._reaping: asyncio.Task[None] | None = None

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
        self._task.add_done_callback(self._worker_ended)
        if not self._pool:
            await self.quota.give_up_lost()
            await self._open_coordinator()

    async def _open_coordinator(self) -> None:
        if self._ingester:
            self._ingesting = asyncio.create_task(self._ingester.run())
        if self._curator:
            self._curating = asyncio.create_task(self._curator.run())
        if self._learner:
            self._learning = asyncio.create_task(self._learner.run())
        await self.workflows.open()

    @asynccontextmanager
    async def _pool_lifespan(self) -> AsyncIterator[None]:
        # Runs inside the lock monitor, once per connection, including reconnects.
        assert self._pool
        await self.quota.give_up_lost()
        if self._pool.role == "worker":
            yield
            return
        try:
            await self._open_coordinator()
            self._reaping = asyncio.create_task(self._reap())
            yield
        finally:
            self.workflows.stop_now()
            tasks = self._background()
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            await self.workflows.close()

    async def _reap(self, interval: float = 30.0) -> None:
        while True:
            await asyncio.sleep(interval)
            try:
                await self.quota.give_up_lost()
            except (SQLAlchemyError, OSError):
                logger.warning("could not settle lost reservations, will retry")

    async def wait_for_worker(self) -> None:
        assert self._task is not None
        await self._task

    def _background(self) -> set[asyncio.Task[None]]:
        background = (self._ingesting, self._curating, self._reaping, self._learning)
        return {t for t in background if t}

    async def stop(self) -> None:
        self.broadcaster.close()
        tasks = set[asyncio.Task[None]]()
        if not self._pool:
            await self.workflows.close()
            tasks = self._background()
        if self._task:
            tasks.add(self._task)
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        if self.mcp:
            await self.mcp.stop()

    def _worker_ended(self, task: asyncio.Task[None]) -> None:
        _log_end(task)
        if not self._pool:
            for other in self._background():
                other.cancel()

    @property
    def coordinator_failed(self) -> bool:
        return self._pool is not None and self._pool.role == "api" and not self.worker_running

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
        if self._pool and not self.worker.ready.is_set():
            raise ApiError(503, "recovering", "The worker is reconnecting. Retry shortly.")

    async def ask(
        self, session_id: UUID, content: str, mode: str, *, user_id: str, key: str | None
    ) -> tuple[str, UUID]:
        """Serialize both destinations on the same session, before deciding the route."""
        question = storable(content)
        workflow_key = f"ask/{session_id}/{key}" if key else None
        async with self._engine.begin() as conn:
            session = (
                select(sessions.c.id)
                .where(sessions.c.id == session_id, sessions.c.user_id == user_id)
                .with_for_update(key_share=True)
            )
            if await conn.scalar(session) is None:
                raise SessionNotFound(f"session {session_id} does not exist")
            route: str | None = None
            if key and workflow_key:
                saved = select(ask_requests).where(
                    ask_requests.c.session_id == session_id,
                    ask_requests.c.user_id == user_id,
                    ask_requests.c.key_hash == content_hash(key),
                )
                previous = (await conn.execute(saved)).first()
                if previous:
                    if (previous.question_hash, previous.mode) != (content_hash(question), mode):
                        raise IdempotencyConflict("the key was used for another question or mode")
                    return previous.route, previous.target_id

                # A request accepted before the routing table existed still has a
                # deterministic target. Detect it before switching destinations.
                chat = await conn.scalar(
                    select(run_rows.c.id).where(
                        run_rows.c.id == keyed_run_id(user_id, session_id, key)
                    )
                )
                report = await conn.scalar(
                    select(workflow_rows.c.input).where(
                        workflow_rows.c.id == keyed_workflow_id(user_id, workflow_key)
                    )
                )
                if chat and report is not None:
                    raise IdempotencyConflict("ambiguous legacy request")
                if chat or report is not None:
                    route = "chat" if chat else report.get("mode")
                    if not route or mode not in ("auto", route):
                        raise IdempotencyConflict("the key was used for another mode")

            route = route or (route_question(question) if mode == "auto" else mode)
            if route == "chat":
                target, _ = await self.sessions.start_run(
                    session_id,
                    question,
                    user_id=user_id,
                    budget=self._budget,
                    idempotency_key=key,
                    backlog=self._pool.backlog if self._pool else None,
                    transaction=conn,
                )
            else:
                target = await self.workflows.start(
                    "research",
                    {"question": question, "mode": route},
                    user_id=user_id,
                    key=workflow_key,
                    transaction=conn,
                )
            if key:
                await conn.execute(
                    insert(ask_requests).values(
                        session_id=session_id,
                        user_id=user_id,
                        key_hash=content_hash(key),
                        question_hash=content_hash(question),
                        mode=mode,
                        route=route,
                        target_id=target,
                    )
                )
        if route == "chat":
            self.worker.submit(target)
        else:
            self.workflows.submit(target)
        return route, target

    async def start_run(
        self, session_id: UUID, content: str, *, user_id: str, key: str | None
    ) -> UUID:
        run_id, _ = await self.sessions.start_run(
            session_id,
            content,
            user_id=user_id,
            budget=self._budget,
            idempotency_key=key,
            backlog=self._pool.backlog if self._pool else None,
        )
        self.worker.submit(run_id)  # also a run that exists already: see Sessions.start_run
        return run_id

    async def close_session(self, session_id: UUID, *, user_id: str) -> SessionRecord:
        closed = await self.sessions.close(session_id, user_id=user_id)
        if self._curator:
            self._curator.wake()
        if self._learner:
            self._learner.wake()
        return closed

    async def _cancel(self, run_id: UUID, user_id: str) -> None:
        await self.worker.cancel(run_id, user_id=user_id)

    @property
    def learns_skills(self) -> bool:
        return self._learner is not None

    async def decide_skill(
        self, version_id: UUID, decision: Decision, *, user_id: str
    ) -> SkillVersion:
        return await self.learned_skills.decide(
            version_id, decision, user_id=user_id, shipped=self.skills
        )

    async def add_fact(self, content: str, kind: FactKind, *, user_id: str) -> tuple[Fact, bool]:
        """The flag says if it is new."""
        vector = await quick_vector(self._embeddings, content)
        change = await self.facts.add(
            content,
            user_id=user_id,
            kind=kind,
            embedding=vector,
            explicit=True,
            tainted=False,
            by_hand=True,
        )
        assert change.fact  # nothing keeps the user from it
        return change.fact, change.outcome is Outcome.ADDED

    async def edit_fact(
        self, fact_id: UUID, content: str | None, kind: FactKind | None, *, user_id: str
    ) -> Fact:
        old = await self.facts.get(fact_id, user_id=user_id)  # a version never changes
        text = old.content if content is None else content
        vector = await quick_vector(self._embeddings, text)
        change = await self.facts.edit(
            fact_id, text, user_id=user_id, kind=kind or old.kind, embedding=vector
        )
        return await self._changed(fact_id, change, user_id)

    async def pin_fact(self, fact_id: UUID, pinned: bool, *, user_id: str) -> Fact:
        change = await (self.facts.pin if pinned else self.facts.unpin)(fact_id, user_id=user_id)
        return await self._changed(fact_id, change, user_id)

    async def _changed(self, fact_id: UUID, change: Change, user_id: str) -> Fact:
        """Raises FactChanged if something else has taken the place of the fact meanwhile."""
        if change.fact:
            return change.fact
        if now := await self.facts.newest(fact_id, user_id=user_id):
            raise FactChanged(now)
        raise FactNotFound(f"fact {fact_id} does not hold any more")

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
        self, data: bytes, name: str, *, user_id: str, collection: Collection | None = None
    ) -> tuple[DocumentRecord, bool]:
        """``name`` as the client gave it. The flag says if there is work to do."""
        assert self._ingester
        added = await self.documents.add(
            data,
            user_id=user_id,
            title=name,
            format=detect(name, data),
            collection=collection,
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
