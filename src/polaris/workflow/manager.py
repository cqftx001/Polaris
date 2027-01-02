"""Runs the workflows of users, and carries them over restarts (Plan.md §14.2, T4.2).

A workflow has a row in ``workflows``: whose it is, what it was started with, what it asks and
what the user has answered. LangGraph has the state of the graph. The row is written first and
is what counts; the graph catches up with it. So an answer that was accepted is not lost in a
crash, the same answer sent twice counts once, and at the start of the server it is enough to
go on with every row that has not ended.

Each of them has a driver, a task that lets the graph go on until it stops, and then waits for
what it needs: an answer in the row, or a decision about a run in the journal. Before it waits
it always looks if that is there already (``Runs.decided``).
"""

from __future__ import annotations

import asyncio
import json
import logging
from collections.abc import AsyncGenerator, Mapping, Sequence
from contextlib import AsyncExitStack, nullcontext
from typing import Any
from uuid import UUID, uuid4, uuid5

import psycopg
from pydantic import AwareDatetime, JsonValue
from sqlalchemy import ColumnElement, Select, func, null, select, text, update
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.exc import InterfaceError, OperationalError
from sqlalchemy.exc import TimeoutError as PoolTimeout
from sqlalchemy.ext.asyncio import AsyncConnection, AsyncEngine

from polaris.core._base import DomainModel
from polaris.core.broadcast import Broadcaster
from polaris.core.events import RunStatus
from polaris.core.journal import IdempotencyConflict
from polaris.core.sessions import QueueFull
from polaris.core.text import storable
from polaris.core.worker import Worker
from polaris.db import runs as runs_table
from polaris.db import workflows
from polaris.workflow import graph as graphs
from polaris.workflow.definition import InvalidInput, Kit, Workflow, WorkflowEnded, WorkflowStatus
from polaris.workflow.runs import BY_QUOTA, BY_RUN, GO_ON, POLARIS_NS, STOP, StillRunning

logger = logging.getLogger(__name__)

_FAILURES = 3  # in a row, of the same graph
_OFFLINE = (OperationalError, InterfaceError, PoolTimeout, psycopg.OperationalError)
_OPEN = [status.value for status in WorkflowStatus if not status.ended]
_MAX_PAUSE_S = 30.0
_LEFT_BEHIND = """
    SELECT id::text FROM workflows WHERE result IS NOT NULL AND id::text IN (
        SELECT thread_id FROM checkpoints
        UNION SELECT thread_id FROM checkpoint_blobs
        UNION SELECT thread_id FROM checkpoint_writes
    )
"""


def keyed_workflow_id(user_id: str, key: str) -> UUID:
    return uuid5(POLARIS_NS, json.dumps(["workflow", user_id, key]))


class WorkflowNotFound(LookupError):
    pass


class AnswerConflict(Exception):
    """The workflow does not wait for this answer."""


class Answer(DomainModel):
    given: JsonValue  # as it came, to know the same request again
    value: JsonValue  # as the node gets it


class WorkflowRecord(DomainModel):
    id: UUID
    user_id: str
    name: str
    input: dict[str, JsonValue]
    status: WorkflowStatus
    reason: str | None
    cancel_requested: bool
    # What it asks now. Those that begin with BY_RUN are answered by a decision about the run.
    questions: list[dict[str, JsonValue]]
    answers: dict[str, Answer]  # by what they are about
    result: dict[str, JsonValue] | None  # the last view, once it has ended
    created_at: AwareDatetime
    updated_at: AwareDatetime


class Workflows:
    def __init__(
        self,
        engine: AsyncEngine,
        definitions: Sequence[Workflow],
        kit: Kit,
        worker: Worker,
        broadcaster: Broadcaster,
        *,
        backlog: int | None = None,
        poll_s: float = 5.0,
        pause_s: float = 1.0,
    ):
        self._engine = engine
        self._backlog = backlog
        self._definitions = {definition.name: definition for definition in definitions}
        if len(self._definitions) < len(definitions):
            raise ValueError("two workflows have the same name")
        self._kit = kit
        self._worker = worker
        self._broadcaster = broadcaster
        self._poll_s = poll_s
        self._pause_s = pause_s  # after an error, longer each time
        self._graphs: dict[str, graphs.Graph] = {}
        self._drivers: dict[UUID, asyncio.Task[None]] = {}
        self._ending: set[UUID] = set()  # these drivers must not be interrupted any more
        self._sweeper: asyncio.Task[None] | None = None
        self._resources = AsyncExitStack()
        self._closed = False

    @property
    def names(self) -> list[str]:
        return sorted(self._definitions)

    # --- start and stop ---

    async def open(self) -> None:
        """Goes on with all workflows that have not ended. Those that this server does not know
        any more fail."""
        url = self._engine.url.set(drivername="postgresql")
        self._saver = await self._resources.enter_async_context(
            graphs.checkpointer(url.render_as_string(hide_password=False))
        )
        for name, definition in self._definitions.items():
            self._graphs[name] = definition.graph(self._kit).compile(checkpointer=self._saver)
        async with self._engine.connect() as conn:
            # The process died between the end of a workflow and the removal of its state.
            old = (await conn.execute(text(_LEFT_BEHIND))).scalars().all()
        for thread in old:
            await self._saver.adelete_thread(thread)
        self._closed = False
        self._sweeper = asyncio.create_task(self._sweep())

    async def close(self) -> None:
        """They stay as they are, and go on after the next start."""
        await self.stop_driving()
        await self._resources.aclose()
        self._graphs.clear()
        self._sweeper = None

    async def stop_driving(self) -> None:
        drivers = self.stop_now()
        if drivers:
            await asyncio.wait(drivers)

    def stop_now(self) -> set[asyncio.Task[None]]:
        """On loss of the coordinator connection, stop advancing checkpoints."""
        self._closed = True
        drivers = {*self._drivers.values(), *([self._sweeper] if self._sweeper else [])}
        for driver in drivers:
            driver.cancel()
        return drivers

    # --- for users ---

    async def start(
        self,
        name: str,
        given: Mapping[str, JsonValue],
        *,
        user_id: str,
        key: str | None = None,
        transaction: AsyncConnection | None = None,
    ) -> UUID:
        """With the same ``key`` it is the same workflow. Raises InvalidInput."""
        given = storable(dict(given))
        workflow_id = keyed_workflow_id(user_id, key) if key else uuid4()

        async def existing() -> WorkflowRecord:
            if transaction is not None:
                return await _read(transaction, _one(workflow_id, user_id))
            return await self.get(workflow_id, user_id=user_id)

        try:
            stored = await existing()
        except WorkflowNotFound:
            # So that a wrong input is an answer to the request, and not a failed workflow.
            await self._definitions[name].begin(
                given, thread=str(workflow_id), user_id=user_id, kit=self._kit
            )
            context = nullcontext(transaction) if transaction is not None else self._engine.begin()
            async with context as conn:
                if self._backlog is not None:
                    await conn.execute(select(func.pg_advisory_xact_lock(8402176)))
                    already = select(workflows.c.id).where(workflows.c.id == workflow_id)
                    count = (
                        select(func.count())
                        .select_from(workflows)
                        .where(workflows.c.status == WorkflowStatus.RUNNING)
                    )
                    if (
                        not await conn.scalar(already)
                        and (await conn.execute(count)).scalar_one() >= self._backlog
                    ):
                        raise QueueFull from None
                await conn.execute(
                    insert(workflows)
                    .values(id=workflow_id, user_id=user_id, name=name, input=given)
                    .on_conflict_do_nothing()
                )
            stored = await existing()
        if (stored.name, stored.input) != (name, given):
            raise IdempotencyConflict(f"workflow {workflow_id} was started with something else")
        if transaction is None:
            self.submit(workflow_id)
        return workflow_id

    def submit(self, workflow_id: UUID) -> None:
        """Wake the driver only after the transaction that created its row committed."""
        self._drive(workflow_id)

    async def get(self, workflow_id: UUID, *, user_id: str) -> WorkflowRecord:
        async with self._engine.connect() as conn:
            return await _read(conn, _one(workflow_id, user_id))

    async def list_recent(
        self, *, user_id: str, limit: int, offset: int = 0, name: str | None = None
    ) -> list[WorkflowRecord]:
        """Newest first. ``name``: only those of this kind."""
        query = (
            select(workflows)
            .where(workflows.c.user_id == user_id)
            .order_by(workflows.c.created_at.desc(), workflows.c.id)
        )
        if name is not None:
            query = query.where(workflows.c.name == name)
        async with self._engine.connect() as conn:
            rows = (await conn.execute(query.limit(limit).offset(offset))).mappings().all()
        return [WorkflowRecord(**row) for row in rows]

    async def view(self, record: WorkflowRecord) -> dict[str, JsonValue]:
        if record.result is not None:
            return record.result
        if record.name not in self._graphs:
            return {}
        snapshot = await self._graphs[record.name].aget_state(graphs.config_for(str(record.id)))
        if not snapshot.values:  # it may have ended since the record was read
            async with self._engine.connect() as conn:
                record = await _read(conn, select(workflows).where(workflows.c.id == record.id))
            if record.result is not None:
                return record.result
        try:
            return self._definitions[record.name].view(snapshot.values)
        except Exception as error:
            if not record.status.ended:
                raise
            # It ended without a view, see ``_end``. A later version may be able to show it.
            logger.error("workflow %s cannot be shown: %s", record.id, _kind(error))
            return {}

    async def title(self, record: WorkflowRecord) -> str | None:
        """What it is about, for a list, if its view has a title."""
        try:
            return title_of(await self.view(record))
        except _OFFLINE:
            raise
        except Exception as error:  # one that cannot be shown must not hide the others
            logger.error("workflow %s cannot be shown: %s", record.id, _kind(error))
            return None

    async def answer(
        self, workflow_id: UUID, about: str, answer: JsonValue, *, user_id: str
    ) -> None:
        """The first answer to a question counts. The same one again changes nothing."""
        async with self._engine.begin() as conn:
            record = await _read(conn, _one(workflow_id, user_id).with_for_update())
            definition = self._definitions.get(record.name)
            question = next((q for q in record.questions if q["about"] == about), None)
            if about in record.answers:
                if record.answers[about].given != storable(answer):
                    raise AnswerConflict("this question has another answer already")
                self._drive(workflow_id)  # the first request may have died before it did this
                return
            if record.cancel_requested:
                raise AnswerConflict("the workflow is being cancelled")
            if definition is None or question is None or about.startswith(BY_RUN):
                raise AnswerConflict("the workflow does not wait for this answer")
            left = [other for other in record.questions if other["about"] != about]
            if about.startswith(BY_QUOTA):  # asked by ``Runs``, so no workflow knows it
                if answer not in (GO_ON, STOP):
                    raise InvalidInput(f"Answer one of: {GO_ON}, {STOP}.")
                checked: JsonValue = answer
            else:
                checked = definition.check(question, answer)
            found = Answer(given=storable(answer), value=storable(checked))
            await _change(
                conn,
                workflow_id,
                answers={
                    name: kept.model_dump(mode="json")
                    for name, kept in {**record.answers, about: found}.items()
                },
                questions=left,
                status=WorkflowStatus.WAITING if left else WorkflowStatus.RUNNING,
            )
        self._broadcaster.notify(workflow_id)  # also those who watch it
        self._drive(workflow_id)

    async def cancel(self, workflow_id: UUID, *, user_id: str) -> None:
        """Harmless if it has ended. A call that has begun still finishes, also if it records a
        score."""
        async with self._engine.begin() as conn:
            record = await _read(conn, _one(workflow_id, user_id).with_for_update())
            if record.status.ended:
                return
            await _change(conn, workflow_id, cancel_requested=True)
            # Those that are still queued must not begin between this commit and ``_end``, also
            # if the server dies now.
            await conn.execute(
                update(runs_table).where(*_working(record)).values(cancel_requested=True)
            )
        # The driver may be in the middle of the graph. The next one then finds the request.
        if (driver := self._drivers.get(workflow_id)) and workflow_id not in self._ending:
            driver.cancel()
        else:
            self._drive(workflow_id)

    async def watch(
        self, workflow_id: UUID, *, user_id: str, poll_s: float = 2.0
    ) -> AsyncGenerator[tuple[WorkflowRecord, dict[str, JsonValue]] | None, None]:
        """What there is to see, now and whenever it changes, until it has ended. None: nothing
        new, so that the caller can keep a connection alive."""
        last: Any = None
        with self._broadcaster.reading(workflow_id) as wake:
            while not self._broadcaster.closing:
                wake.clear()
                record = await self.get(workflow_id, user_id=user_id)
                view = await self.view(record)
                now = (record.status, record.questions, view)
                yield (record, view) if now != last else None
                last = now
                if record.status.ended:
                    return
                try:
                    async with asyncio.timeout(poll_s):  # the graph itself wakes nobody
                        await wake.wait()
                except TimeoutError:
                    pass

    # --- the drivers ---

    def _drive(self, workflow_id: UUID) -> None:
        """Harmless if there is one: it reads the row again."""
        if self._closed:
            return
        if workflow_id in self._drivers:
            self._broadcaster.notify(workflow_id)
            return
        driver = asyncio.create_task(self._work(workflow_id))
        self._drivers[workflow_id] = driver

        def ended(task: asyncio.Task[None]) -> None:
            del self._drivers[workflow_id]
            self._ending.discard(workflow_id)
            if task.cancelled():
                self._drive(workflow_id)

        driver.add_done_callback(ended)

    async def _sweep(self) -> None:
        """At the start, and then now and again: a request can die between its commit and the
        moment when it would have started a driver."""
        query = select(workflows.c.id).where(workflows.c.status.in_(_OPEN))
        while True:
            try:
                async with self._engine.connect() as conn:
                    found = (await conn.execute(query)).scalars().all()
                for workflow_id in found:
                    if workflow_id not in self._drivers:
                        self._drive(workflow_id)
            except _OFFLINE as error:
                logger.warning("cannot look for workflows: %s", _kind(error))
            await asyncio.sleep(self._poll_s)

    async def _work(self, workflow_id: UUID) -> None:
        # None: nobody knows where the graph is, as after a crash or an error.
        stopped: dict[str, Any] | None = None
        ending: tuple[WorkflowStatus, str | None] | None = None
        failures = 0
        pause = self._pause_s
        query = select(workflows).where(workflows.c.id == workflow_id)
        with self._broadcaster.reading(workflow_id) as wake:
            while True:
                try:
                    await self._worker.ready.wait()
                    wake.clear()  # before reading, so an answer after it wakes us again
                    async with self._engine.connect() as conn:
                        record = await _read(conn, query)
                    if record.status.ended:
                        return
                    if ending is None and record.cancel_requested:
                        ending = WorkflowStatus.ABORTED, "cancelled"
                    elif ending is None and record.name not in self._graphs:
                        ending = WorkflowStatus.FAILED, "unknown_workflow"
                    if ending:
                        self._ending.add(workflow_id)
                        # Rather without its view than never.
                        await self._end(record, *ending, bare=failures >= 2 * _FAILURES)
                        return
                    before = stopped
                    stopped = await self._go_on(record, stopped, wake)
                    if "__interrupt__" not in stopped:
                        ending = WorkflowStatus(stopped["outcome"]), stopped.get("reason")
                    if before is not None:  # otherwise it is only back where it was
                        failures, pause = 0, self._pause_s
                    continue
                except WorkflowEnded as ended:
                    ending = ended.status, ended.reason
                    continue
                except StillRunning:
                    stopped = None
                    continue
                except _OFFLINE as error:
                    logger.warning("workflow %s: no database (%s)", workflow_id, _kind(error))
                except Exception as error:
                    # Without its text, which can quote messages.
                    failures += 1
                    logger.error("workflow %s failed: %s", workflow_id, _kind(error))
                    if failures >= _FAILURES and ending is None:
                        ending = WorkflowStatus.FAILED, "internal_error"
                stopped = None
                await asyncio.sleep(pause)
                pause = min(2 * pause, _MAX_PAUSE_S)

    async def _go_on(
        self, record: WorkflowRecord, stopped: dict[str, Any] | None, wake: asyncio.Event
    ) -> dict[str, Any]:
        """One step: until the graph stops the next time, or something it waits for is there."""
        graph, thread = self._graphs[record.name], str(record.id)
        if stopped is None:
            snapshot = await graph.aget_state(graphs.config_for(thread))
            # "input": it died before the first step, and LangGraph would start without the state.
            if not snapshot.metadata or snapshot.metadata.get("source") == "input":
                state = await self._definitions[record.name].begin(
                    record.input, thread=thread, user_id=record.user_id, kit=self._kit
                )
                await graphs.start(graph, thread, state)
            # Not "next": it leaves out the nodes whose results are stored already. If it died
            # between those and the checkpoint after them, "next" is empty as at the end.
            elif snapshot.tasks:
                await graphs.go_on(graph, thread)
            return await self._stopped(graph, thread)
        questions = [storable(question.value) for question in stopped["__interrupt__"]]
        answers: dict[str, Any] = {
            question["about"]: record.answers[question["about"]].value
            for question in questions
            if question["about"] in record.answers
        }
        answers |= await self._kit.runs.decided(stopped)
        left = [question for question in questions if question["about"] not in answers]
        status = WorkflowStatus.RUNNING if answers and not left else WorkflowStatus.WAITING
        if (record.questions, record.status) != (left, status):
            async with self._engine.begin() as conn:
                now = await _read(
                    conn, select(workflows).where(workflows.c.id == record.id).with_for_update()
                )
                # Ended: by another server, if this one was asleep and has lost the database.
                if now.status.ended or now.answers != record.answers or now.cancel_requested:
                    return stopped  # look again
                await _change(conn, record.id, questions=left, status=status)
            self._broadcaster.notify(record.id)
        if answers:
            await graphs.resume(graph, thread, answers)
            return await self._stopped(graph, thread)
        await self._wait(questions, wake)
        return stopped

    async def _stopped(self, graph: graphs.Graph, thread: str) -> dict[str, Any]:
        """With all questions. What the graph returns has only those of its last step."""
        snapshot = await graph.aget_state(graphs.config_for(thread))
        values = dict(snapshot.values)
        if not snapshot.tasks:  # and not "next", see above
            return values
        if not snapshot.interrupts:
            raise RuntimeError("the graph stopped without a question")
        return {**values, "__interrupt__": snapshot.interrupts}

    async def _wait(self, questions: Sequence[Mapping[str, Any]], wake: asyncio.Event) -> None:
        """For an answer, or a change of a run that is asked about."""
        runs = {UUID(q["run_id"]) for q in questions if q["about"].startswith(BY_RUN)}
        async with AsyncExitStack() as stack:
            events = [wake]
            events += [stack.enter_context(self._broadcaster.reading(run)) for run in runs]
            waits = [asyncio.create_task(event.wait()) for event in events]
            try:
                # With a limit: the decision may have come just before we listened, or the
                # request with the answer may have died before it could wake us.
                await asyncio.wait(waits, timeout=self._poll_s, return_when=asyncio.FIRST_COMPLETED)
            finally:
                for task in waits:
                    task.cancel()

    async def _end(
        self, record: WorkflowRecord, status: WorkflowStatus, reason: str | None, *, bare: bool
    ) -> None:
        """With the runs that still work for it. The graph is not needed any more, unless the end
        is ``bare``: then it has the only copy of the results."""
        thread = str(record.id)
        query = select(runs_table.c.id).where(*_working(record))
        async with self._engine.connect() as conn:
            working = (await conn.execute(query)).scalars().all()
        for run_id in working:
            await self._worker.cancel(run_id, user_id=record.user_id)
        result = null() if bare else storable(await self.view(record))
        async with self._engine.begin() as conn:
            query = select(workflows).where(workflows.c.id == record.id).with_for_update()
            now = await _read(conn, query)
            if now.status.ended:
                return  # see ``_go_on``. The other one has its result and has removed its state
            if now.cancel_requested:
                status, reason = WorkflowStatus.ABORTED, "cancelled"  # it was accepted
            await _change(
                conn, record.id, status=status, reason=reason, questions=[], result=result
            )
        logger.info("workflow %s (%s) is %s", record.id, record.name, status)
        self._broadcaster.notify(record.id)
        if bare:
            return
        try:
            await self._saver.adelete_thread(thread)
        except psycopg.Error as error:
            logger.warning("the state of workflow %s was not removed: %s", thread, _kind(error))


def title_of(view: Mapping[str, JsonValue]) -> str | None:
    title = view.get("title")
    return title if isinstance(title, str) and title else None


def _kind(error: BaseException) -> str:
    return type(error).__name__


def _working(record: WorkflowRecord) -> list[ColumnElement[bool]]:
    """Its runs that have not ended."""
    return [
        runs_table.c.parent_ref.startswith(f"{record.id}:", autoescape=True),
        runs_table.c.user_id == record.user_id,
        runs_table.c.status.not_in([s.value for s in RunStatus if s.terminal]),
    ]


def _one(workflow_id: UUID, user_id: str) -> Select[Any]:
    """Another user's workflow looks as if it did not exist."""
    return select(workflows).where(workflows.c.id == workflow_id, workflows.c.user_id == user_id)


async def _read(conn: AsyncConnection, query: Select[Any]) -> WorkflowRecord:
    row = (await conn.execute(query)).mappings().first()
    if row is None:
        raise WorkflowNotFound("the workflow does not exist")
    return WorkflowRecord(**row)


async def _change(conn: AsyncConnection, workflow_id: UUID, **values: Any) -> None:
    await conn.execute(
        update(workflows)
        .where(workflows.c.id == workflow_id)
        .values(updated_at=func.now(), **values)
    )
