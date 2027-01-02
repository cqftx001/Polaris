"""The worker: runs queued runs and continues interrupted ones.

Pool mode runs postgres-backed consumers under shared locks. A second lock keeps the
workflow driver and background services on a single API node. The default solo mode
below excludes pool members.

In solo mode there may be only one worker per database. It has no leases: at startup it takes every
RUNNING run for one that a dead worker left behind. Three things keep two workers from
running the same run:

1. A PostgreSQL advisory lock. It is lost if its connection breaks, even though the
   process lives on. The worker then stops its runs at once, before anything else.
2. A worker that takes the lock waits until any other must have noticed the loss.
3. Every holder of the lock gets a higher epoch. Claiming a run stores the epoch, and
   the journal rejects writes with an older one. A tool only starts after such a write,
   so an old worker cannot start a tool in a run that has been taken over.

What remains possible: a tool that is already running cannot be recalled. If its worker
loses the lock, the tool is cancelled, but a request it has sent may still take effect.
The new worker treats that call like any interrupted one. If the old process also
is frozen or its event loop blocked, a repeatable tool can run in both at the same time;
its idempotency key has to cope with that.
"""

from __future__ import annotations

import asyncio
import logging
import time
from collections import Counter
from collections.abc import Callable, Mapping
from contextlib import AbstractAsyncContextManager, nullcontext
from dataclasses import dataclass, replace
from datetime import datetime
from functools import partial
from typing import Any, Protocol
from uuid import UUID

import psycopg
from sqlalchemy import select, text, update
from sqlalchemy.exc import InterfaceError, OperationalError, SQLAlchemyError
from sqlalchemy.exc import TimeoutError as PoolTimeout
from sqlalchemy.ext.asyncio import AsyncConnection, AsyncEngine

from polaris.context.builder import RunInput
from polaris.core.agents import Agents
from polaris.core.events import RunStatus
from polaris.core.ids import invocation_id
from polaris.core.journal import Journal, JournalError, RunNotFound, RunRecord, StaleWorker
from polaris.core.loop import AgentLoop, Progress, StopReason
from polaris.core.profiles import AGENT_PREFIX, CHAT, Profile
from polaris.core.scheduler import SUSPECT_AFTER, Claim, PoolOptions, Scheduler
from polaris.db import worker_state
from polaris.observability import logs, tracing
from polaris.rag.citations import Citations
from polaris.tools.registry import ToolRegistry

logger = logging.getLogger(__name__)

_WORKER_LOCK = 0x506F6C61726973  # "Polaris"; advisory locks are per database

# The holder checks its lock every LOCK_CHECK_S and waits as long for the answer, so it
# notices a loss after at most 2 * LOCK_CHECK_S. A successor waits for one more, which
# leaves the old worker that time to cancel its runs.
LOCK_CHECK_S = 1.0
_TAKEOVER_CHECKS = 3

_RECALL_TIMEOUT_S = 5.0
_RECALLS = 2  # the user may forget something just then

_OFFLINE = (OperationalError, InterfaceError, PoolTimeout, psycopg.OperationalError, OSError)


class WorkerAlreadyRunning(RuntimeError):
    pass


class _LockLost(Exception):
    pass


class _Queue:
    """Runs that wait, in order and each only once, so that a scan can add what is missing."""

    def __init__(self) -> None:
        self._ids: dict[UUID, None] = {}
        self._filled = asyncio.Event()

    def __contains__(self, run_id: UUID) -> bool:
        return run_id in self._ids

    def __len__(self) -> int:
        return len(self._ids)

    def put(self, run_id: UUID) -> None:
        self._ids.setdefault(run_id)
        self._filled.set()

    async def filled(self) -> None:
        while not self._ids:
            self._filled.clear()
            await self._filled.wait()

    async def get(self) -> UUID:
        await self.filled()
        run_id = next(iter(self._ids))
        del self._ids[run_id]
        return run_id


class Recall(Protocol):
    async def __call__(self, question: str, *, user_id: str, session_id: UUID) -> Any: ...
    async def holds(self, conn: AsyncConnection, found: Any, *, user_id: str) -> bool: ...


class Equip(Protocol):
    async def __call__(self, loop: AgentLoop, run: RunRecord) -> AgentLoop: ...


@dataclass(frozen=True)
class _Lock:
    conn: AsyncConnection  # holds the lock as long as it is open
    epoch: int
    clean: bool  # the previous holder stopped all its runs


class Worker:
    """``await worker.run()`` until cancelled.

    Cancelling it is the way to shut down: the runs in progress stay RUNNING and
    continue at the next start.
    """

    def __init__(
        self,
        engine: AsyncEngine,
        loop: AgentLoop,
        *,
        journal: Journal | None = None,
        pool: PoolOptions | None = None,
        pool_lifespan: Callable[[], AbstractAsyncContextManager[None]] = nullcontext,
        holder: UUID | None = None,
        concurrency: int = 4,
        max_resumes: int = 5,
        retry_delay_s: float = 2.0,
        lock_wait_s: float = 10.0,
        lock_check_s: float = LOCK_CHECK_S,
        takeover_delay_s: float | None = None,
        scan_s: float = 10.0,
        recall: Recall | None = None,
        profiles: Mapping[str, Profile] | None = None,
        equip: Equip | None = None,
        agents: Agents | None = None,
        local_time: Callable[[datetime], datetime] | None = None,
    ):
        """``takeover_delay_s``: only for callers that know the last worker is dead. ``recall``:
        looks into the memory for the question of a run. ``loop`` is for the conversations,
        ``profiles`` are for the runs that workflows start. ``equip`` gives a run the skills of
        its user, each time that it is taken up. ``agents``: those that a conversation can hand a
        task to; their profiles are in ``profiles``. ``local_time``: of the user. With it the model
        is told when a question was asked."""
        self.journal = journal or Journal(engine)
        self.ready = asyncio.Event()  # set while this is the only worker
        self._engine = engine
        self._citations = Citations(engine)
        self._loop = loop
        self._profiles: dict[str, Profile] = {**(profiles or {}), CHAT: lambda given: loop}
        self._scheduler = Scheduler(engine, pool) if pool else None
        self._pool_lifespan = pool_lifespan
        self._holder = holder
        self._concurrency = concurrency
        self._max_resumes = max_resumes
        self._retry_delay_s = retry_delay_s
        self._lock_wait_s = lock_wait_s
        self._lock_check_s = lock_check_s
        self._takeover_delay_s = (
            _TAKEOVER_CHECKS * lock_check_s if takeover_delay_s is None else takeover_delay_s
        )
        self._scan_s = scan_s
        self._recall = recall
        self._equip = equip
        self._agents = agents
        self._local_time = local_time
        self._epoch = 0
        self._settled = False  # no older worker can be active any more
        self._queue = _Queue()
        self._suspects = _Queue()
        self._running: dict[UUID, asyncio.Event] = {}  # runs in progress and their cancel signal
        self._again: set[UUID] = set()  # runs submitted while in progress
        self._retrying: set[UUID] = set()  # failed runs that wait for their next attempt
        self._interrupted: set[UUID] = set()  # runs that a proper shutdown interrupted
        self._idle = asyncio.Event()  # nothing is queued or in progress, except suspects

    def submit(self, run_id: UUID) -> None:
        """Queue a run that is QUEUED. Submitting it more than once is harmless."""
        if self._scheduler:
            self._scheduler.wake.set()
            return
        self._queue.put(run_id)
        self._idle.clear()

    async def cancel(self, run_id: UUID, *, user_id: str | None) -> bool:
        """Ask for a run to be cancelled. False if it has already ended."""
        # The flag first: a run that is being claimed right now reads it afterwards.
        accepted = await self.journal.request_cancel(run_id, user_id=user_id)
        if accepted and (event := self._running.get(run_id)):
            event.set()
        if accepted:
            await self._follow_up(run_id)
        return accepted

    async def _follow_up(self, run_id: UUID) -> None:
        """Passes on what has become of a run that waits for another agent, or of that agent. If
        this fails, or the process dies, ``_sweep`` does it."""
        if self._agents is None:
            return
        try:
            for invocation in await self._agents.open_calls(run_id):
                await self._settle(self._agents, invocation)
        except (SQLAlchemyError, JournalError, OSError) as error:
            logger.warning("could not follow up a task for an agent: %s", type(error).__name__)

    async def _sweep(self) -> None:
        """What ``_follow_up`` has missed, and agents whose time is up."""
        if self._agents is None:
            return
        for invocation in await self._agents.due():
            try:
                await self._settle(self._agents, invocation)
            except (SQLAlchemyError, OSError):
                raise
            except Exception as error:  # one unreadable run must not keep the others waiting
                logger.error("could not settle call %s: %s", invocation, type(error).__name__)

    async def _settle(self, agents: Agents, invocation: UUID) -> None:
        settled = await agents.settle(invocation)
        if settled.queue:
            self.submit(settled.queue)
        if settled.cancel:
            if await self.journal.request_cancel(settled.cancel, user_id=None) and (
                event := self._running.get(settled.cancel)
            ):
                event.set()
            await agents.settle(invocation)  # it has ended already if nobody worked on it

    async def run(self) -> None:
        if self._scheduler:
            await self._run_pool(self._scheduler)
            return
        lock = await self._acquire_lock()
        while True:
            self.ready.set()
            lost = False
            try:
                async with asyncio.TaskGroup() as tasks:
                    tasks.create_task(self._start(lock, tasks))
                    await self._watch(lock)
            except* _LockLost:
                lost = True
            finally:
                # The group has ended, so none of its runs is active any more.
                if not lost and self._settled:
                    await self._release(lock)
                await _discard(lock.conn)
            logger.warning("lost the worker lock and stopped all runs; trying to get it back")
            lock = await self._reacquire_lock()

    async def _run_pool(self, pool: Scheduler) -> None:
        pause = self._retry_delay_s
        while True:
            opened = asyncio.Event()
            try:
                await self._pool(pool, opened)
            except (_LockLost, *_OFFLINE):
                if opened.is_set():
                    pause = self._retry_delay_s
                logger.warning("pool connection lost, retrying after %.2fs", pause)
                await asyncio.sleep(pause)
                pause = min(10.0, pause * 2)

    async def _pool(self, pool: Scheduler, opened: asyncio.Event) -> None:
        conn = await self._engine.connect()
        try:
            await conn.execution_options(isolation_level="AUTOCOMMIT")
            deadline = time.monotonic() + self._lock_wait_s

            async def acquire(sql: str, args: dict[str, Any], reason: str) -> None:
                while not await conn.scalar(text(sql), args):
                    if time.monotonic() >= deadline:
                        raise WorkerAlreadyRunning(reason)
                    await asyncio.sleep(0.1)

            await acquire(
                "SELECT pg_try_advisory_lock_shared(:key)",
                {"key": _WORKER_LOCK},
                "solo mode is active",
            )
            if pool.options.role == "api":
                await acquire(
                    "SELECT pg_try_advisory_lock(:key)",
                    {"key": _WORKER_LOCK + 1},
                    "another API owns the coordinator lock",
                )
            if self._holder:
                await acquire(
                    "SELECT pg_try_advisory_lock(hashtextextended(:holder, 71))",
                    {"holder": str(self._holder)},
                    "previous holder is still connected",
                )
            # Watch even during takeover and opening the checkpointer. On loss the
            # task group stops all slots and the coordinator before reconnecting.
            try:
                async with asyncio.TaskGroup() as tasks:
                    tasks.create_task(self._watch(_Lock(conn, 0, False)))
                    if pool.options.role == "api":
                        await asyncio.sleep(self._takeover_delay_s)
                    async with self._pool_lifespan():
                        tasks.create_task(self._dispatch(pool))
                        tasks.create_task(self._expire(pool))
                        opened.set()
                        self.ready.set()
                        try:
                            await asyncio.Future[None]()
                        finally:
                            self.ready.clear()
            except* (_LockLost, *_OFFLINE) as exc:
                raise _LockLost from exc
        finally:
            self.ready.clear()
            await _discard(conn)

    async def _expire(self, pool: Scheduler) -> None:
        while True:
            try:
                if await self.journal.expire_approvals():
                    pool.wake.set()
                await self._sweep()
            except (SQLAlchemyError, JournalError, OSError):
                logger.warning("failed to expire approvals")
            await asyncio.sleep(self._scan_s)

    async def _dispatch(self, pool: Scheduler) -> None:
        # One local admission decision at a time. Different processes still
        # compete via SKIP LOCKED. Never hold a claim while draining other jobs.
        active: set[asyncio.Task[None]] = set()
        next_probe = 0.0
        async with asyncio.TaskGroup() as tasks:
            while True:
                if len(active) >= pool.options.concurrency:
                    await asyncio.wait(active, return_when=asyncio.FIRST_COMPLETED)
                    continue
                pool.wake.clear()
                try:
                    claim = None
                    busy = bool(active)
                    if not busy or time.monotonic() >= next_probe:
                        async with pool.admit(active) as claim:
                            if claim and claim.crashes >= SUSPECT_AFTER:
                                # Keep the election until the isolated job has stopped.
                                await self._slot(pool, claim)
                                continue
                        if busy:
                            next_probe = time.monotonic() + 0.5
                    if busy and claim is None:
                        claim = await pool.claim()
                except (SQLAlchemyError, JournalError, OSError) as exc:
                    logger.warning("could not claim a run: %s", type(exc).__name__)
                    await asyncio.sleep(self._retry_delay_s)
                    continue
                if not claim:
                    try:
                        async with asyncio.timeout(0.5):
                            await pool.wake.wait()
                    except TimeoutError:
                        pass
                    continue
                task = tasks.create_task(self._slot(pool, claim))
                active.add(task)
                task.add_done_callback(active.discard)

    async def _slot(self, pool: Scheduler, claim: Claim) -> None:
        cancel = asyncio.Event()
        with logs.bind(run_id=claim.id):
            try:
                await pool.execute(
                    claim,
                    cancel,
                    partial(self._claimed, claim.id, cancel, claim.epoch, claim.crashes),
                )
            except asyncio.CancelledError:
                task = asyncio.current_task()
                if task and task.cancelling():
                    # The job has drained. A broken connection may leave it to expire.
                    try:
                        async with asyncio.timeout(1):
                            await pool.release(claim)
                    except (SQLAlchemyError, OSError):
                        logger.warning("leaving run to expire after shutdown")
                    raise
            except (RunNotFound, StaleWorker):
                pass
            except Exception as exc:
                logger.warning("pool slot interrupted: %s", type(exc).__name__)
                await asyncio.sleep(self._retry_delay_s)
            await self._follow_up(claim.id)  # the lease has ended, so this cannot lose it

    async def _start(self, lock: _Lock, tasks: asyncio.TaskGroup) -> None:
        self._settled = False
        if not lock.clean:
            await asyncio.sleep(self._takeover_delay_s)
        self._settled = True
        self._interrupted.clear()
        self._suspects = _Queue()
        try:
            await self.journal.expire_approvals()  # these runs are QUEUED then
            await self._sweep()
            unfinished = await self.journal.unfinished_runs()
        except (OperationalError, InterfaceError, OSError) as error:
            # Start again with a new connection, as if the lock were lost. It may be.
            logger.warning("could not read the unfinished runs: %s", error)
            self.ready.clear()
            raise _LockLost from error
        for run_id, status, crashes in unfinished:
            if lock.clean and status is RunStatus.RUNNING:
                self._interrupted.add(run_id)
            if crashes >= SUSPECT_AFTER:
                self._suspects.put(run_id)
            else:
                self.submit(run_id)
        self._update_idle()
        for _ in range(self._concurrency):
            tasks.create_task(self._consume(tasks))
        tasks.create_task(self._consume_suspects(tasks))
        tasks.create_task(self._housekeeping())

    async def _consume(self, tasks: asyncio.TaskGroup) -> None:
        while True:
            run_id = await self._queue.get()
            with logs.bind(run_id=run_id):
                await self._process(run_id, self._queue, tasks)
            self._update_idle()

    async def _housekeeping(self) -> None:
        """Deny approvals that have expired, and submit QUEUED runs that nobody did.

        A request can fail, or be cancelled, after its commit and before ``submit``. Also while
        others are waiting: a queue that never gets empty would hide such a run for good.
        """
        while True:
            await asyncio.sleep(self._scan_s)
            try:
                for run_id in await self.journal.expire_approvals():
                    self.submit(run_id)
                await self._sweep()
                found = await self.journal.queued_runs()
            except (SQLAlchemyError, JournalError, OSError) as error:
                logger.warning("could not look for runs that can go on: %s", error)
                continue
            for run_id in found:
                known = (self._running, self._suspects, self._retrying)
                if not any(run_id in runs for runs in known):
                    self.submit(run_id)

    async def _consume_suspects(self, tasks: asyncio.TaskGroup) -> None:
        """One at a time, and only once there is nothing else to do.

        A crash counts against every run in progress. This way the run that causes the
        crashes is soon alone, and only its own count goes on rising.
        """
        while True:
            await self._suspects.filled()
            await self._idle.wait()  # until then it stays there, so that no scan submits it
            run_id = await self._suspects.get()
            with logs.bind(run_id=run_id):
                await self._process(run_id, self._suspects, tasks)
            self._update_idle()

    def _update_idle(self) -> None:
        if not self._queue and not self._running:
            self._idle.set()
        else:
            self._idle.clear()

    async def _process(self, run_id: UUID, queue: _Queue, tasks: asyncio.TaskGroup) -> None:
        if run_id in self._retrying:
            return  # it is queued again after its delay
        if run_id in self._running:
            # Look again afterwards: the user may have decided, and re-queued the run,
            # while its last execution was still ending.
            self._again.add(run_id)
            return
        cancel = self._running[run_id] = asyncio.Event()
        try:
            await self._execute(run_id, cancel)
        except (RunNotFound, StaleWorker) as error:
            logger.warning("skipped: %s", str(error))  # the text is our own
        except (Exception, asyncio.CancelledError) as error:
            task = asyncio.current_task()
            if isinstance(error, asyncio.CancelledError) and task and task.cancelling():
                raise  # shutdown; otherwise a tool or provider leaked its own
            # Whatever went wrong, the run is still RUNNING in the journal, so it can
            # be handled like one that a crash interrupted.
            logger.exception("run %s failed; it will be resumed", run_id)
            self._retrying.add(run_id)
            tasks.create_task(self._retry_later(run_id, queue))
        finally:
            del self._running[run_id]
            if run_id in self._again:
                self._again.remove(run_id)
                self.submit(run_id)

    async def _execute(self, run_id: UUID, cancel: asyncio.Event) -> None:
        epoch = self._epoch
        crashed = run_id not in self._interrupted
        self._interrupted.discard(run_id)
        crashes = await self.journal.claim_run(run_id, epoch=epoch, crashed=crashed)
        if crashes is None:
            return  # already finished, or waiting for the user or another agent
        await self._claimed(run_id, cancel, epoch, crashes)
        await self._follow_up(run_id)

    async def _claimed(self, run_id: UUID, cancel: asyncio.Event, epoch: int, crashes: int) -> None:
        with tracing.execution(run_id, epoch=epoch, crashes=crashes):
            if crashes > self._max_resumes:
                reason = StopReason.RECOVERY_FAILED
                status = await self.journal.abandon_run(run_id, reason, epoch=epoch)
                tracing.stopped(status, reason, None)
                logger.error("run %s kept failing and is now %s", run_id, status)
                return
            await self._work_on(run_id, cancel, epoch=epoch, crashes=crashes)

    async def _work_on(
        self, run_id: UUID, cancel: asyncio.Event, *, epoch: int, crashes: int
    ) -> None:
        run = await self.journal.get_run(run_id, user_id=None)
        if run.cancel_requested or (
            self._agents
            and run.profile.startswith(AGENT_PREFIX)
            and await self._agents.unwanted(run_id)
        ):
            cancel.set()
        if (profile := self._profiles.get(run.profile)) is None:
            # Not with another one instead: it could have tools that this run must not have.
            reason = f"{StopReason.UNKNOWN_PROFILE}:{run.profile}"
            status = await self.journal.abandon_run(run_id, reason, epoch=epoch)
            tracing.stopped(status, StopReason.UNKNOWN_PROFILE, None)
            logger.error("there is no profile %r, so the run is now %s", run.profile, status)
            return
        progress = await self.journal.progress(run_id)
        resumed = crashes > 0 or bool(progress.responses) or progress.partial_text
        tracing.loaded(resumed=resumed, replayed_steps=len(progress.responses), tainted=run.tainted)
        given = await self.journal.run_input(run_id)
        loop = profile(given)
        if self._equip:
            loop = await self._equip(loop, run)
        self._trace_replay(run_id, progress, loop.registry)
        logger.info("run %s", "resumed" if resumed else "started")
        if given.memory is None and not progress.responses:
            given = await self._remind(run, given, epoch)
        if self._local_time and run.profile == CHAT and run.parent_ref is None:
            # When it was asked and not now, so that it is the same after an interruption.
            given = replace(given, asked_at=self._local_time(run.created_at))
        outcome = await loop.run(
            run_id,
            given,
            user_id=run.user_id,
            budget=run.budget,
            emit=self.journal.sink(run_id, loop.registry, epoch=epoch),
            cancel=cancel,
            progress=progress,
        )
        logger.info("run stopped: %s", outcome.status)
        if outcome.status is RunStatus.SUCCEEDED:
            await self._trace_citations(run_id, outcome.text, run.user_id)

    async def _remind(self, run: RunRecord, given: RunInput, epoch: int) -> RunInput:
        """With what the memory has for the question. Without it the run can go on as well.

        Not for a subtask: whoever started it has told it what it needs."""
        if self._recall is None or run.session_id is None or run.parent_ref is not None:
            return given
        question = given.entries[-1].message.content
        recall, user_id = self._recall, run.user_id
        for _ in range(_RECALLS):
            try:
                async with asyncio.timeout(_RECALL_TIMEOUT_S):
                    found = await recall(question, user_id=user_id, session_id=run.session_id)
            except Exception as error:  # its text may have words of the user
                logger.warning("the run goes on without the memory: %s", type(error).__name__)
                break
            if await self.journal.save_memories(
                run.id,
                found.block,
                found.memories,
                tainted=found.tainted,
                epoch=epoch,
                holds=partial(recall.holds, found=found, user_id=user_id),
            ):
                return replace(given, memory=found.block)
        # Also stored: if the run is continued, it must not see more than now.
        await self.journal.save_memories(run.id, "", [], tainted=False, epoch=epoch)
        return replace(given, memory="")

    async def _trace_citations(self, run_id: UUID, answer: str, user_id: str) -> None:
        """Only counts, and only here: the API checks them each time it shows the answer."""
        try:
            citations = await self._citations.of_answer(run_id, answer, user_id=user_id)
        except (SQLAlchemyError, OSError) as error:  # the run has ended all the same
            logger.warning("could not check the citations: %s", type(error).__name__)
            return
        if citations:
            count = Counter(citation.status.value for citation in citations)
            tracing.cited(valid=count["valid"], gone=count["gone"], unknown=count["unknown"])

    def _trace_replay(self, run_id: UUID, progress: Progress, tools: ToolRegistry) -> None:
        for response in progress.responses:
            tracing.replayed_step(response.step_no, response.usage, response.finish_reason)
            for index, call in enumerate(response.tool_calls):
                known = progress.calls[response.step_no, index]
                tool = tools.get(call.name)
                tracing.replayed_call(
                    tool.name if tool else None,
                    response.step_no,
                    invocation_id(run_id, response.step_no, index),
                    known.status,
                    starts=known.attempts,
                )
            if response.step_no in progress.continued:
                tracing.replayed_continuation(response.step_no)

    async def _retry_later(self, run_id: UUID, queue: _Queue) -> None:
        try:
            await asyncio.sleep(self._retry_delay_s)
        finally:
            self._retrying.discard(run_id)
        queue.put(run_id)
        self._update_idle()

    async def _acquire_lock(self) -> _Lock:
        """Wait a little: the server may not have noticed yet that the last worker died."""
        deadline = time.monotonic() + self._lock_wait_s
        while True:
            conn = await self._engine.connect()
            try:
                await conn.execution_options(isolation_level="AUTOCOMMIT")
                query = text("SELECT pg_try_advisory_lock(:key)")
                if (await conn.execute(query, {"key": _WORKER_LOCK})).scalar_one():
                    return await self._new_epoch(conn)
            except BaseException:
                await _discard(conn)
                raise
            await conn.close()
            if time.monotonic() >= deadline:
                raise WorkerAlreadyRunning("another worker is using this database")
            await asyncio.sleep(0.1)

    async def _new_epoch(self, conn: AsyncConnection) -> _Lock:
        previous = (await conn.execute(select(worker_state))).one()
        # If it was this worker itself, its runs have ended too: see run().
        clean = previous.released or (self._settled and previous.epoch == self._epoch)
        # On the connection that holds the lock, so the epochs are in the order of holders.
        change = update(worker_state).values(epoch=worker_state.c.epoch + 1, released=False)
        self._epoch = (await conn.execute(change.returning(worker_state.c.epoch))).scalar_one()
        return _Lock(conn, self._epoch, clean)

    async def _reacquire_lock(self) -> _Lock:
        while True:
            try:
                try:
                    return await self._acquire_lock()
                except WorkerAlreadyRunning:
                    # Or the server has not noticed yet that our old connection is gone.
                    async with self._engine.connect() as conn:
                        latest = (await conn.execute(select(worker_state.c.epoch))).scalar_one()
                    if latest != self._epoch:
                        raise
            except (SQLAlchemyError, OSError):  # the database is still down
                pass
            await asyncio.sleep(self._retry_delay_s)

    async def _watch(self, lock: _Lock) -> None:
        """Raises as soon as the lock may be lost."""
        while True:
            await asyncio.sleep(self._lock_check_s)
            # Not asyncio.timeout: cancelling a query waits for the server's answer.
            check = asyncio.create_task(_ping(lock.conn))
            try:
                await asyncio.wait({check}, timeout=self._lock_check_s)
            except asyncio.CancelledError:
                await asyncio.wait({check}, timeout=self._lock_check_s)
                raise
            if not check.done() or not check.result():
                self.ready.clear()
                raise _LockLost

    async def _release(self, lock: _Lock) -> None:
        """Tell the next worker that it need not wait and that nothing has crashed."""
        change = update(worker_state).where(worker_state.c.epoch == lock.epoch)
        try:
            async with asyncio.timeout(self._lock_check_s):
                await lock.conn.execute(change.values(released=True))
        except (SQLAlchemyError, OSError, TimeoutError):
            logger.warning("could not record the shutdown; the next start will be slower")


async def _ping(conn: AsyncConnection) -> bool:
    try:
        await conn.execute(text("SELECT 1"))
        return True
    except (SQLAlchemyError, OSError):
        return False


async def _discard(conn: AsyncConnection) -> None:
    """Really close the connection, which releases the lock. It may be broken already."""
    try:
        if not conn.closed:
            await conn.invalidate()
            await conn.close()
    except (SQLAlchemyError, OSError):
        logger.warning("could not close the connection of the worker lock", exc_info=True)
