"""The worker: runs queued runs and continues interrupted ones (Plan.md §14.2, T1.6).

There may be only one worker per database. It has no leases: at startup it takes every
RUNNING run for one that a dead worker left behind. A PostgreSQL advisory lock keeps a
second worker from starting.
"""

from __future__ import annotations

import asyncio
import logging
import time
from uuid import UUID

from sqlalchemy import text
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.ext.asyncio import AsyncConnection, AsyncEngine

from polaris.core.journal import Journal, RunNotFound
from polaris.core.loop import AgentLoop, StopReason

logger = logging.getLogger(__name__)

_WORKER_LOCK = 0x506F6C61726973  # "Polaris"; advisory locks are per database


class WorkerAlreadyRunning(RuntimeError):
    pass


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
        concurrency: int = 4,
        max_resumes: int = 5,
        retry_delay_s: float = 2.0,
        lock_wait_s: float = 10.0,
        lock_check_s: float = 5.0,
    ):
        self.journal = Journal(engine)
        self._engine = engine
        self._loop = loop
        self._concurrency = concurrency
        self._max_resumes = max_resumes
        self._retry_delay_s = retry_delay_s
        self._lock_wait_s = lock_wait_s
        self._lock_check_s = lock_check_s
        self._queue: asyncio.Queue[UUID] = asyncio.Queue()
        self._running: dict[UUID, asyncio.Event] = {}  # runs in progress and their cancel signal
        self._again: set[UUID] = set()  # runs submitted while in progress

    def submit(self, run_id: UUID) -> None:
        """Queue a run that is QUEUED. Submitting it more than once is harmless."""
        self._queue.put_nowait(run_id)

    async def cancel(self, run_id: UUID, *, user_id: str | None) -> bool:
        """Ask for a run to be cancelled. False if it has already ended."""
        # The flag first: a run that is being claimed right now reads it afterwards.
        accepted = await self.journal.request_cancel(run_id, user_id=user_id)
        if accepted and (event := self._running.get(run_id)):
            event.set()
        return accepted

    async def run(self) -> None:
        self._lock = await self._acquire_lock()
        try:
            async with asyncio.TaskGroup() as tasks:
                tasks.create_task(self._keep_lock())
                for run_id, _ in await self.journal.unfinished_runs():
                    self.submit(run_id)
                for _ in range(self._concurrency):
                    tasks.create_task(self._consume(tasks))
        finally:
            await self._lock.invalidate()  # closing the connection releases the lock
            await self._lock.close()

    async def _consume(self, tasks: asyncio.TaskGroup) -> None:
        while True:
            run_id = await self._queue.get()
            if run_id in self._running:
                # Look again afterwards: the user may have decided, and re-queued the run,
                # while its last execution was still ending.
                self._again.add(run_id)
                continue
            cancel = self._running[run_id] = asyncio.Event()
            try:
                await self._execute(run_id, cancel)
            except RunNotFound as error:
                logger.warning("skipped: %s", error)
            except (Exception, asyncio.CancelledError) as error:
                task = asyncio.current_task()
                if isinstance(error, asyncio.CancelledError) and task and task.cancelling():
                    raise  # shutdown; otherwise a tool or provider leaked its own
                # Whatever went wrong, the run is still RUNNING in the journal, so it can
                # be handled like one that a crash interrupted.
                logger.exception("run %s failed; it will be resumed", run_id)
                tasks.create_task(self._submit_later(run_id))
            finally:
                del self._running[run_id]
                if run_id in self._again:
                    self._again.remove(run_id)
                    self.submit(run_id)

    async def _execute(self, run_id: UUID, cancel: asyncio.Event) -> None:
        resumed = await self.journal.claim_run(run_id)
        if resumed is None:
            return  # already finished, or waiting for the user
        if resumed > self._max_resumes:
            status = await self.journal.abandon_run(run_id, StopReason.RECOVERY_FAILED)
            logger.error("run %s kept failing and is now %s", run_id, status)
            return
        run = await self.journal.get_run(run_id, user_id=None)
        if run.cancel_requested:
            cancel.set()
        await self._loop.run(
            run_id,
            run.messages,
            budget=run.budget,
            emit=self.journal.sink(run_id, self._loop.registry),
            cancel=cancel,
            progress=await self.journal.progress(run_id),
        )

    async def _submit_later(self, run_id: UUID) -> None:
        await asyncio.sleep(self._retry_delay_s)
        self.submit(run_id)

    async def _acquire_lock(self) -> AsyncConnection:
        """Wait a little: the server may not have noticed yet that the last worker died."""
        deadline = time.monotonic() + self._lock_wait_s
        while True:
            conn = await self._engine.connect()
            await conn.execution_options(isolation_level="AUTOCOMMIT")
            query = text("SELECT pg_try_advisory_lock(:key)")
            if (await conn.execute(query, {"key": _WORKER_LOCK})).scalar_one():
                return conn
            await conn.close()
            if time.monotonic() >= deadline:
                raise WorkerAlreadyRunning("another worker is using this database")
            await asyncio.sleep(0.1)

    async def _keep_lock(self) -> None:
        """The lock lives as long as its connection, so replace the connection if it breaks.

        If another worker took the lock meanwhile, this one stops.
        """
        while True:
            await asyncio.sleep(self._lock_check_s)
            try:
                await self._lock.execute(text("SELECT 1"))
            except (SQLAlchemyError, OSError):
                logger.warning("the connection holding the worker lock broke")
                await self._lock.invalidate()
                await self._lock.close()
                await self._reacquire_lock()

    async def _reacquire_lock(self) -> None:
        while True:
            try:
                self._lock = await self._acquire_lock()
                return
            except (SQLAlchemyError, OSError):  # the database is still down
                await asyncio.sleep(self._retry_delay_s)
