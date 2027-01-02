"""PostgreSQL run scheduling. A transaction claims one free slot, never runs a model."""

from __future__ import annotations

import asyncio
import os
import time
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from datetime import timedelta
from typing import Any
from uuid import UUID

from sqlalchemy import ColumnElement, Row, Select, case, func, or_, select, update
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.ext.asyncio import AsyncConnection, AsyncEngine

from polaris.core.events import RunStatus, RunStatusChanged
from polaris.core.journal import StaleWorker, _change_status, _update_run, _write_events
from polaris.core.profiles import AGENT_PREFIX, CHAT
from polaris.db import runs, worker_state
from polaris.tools.executor import before_tool

SUSPECT_AFTER = 2
_SAFETY_S = 0.25


# One session per database may drain OR run a suspect, including on an idle worker.
# The drain clock starts at expiry or clean handoff.
_DRAIN_LOCK = 8402177
_DRAIN_AFTER = timedelta(seconds=60)


@dataclass(frozen=True)
class PoolOptions:
    role: str = "api"
    concurrency: int = 4
    per_user: int = 4
    lease_s: int = 30
    backlog: int = 100

    def __post_init__(self) -> None:
        if self.role not in {"api", "worker"}:
            raise ValueError("POLARIS_POOL must be off, api or worker")
        if not (
            1 <= self.concurrency <= 32
            and 1 <= self.per_user <= 256
            and 6 <= self.lease_s <= 3600
            and 1 <= self.backlog <= 100000
        ):
            raise ValueError("invalid pool concurrency, user limit, lease or queue limit")

    @classmethod
    def configured(cls) -> PoolOptions | None:
        role = os.getenv("POLARIS_POOL", "off")
        if role == "off":
            return None
        return cls(
            role,
            int(os.getenv("POLARIS_SLOTS", "4")),
            int(os.getenv("POLARIS_USER_SLOTS", "4")),
            int(os.getenv("POLARIS_LEASE_SECONDS", "30")),
            int(os.getenv("POLARIS_QUEUE_LIMIT", "100")),
        )


@dataclass(frozen=True)
class Claim:
    id: UUID
    epoch: int
    crashes: int
    # Conservative local deadline. Never start a timer from receipt of a delayed reply.
    deadline: float | None = None
    # Only valid inside admit(). The exclusive session doubles as the lease heartbeat.
    isolation: AsyncConnection | None = field(default=None, repr=False, compare=False)


def _conversation() -> ColumnElement[bool]:
    """Someone waits for the answer, also if another agent works on a part of it."""
    return or_(runs.c.profile == CHAT, runs.c.profile.startswith(AGENT_PREFIX, autoescape=True))


class Scheduler:
    def __init__(self, engine: AsyncEngine, options: PoolOptions):
        self.engine = engine
        self.options = options
        self.wake = asyncio.Event()

    def _candidates(self, *, idle: bool, overdue_only: bool = False) -> Select[Any]:
        now = func.statement_timestamp()
        running = runs.c.status == RunStatus.RUNNING
        expired = runs.c.lease_until <= now
        active = select(runs.c.user_id).where(running, runs.c.lease_until > now)
        full = active.group_by(runs.c.user_id).having(func.count() >= self.options.per_user)
        # Compute the count once for both admission and the eventual claim. A
        # queued run starts at zero, a clean handoff keeps its previous count.
        crashes = case((running, runs.c.resume_count + case((expired, 1), else_=0)), else_=0).label(
            "crashes"
        )
        waiting_since = func.coalesce(runs.c.lease_until, runs.c.updated_at)
        overdue = (crashes >= SUSPECT_AFTER) & (waiting_since <= now - _DRAIN_AFTER)
        query = select(runs.c.id, runs.c.user_id, runs.c.status, crashes).where(
            or_(
                runs.c.status == RunStatus.QUEUED,
                running & or_(runs.c.lease_until.is_(None), expired),
            ),
            runs.c.user_id.not_in(full),
        )
        if overdue_only:
            # A probe must never lock a run while the local jobs drain.
            return query.where(overdue).limit(1)
        # Skip before LIMIT, so an older suspect cannot hide a later chat.
        query = query.order_by(overdue.desc()) if idle else query.where(crashes < SUSPECT_AFTER)
        priority = case(
            (or_(_conversation(), runs.c.created_at < now - timedelta(seconds=30)), 0),
            else_=1,
        )
        return (
            query.order_by(priority, runs.c.created_at, runs.c.id)
            .limit(1)
            .with_for_update(skip_locked=True)
        )

    async def _try_isolation(self, conn: AsyncConnection) -> bool:
        # Arm both timeouts in the lock statement itself. A holder can freeze
        # between statements in a short transaction or between heartbeats.
        # WHERE leaves a losing session's settings untouched.
        timeout = f"{self.options.lease_s}s"
        election = select(
            func.set_config("idle_session_timeout", timeout, False),
            func.set_config("idle_in_transaction_session_timeout", timeout, False),
        ).where(func.pg_try_advisory_lock(_DRAIN_LOCK))
        return (await conn.execute(election)).first() is not None

    @asynccontextmanager
    async def admit(self, active: set[asyncio.Task[None]]) -> AsyncIterator[Claim | None]:
        """Admit an idle worker or elect a busy worker to drain for an overdue run.

        Only a suspect keeps the connection across the yield. All row locks and
        transactions end before waiting for jobs or running the model.
        """
        busy = bool(active)
        due = self._candidates(idle=True, overdue_only=True)
        item = None
        async with self.engine.connect() as conn:
            locked = False
            try:
                async with conn.begin():
                    if busy:
                        row = None
                        elect = bool(await conn.scalar(due))
                    else:
                        row = (await conn.execute(self._candidates(idle=True))).first()
                        elect = row is not None and row.crashes >= SUSPECT_AFTER
                    if elect:
                        # A cancelled request might have acquired the lock on the server.
                        locked = True
                        locked = await self._try_isolation(conn)
                        if not locked and not busy:
                            row = (await conn.execute(self._candidates(idle=False))).first()
                    if row is not None:
                        item = await self._take(conn, row)
                if busy and locked:
                    item = await self._drain(conn, active, due)
                if item is not None and item.isolation is not None:
                    yield item
                    return
            finally:
                if locked:
                    # Never return a potentially locked session to the pool.
                    await conn.invalidate()
        yield item

    async def _drain(
        self, conn: AsyncConnection, active: set[asyncio.Task[None]], due: Select[Any]
    ) -> Claim | None:
        while active:
            async with conn.begin():
                if not await conn.scalar(due):
                    return None
            if active:
                await asyncio.wait(active, timeout=0.5)
        # No lease was reserved during the wait. Recheck eligibility and per-user limits.
        async with conn.begin():
            row = (await conn.execute(self._candidates(idle=True))).first()
            return await self._take(conn, row) if row is not None else None

    async def claim(self) -> Claim | None:
        """Ordinary work only. A suspect must stay inside the admission context."""
        async with self.engine.begin() as conn:
            row = (await conn.execute(self._candidates(idle=False))).first()
            return await self._take(conn, row) if row is not None else None

    async def _take(self, conn: AsyncConnection, row: Row[Any]) -> Claim | None:
        crashes = row.crashes
        await conn.execute(
            select(func.pg_advisory_xact_lock(func.hashtextextended(row.user_id, 72)))
        )
        count = (
            select(func.count())
            .select_from(runs)
            .where(
                runs.c.user_id == row.user_id,
                runs.c.status == RunStatus.RUNNING,
                runs.c.lease_until > func.statement_timestamp(),
            )
        )
        if (await conn.execute(count)).scalar_one() >= self.options.per_user:
            return None
        if row.status == RunStatus.QUEUED:
            move = RunStatusChanged(from_status=RunStatus.QUEUED, to_status=RunStatus.RUNNING)
            await _change_status(conn, row.id, RunStatus.QUEUED, move)
            await _write_events(conn, row.id, [move])
        # Share the monotonic counter with solo mode, including after switching back.
        bump = update(worker_state).values(epoch=worker_state.c.epoch + 1, released=False)
        epoch = (await conn.execute(bump.returning(worker_state.c.epoch))).scalar_one()
        deadline = time.monotonic() + self.options.lease_s - _SAFETY_S
        await _update_run(
            conn,
            row.id,
            worker_epoch=epoch,
            resume_count=crashes,
            lease_until=func.clock_timestamp() + timedelta(seconds=self.options.lease_s),
        )
        return Claim(row.id, epoch, crashes, deadline, conn if crashes >= SUSPECT_AFTER else None)

    @asynccontextmanager
    async def _heartbeat(self, claim: Claim) -> AsyncIterator[AsyncConnection]:
        if claim.isolation is None:
            async with self.engine.begin() as conn:
                yield conn
            return
        # Never reconnect a suspect's heartbeat on a session without its lock.
        conn = claim.isolation
        if conn.invalidated or conn.closed:
            raise StaleWorker(f"lost isolation for {claim.id}")
        try:
            async with conn.begin():
                yield conn
        except (SQLAlchemyError, OSError) as exc:
            raise StaleWorker(f"lost isolation for {claim.id}") from exc

    async def renew(self, claim: Claim) -> bool:
        """Returns the durable cancellation flag. An expired lease cannot be revived."""
        async with self._heartbeat(claim) as conn:
            stmt = (
                update(runs)
                .where(
                    runs.c.id == claim.id,
                    runs.c.worker_epoch == claim.epoch,
                    runs.c.status == RunStatus.RUNNING,
                    runs.c.lease_until > func.clock_timestamp(),
                )
                .values(
                    lease_until=func.clock_timestamp() + timedelta(seconds=self.options.lease_s)
                )
                .returning(runs.c.cancel_requested)
            )
            flag = (await conn.execute(stmt)).scalar_one_or_none()
            if flag is None:
                raise StaleWorker(f"no live lease for {claim.id}")
            return bool(flag)

    async def release(self, claim: Claim) -> None:
        """The caller has drained the job. Fence the old writer before making it available."""
        async with self.engine.begin() as conn:
            # Reserve a fresh epoch in the same order as claim(): run first, counter last.
            current = (
                select(runs.c.id)
                .where(
                    runs.c.id == claim.id,
                    runs.c.worker_epoch == claim.epoch,
                    runs.c.status == RunStatus.RUNNING,
                    runs.c.lease_until > func.clock_timestamp(),
                )
                .with_for_update()
            )
            if await conn.scalar(current):
                bump = update(worker_state).values(epoch=worker_state.c.epoch + 1)
                epoch = (await conn.execute(bump.returning(worker_state.c.epoch))).scalar_one()
                await _update_run(conn, claim.id, lease_until=None, worker_epoch=epoch)

    async def execute(
        self, claim: Claim, cancel: asyncio.Event, work: Callable[[], Awaitable[None]]
    ) -> None:
        duration = self.options.lease_s - _SAFETY_S
        deadline = claim.deadline if claim.deadline is not None else time.monotonic() + duration

        def check() -> None:
            if time.monotonic() >= deadline:
                raise StaleWorker(f"local lease expired for {claim.id}")

        async def monitor() -> None:
            nonlocal deadline
            delay = 1.0
            while True:
                remaining = deadline - time.monotonic()
                await asyncio.sleep(min(delay, max(0, remaining)))
                check()
                started = time.monotonic()
                try:
                    async with asyncio.timeout(min(self.options.lease_s / 3, deadline - started)):
                        requested = await self.renew(claim)
                except (SQLAlchemyError, OSError):
                    # A transport error proves nothing about the durable lease. Never
                    # extend it locally until a renewal has actually been acknowledged.
                    check()
                    delay = 0.2
                    continue
                check()
                deadline = started + duration
                delay = 1.0
                if requested:
                    cancel.set()

        async def guarded_work() -> None:
            token = before_tool.set(check)
            try:
                check()
                await work()
            finally:
                before_tool.reset(token)

        job = asyncio.create_task(guarded_work())
        guard = asyncio.create_task(monitor())
        try:
            await asyncio.wait({guard, job}, return_when=asyncio.FIRST_COMPLETED)
            if job.done():
                await job
            else:
                await guard
        finally:
            # Also fence inherited task contexts during shutdown.
            deadline = 0
            guard.cancel()
            job.cancel()
            await asyncio.gather(guard, job, return_exceptions=True)
