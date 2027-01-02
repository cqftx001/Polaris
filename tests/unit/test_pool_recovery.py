"""Pool failures that can be exercised without a database or a model."""

from __future__ import annotations

import asyncio
import json
import signal
import time
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, MagicMock
from uuid import uuid4

import pytest
from fastapi import FastAPI

from polaris.api.__main__ import _consume
from polaris.api.app import Server
from polaris.api.service import Service
from polaris.core import scheduler
from polaris.core.journal import StaleWorker
from polaris.core.loop import AgentLoop
from polaris.core.scheduler import Claim, PoolOptions, Scheduler
from polaris.core.worker import WorkerAlreadyRunning
from polaris.model.gateway import ModelGateway
from polaris.model.mock import MockProvider
from polaris.tools.executor import ToolExecutor
from polaris.tools.registry import ToolRegistry
from polaris.workflow.research import MAX_FINDINGS, _read_findings
from tests.unit.tools.test_executor import CTX, call, executor


def test_classic_preserves_the_original_limit_and_shape() -> None:
    finding = {"claim": "claim", "chunk": 1, "quote": "a supporting quotation"}
    payload = json.dumps({"findings": [finding] * 20 + [{**finding, "chunk": 2}]})
    assert _read_findings(payload) == [finding] * MAX_FINDINGS
    for mode in ("single", "adaptive"):
        assert [f["chunk"] for f in _read_findings(payload, mode=mode)] == [1, 2]
    extra = json.dumps({"findings": [{**finding, "point": 99}]})
    assert _read_findings(extra) == [finding]


def service(engine: Any, role: str = "api") -> Service:
    loop = AgentLoop(ModelGateway(MockProvider([])), ToolExecutor(ToolRegistry()))
    return Service(engine, loop, pool=PoolOptions(role=role, concurrency=3))


@pytest.mark.parametrize("role", ["api", "worker"])
async def test_pool_reconnects_and_drains_before_reopening(
    monkeypatch: pytest.MonkeyPatch, role: str
) -> None:
    monkeypatch.setattr("polaris.api.service.schema_problem", AsyncMock(return_value=None))
    engine = MagicMock()
    connections = [AsyncMock(closed=False) for _ in range(2)]
    for conn in connections:
        conn.scalar.return_value = True
    disconnected = asyncio.Event()
    resumed = asyncio.Event()
    first_slot_stopped = asyncio.Event()

    async def ping(*args: Any) -> None:
        await disconnected.wait()
        raise OSError("lost lock")

    async def connect() -> Any:
        if engine.connect.await_count == 1:
            return connections[0]
        assert first_slot_stopped.is_set()
        if engine.connect.await_count == 2:
            raise OSError("still down")
        return connections[1]

    connections[0].execute.side_effect = ping
    engine.connect = AsyncMock(side_effect=connect)
    app = service(engine, role)
    worker = app.worker
    worker._lock_check_s = 0.03
    worker._takeover_delay_s = 0
    worker._retry_delay_s = 0.005
    monkeypatch.setattr(app.quota, "give_up_lost", AsyncMock(return_value=0))
    opened, closed = AsyncMock(), AsyncMock()
    monkeypatch.setattr(app.workflows, "open", opened)
    monkeypatch.setattr(app.workflows, "close", closed)
    monkeypatch.setattr(app.journal, "expire_approvals", AsyncMock(return_value=[]))
    monkeypatch.setattr(app.agents, "due", AsyncMock(return_value=[]))
    started = asyncio.Event()

    async def jobs(pool: Scheduler) -> None:
        if started.is_set():
            resumed.set()
        started.set()
        try:
            await asyncio.Event().wait()
        finally:
            first_slot_stopped.set()

    monkeypatch.setattr(worker, "_dispatch", jobs)
    async with asyncio.timeout(3):
        await app.start()
        try:
            await started.wait()
            disconnected.set()
            await resumed.wait()
            assert app.health == "ok"
            assert connections[0].invalidate.await_count == 1
            assert connections[1].scalar.await_count == (3 if role == "api" else 2)
            assert opened.await_count == (2 if role == "api" else 0)
            assert closed.await_count == (1 if role == "api" else 0)
        finally:
            await app.stop()
    assert closed.await_count == opened.await_count
    assert not worker.ready.is_set()


async def test_lost_coordinator_does_not_serve_forever() -> None:
    engine = MagicMock()
    conn = AsyncMock(closed=False)
    conn.scalar.side_effect = [True, False]
    engine.connect = AsyncMock(return_value=conn)
    app = service(engine)
    app.worker._lock_wait_s = 0
    with pytest.raises(WorkerAlreadyRunning):
        await app.worker.run()
    assert conn.invalidate.await_count == 1
    fastapi = FastAPI()
    fastapi.state.service = app
    fastapi.state.stream_options = app.stream_options
    server = Server(fastapi, "127.0.0.1", 0)
    assert await server.on_tick(1)
    assert server.coordinator_failed


async def test_suspect_excludes_ordinary_jobs_on_both_sides(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    worker = service(MagicMock()).worker
    pool = Scheduler(MagicMock(), PoolOptions(concurrency=3))
    pending = [(0, 0), (1, 0), (2, 2), (3, 0)]
    active: set[int] = set()
    bypassed, drained, exclusive, finish, resumed = (asyncio.Event() for _ in range(5))
    overlap: list[set[int]] = []

    async def claim(*, idle: bool = False) -> Claim | None:
        for i, (epoch, crashes) in enumerate(pending):
            if idle or not crashes:
                pending.pop(i)
                return Claim(uuid4(), epoch, crashes)
        return None

    async def slot(pool: Scheduler, item: Claim) -> None:
        active.add(item.epoch)
        overlap.append(active.copy())
        try:
            if item.epoch < 2:
                await drained.wait()
            elif item.epoch == 3:
                bypassed.set()
            elif item.epoch == 2:
                exclusive.set()
                await finish.wait()
            else:
                resumed.set()
        finally:
            active.remove(item.epoch)

    @asynccontextmanager
    async def admit(jobs: set[asyncio.Task[None]]) -> AsyncIterator[Claim | None]:
        yield None if jobs else await claim(idle=True)

    monkeypatch.setattr(pool, "claim", claim)
    monkeypatch.setattr(pool, "admit", admit)
    monkeypatch.setattr(worker, "_slot", slot)
    task = asyncio.create_task(worker._dispatch(pool))
    try:
        async with asyncio.timeout(2):
            await bypassed.wait()
            assert not exclusive.is_set()
            drained.set()
            await exclusive.wait()
            pending.append((4, 0))
            pool.wake.set()
            await asyncio.sleep(0)
            assert not resumed.is_set()
            finish.set()
            await resumed.wait()
            assert overlap == [{0}, {0, 1}, {0, 1, 3}, {2}, {4}]
    finally:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)


async def test_reconnect_backoff_resets_on_success(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    worker = service(MagicMock()).worker
    worker._retry_delay_s = 0.01
    attempts = 0

    async def attempt(pool: Scheduler, opened: asyncio.Event) -> None:
        nonlocal attempts
        attempts += 1
        if attempts == 3:
            opened.set()
        if attempts == 4:
            raise WorkerAlreadyRunning
        raise OSError()

    monkeypatch.setattr(worker, "_pool", attempt)
    with pytest.raises(WorkerAlreadyRunning):
        await worker.run()
    waits = [
        r.getMessage().split()[-1] for r in caplog.records if "retrying after" in r.getMessage()
    ]
    assert waits == ["0.01s", "0.02s", "0.01s"]


@pytest.mark.parametrize("cancel", [False, True])
async def test_election_ends_on_cancellation_or_when_another_worker_claims(
    monkeypatch: pytest.MonkeyPatch, cancel: bool
) -> None:
    engine, conn = MagicMock(), MagicMock()
    conn.scalar = AsyncMock()
    conn.execute = AsyncMock(return_value=MagicMock())
    conn.execute.return_value.first.return_value = ("30s", "30s")
    conn.invalidate = AsyncMock()
    engine.connect.return_value.__aenter__.return_value = conn
    pool = Scheduler(engine, PoolOptions())
    claim = AsyncMock()
    monkeypatch.setattr(pool, "_take", claim)
    job = asyncio.create_task(asyncio.sleep(20))

    async def elect() -> Claim | None:
        async with pool.admit({job}) as item:
            return item

    # Probe, election, recheck. The candidate may have become ineligible.
    conn.scalar.side_effect = [uuid4(), uuid4() if cancel else None]
    election = asyncio.create_task(elect())
    try:
        async with asyncio.timeout(2):
            while conn.scalar.await_count + conn.execute.await_count < 3:
                await asyncio.sleep(0)
            if cancel:
                election.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await election
            else:
                assert await election is None
        assert not job.done()
        claim.assert_not_called()
        conn.execute.assert_awaited_once()
        conn.invalidate.assert_awaited_once()
    finally:
        job.cancel()
        election.cancel()
        await asyncio.gather(job, election, return_exceptions=True)


async def test_renewal_error_retries_in_the_same_job(monkeypatch: pytest.MonkeyPatch) -> None:
    pool = Scheduler(MagicMock(), PoolOptions())
    renew = AsyncMock(side_effect=[OSError(), True])
    monkeypatch.setattr(pool, "renew", renew)
    cancel = asyncio.Event()

    async def job() -> None:
        await cancel.wait()

    async with asyncio.timeout(3):
        await pool.execute(Claim(uuid4(), 1, 0), cancel, job)
    assert renew.await_count == 2


async def test_persistent_error_cannot_extend_the_last_deadline(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pool = Scheduler(MagicMock(), PoolOptions())
    renew = AsyncMock(side_effect=OSError())
    monkeypatch.setattr(pool, "renew", renew)
    drained = asyncio.Event()

    async def job() -> None:
        try:
            await asyncio.Event().wait()
        finally:
            drained.set()

    end = time.monotonic() + 1.35
    with pytest.raises(StaleWorker):
        async with asyncio.timeout(3):
            await pool.execute(Claim(uuid4(), 1, 0, end), asyncio.Event(), job)
    assert drained.is_set() and renew.await_count >= 1


async def test_process_resuming_after_expiry_cannot_enter_the_handler(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pool = Scheduler(MagicMock(), PoolOptions())
    now = 1.0
    monkeypatch.setattr(scheduler, "time", SimpleNamespace(monotonic=lambda: now))
    handler = AsyncMock(return_value="sent")
    tools = executor(handler)

    async def job() -> None:
        nonlocal now
        now = 20.0  # resumed after start_call committed but before the tool ran
        await tools.execute(call(query="q"), CTX)

    with pytest.raises(StaleWorker):
        await pool.execute(Claim(CTX.run_id, 1, 0, 10.0), asyncio.Event(), job)
    handler.assert_not_called()
    await tools.execute(call(query="q"), CTX)  # no lease leaked to the caller
    handler.assert_awaited_once()


@pytest.mark.parametrize("sig", [signal.SIGINT, signal.SIGTERM])
async def test_headless_signal_drains_once(
    sig: signal.Signals, monkeypatch: pytest.MonkeyPatch
) -> None:
    loop = asyncio.get_running_loop()
    callbacks: dict[int, Callable[[], None]] = {}
    monkeypatch.setattr(loop, "add_signal_handler", callbacks.__setitem__)
    monkeypatch.setattr(loop, "remove_signal_handler", callbacks.pop)
    stopped: list[str] = []

    async def job() -> None:
        callbacks[sig]()
        callbacks[sig]()
        try:
            await asyncio.Event().wait()
        finally:
            stopped.append("drained")

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        app.state.service = SimpleNamespace(wait_for_worker=job)
        try:
            yield
        finally:
            await asyncio.sleep(0)
            stopped.append("closed")

    await asyncio.create_task(_consume(FastAPI(lifespan=lifespan)))
    assert not callbacks
    assert stopped == ["drained", "closed"]
