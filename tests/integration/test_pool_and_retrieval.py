"""Isolated databases with independent pools. No real provider or API credentials needed."""

from __future__ import annotations

import asyncio
import multiprocessing
import os
import signal
from collections.abc import AsyncIterator, Callable
from functools import partial
from multiprocessing.context import SpawnProcess
from pathlib import Path
from uuid import UUID, uuid4

import pytest
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncEngine

from polaris.api.service import Service
from polaris.core.budget import Budget
from polaris.core.events import RunStatus
from polaris.core.journal import IdempotencyConflict, Journal, StaleWorker
from polaris.core.loop import AgentLoop
from polaris.core.quota import Quota
from polaris.core.scheduler import Claim, PoolOptions, Scheduler
from polaris.core.sessions import QueueFull, SessionNotFound, Sessions
from polaris.db import create_engine
from polaris.model.gateway import ModelGateway
from polaris.rag.chunking import Chunk
from polaris.rag.refine import Refinements
from polaris.rag.retrieve import Retriever
from polaris.rag.status import ALL
from polaris.tools.executor import ToolExecutor
from tests.integration.api_server import ALICE, BOB, Proxy, running_server
from tests.integration.test_quota import call, sums, tokens
from tests.integration.test_search import store
from tests.integration.test_worker import Setup

pytestmark = pytest.mark.integration


@pytest.fixture
async def pools(new_database: Callable[..., str]) -> AsyncIterator[tuple[AsyncEngine, AsyncEngine]]:
    url = new_database()
    a, b = create_engine(url), create_engine(url)
    try:
        yield a, b
    finally:
        await asyncio.gather(a.dispose(), b.dispose())


async def test_claim_and_fence(pools: tuple[AsyncEngine, AsyncEngine]) -> None:
    a, b = pools
    setup = Setup(a)
    rid = await setup.new_run()
    left, right = Scheduler(a, PoolOptions()), Scheduler(b, PoolOptions())
    owners = [c for c in await asyncio.gather(left.claim(), right.claim()) if c]
    assert len(owners) == 1
    old = owners[0]
    assert old.id == rid and not await left.renew(old)
    assert await right.claim() is None
    assert await Journal(b).request_cancel(rid, user_id=None)
    assert await left.renew(old)
    async with b.begin() as conn:
        await conn.execute(
            text("UPDATE runs SET lease_until=clock_timestamp()-interval '1 second'")
        )
    with pytest.raises(StaleWorker):
        await setup.journal.abandon_run(rid, "test", epoch=old.epoch)
    new = await right.claim()
    assert new and new.id == rid and new.epoch > old.epoch and new.crashes == 1
    with pytest.raises(StaleWorker):
        await left.renew(old)
    with pytest.raises(StaleWorker):
        await setup.journal.abandon_run(rid, "test", epoch=old.epoch)
    assert await right.renew(new)


async def test_user_limit_across_processes(pools: tuple[AsyncEngine, AsyncEngine]) -> None:
    a, b = pools
    setup = Setup(a)
    for _ in range(3):
        await setup.new_run()
    options = PoolOptions(per_user=1)
    owners = await asyncio.gather(*(Scheduler(pool, options).claim() for pool in (a, b, a)))
    assert sum(c is not None for c in owners) == 1
    assert await Scheduler(b, options).claim() is None


async def test_two_consumers_and_live_reservations(pools: tuple[AsyncEngine, AsyncEngine]) -> None:
    a, b = pools
    one, two = Setup(a), Setup(b)
    owner, other = Quota(a), Quota(b)
    blocked = asyncio.Event()
    release = asyncio.Event()

    async def hold(question: str) -> None:
        blocked.set()
        await release.wait()

    one.provider.on_call = hold
    async with one.running(pool=PoolOptions(concurrency=1), holder=owner.holder) as api:
        await api.ready.wait()
        await call(owner, 50)
        rid = await one.new_run("first")
        await blocked.wait()
        async with two.running(pool=PoolOptions(role="worker", concurrency=1)) as worker:
            await worker.ready.wait()
            assert await other.give_up_lost() == 0
            assert await sums(owner) == (0, 50)
            await two.wait(await two.new_run("second"), RunStatus.SUCCEEDED)
            release.set()
            await one.wait(rid, RunStatus.SUCCEEDED)
            assert one.provider.questions == ["first"]
            assert two.provider.questions == ["second"]
    assert await other.give_up_lost() == 1


async def test_replay_before_admission(pools: tuple[AsyncEngine, AsyncEngine]) -> None:
    a, _ = pools
    sessions = Sessions(a, Journal(a))
    first = await sessions.create(user_id=ALICE)
    second = await sessions.create(user_id=ALICE)
    rid, _ = await sessions.start_run(
        first.id, "q", user_id=ALICE, budget=Budget(), idempotency_key="x", backlog=1
    )
    assert (
        await sessions.start_run(
            first.id, "q", user_id=ALICE, budget=Budget(), idempotency_key="x", backlog=1
        )
    ) == (rid, False)
    with pytest.raises(QueueFull):
        await sessions.start_run(second.id, "q", user_id=ALICE, budget=Budget(), backlog=1)


async def test_parent_window_is_scoped(pools: tuple[AsyncEngine, AsyncEngine]) -> None:
    a, _ = pools
    await store(
        a,
        [
            Chunk("other section", ("B",), 1),
            Chunk("needle", ("A",), 1),
            Chunk("context", ("A",), 1),
            Chunk("next page", ("A",), 2),
        ],
    )
    await store(a, ["needle", "other user"], user=BOB)
    retriever = Retriever(a, None, refinements=Refinements(True, True, True))
    found = await retriever.search(
        "请搜索needle", user_id=ALICE, scope=ALL, limit=1, run_id=uuid4()
    )
    assert [h.text for h in found.hits] == ["needle"]
    assert [h.text for h in found.context] == ["context"]
    assert found.hits[0].chunk_id != found.context[0].chunk_id


async def test_clean_handoff_fences_without_charging_a_crash(
    pools: tuple[AsyncEngine, AsyncEngine],
) -> None:
    a, b = pools
    one, two = Scheduler(a, PoolOptions()), Scheduler(b, PoolOptions())
    setup = Setup(a)
    rid = await setup.new_run()
    first = await one.claim()
    assert first
    await one.release(first)
    with pytest.raises(StaleWorker):
        await setup.journal.abandon_run(rid, "test", epoch=first.epoch)
    second = await two.claim()
    assert second and second.epoch > first.epoch and second.crashes == 0
    await one.release(first)
    assert not await two.renew(second)


async def test_lock_skip_and_takeover(pools: tuple[AsyncEngine, AsyncEngine]) -> None:
    a, b = pools
    setup = Setup(a)
    first = await setup.new_run("first")
    second = await setup.new_run("second")
    async with a.begin() as conn:
        await conn.execute(text("SELECT id FROM runs WHERE id=:id FOR UPDATE"), {"id": first})
        async with asyncio.timeout(2):
            claim = await Scheduler(b, PoolOptions()).claim()
        assert claim and claim.id == second
    async with b.begin() as conn:
        await conn.execute(
            text("UPDATE runs SET lease_until=now()-interval '1 second' WHERE id=:id"),
            {"id": second},
        )
    async with setup.running(pool=PoolOptions(role="worker")):
        await setup.wait(first, RunStatus.SUCCEEDED)
        await setup.wait(second, RunStatus.SUCCEEDED)
        assert sorted(setup.provider.questions) == ["first", "second"]


async def test_pool_recovers_after_three_seconds_offline(new_database: Callable[..., str]) -> None:
    proxy = Proxy(new_database())
    await proxy.up()
    engine = create_engine(proxy.url)
    setup = Setup(engine)
    service = Service(
        engine,
        AgentLoop(ModelGateway(setup.provider), ToolExecutor(setup.tools)),
        pool=PoolOptions(lease_s=6),
    )
    service.worker._lock_check_s = 0.2
    service.worker._retry_delay_s = 0.1
    blocked = asyncio.Event()

    async def hold_first(question: str) -> None:
        if not blocked.is_set():
            blocked.set()
            await asyncio.Event().wait()

    setup.provider.on_call = hold_first
    try:
        async with asyncio.timeout(30):
            await service.start()
            old = service.workflows._sweeper
            rid = await setup.new_run()
            await blocked.wait()
            await proxy.down()
            await asyncio.sleep(3)
            assert service.health == "recovering"
            await proxy.up()
            while not service.worker.ready.is_set():
                assert service.worker_running
                await asyncio.sleep(0.05)
            assert old and old.done()
            new = service.workflows._sweeper
            assert new and not new.done() and not service.workflows._closed
            await setup.wait(rid, RunStatus.SUCCEEDED)
            await setup.wait(await setup.new_run("next"), RunStatus.SUCCEEDED)
    finally:
        await service.stop()
        await engine.dispose()
        await proxy.down()


async def test_pool_does_not_repeatedly_charge_bystanders(
    pools: tuple[AsyncEngine, AsyncEngine], monkeypatch: pytest.MonkeyPatch
) -> None:
    setup = Setup(pools[0])
    healthy = [await setup.new_run("healthy") for _ in range(3)]
    poison = await setup.new_run("poison")
    crashed = asyncio.Event()

    async def die(question: str) -> None:
        if question == "poison":
            crashed.set()
            await asyncio.Event().wait()
        await asyncio.sleep(0.3)

    async def no_handoff(self: Scheduler, claim: Claim) -> None:
        pass  # simulate process death, leaving the recorded lease exactly as it was

    setup.provider.on_call = die
    monkeypatch.setattr(Scheduler, "release", no_handoff)
    for _ in range(6):
        crashed.clear()
        async with setup.running(pool=PoolOptions(), max_resumes=3):
            dying = asyncio.create_task(crashed.wait())
            failed = asyncio.create_task(setup.wait(poison, RunStatus.FAILED))
            try:
                await asyncio.wait({dying, failed}, return_when=asyncio.FIRST_COMPLETED)
            finally:
                dying.cancel()
                failed.cancel()
                await asyncio.gather(dying, failed, return_exceptions=True)
        if (await setup.get(poison)).status is RunStatus.FAILED:
            break
        async with pools[1].begin() as conn:
            await conn.execute(
                text(
                    "UPDATE runs SET lease_until = clock_timestamp() - interval '1 second' "
                    "WHERE lease_until IS NOT NULL AND status = 'running'"
                )
            )
    assert (await setup.get(poison)).status_reason == "recovery_failed"
    for rid in healthy:
        row = await setup.get(rid)
        assert row.status is RunStatus.SUCCEEDED and row.resume_count <= 2


async def test_periodic_reaper_charges_only_abandoned_reservations(
    pools: tuple[AsyncEngine, AsyncEngine],
) -> None:
    a, b = pools
    setup = Setup(a)
    service = Service(a, AgentLoop(ModelGateway(setup.provider), ToolExecutor(setup.tools)))
    owner = Quota(b)
    live = asyncio.create_task(service._reap(interval=0.05))
    try:
        async with setup.running(pool=PoolOptions(role="worker"), holder=owner.holder) as worker:
            await worker.ready.wait()
            call_id = await call(owner, 50)
            await asyncio.sleep(0.2)
            assert await sums(owner) == (0, 50)
        async with asyncio.timeout(3):
            while await sums(owner) != (50, 0):
                await asyncio.sleep(0.05)
        await owner.settle(call_id, tokens(8), estimated=False)
        assert await sums(owner) == (8, 0)
    finally:
        live.cancel()
        await asyncio.gather(live, return_exceptions=True)


async def test_ask_route_is_durable_across_retries_and_processes(
    pools: tuple[AsyncEngine, AsyncEngine], monkeypatch: pytest.MonkeyPatch
) -> None:
    def app(engine: AsyncEngine) -> Service:
        setup = Setup(engine)
        service = Service(
            engine,
            AgentLoop(ModelGateway(setup.provider), ToolExecutor(setup.tools)),
            pool=PoolOptions(backlog=1),
        )
        service.workflows.stop_now()  # inspect admitted requests without running them
        return service

    a, b = map(app, pools)
    session = await a.sessions.create(user_id=ALICE)

    async def submit(service: Service, mode: str, content: str = "q") -> tuple[str, UUID]:
        return await service.ask(session.id, content, mode, user_id=ALICE, key="same")

    accepted = await asyncio.gather(*(submit(s, "auto") for s in (a, b, a, b)))
    assert len(set(accepted)) == 1 and accepted[0][0] == "chat"
    monkeypatch.setattr("polaris.api.service.route_question", lambda q: "adaptive")
    assert await submit(b, "auto") == accepted[0]
    for other in ("chat", "single", "adaptive"):
        with pytest.raises(IdempotencyConflict):
            await submit(b, other)
    with pytest.raises(IdempotencyConflict):
        await submit(b, "auto", "new")
    with pytest.raises(SessionNotFound):
        await b.ask(session.id, "q", "auto", user_id=BOB, key="same")
    second = await b.sessions.create(user_id=ALICE)
    with pytest.raises(QueueFull):
        await b.ask(second.id, "q", "chat", user_id=ALICE, key="same")
    # Failed admission must not reserve a key.
    report = await b.ask(second.id, "q", "single", user_id=ALICE, key="same")
    assert report[0] == "single"
    assert await a.ask(second.id, "q", "single", user_id=ALICE, key="same") == report
    with pytest.raises(IdempotencyConflict):
        await a.ask(second.id, "q", "chat", user_id=ALICE, key="same")
    async with pools[0].connect() as conn:
        assert await conn.scalar(text("SELECT count(*) FROM ask_requests")) == 2
        assert await conn.scalar(text("SELECT count(*) FROM runs")) == 1
        assert await conn.scalar(text("SELECT count(*) FROM workflows")) == 1


async def test_ask_http_conflict(new_database: Callable[..., str]) -> None:
    async with running_server(new_database()) as server:
        path = f"/v1/sessions/{await server.api.session()}/ask"
        headers = {"Idempotency-Key": "k"}
        body = {"content": "hello", "mode": "chat"}
        first = await server.api.call("POST", path, 202, headers=headers, json=body)
        assert first["route"] == "chat"
        assert await server.api.call("POST", path, 202, headers=headers, json=body) == first
        error = await server.api.call(
            "POST", path, 409, headers=headers, json={**body, "mode": "adaptive"}
        )
        assert error["error"]["code"] == "idempotency_conflict"


async def test_busy_workers_skip_a_suspect_without_blocking_chat(
    pools: tuple[AsyncEngine, AsyncEngine],
) -> None:
    a, b = pools
    left, right = Setup(a), Setup(b)
    # The oldest row becomes a suspect only when its second lease expires.
    suspect = await left.new_run("suspect", running=True)
    async with a.begin() as conn:
        await conn.execute(
            text(
                "UPDATE runs SET resume_count=1, lease_until=now()+interval '1 hour' WHERE id=:id"
            ),
            {"id": suspect},
        )
    gates = [asyncio.Event(), asyncio.Event()]
    started = [asyncio.Event(), asyncio.Event()]
    alone: list[bool] = []

    async def hold(index: int, question: str) -> None:
        if question == "suspect":
            alone.append(gates[index].is_set())
        elif question == "long":
            if started[index].is_set():
                # Keep this worker from taking all four jobs before its peer starts.
                await started[1 - index].wait()
            else:
                started[index].set()
                await gates[index].wait()

    left.provider.on_call = partial(hold, 0)
    right.provider.on_call = partial(hold, 1)
    options = PoolOptions(role="worker", concurrency=2)
    async with left.running(pool=options) as one, right.running(pool=options) as two:
        await asyncio.gather(one.ready.wait(), two.ready.wait())
        # Each process blocks on its first long job. A burst fills both pools.
        for _ in range(4):
            await left.new_run("long")
        await asyncio.gather(*(event.wait() for event in started))
        async with b.begin() as conn:
            await conn.execute(
                text("UPDATE runs SET lease_until=now()-interval '1 second' WHERE id=:id"),
                {"id": suspect},
            )
        chats = [await left.new_run("short") for _ in range(10)]
        async with asyncio.timeout(2):
            await asyncio.gather(*(left.wait(rid, RunStatus.SUCCEEDED) for rid in chats))
        assert not alone
        assert (await left.get(suspect)).resume_count == 1
        gates[0].set()
        await left.wait(suspect, RunStatus.SUCCEEDED)
        assert alone == [True]
        gates[1].set()


async def test_only_one_busy_worker_drains_for_an_overdue_suspect(
    pools: tuple[AsyncEngine, AsyncEngine],
) -> None:
    a, b = pools
    setup = Setup(a)
    ordinary = await setup.new_run("older chat")
    suspect = await setup.new_run("overdue", running=True)
    async with a.begin() as conn:
        await conn.execute(
            text(
                "UPDATE runs SET resume_count=1, lease_until=now()-interval '61 seconds' "
                "WHERE id=:id"
            ),
            {"id": suspect},
        )
    # Two independent sessions compete for the same advisory lock while busy.
    pools_ = [Scheduler(e, PoolOptions(role="worker")) for e in (a, b)]
    gate = asyncio.Event()

    async def long() -> None:
        await gate.wait()

    async def elect(pool: Scheduler, active: set[asyncio.Task[None]]) -> Claim | None:
        async with pool.admit(active) as item:
            return item

    jobs = [asyncio.create_task(long()) for _ in pools_]
    elections = []
    for pool, job in zip(pools_, jobs, strict=True):
        active = {job}
        job.add_done_callback(active.discard)
        elections.append(asyncio.create_task(elect(pool, active)))
    try:
        async with asyncio.timeout(4):
            done, waiting = await asyncio.wait(elections, return_when=asyncio.FIRST_COMPLETED)
            assert len(done) == len(waiting) == 1
            peer = done.pop()
            assert peer.result() is None
            claim = await pools_[elections.index(peer)].claim()
            assert claim and claim.id == ordinary
            assert (await setup.get(suspect)).resume_count == 1
            # Even a newly idle peer must respect the election while the winner drains.
            async with pools_[elections.index(peer)].admit(set()) as other:
                assert other is None
            # A new regular task must not starve the overdue run after drain.
            await setup.new_run("still busy")
            gate.set()
            isolated = await waiting.pop()
            assert isolated and isolated.id == suspect and isolated.crashes == 2
    finally:
        gate.set()
        for task in elections:
            task.cancel()
        await asyncio.gather(*jobs, *elections, return_exceptions=True)


@pytest.mark.parametrize(
    ("count", "age", "expected"), [(1, None, 1), (2, None, 2), (0, 1, 1), (1, 1, 2)]
)
async def test_busy_filter_matches_the_crash_count(
    pools: tuple[AsyncEngine, AsyncEngine], count: int, age: int | None, expected: int
) -> None:
    a, b = pools
    rid = await Setup(a).new_run(running=True)
    async with a.begin() as conn:
        await conn.execute(
            text(
                "UPDATE runs SET resume_count=:count, lease_until=now()-make_interval(secs=>:age) "
                "WHERE id=:id"
            ),
            {"id": rid, "count": count, "age": age},
        )
    scheduler = Scheduler(b, PoolOptions())
    claim = await scheduler.claim()
    if expected >= 2:
        assert claim is None
        async with scheduler.admit(set()) as item:
            claim = item
    assert claim and claim.id == rid and claim.crashes == expected


def _pool_process(url: str, path: Path) -> None:
    """Real process and database sessions, with file gates in place of slow model calls."""

    async def run() -> None:
        engine = create_engine(url)
        setup = Setup(engine)

        async def hold(question: str) -> None:
            if question.startswith("suspect"):
                (path / f"{question}.{os.getpid()}").touch()
                try:
                    while not (path / f"finish-{question}").exists():
                        await asyncio.sleep(0.02)
                except asyncio.CancelledError:
                    (path / f"cancelled-{question}.{os.getpid()}").touch()
                    raise

        setup.provider.on_call = hold
        options = PoolOptions(role="worker", concurrency=4, lease_s=6)
        async with asyncio.TaskGroup() as tasks:
            worker = setup.worker(pool=options)
            tasks.create_task(worker.run())
            await worker.ready.wait()
            (path / f"ready-{os.getpid()}").touch()
            await asyncio.Future[None]()

    asyncio.run(run())


async def _markers(path: Path, pattern: str = "suspect*.*") -> set[Path]:
    return await asyncio.to_thread(lambda: set(path.glob(pattern)))


async def _started(path: Path, previous: set[Path]) -> Path:
    async with asyncio.timeout(10):
        while not (new := await _markers(path) - previous):
            await asyncio.sleep(0.02)
        assert len(new) == 1
        return new.pop()


type SuspectPool = tuple[Setup, dict[str, UUID], list[SpawnProcess]]


@pytest.fixture
async def suspect_pool(
    pools: tuple[AsyncEngine, AsyncEngine], tmp_path: Path
) -> AsyncIterator[SuspectPool]:
    a, _ = pools
    setup = Setup(a)
    ids = {f"suspect{i}": await setup.new_run(f"suspect{i}", running=True) for i in range(3)}
    async with a.begin() as conn:
        await conn.execute(text("UPDATE runs SET resume_count=1, lease_until=now()+interval '1h'"))
    url = a.url.render_as_string(hide_password=False)
    ctx = multiprocessing.get_context("spawn")
    workers = [ctx.Process(target=_pool_process, args=(url, tmp_path)) for _ in range(3)]

    try:
        for proc in workers:
            proc.start()
        async with asyncio.timeout(30):
            while len(await _markers(tmp_path, "ready-*")) < 3:
                assert all(proc.is_alive() for proc in workers)
                await asyncio.sleep(0.05)
        async with a.begin() as conn:
            await conn.execute(text("UPDATE runs SET lease_until=now()-interval '1s'"))
        yield setup, ids, workers
    finally:
        for proc in workers:
            if proc.is_alive():
                proc.kill()
            if proc.pid is not None:
                await asyncio.to_thread(proc.join, 5)


async def test_three_processes_serialize_suspects_and_survive_holder_death(
    suspect_pool: SuspectPool, tmp_path: Path
) -> None:
    setup, ids, workers = suspect_pool
    first = await _started(tmp_path, set())
    # Leave the first model blocked. Even after all workers have polled, no
    # other suspect should start, and all ten ordinary jobs must finish.
    await asyncio.sleep(0.65)
    assert await _markers(tmp_path) == {first}
    # They share three slots of one user and a full worker looks again after 0.5 s: about 2 s.
    async with asyncio.timeout(10):
        chats = [await setup.new_run("short") for _ in range(10)]
        await asyncio.gather(*(setup.wait(rid, RunStatus.SUCCEEDED) for rid in chats))
    assert await _markers(tmp_path) == {first}
    (tmp_path / f"finish-{first.stem}").touch()
    second = await _started(tmp_path, {first})
    assert first.stem != second.stem
    rid = ids[second.stem]
    before = await setup.get(rid)
    holder = next(p for p in workers if p.pid == int(second.suffix[1:]))
    holder.kill()
    await asyncio.to_thread(holder.join, 5)
    assert not holder.is_alive()
    # Another suspect can proceed immediately, but the dead owner's run
    # cannot be taken again while its lease is live.
    async with asyncio.timeout(3):
        third = await _started(tmp_path, {first, second})
    assert {first.stem, second.stem, third.stem} == set(ids)
    assert (await setup.get(rid)).worker_epoch == before.worker_epoch
    (tmp_path / f"finish-{third.stem}").touch()
    retry = await _started(tmp_path, {first, second, third})
    assert retry.stem == second.stem
    assert (await setup.get(rid)).worker_epoch > before.worker_epoch
    (tmp_path / f"finish-{retry.stem}").touch()
    async with asyncio.timeout(3):
        await asyncio.gather(*(setup.wait(run, RunStatus.SUCCEEDED) for run in ids.values()))


async def test_isolation_timeout_covers_the_claim_transaction_and_only_the_winner(
    pools: tuple[AsyncEngine, AsyncEngine],
) -> None:
    a, b = pools
    options = PoolOptions(lease_s=6)
    owner, peer = Scheduler(a, options), Scheduler(b, options)
    settings = text(
        "SELECT current_setting('idle_session_timeout'), "
        "current_setting('idle_in_transaction_session_timeout')"
    )
    async with a.connect() as stalled, b.connect() as other:
        try:
            # Simulate a freeze immediately after election, before any other
            # statement or COMMIT. The lock and both timeouts must be atomic.
            assert await owner._try_isolation(stalled)
            async with other.begin():
                before = (await other.execute(settings)).one()
                assert not await peer._try_isolation(other)
            async with other.begin():
                assert (await other.execute(settings)).one() == before

            async with asyncio.timeout(10):
                while True:
                    async with other.begin():
                        if await peer._try_isolation(other):
                            break
                    await asyncio.sleep(0.25)
            assert (await other.execute(settings)).one() == ("6s", "6s")
        finally:
            await asyncio.gather(stalled.invalidate(), other.invalidate())


@pytest.mark.skipif(not hasattr(signal, "SIGSTOP"), reason="needs POSIX stop and continue")
async def test_frozen_holder_loses_isolation_and_cannot_resume_writing(
    suspect_pool: SuspectPool, tmp_path: Path
) -> None:
    setup, ids, workers = suspect_pool
    first = await _started(tmp_path, set())
    pid = int(first.suffix[1:])
    holder = next(p for p in workers if p.pid == pid)
    rid = ids[first.stem]
    old = await setup.get(rid)

    # Longer than the six-second lease. Heartbeats keep a healthy session alive.
    await asyncio.sleep(7)
    assert await _markers(tmp_path) == {first}
    assert (await setup.get(rid)).worker_epoch == old.worker_epoch
    assert holder.is_alive()
    os.kill(pid, signal.SIGSTOP)
    seen = {first}
    pending = set(ids)
    resumed = False
    try:
        while pending:
            marker = await _started(tmp_path, seen)
            seen.add(marker)
            pending.remove(marker.stem)
            if marker.stem == first.stem:
                assert marker != first
                current = await setup.get(rid)
                assert current.worker_epoch > old.worker_epoch
                assert current.resume_count == old.resume_count + 1
                os.kill(pid, signal.SIGCONT)
                resumed = True
                async with asyncio.timeout(3):
                    while not (tmp_path / f"cancelled-{first.name}").exists():
                        await asyncio.sleep(0.02)
                assert holder.is_alive()
                with pytest.raises(StaleWorker):
                    await setup.journal.abandon_run(rid, "old writer", epoch=old.worker_epoch)
                assert (await setup.get(rid)).worker_epoch == current.worker_epoch
            (tmp_path / f"finish-{marker.stem}").touch()
        async with asyncio.timeout(3):
            await asyncio.gather(*(setup.wait(run, RunStatus.SUCCEEDED) for run in ids.values()))
        assert await _markers(tmp_path) == seen
    finally:
        if not resumed and holder.is_alive():
            os.kill(pid, signal.SIGCONT)


async def test_single_worker_finishes_both_kinds_of_work(
    pools: tuple[AsyncEngine, AsyncEngine],
) -> None:
    setup = Setup(pools[0])
    suspect = await setup.new_run("suspect", running=True)
    async with pools[0].begin() as conn:
        await conn.execute(text("UPDATE runs SET resume_count=1, lease_until=now()-interval '61s'"))
    chat = await setup.new_run("chat")
    async with setup.running(pool=PoolOptions(role="worker", concurrency=1)):
        await setup.wait(suspect, RunStatus.SUCCEEDED)
        await setup.wait(chat, RunStatus.SUCCEEDED)
    assert setup.provider.questions == ["suspect", "chat"]


async def test_lost_isolation_session_stops_heartbeat_without_reviving_or_stealing_lease(
    pools: tuple[AsyncEngine, AsyncEngine],
) -> None:
    a, b = pools
    setup = Setup(a)
    rid = await setup.new_run("suspect", running=True)
    async with a.begin() as conn:
        await conn.execute(text("UPDATE runs SET resume_count=1, lease_until=now()-interval '1s'"))
    owner, peer = Scheduler(a, PoolOptions()), Scheduler(b, PoolOptions())
    stopped = asyncio.Event()

    async def lose_session() -> None:
        try:
            async with b.begin() as conn:
                # Only target the test's session in the new, dedicated database.
                pid, state, xact = (
                    await conn.execute(
                        text(
                            "SELECT a.pid, a.state, a.xact_start FROM pg_locks l "
                            "JOIN pg_stat_activity a USING(pid) WHERE a.datname=current_database() "
                            "AND l.locktype='advisory' AND l.classid=0 "
                            "AND l.objid=8402177 AND l.granted"
                        )
                    )
                ).one()
                assert state == "idle" and xact is None
                await conn.execute(text("SELECT id FROM runs FOR UPDATE NOWAIT"))
                assert await conn.scalar(text("SELECT pg_terminate_backend(:pid)"), {"pid": pid})
            await asyncio.Event().wait()
        finally:
            stopped.set()

    async with owner.admit(set()) as old:
        assert old and old.id == rid and old.crashes == 2
        async with asyncio.timeout(4):
            with pytest.raises(StaleWorker):
                await owner.execute(old, asyncio.Event(), lose_session)
        assert stopped.is_set()
    async with peer.admit(set()) as early:
        assert early is None
    assert (await setup.get(rid)).worker_epoch == old.epoch
    async with b.begin() as conn:
        await conn.execute(text("UPDATE runs SET lease_until=now()-interval '1s'"))
    async with peer.admit(set()) as retry:
        assert retry and retry.id == rid and retry.epoch > old.epoch and retry.crashes == 3
        with pytest.raises(StaleWorker):
            await setup.journal.abandon_run(rid, "old writer", epoch=old.epoch)


async def test_shutdown_hands_off_isolated_job_only_after_the_model_stops(
    pools: tuple[AsyncEngine, AsyncEngine],
) -> None:
    a, b = pools
    setup = Setup(a)
    rid = await setup.new_run("suspect", running=True)
    async with a.begin() as conn:
        await conn.execute(text("UPDATE runs SET resume_count=2 WHERE id=:id"), {"id": rid})
    started = asyncio.Event()
    released_too_soon = []

    async def hold(question: str) -> None:
        started.set()
        try:
            await asyncio.Event().wait()
        finally:
            async with b.begin() as conn:
                released_too_soon.append(
                    await conn.scalar(text("SELECT pg_try_advisory_xact_lock(8402177)"))
                )

    setup.provider.on_call = hold
    options = PoolOptions(role="worker")
    async with setup.running(pool=options):
        await started.wait()
        old = await setup.get(rid)
    assert released_too_soon == [False]
    async with Scheduler(b, options).admit(set()) as handoff:
        assert handoff and handoff.id == rid and handoff.crashes == 2
        assert handoff.epoch > old.worker_epoch
