"""多 worker 压测：真进程、真 PostgreSQL、模拟模型（每次调用固定等待）。

每个任务：模型调用 -> 查询工具 -> 模型调用，共两次模型调用。任务直接入库，不经过 HTTP 接口。
每次运行都新建一个 bench_* 数据库，结束后删掉，不碰已有数据。

用法（在仓库根目录，先 `make up`）：
    export BENCH_PG=postgresql://polaris:polaris@localhost:5432
    uv run python -m bench.pool_bench scale <进程数> <每进程并发> <任务数> <延迟ms>
    uv run python -m bench.pool_bench kill <任务数> <延迟ms>

环境变量 LIMIT 是最长等待秒数，默认 400。结果和限制见同目录的 README.zh-CN.md。
"""

from __future__ import annotations

import asyncio
import json
import multiprocessing
import os
import sys
import time
from collections.abc import AsyncGenerator
from multiprocessing.process import BaseProcess
from typing import Any
from uuid import UUID, uuid4

import psycopg
from alembic import command
from psycopg import sql
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncEngine

from polaris.core.budget import Budget
from polaris.core.messages import UserMessage
from polaris.core.scheduler import PoolOptions
from polaris.db import create_engine
from polaris.model.types import Finish, ModelRequest, TextDelta, ToolCallComplete, Usage
from tests.integration.conftest import alembic_config
from tests.integration.test_worker import Setup

USERS = 200


def child(url: str, slots: int, delay: float, lease: int) -> None:
    """一个纯 worker 进程，一直认领任务，直到被杀。"""

    async def run() -> None:
        setup = Setup(create_engine(url))

        async def stream(
            request: ModelRequest,
        ) -> AsyncGenerator[TextDelta | ToolCallComplete | Usage | Finish]:
            await asyncio.sleep(delay)
            if any(m.role == "tool" for m in request.messages):
                yield TextDelta("ok")
                yield Finish("stop")
            else:
                yield ToolCallComplete("c0", "look", {})
                yield Finish("tool_calls")

        setup.provider.stream = stream  # type: ignore[method-assign]
        pool = PoolOptions(role="worker", concurrency=slots, lease_s=lease)
        await setup.worker(pool=pool).run()

    asyncio.run(run())


async def measure(
    engine: AsyncEngine, ps: list[BaseProcess], n: int, kills: int, limit: float
) -> dict[str, Any]:
    async def rows(query: str) -> list[Any]:
        async with engine.connect() as conn:
            return list((await conn.execute(text(query))).all())

    journal = Setup(engine).journal
    await asyncio.sleep(6)  # 进程先就绪，再放入任务
    ids = [uuid4() for _ in range(n)]

    async def put(i: int) -> None:
        question = [UserMessage(content="q")]
        await journal.create_run(ids[i], question, user_id=f"u{i % USERS}", budget=Budget())

    start = time.monotonic()
    for k in range(0, n, 10):
        await asyncio.gather(*(put(i) for i in range(k, min(n, k + 10))))
    enqueue_s = time.monotonic() - start

    killed: list[dict[str, int]] = []
    lost: dict[UUID, int] = {}  # 被杀进程留下的任务和当时的 epoch
    while True:
        done = (
            await rows("SELECT count(*) FROM runs WHERE lower(status) NOT IN ('queued', 'running')")
        )[0][0]
        if len(killed) < kills and done >= n * (len(killed) + 1) / (kills + 2):
            ps[len(killed)].kill()
            await asyncio.sleep(2)
            # 存活进程每秒续租；2 秒后租约（6 秒）仍未更新的，就是被杀进程留下的任务
            orphans = await rows(
                "SELECT id, worker_epoch FROM runs WHERE lower(status) = 'running'"
                " AND lease_until < clock_timestamp() + interval '4.6 s'"
            )
            lost.update({r[0]: r[1] for r in orphans})
            killed.append({"done": done, "orphans": len(orphans)})
        if done == n or time.monotonic() - start > limit:
            break
        await asyncio.sleep(0.1)

    # 只取全部进程满载的中段：第 10% 到第 90% 个完成的任务
    first, last = int(n * 0.1), int(n * 0.9)
    middle = (
        await rows(
            "WITH f AS (SELECT max(created_at) t FROM run_events GROUP BY run_id),"
            " r AS (SELECT t, row_number() OVER (ORDER BY t) k FROM f)"
            f" SELECT extract(epoch FROM max(t) FILTER (WHERE k = {last})"
            f" - max(t) FILTER (WHERE k = {first})) FROM r"
        )
    )[0][0]
    final = {r[0]: (r[1], r[2]) for r in await rows("SELECT id, status, worker_epoch FROM runs")}
    return {
        "enqueue_s": round(enqueue_s, 1),
        "mid_rate": round((last - first) / float(middle), 1),
        "status": {r[0]: r[1] for r in await rows("SELECT status, count(*) FROM runs GROUP BY 1")},
        "killed": killed,
        "orphans": len(lost),
        "taken_over": sum(
            final[i][0] == "succeeded" and final[i][1] > epoch for i, epoch in lost.items()
        ),
        # 从任务表左连接，一个步骤都没有的任务也算进来
        "runs_not_2_steps": (
            await rows(
                "SELECT count(*) FROM (SELECT r.id FROM runs r LEFT JOIN steps s ON s.run_id = r.id"
                " GROUP BY r.id HAVING count(s.run_id) <> 2) x"
            )
        )[0][0],
    }


async def bench(
    procs: int, slots: int, n: int, delay: float, *, kills: int = 0, lease: int = 30
) -> None:
    base = os.environ["BENCH_PG"].rstrip("/")
    limit = float(os.getenv("LIMIT", "400"))
    name = f"bench_{uuid4().hex[:8]}"
    url = base.replace("postgresql://", "postgresql+psycopg://") + "/" + name
    ps: list[BaseProcess] = []
    with psycopg.connect(base + "/postgres", autocommit=True) as conn:
        conn.execute(sql.SQL("CREATE DATABASE {}").format(sql.Identifier(name)))
    try:
        command.upgrade(alembic_config(url), "head")
        engine = create_engine(url)
        ctx = multiprocessing.get_context("spawn")
        for _ in range(procs):
            p: BaseProcess = ctx.Process(target=child, args=(url, slots, delay, lease))
            p.start()
            ps.append(p)
        try:
            found = await measure(engine, ps, n, kills, limit)
        finally:
            await engine.dispose()
    finally:
        for p in ps:
            p.kill()
            p.join()
        with psycopg.connect(base + "/postgres", autocommit=True) as conn:
            conn.execute(sql.SQL("DROP DATABASE {} WITH (FORCE)").format(sql.Identifier(name)))
    given = {"procs": procs, "slots": slots, "n": n, "delay_ms": delay * 1000, "lease_s": lease}
    print(json.dumps(given | found), flush=True)


def main(args: list[str]) -> None:
    match args:
        case ["scale", procs, slots, n, delay]:
            asyncio.run(bench(int(procs), int(slots), int(n), int(delay) / 1000))
        case ["kill", n, delay]:
            # 固定 4 进程、每进程并发 4；租约取最小值 6 秒，让接管在压测时间内发生
            asyncio.run(bench(4, 4, int(n), int(delay) / 1000, kills=2, lease=6))
        case _:
            sys.exit(__doc__)


if __name__ == "__main__":
    main(sys.argv[1:])
