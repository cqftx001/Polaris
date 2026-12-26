"""Running a graph so that it survives a crash (Plan.md §4.4).

The tables are made by our migrations. Threads have no owner in them: who offers a workflow
to users has to check whose thread it is.
"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Mapping
from contextlib import asynccontextmanager
from typing import Any
from weakref import WeakValueDictionary

from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from langgraph.graph.state import CompiledStateGraph
from langgraph.types import Command
from psycopg import AsyncConnection
from psycopg.rows import DictRow, dict_row
from psycopg_pool import AsyncConnectionPool

from polaris.core.budget import Budget, BudgetUsage, TokenUsage
from polaris.workflow.runs import BY_RUN
from polaris.workflow.state import MAX_PARALLEL

_locks: WeakValueDictionary[str, asyncio.Lock] = WeakValueDictionary()

type Graph = CompiledStateGraph[Any, Any, Any, Any]

# What a state may hold besides plain data. LangGraph would restore any class by its name.
_STORED = [(kind.__module__, kind.__name__) for kind in (Budget, BudgetUsage, TokenUsage)]


@asynccontextmanager
async def checkpointer(
    libpq_url: str, *, connections: int = 2
) -> AsyncIterator[AsyncPostgresSaver]:
    pool: AsyncConnectionPool[AsyncConnection[DictRow]] = AsyncConnectionPool(
        libpq_url,
        min_size=1,
        max_size=connections,
        open=False,
        # What the saver asks for.
        kwargs={"autocommit": True, "prepare_threshold": 0, "row_factory": dict_row},
        check=AsyncConnectionPool.check_connection,  # the database may have been restarted
    )
    async with pool:
        serde = JsonPlusSerializer(allowed_msgpack_modules=_STORED)
        yield AsyncPostgresSaver(pool, serde=serde)


def _lock(thread: str) -> asyncio.Lock:
    """Two at once would both go on from the same state. There is only one process."""
    return _locks.setdefault(thread, asyncio.Lock())


def config_for(thread: str) -> RunnableConfig:
    return {"configurable": {"thread_id": thread}, "max_concurrency": MAX_PARALLEL}


async def start(graph: Graph, thread: str, state: Mapping[str, Any]) -> dict[str, Any]:
    """Until the graph ends or needs an answer: then the result has ``__interrupt__``."""
    async with _lock(thread):
        return await _invoke(graph, thread, dict(state))


async def go_on(graph: Graph, thread: str) -> dict[str, Any]:
    """After a crash or an error. The nodes that had not finished run again."""
    async with _lock(thread):
        return await _invoke(graph, thread, None)


async def resume(graph: Graph, thread: str, answers: Mapping[str, Any]) -> dict[str, Any]:
    """After an interrupt. ``answers`` by what they are about (see ``runs.ask``). Questions
    without an answer are asked again."""
    async with _lock(thread):
        snapshot = await graph.aget_state(config_for(thread))
        given = {}
        for waiting in snapshot.interrupts:
            about = waiting.value["about"]
            same = sum(other.value["about"] == about for other in snapshot.interrupts)
            if same > 1 and not about.startswith(BY_RUN):
                raise ValueError(f"two questions are both about {about!r}")
            if about in answers:
                given[waiting.id] = {"about": about, "answer": answers[about]}
        if not given:
            raise ValueError("the workflow does not wait for any of these answers")
        return await _invoke(graph, thread, Command(resume=given))


async def _invoke(graph: Graph, thread: str, given: Any) -> dict[str, Any]:
    # "sync": the next nodes only start once the state is stored. Otherwise a crash could
    # take back a state that runs have been started from.
    result: dict[str, Any] = await graph.ainvoke(given, config_for(thread), durability="sync")
    return result
