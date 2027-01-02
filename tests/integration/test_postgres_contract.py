"""Contract tests against a real PostgreSQL with pgvector (Plan.md §3, §4.4, §7).

Run with `make up && make test-integration`.
"""

from __future__ import annotations

import uuid
from typing import Any, TypedDict

import pytest
from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt
from sqlalchemy import text
from sqlalchemy.ext.asyncio import create_async_engine

from polaris.config import Settings

pytestmark = pytest.mark.integration


class GateState(TypedDict):
    plan: str
    approved_plan: str


def _build_graph() -> StateGraph[GateState]:
    def gate(state: GateState) -> dict[str, Any]:
        answer = interrupt({"plan": state["plan"]})
        return {"approved_plan": answer}

    builder = StateGraph(GateState)
    builder.add_node("gate", gate)
    builder.add_edge(START, "gate")
    builder.add_edge("gate", END)
    return builder


async def test_checkpointer_survives_a_new_saver_instance(settings: Settings) -> None:
    """Interrupt with one saver, resume with a fresh one, as after a process restart."""
    thread_id = f"contract-{uuid.uuid4()}"
    config: RunnableConfig = {"configurable": {"thread_id": thread_id}}

    async with AsyncPostgresSaver.from_conn_string(settings.libpq_database_url) as saver:
        await saver.setup()  # creates the checkpoint tables; safe to call repeatedly
        graph = _build_graph().compile(checkpointer=saver)
        first = await graph.ainvoke({"plan": "p1", "approved_plan": ""}, config, durability="sync")
        assert "__interrupt__" in first

    async with AsyncPostgresSaver.from_conn_string(settings.libpq_database_url) as saver:
        graph = _build_graph().compile(checkpointer=saver)
        snapshot = await graph.aget_state(config)
        assert snapshot.next == ("gate",)
        final = await graph.ainvoke(Command(resume="p1-ok"), config, durability="sync")

    assert final["approved_plan"] == "p1-ok"


async def test_pgvector_extension_and_hnsw_index(settings: Settings) -> None:
    engine = create_async_engine(settings.database_url)
    table = f"contract_vec_{uuid.uuid4().hex[:8]}"
    try:
        async with engine.begin() as conn:
            await conn.execute(text("CREATE EXTENSION IF NOT EXISTS vector"))
            version = (
                await conn.execute(
                    text("SELECT extversion FROM pg_extension WHERE extname = 'vector'")
                )
            ).scalar_one()
            assert version == "0.8.7"

            # 1024 dims is what the plan uses for text-embedding-v4 / bge-m3 (HNSW limit: 2000).
            await conn.execute(text(f"CREATE TABLE {table} (id int PRIMARY KEY, e vector(1024))"))
            await conn.execute(text(f"CREATE INDEX ON {table} USING hnsw (e vector_cosine_ops)"))
            near = [1.0] + [0.0] * 1023
            far = [0.0, 1.0] + [0.0] * 1022
            await conn.execute(
                text(f"INSERT INTO {table} VALUES (1, :near), (2, :far)"),
                {"near": str(near), "far": str(far)},
            )
            nearest = (
                await conn.execute(
                    text(f"SELECT id FROM {table} ORDER BY e <=> CAST(:q AS vector) LIMIT 1"),
                    {"q": str(near)},
                )
            ).scalar_one()
            assert nearest == 1
    finally:
        async with engine.begin() as conn:
            await conn.execute(text(f"DROP TABLE IF EXISTS {table}"))
        await engine.dispose()
