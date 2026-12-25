# Dependencies: verified versions and APIs (T0.1)

Checked on 2026-12-24. `uv.lock` pins the exact versions; `pyproject.toml` allows updates up to the next major version.

## Runtime and infrastructure

| Component | Locked version | Where it was checked |
|---|---|---|
| Python | 3.12 (`.python-version`; supports 3.12–3.13) | — |
| langgraph | 1.3.6 | PyPI; API inspected in an installed env; contract tests |
| langgraph-checkpoint | 4.4.2 | pulled in by langgraph |
| langgraph-checkpoint-postgres | 3.3.0 (released 2026-12-10) | PyPI page; contract test against PostgreSQL |
| mcp (Python SDK) | 2.4.1 (released 2026-12-23) | PyPI page; v2 migration guide; contract test |
| pgvector (Python) | 0.5.1 | PyPI; API inspected |
| pgvector (extension) | 0.8.7, image `pgvector/pgvector:0.8.7-pg16` | pgvector README; contract test reads `extversion` |
| PostgreSQL | 16 | — |
| Redis | 7.4 (`redis:7.4-alpine`), client `redis` 8.2.1 | contract test |
| SQLAlchemy | 2.1.10 (async) | — |
| psycopg | 3.3.11 (+ psycopg-pool 3.3.4) | required by the checkpointer |
| pydantic | 2.14.4 | — |
| openai | 3.76.1 | — |
| fastapi / uvicorn | 0.168.4 / 0.58.0 | — |
| alembic | 1.20.1 | — |

Dev tools: pytest 9.2.0, pytest-asyncio 1.5.0, ruff 0.17.8, mypy 2.5.0, uv 0.11.32.

## APIs the plan depends on

**LangGraph 1.3.6**
- `from langgraph.graph import StateGraph, START, END`; `compile(checkpointer=...)`.
- `from langgraph.types import Send, interrupt, Command, Durability`.
- `Send(node, arg)` fans out; a reducer such as `Annotated[list, operator.add]` merges results.
- `interrupt(value)` pauses; `invoke(Command(resume=...), config)` continues.
- `invoke/ainvoke(..., durability=...)` with `Durability = Literal["sync", "async", "exit"]`. Polaris uses `"sync"` so a checkpoint is written before the next step starts.
- **On resume, the interrupted node runs again from its first line.** Checked by `tests/contract/test_langgraph_contract.py::test_interrupt_resume_reruns_node_from_the_top`. This is why Plan.md §4.4 / §14.1 require deterministic run IDs for Harness calls made from nodes.

**langgraph-checkpoint-postgres 3.3.0**
- `from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver`; `async with AsyncPostgresSaver.from_conn_string(url) as saver: await saver.setup()`.
- `setup()` creates the checkpoint tables. The PyPI page says to call it the first time; calling it again is harmless (checked by running the test repeatedly).
- It uses psycopg 3, not asyncpg. When creating a connection by hand, the page requires `autocommit=True` and `row_factory=dict_row`. `from_conn_string` handles this.
- The URL must be a plain `postgresql://...` URL (see `Settings.libpq_database_url`).
- A graph interrupted with one saver instance resumes with a new one: `tests/integration/test_postgres_contract.py::test_checkpointer_survives_a_new_saver_instance`.

**MCP Python SDK 2.4.1**
- v2 renamed `FastMCP` to `MCPServer` (`from mcp.server.mcpserver import MCPServer`); constructor arguments after `name` are keyword-only; transport is chosen in `run(transport="stdio")`.
- Client: `from mcp import ClientSession, StdioServerParameters`, `from mcp.client.stdio import stdio_client`; `await session.initialize()`, `list_tools()`, `call_tool(name, args)`.
- Result fields are snake_case in v2: `result.is_error`, `result.structured_content`.
- v2 also has a high-level `mcp.Client`; Polaris uses `ClientSession` because T2.5 needs explicit control over tool listing and namespacing.
- Checked by `tests/contract/test_mcp_contract.py`.

**pgvector 0.8.7**
- `CREATE EXTENSION vector`; column `vector(1024)`; `CREATE INDEX ... USING hnsw (e vector_cosine_ops)`; cosine distance operator `<=>`.
- HNSW indexes `vector` up to 2,000 dimensions (`halfvec` up to 4,000), so 1024-dim embeddings fit.
- Python: `pgvector.sqlalchemy.Vector` is available for SQLAlchemy models (used from T1.5/T2.1).
- Checked by `tests/integration/test_postgres_contract.py::test_pgvector_extension_and_hnsw_index`.

## Decisions made in T0.1

1. **psycopg 3 instead of asyncpg.** The LangGraph checkpointer requires psycopg 3. Using it for SQLAlchemy too (`postgresql+psycopg://`) means one PostgreSQL driver instead of two. Plan.md §3 listed asyncpg; this replaces it and adds no component.
2. **Integration tests use docker compose locally and service containers in CI, not testcontainers.** Same coverage with one less dependency. Plan.md T1.5 mentioned testcontainers; this replaces it.
3. **Only the dependencies the plan already names are declared.** Libraries for later tasks (jieba, PDF/PPTX parsing, Docker SDK, OpenTelemetry) are added in their own tasks, after checking their versions the same way.

## Sources

- https://pypi.org/project/langgraph-checkpoint-postgres/
- https://pypi.org/project/mcp/
- https://py.sdk.modelcontextprotocol.io/v2/migration/
- https://github.com/pgvector/pgvector
- https://docs.langchain.com/oss/python/langgraph/durable-execution
- https://reference.langchain.com/python/langgraph/types/Durability
