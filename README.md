# Polaris

A personal learning agent: a self-built single-agent runtime (loop, tool calling,
context engineering, permissions), three-layer memory, and LangGraph workflows for
lecture study and topic research. See [Plan.md](Plan.md) for the full plan.

Status: V1 in progress (agent runtime core). Nothing user-facing yet. See
[task.md](task.md) for per-task progress.

## Development

Requirements: [uv](https://docs.astral.sh/uv/) and Docker.

```bash
make install          # create .venv from uv.lock
make check            # ruff + mypy + unit/contract tests
make up               # start PostgreSQL (pgvector) and Redis
make migrate          # create or update the tables
make test-integration # tests that need PostgreSQL and Redis
make down
```

If ports 5432 or 6379 are already in use, copy `.env.example` to `.env`, change the
ports there, and run `set -a; source .env; set +a` before the commands above. The
integration tests create their own temporary database and drop it afterwards.

Verified dependency versions and APIs are recorded in [docs/dependencies.md](docs/dependencies.md).
