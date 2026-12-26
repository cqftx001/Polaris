STUDY = --project servers/study_mcp

.PHONY: install lint format typecheck test test-integration test-integration-api \
	test-integration-sse \
	test-integration-crash test-integration-rest check up down migrate run \
	mcp-lock jaeger study-setup study-check study-test

install:
	uv sync --locked
	uv sync --locked $(STUDY)

lint:
	uv run ruff check .
	uv run ruff format --check .

format:
	uv run ruff format .
	uv run ruff check --fix .

typecheck:
	uv run mypy

# Unit and contract tests: no external services needed.
test:
	uv run pytest -m "not integration"

# Needs `make up` (PostgreSQL with pgvector, Redis).
# Four parts at the same time: each creates its own databases, and most of it is waiting.
test-integration:
	$(MAKE) -j4 test-integration-api test-integration-sse test-integration-crash \
		test-integration-rest

API_TESTS = tests/integration/test_api.py
SSE_TESTS = tests/integration/test_sse.py
CRASH_TESTS = tests/integration/test_crash.py

test-integration-api:
	uv run pytest -m integration $(API_TESTS)

test-integration-sse:
	uv run pytest -m integration $(SSE_TESTS)

test-integration-crash:
	uv run pytest -m integration $(CRASH_TESTS)

# Everything else, so a new test file is never left out.
test-integration-rest:
	uv run pytest -m integration $(addprefix --ignore=,$(API_TESTS) $(SSE_TESTS) $(CRASH_TESTS))

check: lint typecheck test

up:
	docker compose up -d --wait

# Creates or updates the tables in POLARIS_DATABASE_URL.
migrate:
	uv run alembic upgrade head

# The API server. Needs `make up`, `make migrate` and the variables in .env.example.
run:
	uv run python -m polaris.api

# Writes config/mcp_tools.lock from what the MCP servers say. Check the diff, then commit it.
# For some of them only: make mcp-lock SERVERS="fetch"
mcp-lock:
	uv run python -m polaris.ext.mcp_host.lock $(SERVERS)

# The database account and the tables of the study server. Safe to repeat. Needs `make up`,
# STUDY_DATABASE_URL and STUDY_ADMIN_DATABASE_URL, see .env.example.
study-setup:
	@uv run $(STUDY) --locked --no-dev study-mcp-setup

study-check:
	cd servers/study_mcp && uv run ruff check . && uv run ruff format --check . && uv run mypy

# Needs `make up`. The tests create a database and an account of their own.
study-test:
	cd servers/study_mcp && uv run pytest

# The trace viewer, on http://127.0.0.1:16686. See "Logs and traces" in the README.
jaeger:
	docker compose --profile tracing up -d jaeger

down:
	docker compose --profile tracing down
