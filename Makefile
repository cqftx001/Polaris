STUDY = --project servers/study_mcp
AGENDA = --project servers/agenda_mcp
AGENDA_WORKER = @uv run $(AGENDA) --locked --no-dev agenda-mcp-worker

.PHONY: demo install lint format typecheck test test-integration test-integration-api \
	test-integration-sse \
	test-integration-crash test-integration-documents test-integration-rest check up down \
	migrate run web web-check \
	mcp-lock jaeger sandbox-image study-setup study-check study-test \
	agenda-setup agenda-check agenda-test agenda-worker agenda-once agenda-briefing \
	agenda-samples agenda-model-check agenda-gmail-login

install:
	uv sync --locked
	uv sync --locked $(STUDY)
	uv sync --locked $(AGENDA)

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
# Five parts at the same time: each creates its own databases, and most of it is waiting.
test-integration:
	$(MAKE) -j5 test-integration-api test-integration-sse test-integration-crash \
		test-integration-documents test-integration-rest

API_TESTS = tests/integration/test_api.py
SSE_TESTS = tests/integration/test_sse.py
CRASH_TESTS = tests/integration/test_crash.py
DOCUMENT_TESTS = $(addprefix tests/integration/, \
	test_documents.py test_search.py test_citations.py test_eval.py test_mcp.py test_study.py test_agenda.py)

test-integration-api:
	uv run pytest -m integration $(API_TESTS)

test-integration-sse:
	uv run pytest -m integration $(SSE_TESTS)

test-integration-crash:
	uv run pytest -m integration $(CRASH_TESTS)

test-integration-documents:
	uv run pytest -m integration $(DOCUMENT_TESTS)

# Everything else, so a new test file is never left out.
test-integration-rest:
	uv run pytest -m integration \
		$(addprefix --ignore=,$(API_TESTS) $(SSE_TESTS) $(CRASH_TESTS) $(DOCUMENT_TESTS))

check: lint typecheck test

up:
	docker compose up -d --wait

# Creates or updates the tables in POLARIS_DATABASE_URL.
migrate:
	uv run alembic upgrade head

# The API server. Needs `make up`, `make migrate` and the variables in .env.example.
run:
	uv run python -m polaris.api

# The chat page that `make run` serves at /. Needs Node 22.22 or newer. Again after each update.
web:
	npm --prefix web ci --no-fund --no-audit
	npm --prefix web run build

web-check:
	npm --prefix web ci --no-fund --no-audit
	npm --prefix web run typecheck
	npm --prefix web test
	npm --prefix web run build

# Five scenes with a scripted model, so without a key. Needs `make up`; the code exercise also
# needs `make sandbox-image`.
demo:
	uv run python -m demo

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

# The same for the agenda server, with AGENDA_DATABASE_URL and AGENDA_ADMIN_DATABASE_URL.
agenda-setup:
	@uv run $(AGENDA) --locked --no-dev agenda-mcp-setup

agenda-check:
	cd servers/agenda_mcp && uv run ruff check . && uv run ruff format --check . && uv run mypy

agenda-test:
	cd servers/agenda_mcp && uv run pytest

# Reads mail from time to time and writes the briefing at eight. Leave it running.
agenda-worker:
	$(AGENDA_WORKER) run

# Reads new mail now and shows the briefing as it would be.
agenda-once:
	$(AGENDA_WORKER) once

agenda-briefing:
	$(AGENDA_WORKER) briefing

# Invented mails, as if they had come yesterday, for AGENDA_MAILBOX=folder:<path>
FOLDER ?= $(HOME)/.config/polaris/sample-mails
agenda-samples:
	$(AGENDA_WORKER) samples "$(FOLDER)"

# Asks the real model about the invented mails and compares.
agenda-model-check:
	$(AGENDA_WORKER) check

# make agenda-gmail-login CLIENT=~/Downloads/client_secret_....json
agenda-gmail-login:
	$(AGENDA_WORKER) gmail-login "$(CLIENT)"

# The image for `run_python`. A call never downloads it, so this is needed once. The integration
# tests need it too.
sandbox-image:
	docker pull --quiet $$(uv run python -c "from polaris.tools.sandbox import IMAGE; print(IMAGE)")

# The trace viewer, on http://127.0.0.1:16686. See "Logs and traces" in docs/guide.md.
jaeger:
	docker compose --profile tracing up -d jaeger

down:
	docker compose --profile tracing down
