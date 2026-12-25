.PHONY: install lint format typecheck test test-integration check up down migrate

install:
	uv sync --locked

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
test-integration:
	uv run pytest -m integration

check: lint typecheck test

up:
	docker compose up -d --wait

# Creates or updates the tables in POLARIS_DATABASE_URL.
migrate:
	uv run alembic upgrade head

down:
	docker compose down
