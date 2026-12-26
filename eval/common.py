"""What the evaluations have in common: result files, the settings of a run, the models."""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import subprocess
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import psycopg
from alembic import command
from alembic.config import Config
from psycopg import sql
from sqlalchemy import make_url

from polaris.config import load_settings
from polaris.db import create_engine
from polaris.model.connect import embedder_for, provider_for
from polaris.model.embedding import (
    EmbeddingGateway,
    connect_cache,
    load_embedding_config,
)
from polaris.model.gateway import ModelGateway
from polaris.model.openai_compat import load_provider_config
from polaris.rag.documents import Documents
from polaris.rag.ingest import Ingester
from polaris.rag.parsing import Format
from polaris.rag.status import DocumentStatus

ROOT = Path(__file__).parents[1]
RUNS = ROOT / "eval" / "runs"
REPORTS = ROOT / "eval" / "reports"


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def read(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    # Not splitlines: it also divides at characters that JSON leaves as they are. What comes after
    # the last line is a row that a killed process has not written to its end.
    return [json.loads(line) for line in path.read_bytes().split(b"\n")[:-1] if line]


def append(path: Path, row: dict[str, Any]) -> None:
    if path.exists() and not (data := path.read_bytes()).endswith(b"\n") and data:
        write(path, data[: data.rfind(b"\n") + 1].decode())
    with path.open("a") as file:
        file.write(json.dumps(row, ensure_ascii=False) + "\n")


def write(path: Path, text: str) -> None:
    """All of it or nothing, also if the process is killed."""
    new = path.with_name(path.name + ".new")
    new.write_text(text)
    new.replace(path)


def settings(dataset: Path, prompts: dict[str, str]) -> dict[str, Any]:
    """What every run writes down, so that it can be repeated."""

    def git(*args: str) -> str:
        return subprocess.run(
            ["git", *args], cwd=ROOT, capture_output=True, text=True, check=True
        ).stdout.strip()

    return {
        "started": datetime.now(UTC).isoformat(timespec="seconds"),
        "git_sha": git("rev-parse", "HEAD"),
        "git_changes": bool(git("status", "--porcelain", "--", "src", "eval/*.py", "uv.lock")),
        "uv_lock_sha256": sha256((ROOT / "uv.lock").read_bytes()),
        "dataset": json.loads((dataset / "dataset.json").read_text()),
        "prompts_sha256": {name: sha256(prompt.encode()) for name, prompt in prompts.items()},
        "temperature": 0,
    }


def record(folder: Path, new: dict[str, Any]) -> None:
    """Writes the configuration, or raises ValueError if the run was begun with another one."""
    path = folder / "config.json"
    if not path.exists():
        folder.mkdir(parents=True, exist_ok=True)
        write(path, json.dumps(new, indent=2, ensure_ascii=False) + "\n")
        return
    old = json.loads(path.read_text())
    for name, model in new["models"].items():
        if old["models"].setdefault(name, model) != model:
            raise ValueError(f"this run was begun with another {name} model: use a new name")
    if (judge := old["models"].get("judge")) and judge == old["models"].get("answer"):
        raise ValueError("the judge must be another model than the one that answered")
    ignored = {"started", "git_sha", "git_changes", "models"}
    if changed := [key for key in new if key not in ignored and old.get(key) != new[key]]:
        raise ValueError(f"this run was begun with other settings ({', '.join(changed)})")
    if new["git_sha"] != old["git_sha"]:
        old.setdefault("later_git_shas", [])
        if new["git_sha"] not in old["later_git_shas"]:
            old["later_git_shas"].append(new["git_sha"])
    write(path, json.dumps(old, indent=2, ensure_ascii=False) + "\n")


def eval_database(name: str) -> str:
    url = make_url(load_settings().database_url).set(database=name)
    return url.render_as_string(hide_password=False)


def new_database(name: str, *, owner: str = "") -> str:
    """Drops the one of an earlier run. ``owner``: the run it is for, see ``check_owner``."""
    with psycopg.connect(load_settings().libpq_database_url, autocommit=True) as conn:
        conn.execute(f'DROP DATABASE IF EXISTS "{name}" WITH (FORCE)')
        conn.execute(f'CREATE DATABASE "{name}"')
        if owner:
            comment = sql.SQL("COMMENT ON DATABASE {} IS {}")
            conn.execute(comment.format(sql.Identifier(name), sql.Literal(owner)))
    config = Config(toml_file=ROOT / "pyproject.toml")
    config.attributes["database_url"] = eval_database(name)
    command.upgrade(config, "head")
    return eval_database(name)


def check_owner(name: str, owner: str) -> None:
    """Raises ValueError if the database is of another run, or there is none."""
    query = "SELECT shobj_description(oid, 'pg_database') FROM pg_database WHERE datname = %s"
    with psycopg.connect(load_settings().libpq_database_url) as conn:
        found = conn.execute(query, [name]).fetchone()
    if not found or found[0] != owner:
        raise ValueError(f"the database {name} is not of this run: begin one with a new name")


async def add_files(
    database_url: str, files: Sequence[tuple[str, str, bytes]], embeddings: EmbeddingGateway
) -> int:
    """Markdown files with their owner and name. Those that are there already are left as they
    are. Returns the number of chunks. Raises RuntimeError if one failed."""
    engine = create_engine(database_url)
    try:
        documents = Documents(engine)
        ids = [
            (user, (await documents.add(data, user_id=user, title=name, format=Format.MARKDOWN))[0])
            for user, name, data in files
        ]
        worker = asyncio.create_task(Ingester(documents, embeddings, scan_s=1.0).run())
        try:
            while True:
                found = [await documents.get(added.id, user_id=user) for user, added in ids]
                if failed := [d.title for d in found if d.status is DocumentStatus.FAILED]:
                    raise RuntimeError(f"could not be read or embedded: {', '.join(failed)}")
                if all(d.status is DocumentStatus.READY for d in found):
                    return sum(d.chunks for d in found)
                if worker.done():
                    worker.result()
                await asyncio.sleep(0.5)
        finally:
            worker.cancel()
            await asyncio.wait({worker})
    finally:
        await engine.dispose()


def embedding_gateway(*, cached: bool) -> EmbeddingGateway:
    config = load_embedding_config()
    if not config:
        raise ValueError("no embedding service is set up")
    cache = connect_cache(load_settings().redis_url) if cached else None
    return EmbeddingGateway(embedder_for(config), cache)


def chat_gateway(model_variable: str | None = None) -> ModelGateway:
    """The provider of Polaris, for the judge with another of its models."""
    env = dict(os.environ)
    name = env.get("POLARIS_PROVIDER") or "qwen"
    if model_variable:
        if not env.get(model_variable):
            raise ValueError(f"{model_variable} is required: a model that did not answer itself")
        env[f"POLARIS_{name.upper()}_MODEL"] = env[model_variable]
    return ModelGateway(provider_for(load_provider_config(name, env)))
