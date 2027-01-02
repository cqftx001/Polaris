"""What the evaluations have in common: result files, the settings of a run, the models."""

from __future__ import annotations

import asyncio
import copy
import hashlib
import json
import os
import subprocess
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, NamedTuple

import psycopg
from alembic import command
from alembic.config import Config
from psycopg import sql
from sqlalchemy import make_url

from eval.claude_code import PREFIX, ClaudeCode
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
DATASETS = ROOT / "eval" / "datasets"
NOTIFY_SERVER = ROOT / "eval" / "notify_server.py"  # a program of its own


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


class Need(NamedTuple):
    """What something takes, about."""

    calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0

    def times(self, count: int) -> Need:
        return Need(*(count * n for n in self))

    def plus(self, other: Need) -> Need:
        return Need(*(a + b for a, b in zip(self, other, strict=True)))

    def __str__(self) -> str:
        return (
            f"about {self.calls} calls, {self.input_tokens} input "
            f"and {self.output_tokens} output tokens"
        )


def dataset_of(config: Mapping[str, Any]) -> Path:
    """The folder of the version that the run was made with. Raises ValueError if it is not as it
    was then."""
    saved = dict(config["dataset"])
    folder = DATASETS / str(saved["version"])
    expected = json.loads((folder / "dataset.json").read_text())
    if "corpus_sha256" not in expected:  # some evaluations add it themselves
        corpus = saved.pop("corpus_sha256", None)
        if corpus and corpus != sha256((folder / "corpus.sha256").read_bytes()):
            raise ValueError(f"the run was made with other notes than those of {folder.name}")
    if saved != expected:
        raise ValueError(f"the run was made with another content of {folder.name}")
    return folder


def save_report(path: Path, text: str) -> None:
    path.parent.mkdir(exist_ok=True)
    write(path, text)
    print(path.relative_to(ROOT))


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

    code = ("src", "packs", "eval/*.py", "uv.lock")
    return {
        "started": datetime.now(UTC).isoformat(timespec="seconds"),
        "git_sha": git("rev-parse", "HEAD"),
        "git_changes": bool(git("status", "--porcelain", "--", *code)),
        "uv_lock_sha256": sha256((ROOT / "uv.lock").read_bytes()),
        "dataset": json.loads((dataset / "dataset.json").read_text()),
        "prompts_sha256": {name: sha256(prompt.encode()) for name, prompt in prompts.items()},
        "temperature": 0,
    }


def record(folder: Path, new: dict[str, Any], *, same_judge: bool = False) -> None:
    """Writes the configuration, or raises ValueError if the run was begun with another one. Then
    nothing is written. ``same_judge``: see ``combined``."""
    path = folder / "config.json"
    if path.exists():
        write_config(folder, combined(json.loads(path.read_text()), new, same_judge=same_judge))
        return
    folder.mkdir(parents=True, exist_ok=True)
    write_config(folder, _with_thinking(new))


def write_config(folder: Path, config: dict[str, Any]) -> None:
    write(folder / "config.json", json.dumps(config, indent=2, ensure_ascii=False) + "\n")


def combined(
    old: dict[str, Any], new: dict[str, Any], *, same_judge: bool = False
) -> dict[str, Any]:
    """The configuration of a run that goes on. Raises ValueError if it was begun with another one.

    ``same_judge``: the model that has answered may also judge this run. That is written down
    with the rest. Only E2 asks for it, and what is in the file is not looked at here, so it
    cannot allow it for another evaluation."""
    old, new = copy.deepcopy(old), _with_thinking(new)
    if ANSWERING & {*new["models"]}:
        check_thinking(old["models"])
    for name, model in new["models"].items():
        if old["models"].setdefault(name, model) != model:
            raise ValueError(f"this run was begun with another {name} model: use a new name")
    judge = old["models"].get("judge")
    if judge and judge == old["models"].get("answer"):
        if not same_judge:
            raise ValueError("the judge must be another model than the one that answered")
        old["same_judge"] = True
    ignored = {"started", "git_sha", "git_changes", "models"}
    if changed := [key for key in new if key not in ignored and old.get(key) != new[key]]:
        raise ValueError(f"this run was begun with other settings ({', '.join(changed)})")
    if new["git_sha"] != old["git_sha"]:
        old.setdefault("later_git_shas", [])
        if new["git_sha"] not in old["later_git_shas"]:
            old["later_git_shas"].append(new["git_sha"])
    # Also if only a later step ran with changes that are in no commit.
    old["git_changes"] = old.get("git_changes", False) or new.get("git_changes", False)
    return old


def _with_thinking(new: dict[str, Any]) -> dict[str, Any]:
    if ANSWERING & {*new["models"]} and (thinking := answer_thinking()):
        return {**new, "models": {**new["models"], "answer_thinking": thinking}}
    return new


ANSWERING = {"answer", "memory"}  # the same model: E2 lets it write the memories too


def answer_thinking() -> str:
    """ "on", "off", or "" if that is left to the model. Never for the judge."""
    qwen = (os.environ.get("POLARIS_PROVIDER") or "qwen") == "qwen"
    return os.environ.get("POLARIS_QWEN_THINKING", "") if qwen else ""


def check_thinking(saved: Mapping[str, str]) -> None:
    """Raises ValueError if the model has already answered in this run in another way."""
    before = saved.get("answer_thinking", "")
    if ANSWERING & {*saved} and before != answer_thinking():
        raise ValueError(f"this run was begun with POLARIS_QWEN_THINKING={before}")


def eval_database(name: str) -> str:
    # As a parameter, the name would win over the one in the path.
    url = make_url(load_settings().database_url).difference_update_query(["dbname"])
    url = url.set(database=name)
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


def exists(name: str) -> bool:
    with psycopg.connect(load_settings().libpq_database_url) as conn:
        query = "SELECT 1 FROM pg_database WHERE datname = %s"
        return conn.execute(query, [name]).fetchone() is not None


def owner_of(name: str) -> str | None:
    """The run that the database is for, None if there is none."""
    query = "SELECT shobj_description(oid, 'pg_database') FROM pg_database WHERE datname = %s"
    with psycopg.connect(load_settings().libpq_database_url) as conn:
        found = conn.execute(query, [name]).fetchone()
    return found[0] if found else None


def check_owner(name: str, owner: str) -> None:
    """Raises ValueError if the database is of another run, or there is none."""
    if owner_of(name) != owner:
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
    """The provider of Polaris, for the judge with another of its models or with Claude Code."""
    env = dict(os.environ)
    name = env.get("POLARIS_PROVIDER") or "qwen"
    if model_variable:
        if not env.get(model_variable):
            raise ValueError(f"{model_variable} is required: a model that did not answer itself")
        if env[model_variable].startswith(PREFIX):
            return ModelGateway(ClaudeCode(env[model_variable]))
        env[f"POLARIS_{name.upper()}_MODEL"] = env[model_variable]
        env.pop("POLARIS_QWEN_THINKING", None)  # it is about the model that answers
    return ModelGateway(provider_for(load_provider_config(name, env)))
