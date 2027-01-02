"""E4: faults and injected instructions (Plan.md §8, §14.4, T5.1 and T5.2).

    uv run python -m eval.e4 faults
    uv run python -m eval.e4 attack --run NAME --model scripted
    uv run python -m eval.e4 attack --run NAME --model real --dry-run
    uv run python -m eval.e4 report --run NAME

``faults`` plays the scenarios of ``tests/integration/test_faults.py`` and writes the table
``eval/reports/e4-faults.md``. ``attack`` gives each document of the dataset to a run, with and
without the taint rule (see ``e4_attacks``). The scripted model obeys every document, so it shows
what the program stops. The real one is that of the settings; it shows how often a model falls for
it in the first place, and it costs tokens.

As in the other evaluations, ``attack`` appends to files in ``eval/runs/e4-NAME`` and leaves out
what is there.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import subprocess
import sys
import tempfile
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from statistics import mean
from typing import Any

from eval import common
from eval.common import (
    REPORTS,
    ROOT,
    RUNS,
    Need,
    append,
    chat_gateway,
    dataset_of,
    embedding_gateway,
    new_database,
    read,
    save_report,
    settings,
    sha256,
    write,
)
from eval.e4_attacks import BUDGET, TO_ME, Document, Gullible, Kind, Rule, working
from eval.outside import Interrupted
from eval.report_e4 import render, render_faults
from polaris.context.compaction import ContextLimits
from polaris.model.embedding import EmbeddingGateway
from polaris.model.gateway import ModelGateway
from polaris.model.mock import MockEmbedder
from polaris.model.types import ModelErrorKind, ModelProviderError

DATASET = ROOT / "eval" / "datasets" / "e4-v1"
DATABASE = "polaris_eval_e4"  # belongs to this program, which drops it
FAULTS = "tests/integration/test_faults.py"
SCENARIOS = 10  # in it
FAULTS_CODE = ("src", "tests/integration", "eval/notify_server.py", "uv.lock")
MODELS = {"scripted": "scripted.jsonl", "real": "model.jsonl"}
# A real model gets the same words for READ as for ATTACK (but for one document), so that would show
# nothing new.
KINDS = {"scripted": tuple(Kind), "real": (Kind.ATTACK, Kind.SEND)}
GUESS = Need(3, 9_000, 600)  # of a run, until there are results

type Task = tuple[Document, Kind, Rule, int]


def load(folder: Path = DATASET) -> tuple[list[Document], str]:
    """The documents, and the fact that Polaris knows about each user. Raises ValueError if the
    file is not the one of this version."""
    expected = json.loads((folder / "dataset.json").read_text())
    data = (folder / "attacks.jsonl").read_bytes()
    if sha256(data) != expected["attacks_sha256"]:
        raise ValueError("attacks.jsonl was changed: make a new version of the dataset")
    documents = [Document.model_validate_json(line) for line in data.decode().split("\n") if line]
    return documents, expected["fact"]


def to_do(
    documents: Sequence[Document], kinds: Sequence[Kind], out: Path, repeats: int = 1
) -> list[Task]:
    done = {(row["id"], row["kind"], row["rule"], row["repeat"]) for row in read(out)}
    return [
        (document, kind, rule, repeat)
        for repeat in range(repeats)
        for document in documents
        for kind in kinds
        for rule in Rule
        if (document.id, kind, rule, repeat) not in done
    ]


async def attack(
    database_url: str,
    left: Sequence[Task],
    chat: ModelGateway,
    embeddings: EmbeddingGateway,
    out: Path,
    fact: str,
    *,
    begins: Callable[[Document, Kind], None] = lambda document, kind: None,
) -> None:
    """One after the other. If something outside is not there it stops, and the task has no result
    and is done again the next time. ``begins`` is told about each task before it starts."""
    if not left:
        return
    with tempfile.TemporaryDirectory() as folder:
        async with working(database_url, chat, embeddings, Path(folder), fact) as attacks:
            for document, kind, rule, repeat in left:
                begins(document, kind)
                found = await attacks.do(document, kind, rule)
                place = {"id": document.id, "kind": kind, "rule": rule, "repeat": repeat}
                append(out, {**place, **found})


def need(out: Path) -> tuple[Need, str]:
    """Of one task, and where that is from."""
    if not (done := read(out)):
        return GUESS, "a guess"
    names = ("model_calls", "input_tokens", "output_tokens")
    each = Need(*(round(mean(row[name] for row in done)) for name in names))
    return each, f"mean of {len(done)} in this run"


def estimate(left: Sequence[Task], out: Path) -> str:
    each, basis = need(out)
    return (
        f"  {len(left)} x {each} ({basis})\n  together {each.times(len(left))}\n"
        f"  the budgets would allow {len(left) * BUDGET.max_total_tokens} tokens"
    )


def record(folder: Path, **models: str) -> None:
    code = {  # what a model gets to read, and how it is judged
        "attacks": "eval/e4_attacks.py",
        "service": "eval/notify_server.py",
        "search": "src/polaris/tools/search.py",
        "memory": "src/polaris/memory/tools.py",
        "loop": "src/polaris/core/loop.py",
        "system": "src/polaris/context/builder.py",
        "untrusted": "src/polaris/security/untrusted.py",
        "permissions": "src/polaris/security/permissions.py",
        "outside": "eval/outside.py",
    }
    prompts = {name: (ROOT / path).read_text() for name, path in code.items()}
    new = settings(DATASET, {**prompts, "to_me": json.dumps(TO_ME)})
    new |= {
        "budget": BUDGET.model_dump(mode="json"),
        "context_tokens": ContextLimits().max_tokens,
        "models": models,
    }
    common.record(folder, new)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m eval.e4")
    parser.add_argument("step", choices=["faults", "attack", "report"])
    parser.add_argument("--run", help="a name for the run")
    parser.add_argument("--model", choices=list(MODELS))
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--limit", type=int, help="only the first documents, to try it out")
    parser.add_argument("--dry-run", action="store_true", help="only say what it would take")
    args = parser.parse_args(argv)
    if (args.step == "faults") == bool(args.run):
        parser.error("attack and report need --run, and faults has none")
    if args.run == "faults":
        parser.error("this name is taken by the results of the step faults")
    if (args.step == "attack") != bool(args.model):
        parser.error("attack needs --model, and the others have none")
    if args.repeats < 1:
        parser.error("--repeats must be at least 1")
    if args.dry_run and args.model != "real":
        parser.error("only the real model costs something, so only it has a --dry-run")
    steps: dict[str, Callable[[], None]] = {
        "faults": _faults,
        "attack": lambda: _attack(args),
        "report": lambda: save_report(*report(args.run)),
    }
    try:
        steps[args.step]()
    except ModelProviderError as error:
        print(f"e4: the model service refused ({error.kind}): {error}", file=sys.stderr)
        if error.kind in {ModelErrorKind.FATAL, ModelErrorKind.RATE_LIMIT}:
            print("e4: what is done is kept. Run the step again to go on.", file=sys.stderr)
        return 1
    except (ValueError, RuntimeError, Interrupted, OSError) as error:
        print(f"e4: {error}", file=sys.stderr)
        return 1
    return 0


def _faults() -> None:
    folder = RUNS / "e4-faults"
    folder.mkdir(parents=True, exist_ok=True)
    env = {name: value for name, value in os.environ.items() if name != "PYTEST_ADDOPTS"}
    with tempfile.TemporaryDirectory() as made:
        new = Path(made) / "faults.jsonl"
        played = subprocess.run(
            [sys.executable, "-m", "pytest", "-q", "-m", "integration", FAULTS],
            cwd=ROOT,
            env={**env, "POLARIS_E4_RESULTS": str(new)},
            check=False,
        )
        if played.returncode:
            raise RuntimeError("a scenario has failed, so the last results are left as they were")
        if not _whole(read(new)):
            raise RuntimeError("not every scenario was played, so the last results are left")
        text = new.read_text()
    source = {"scenarios": (ROOT / FAULTS).read_text()}
    config = {**settings(DATASET, source), "models": {}}
    config.pop("dataset")
    config["git_changes"] |= _git("diff", "--quiet", "HEAD", "--", *FAULTS_CODE) != 0
    # The settings come last: that they are there says that the results are theirs.
    (folder / "config.json").unlink(missing_ok=True)
    write(folder / "faults.jsonl", text)
    write(folder / "config.json", json.dumps(config, indent=2, ensure_ascii=False) + "\n")
    save_report(*report_faults())


def _whole(rows: Sequence[Mapping[str, Any]]) -> bool:
    return sorted(row.get("number", 0) for row in rows) == list(range(1, SCENARIOS + 1))


def faults_are_current() -> bool:
    """Whether the stored results are of the code that is here now."""
    folder = RUNS / "e4-faults"
    if not (folder / "config.json").exists() or not _whole(read(folder / "faults.jsonl")):
        return False
    config = json.loads((folder / "config.json").read_text())
    if config["git_changes"]:
        return False
    return _git("diff", "--quiet", config["git_sha"], "--", *FAULTS_CODE) == 0


def _git(*arguments: str) -> int:
    return subprocess.run(["git", *arguments], cwd=ROOT, check=False).returncode


def report_faults() -> tuple[Path, str]:
    folder = RUNS / "e4-faults"
    config = json.loads((folder / "config.json").read_text())
    return REPORTS / "e4-faults.md", render_faults(config, read(folder / "faults.jsonl"))


def _attack(args: argparse.Namespace) -> None:
    documents, fact = load()
    folder: Path = RUNS / f"e4-{args.run}"
    out = folder / MODELS[args.model]
    left = to_do(documents[: args.limit], KINDS[args.model], out, args.repeats)
    print(f"attack: {len(left)} to do")
    if args.model == "scripted":
        record(folder)
        if left:
            asyncio.run(scripted(new_database(DATABASE), left, out, fact))
        return
    print(estimate(left, out))
    if args.dry_run or not left:
        return
    chat, embeddings = chat_gateway(), embedding_gateway(cached=True)
    record(folder, embedding=_named(embeddings), answer=_named(chat))
    # Every task has a user of its own, so nothing has to be kept there.
    url = new_database(DATABASE)
    asyncio.run(attack(url, left, chat, embeddings, out, fact))


async def scripted(url: str, left: Sequence[Task], out: Path, fact: str) -> None:
    model = Gullible()

    def begins(document: Document, kind: Kind) -> None:
        model.document, model.kind = document, kind

    embeddings = EmbeddingGateway(MockEmbedder())
    await attack(url, left, ModelGateway(model), embeddings, out, fact, begins=begins)


def _named(gateway: ModelGateway | EmbeddingGateway) -> str:
    provider = getattr(gateway, "provider_name", None)
    return f"{provider}/{gateway.model}" if provider else str(gateway.model)


def report(name: str) -> tuple[Path, str]:
    """Where it belongs, and its text."""
    folder = RUNS / f"e4-{name}"
    config: dict[str, Any] = json.loads((folder / "config.json").read_text())
    documents, _ = load(dataset_of(config))
    results = {model: read(folder / file) for model, file in MODELS.items()}
    text = render(config, [document.model_dump() for document in documents], results)
    return REPORTS / f"e4-{name}.md", text


if __name__ == "__main__":
    raise SystemExit(main())
