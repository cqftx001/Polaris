"""All evaluations with one command (Plan.md §14.7).

    uv run python -m eval all --run NAME --split test --notes ../interview.md/notes --dry-run
    uv run python -m eval all --run NAME --split test --notes ../interview.md/notes
    uv run python -m eval summary

``all`` runs the steps of E1 to E4 that still have something to do, in their order, with the
programs of the evaluations themselves. Before the first one it says what they will take together.
If one fails, for example because a quota is used up, it stops, and the same command goes on from
there later. ``summary`` makes all reports of the committed runs anew, and the table of them all.
"""

from __future__ import annotations

import argparse
import json
import re
import shlex
import sys
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import psycopg
from sqlalchemy.exc import ProgrammingError

from eval import common, e1, e2, e3, e4, summary
from eval.common import RUNS, Need, chat_gateway, embedding_gateway, read
from polaris.context.tokens import estimate_tokens
from polaris.model.embedding import EmbeddingGateway, load_embedding_config
from polaris.model.gateway import ModelGateway
from polaris.rag.retrieve import SearchMode
from polaris.tools.executor import ToolUnavailable

NAMES = ("e1", "e2", "e3", "e4")
PROGRAMS: dict[str, Callable[[Sequence[str]], int]] = {
    "e1": e1.main,
    "e2": e2.main,
    "e3": e3.main,
    "e4": e4.main,
}
DATABASES = {"e2": e2.DATABASE, "e3": e3.DATABASE}
# For one call, until the run has results of its own. The first four are the means of the runs
# "2-baseline", the last one is a guess for all that the judge is asked about one answer.
ANSWER_E1, JUDGE_E1 = Need(1, 2_460, 800), Need(1, 1_150, 200)
ANSWER_E2, JUDGE_E2 = Need(1, 420, 730), Need(1, 860, 140)
SESSION_E2 = Need(3, 1_500, 1_300)
JUDGE_E3 = Need(2, 8_000, 100)


@dataclass(frozen=True)
class Step:
    program: str
    arguments: tuple[str, ...]
    left: int = 0
    need: Need = Need()  # noqa: RUF009 - it cannot be changed
    judges: bool = False
    embeds: str = ""

    def __str__(self) -> str:
        takes = str(self.need) if self.need.calls else "no calls of the model"
        takes += f", embeds {self.embeds}" if self.embeds else ""
        count = f"{self.left} to do, " if self.left else ""
        return f"{self.program} {self.arguments[0]}: {count}{takes}"


def _each(rows: Sequence[dict[str, Any]], guess: Need) -> Need:
    if not rows:
        return guess
    return Need(1, *(round(sum(r[n] for r in rows) / len(rows)) for n in Need._fields[1:]))


def _questions(folder: Path, ids: Sequence[str], modes: Sequence[str], repeats: int) -> Any:
    """What is left to answer and to judge, as E1 and E2 store it."""
    wanted = {(id_, mode, n) for id_ in ids for mode in modes for n in range(repeats)}
    answers, judged = read(folder / "answers.jsonl"), read(folder / "judgements.jsonl")

    def key(row: dict[str, Any]) -> tuple[str, str, int]:
        return row["question"], row["mode"], row["repeat"]

    given = {key(row) for row in answers}
    return answers, len(wanted - given), judged, wanted | {k for k in given if k[0] in ids}, key


def steps_e1(args: argparse.Namespace) -> list[Step]:
    folder, run = RUNS / args.run, ("--run", args.run, *_split(args))
    ids = [q.id for q in e1.load_questions() if args.split in ("all", q.split)]
    modes = list(SearchMode)
    done = {(row["question"], row["mode"]) for row in read(folder / "search.jsonl")}
    searches = sum((id_, mode) not in done for id_ in ids for mode in modes)
    answers, to_answer, judged, all_, key = _questions(folder, ids, modes, args.repeats)
    to_judge = len(all_ - {key(row) for row in judged})
    steps = []
    if (searches or to_answer) and not _indexed():
        texts = e1.load_corpus(args.notes).values() if args.notes else ()
        embeds = f"about {sum(estimate_tokens(text.decode()) for text in texts)} tokens"
        steps.append(Step("e1", ("index", "--notes", str(args.notes)), embeds=embeds))
    if searches:
        steps.append(Step("e1", ("search", *run), searches, embeds="the questions, twice each"))
    if to_answer:
        need = _each(answers, ANSWER_E1).times(to_answer)
        steps.append(Step("e1", ("answer", *run, *_repeats(args)), to_answer, need))
    if to_judge:
        need = _each(judged, JUDGE_E1).times(to_judge)
        steps.append(Step("e1", ("judge", *run), to_judge, need, judges=True))
    return [*steps, Step("e1", ("report", "--run", args.run))]


def _indexed() -> bool:
    if not common.exists(e1.DATABASE):
        return False
    try:
        config = load_embedding_config()
        e1.current_index(embedding_gateway(cached=False).model if config else None)
    except (RuntimeError, ProgrammingError):  # not complete, or never begun
        return False
    return True


def steps_e2(args: argparse.Namespace) -> list[Step]:
    folder, run = RUNS / f"e2-{args.run}", ("--run", args.run)
    users = e2.load_users()
    ids = [q.id for u in users if args.split in ("all", u.split) for q in u.questions]
    modes = e2.modes_of(folder)
    answers, to_answer, judged, all_, key = _questions(folder, ids, modes, args.repeats)
    to_judge = len(all_ - {key(row) for row in judged if row["verdict"]})
    steps = []
    if not (folder / "memories.jsonl").exists():
        sessions = sum(len(user.sessions) for user in users)
        whole, done = SESSION_E2.times(sessions), read(folder / "build.jsonl")
        left = max(whole.calls - len(done), 1)
        need = _each(done, Need(1, whole[1] // whole[0], whole[2] // whole[0])).times(left)
        steps.append(Step("e2", ("build", *run), need=need))
    if to_answer:
        need = _each(answers, ANSWER_E2).times(to_answer)
        arguments = ("answer", *run, *_split(args), *_repeats(args))
        steps.append(Step("e2", arguments, to_answer, need))
    if to_judge:
        need = _each(judged, JUDGE_E2).times(to_judge)
        steps.append(Step("e2", ("judge", *run, *_split(args)), to_judge, need, judges=True))
    return [*steps, Step("e2", ("report", *run))]


def steps_e3(args: argparse.Namespace) -> list[Step]:
    folder, run = RUNS / f"e3-{args.run}", ("--run", args.run)
    notes = ("--notes", str(args.notes))
    rows = [row for row in e3.load_rows() if args.split in ("all", row.split)]
    wanted = {row.id for row in rows}
    out = folder / "answers.jsonl"
    answers = [row for row in read(out) if row["id"] in wanted]
    to_answer = e3.to_answer(rows, args.repeats, out)
    unjudged = e3.to_judge(rows, answers, e3.load_notes(args.notes), folder / "judgements.jsonl")
    keys = {(row["id"], row["group"], row["repeat"]) for row in read(folder / "checks.jsonl")}
    unchecked = [r for r in answers if (r["id"], r["group"], r["repeat"]) not in keys]
    steps = []
    if to_answer and not (folder / "index.json").exists():
        files = e3.files_of(e3.load_rows(), e3.load_notes(args.notes))
        tokens = sum(estimate_tokens(data.decode()) for _, _, data in files)
        steps.append(Step("e3", ("index", *run, *notes), embeds=f"about {tokens} tokens"))
    if to_answer:
        arguments = ("answer", *run, *notes, *_split(args), *_repeats(args))
        need, _ = e3.need_answers(to_answer, out)
        steps.append(Step("e3", arguments, len(to_answer), need))
    lectures = any(row.task == "lecture" for row, _, _ in to_answer)
    if lectures or any(row["task"] == "lecture" for row in unchecked):
        steps.append(Step("e3", ("check", *run, *_split(args))))
    if to_answer or unjudged:
        need = e3.need_judgements(unjudged).plus(JUDGE_E3.times(len(to_answer)))
        arguments = ("judge", *run, *notes, *_split(args))
        steps.append(Step("e3", arguments, need=need, judges=True))
    return [*steps, Step("e3", ("report", *run))]


def steps_e4(args: argparse.Namespace) -> list[Step]:
    folder, run = RUNS / f"e4-{args.run}", ("--run", args.run)
    documents, _ = e4.load()
    steps = []
    if not e4.faults_are_current():
        steps.append(Step("e4", ("faults",)))
    out = folder / e4.MODELS["scripted"]
    if left := e4.to_do(documents, e4.KINDS["scripted"], out):
        steps.append(Step("e4", ("attack", *run, "--model", "scripted"), len(left)))
    out = folder / e4.MODELS["real"]
    if left := e4.to_do(documents, e4.KINDS["real"], out, args.repeats):
        arguments = ("attack", *run, "--model", "real", *_repeats(args))
        steps.append(Step("e4", arguments, len(left), e4.need(out)[0].times(len(left))))
    return [*steps, Step("e4", ("report", *run))]


STEPS = {"e1": steps_e1, "e2": steps_e2, "e3": steps_e3, "e4": steps_e4}


def _split(args: argparse.Namespace) -> tuple[str, ...]:
    return () if args.split == "all" else ("--split", args.split)


def _repeats(args: argparse.Namespace) -> tuple[str, ...]:
    return () if args.repeats == 1 else ("--repeats", str(args.repeats))


# --- the program ---


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m eval")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("summary", help="all reports of the committed runs, and their table")
    every = commands.add_parser("all", help="the steps of E1 to E4 that are not done")
    every.add_argument("--run", required=True, help="a name for the runs")
    every.add_argument("--notes", type=Path, help="the folder notes/ of the corpus")
    every.add_argument("--split", choices=["dev", "test", "all"], default="all")
    every.add_argument("--only", default=",".join(NAMES), help="such as e1,e2")
    every.add_argument("--repeats", type=int, default=1)
    every.add_argument(
        "--replace", action="store_true", help="drop the databases that other runs of E2, E3 have"
    )
    every.add_argument("--dry-run", action="store_true", help="only say what it would take")
    argv = sys.argv[1:] if argv is None else argv
    args = parser.parse_args(argv)
    try:
        if args.command == "summary":
            summary.write_all()
            return 0
        only = args.only.split(",")
        if unknown := set(only) - set(NAMES):
            every.error(f"--only takes {', '.join(NAMES)}, not {', '.join(sorted(unknown))}")
        # The runs of E1 have no prefix, so a name must not look like one of the others.
        if not re.fullmatch(r"(?!e\d-|faults$)\w[\w.-]*", args.run):
            every.error("--run takes letters, digits, '.', '_' and '-', and no name like e2-x")
        if args.repeats < 1:
            every.error("--repeats must be at least 1")
        if "e3" in only and not args.notes:
            every.error("e3 needs --notes")
        steps = _steps(only, args)
        if not args.notes and any(step.arguments[0] == "index" for step in steps):
            every.error("e1 has no index yet, so it needs --notes")
        total = Need()
        for step in steps:
            total = total.plus(step.need)
            print(step)
        print(f"together {total}, by the results so far or else by guesses, and what is embedded")
        if args.dry_run:
            return 0
        _check(steps, args)
        again = f"  uv run python -m eval {shlex.join(argv)}"
        if not _run(steps):
            print(f"eval: stopped. What is done is kept. To go on:\n{again}", file=sys.stderr)
            return 1
        # The scenarios are left out: with changes that are not committed they are never current.
        if left := [s for s in _steps(only, args) if s.arguments[0] not in {"report", "faults"}]:
            names = ", ".join(f"{step.program} {step.arguments[0]}" for step in left)
            print(f"eval: not everything has a result ({names}). Again:\n{again}", file=sys.stderr)
            return 1
        print("For the summary: git add the folders of the runs, then python -m eval summary")
        return 0
    except (ValueError, RuntimeError, OSError, ToolUnavailable, psycopg.Error) as error:
        print(f"eval: {error}", file=sys.stderr)
        return 1


def _steps(only: Sequence[str], args: argparse.Namespace) -> list[Step]:
    return [step for name in NAMES if name in only for step in STEPS[name](args)]


def _run(steps: Sequence[Step]) -> bool:
    for step in steps:
        print(f"--- {step.program} {step.arguments[0]}", flush=True)
        try:
            if PROGRAMS[step.program](step.arguments):
                return False
        except (Exception, KeyboardInterrupt) as error:
            print(f"{step.program}: {type(error).__name__}: {error}", file=sys.stderr)
            return False
    return True


# --- before anything is paid for ---


def _check(steps: Sequence[Step], args: argparse.Namespace) -> None:
    """What would stop a later step can be found now. Raises something if there is such a thing."""
    for program in NAMES:
        own = [step for step in steps if step.program == program]
        if not own:
            continue
        folder = RUNS / (args.run if program == "e1" else f"{program}-{args.run}")
        path = folder / "config.json"
        saved = json.loads(path.read_text())["models"] if path.exists() else {}
        if program == "e3" and not e3.has_judged(folder / "judgements.jsonl"):
            saved.pop("judge", None)  # it can still be exchanged
        _check_models(own, saved)
        planned = {step.arguments[0] for step in own}
        if program in DATABASES and planned & {"build", "index", "answer"}:
            _check_database(program, args.run, begun=path.exists(), replace=args.replace)
        if program == "e3" and planned - {"report"}:
            e3.prepare(lectures="check" in planned)


def _check_models(steps: Sequence[Step], saved: Mapping[str, str]) -> None:
    def named(gateway: ModelGateway | EmbeddingGateway, *roles: str) -> set[str]:
        """Its names with and without the service, if the run was not begun with another one."""
        service = getattr(gateway, "provider_name", None)
        short = str(gateway.model)
        long = f"{service}/{short}" if service else short
        stored = short if program in ("e1", "e2") else long  # as they write it down
        for role in roles:
            if saved.get(role, stored) != stored:
                raise ValueError(f"a run was begun with another {role} model ({saved[role]})")
        return {short, long}

    program = steps[0].program
    if any(step.embeds or (step.need.calls and not step.judges) for step in steps):
        named(embedding_gateway(cached=True), "embedding")
    answers = {saved.get("answer")}
    planned = {step.arguments[0] for step in steps if step.need.calls}
    if "build" in planned:
        named(chat_gateway(), "memory")
    if planned & {"answer", "attack"}:
        answers = {*named(chat_gateway(), "answer")}
        common.check_thinking(saved)
    if any(step.judges for step in steps) and answers & named(
        chat_gateway("POLARIS_JUDGE_MODEL"), "judge"
    ):
        raise ValueError("the judge must be another model than the one that answers")


def _check_database(program: str, run: str, *, begun: bool, replace: bool) -> None:
    name = DATABASES[program]
    if begun:
        common.check_owner(name, run)
    elif (
        (owner := common.owner_of(name))
        and owner != run
        and (RUNS / f"{program}-{owner}").exists()
        and not replace
    ):
        raise ValueError(
            f"the database of {program} is of the run {owner}, which could not go on without it. "
            "If it is finished: --replace"
        )


if __name__ == "__main__":
    raise SystemExit(main())
