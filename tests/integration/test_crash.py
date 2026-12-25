"""Acceptance for T1.6: SIGKILL a real process at every commit, then recover in a new one."""

from __future__ import annotations

import asyncio
import os
import signal
import subprocess
import sys
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from uuid import UUID

import pytest

from polaris.core.budget import Budget
from polaris.core.events import InvocationStatus, RunStatus, TextDelta, TextReset
from polaris.core.journal import InvocationRecord, Journal, RunRecord
from polaris.core.messages import UserMessage
from polaris.db import create_engine
from tests.integration.crash_child import TURNS

pytestmark = pytest.mark.integration

RUN_ID = UUID(int=6)


@dataclass(frozen=True)
class Stored:
    run: RunRecord
    responses: list[Any]
    invocations: list[InvocationRecord]
    texts: dict[int, str]  # per step, as a client shows it after replaying all events
    seqs: list[int]

    def result(self) -> tuple[Any, ...]:
        """What must not depend on crashes: all but times, attempts and ids of calls."""
        usage = self.run.usage
        return (
            (self.run.status, self.run.status_reason),
            (usage.steps, usage.tool_calls, usage.tokens),
            [(r.content, r.tool_calls, r.finish_reason) for r in self.responses],
            [(i.id, i.status, i.result) for i in self.invocations],
            self.texts,
        )


class Case:
    """One run in its own database, worked on by one process after another."""

    def __init__(self, url: str, work_dir: Path):
        self.url = url
        self.dir = work_dir
        self.dir.mkdir()

        async def create(journal: Journal) -> None:
            await journal.create_run(
                RUN_ID, [UserMessage(content="hi")], user_id="u", budget=Budget()
            )

        self._with_journal(create)

    def _with_journal[T](self, action: Callable[[Journal], Any]) -> Any:
        async def call() -> Any:
            engine = create_engine(self.url)
            try:
                return await action(Journal(engine))
            finally:
                await engine.dispose()

        return asyncio.run(call())

    def process(self, kill_at: int = 0, when: str = "after") -> int | None:
        """Returns the number of commits, or None if the process was killed."""
        arguments = [self.url, str(self.dir), str(RUN_ID), str(kill_at), when]
        child = subprocess.run(
            [sys.executable, "-m", "tests.integration.crash_child", *arguments],
            capture_output=True,
            text=True,
            timeout=60,
        )
        if child.returncode == -signal.SIGKILL:
            return None
        assert child.returncode == 0, child.stderr
        return int(child.stdout)

    def stored(self) -> Stored:
        async def read(journal: Journal) -> Stored:
            events = await journal.events_after(RUN_ID, user_id=None)
            texts: dict[int, str] = {}
            for event in events:
                if isinstance(event.payload, TextReset):
                    texts[event.payload.step_no] = ""
                elif isinstance(event.payload, TextDelta):
                    step = event.payload.step_no
                    texts[step] = texts.get(step, "") + event.payload.text
            return Stored(
                run=await journal.get_run(RUN_ID, user_id=None),
                responses=await journal.responses(RUN_ID, user_id=None),
                invocations=await journal.invocations(RUN_ID, user_id=None),
                texts=texts,
                seqs=[event.seq for event in events],
            )

        result: Stored = self._with_journal(read)
        return result

    def lines(self, name: str) -> list[str]:
        path = self.dir / name
        return path.read_text().splitlines() if path.exists() else []

    def crash_and_check(self, kill_at: int, when: str) -> Stored:
        """Let one more process die, and check that it repeated no stored response."""
        before, calls = self.stored(), len(self.lines("model_calls"))
        assert self.process(kill_at, when) is None, "the process was not killed"
        self.check_model_calls(before, calls)
        return self.stored()

    def check_model_calls(self, before: Stored, calls: int) -> None:
        new_steps = [int(step) for step in self.lines("model_calls")[calls:]]
        assert all(step > len(before.responses) for step in new_steps), (
            f"steps {new_steps} were generated with {len(before.responses)} already stored"
        )

    def recover_and_check(self, baseline: Stored) -> Stored:
        before, calls = self.stored(), len(self.lines("model_calls"))
        self.process()
        self.check_model_calls(before, calls)
        after = self.stored()

        assert after.seqs == list(range(1, len(after.seqs) + 1))
        assert all(i.result is not None for i in after.invocations)
        assert len(self.lines("sent")) <= 1
        assert len(set(self.lines("save_calls"))) == len(list(self.dir.glob("saved_*"))) == 1
        send = [i for i in before.invocations if i.tool_name == "send"]
        if send and send[0].status is InvocationStatus.RUNNING:
            assert after.run.status is RunStatus.NEEDS_ATTENTION
            statuses = {i.tool_name: i.status for i in after.invocations if i.step_no == 2}
            assert statuses == {"send": InvocationStatus.UNKNOWN, "look": InvocationStatus.FAILED}
        elif before.run.status is not RunStatus.NEEDS_ATTENTION:
            assert after.result() == baseline.result()
            assert len(self.lines("sent")) == 1
        return after


@pytest.fixture(scope="module")
def new_case(
    new_database: Callable[[], str], tmp_path_factory: pytest.TempPathFactory
) -> Callable[[], Case]:
    root = tmp_path_factory.mktemp("crash")
    numbers = iter(range(10_000))
    return lambda: Case(new_database(), root / str(next(numbers)))


@pytest.fixture(scope="module")
def baseline(new_case: Callable[[], Case]) -> tuple[Stored, int]:
    """The uninterrupted run, and how many commits it takes."""
    case = new_case()
    commits = case.process()
    stored = case.stored()
    assert stored.run.status is RunStatus.SUCCEEDED
    assert case.lines("model_calls") == [str(n + 1) for n in range(len(TURNS))]
    assert commits is not None
    # Every write of the journal is a commit: status changes, text, responses, tool states.
    assert commits > len(TURNS) * 3
    return stored, commits


def test_recovery_from_a_kill_at_every_commit(
    new_case: Callable[[], Case], baseline: tuple[Stored, int]
) -> None:
    expected, commits = baseline

    def after_commit(number: int) -> None:
        case = new_case()
        case.crash_and_check(number, "after")
        case.recover_and_check(expected)

    def before_commit(number: int) -> None:
        # Work done since the previous commit is lost. The recovery is killed as well.
        case = new_case()
        stored = case.crash_and_check(number, "before")
        if stored.run.status in {RunStatus.QUEUED, RunStatus.RUNNING}:
            case.crash_and_check(1 + number % 2, "after")
        case.recover_and_check(expected)

    failures: list[str] = []
    with ThreadPoolExecutor(min(8, os.cpu_count() or 2)) as pool:
        futures = {
            f"{check.__name__} {number}": pool.submit(check, number)
            for number in range(1, commits + 1)
            for check in (after_commit, before_commit)
        }
        for name, future in futures.items():
            if error := future.exception():
                failures.append(f"{name}: {type(error).__name__}: {error}")
    assert not failures, "\n\n".join(failures)


def test_a_process_that_dies_again_and_again_still_finishes(
    new_case: Callable[[], Case], baseline: tuple[Stored, int]
) -> None:
    case = new_case()
    crashes = 0
    # Five commits are enough to store the longest response after resuming.
    while case.process(kill_at=5) is None:
        crashes += 1
        assert crashes < 20
    assert crashes >= 3
    case.recover_and_check(baseline[0])


def test_a_run_that_never_gets_further_is_given_up(new_case: Callable[[], Case]) -> None:
    case = new_case()
    # Dies right after the first write that follows the claim. In the end, that write is
    # the one that gives the run up.
    crashes = 0
    while case.stored().run.status in {RunStatus.QUEUED, RunStatus.RUNNING}:
        assert case.process(kill_at=2) is None
        crashes += 1
        assert crashes < 20
    after = case.stored()
    assert (after.run.status, after.run.status_reason) == (RunStatus.FAILED, "recovery_failed")
    assert crashes == 7  # the first start, five resumes, and the one that gave up
