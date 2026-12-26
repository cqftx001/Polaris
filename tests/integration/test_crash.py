"""Acceptance for T1.6: SIGKILL a real process at every commit, then recover in a new one."""

from __future__ import annotations

import asyncio
import json
import multiprocessing
import os
import shutil
import signal
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from functools import partial
from itertools import count
from pathlib import Path
from typing import Any
from uuid import UUID

import pytest
from sqlalchemy import text

from polaris.core.budget import Budget
from polaris.core.events import InvocationStatus, RunContinued, RunStatus, TextDelta, TextReset
from polaris.core.journal import InvocationRecord, Journal, RunRecord
from polaris.core.messages import Message, UserMessage
from polaris.core.profiles import CHAT, PROGRAM
from polaris.core.sessions import Sessions
from polaris.db import create_engine
from polaris.security.permissions import AskReason, Permission
from polaris.security.rules import Rules
from polaris.workflow.program import BUDGET as PROGRAM_BUDGET
from polaris.workflow.program import ProgramCall
from tests.integration import crash_child
from tests.integration.crash_child import TURNS
from tests.integration.traces import Trace

pytestmark = pytest.mark.integration

RUN_ID = UUID(int=6)

# Every process is forked from one that has only imported the code. Starting Python and
# importing would take most of the time of these tests.
PROCESSES = multiprocessing.get_context("forkserver")
PROCESSES.set_forkserver_preload(["tests.integration.crash_child"])


@dataclass(frozen=True)
class Stored:
    run: RunRecord
    responses: list[Any]
    invocations: list[InvocationRecord]
    texts: dict[int, str]  # per step, as a client shows it after replaying all events
    seqs: list[int]
    continued: set[int]  # steps after which a Stop hook made the run go on
    history: list[Message]  # what the run added to its session

    def result(self) -> tuple[Any, ...]:
        """What must not depend on crashes: all but times, attempts and ids of calls."""
        usage = self.run.usage
        return (
            (self.run.status, self.run.status_reason),
            (usage.steps, usage.tool_calls, usage.tokens),
            [(r.content, r.tool_calls, r.finish_reason) for r in self.responses],
            [(i.id, i.status, i.result) for i in self.invocations],
            self.texts,
            self.history,
        )


class Case:
    """One run in its own database, worked on by one process after another."""

    def __init__(
        self,
        new_database: Callable[..., str],
        work_dir: Path,
        source: Case | None,
        flags: tuple[str, ...],
    ):
        self.url: str = new_database(source.url if source else None)
        self.dir = work_dir
        if source:
            shutil.copytree(source.dir, work_dir)
            return
        work_dir.mkdir()
        for flag in flags:  # see crash_child
            (work_dir / flag).touch()

        async def create(journal: Journal) -> None:
            # So that only taint can lead to a question.
            await Rules(journal._engine).set("send", Permission.ALLOW, user_id="u")
            sessions = Sessions(journal._engine, journal)
            session = await sessions.create(user_id="u")
            program = [flag.removeprefix("program_") for flag in flags if "program_" in flag]
            question = UserMessage(content="hi")
            await journal.create_run(
                RUN_ID,
                [ProgramCall(tool=program[0], arguments={}).message() if program else question],
                user_id="u",
                budget=PROGRAM_BUDGET if program else Budget(),
                session_id=session.id,
                parent_ref="t:n:i" if program else None,
                profile=PROGRAM if program else CHAT,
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

    def process(
        self, kill_at: int | str = 0, when: str = "after", action: str = "run"
    ) -> int | None:
        """Returns the number of commits, or None if the process was killed."""
        (self.dir / "commits").unlink(missing_ok=True)
        arguments = (self.url, self.dir, RUN_ID, str(kill_at), when, action)
        child = PROCESSES.Process(target=crash_child.start, args=arguments)
        child.start()
        child.join(60)
        if child.is_alive():
            child.kill()
            raise TimeoutError("the process did not end")
        assert not self.lines("error"), "\n".join(self.lines("error"))
        if (self.dir / "commits").exists():
            return int((self.dir / "commits").read_text())
        # 255 means unknown: starting a process in another thread also polls this one, and
        # only one of the two gets the exit code.
        assert child.exitcode in {-signal.SIGKILL, 255}
        return None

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
            sessions = Sessions(journal._engine, journal)
            [session] = await sessions.list_recent(user_id="u", limit=2)
            history = await sessions.messages(session.id, user_id="u", limit=100)
            return Stored(
                run=await journal.get_run(RUN_ID, user_id=None),
                responses=await journal.responses(RUN_ID, user_id=None),
                invocations=await journal.invocations(RUN_ID, user_id=None),
                texts=texts,
                seqs=[event.seq for event in events],
                continued={
                    e.payload.step_no for e in events if isinstance(e.payload, RunContinued)
                },
                history=[stored.message for stored in history],
            )

        result: Stored = self._with_journal(read)
        return result

    def lines(self, name: str) -> list[str]:
        path = self.dir / name
        return path.read_text().splitlines() if path.exists() else []

    def crash_and_check(
        self, kill_at: int | str, when: str = "after", action: str = "run"
    ) -> Stored:
        """Let one more process die, and check that it repeated no stored response."""
        before, calls = self.stored(), len(self.lines("model_calls"))
        assert self.process(kill_at, when, action) is None, "the process was not killed"
        self.check_model_calls(before, calls)
        return self.stored()

    def check_model_calls(self, before: Stored, calls: int) -> None:
        new_steps = [int(step) for step in self.lines("model_calls")[calls:]]
        assert all(step > len(before.responses) for step in new_steps), (
            f"steps {new_steps} were generated with {len(before.responses)} already stored"
        )

    def recover_and_check(self, expected: Stored, action: str = "run") -> Stored:
        """``expected``: how it ends without this crash."""
        before, calls = self.stored(), len(self.lines("model_calls"))
        self.process(action=action)
        self.check_model_calls(before, calls)
        after = self.stored()

        assert after.seqs == list(range(1, len(after.seqs) + 1))
        assert after.run.status not in {RunStatus.QUEUED, RunStatus.RUNNING}
        assert all(i.result is not None for i in after.invocations)
        assert len(self.lines("sent")) <= (2 if action == "decide:pending" else 1)
        saves = [i for i in after.invocations if i.tool_name == "save" and i.attempts]
        assert len(set(self.lines("save_calls"))) == len(list(self.dir.glob("saved_*")))
        assert len(set(self.lines("save_calls"))) == len(saves)
        send = [i for i in before.invocations if i.tool_name == "send"]
        interrupted = send and send[0].status is InvocationStatus.RUNNING
        if interrupted and action in {"run", "decide:pending"}:
            assert after.run.status is RunStatus.NEEDS_ATTENTION
            statuses = {i.tool_name: i.status for i in after.invocations if i.step_no == 2}
            assert statuses == {"send": InvocationStatus.UNKNOWN, "look": InvocationStatus.FAILED}
        elif before.run.status is not RunStatus.NEEDS_ATTENTION or action != "run":
            assert after.result() == expected.result()
        for call in after.invocations:  # nothing that was started is reported as not executed
            assert call.result
            assert not (call.attempts and call.result.error_code == "not_executed")
        self.check_trace(before, after, abandoned=action == "abandon")
        return after

    def check_trace(self, before: Stored, after: Stored, *, abandoned: bool) -> None:
        """Spans that a kill has lost must not leave a gap, nor work that is repeated look new."""
        trace = Trace(RUN_ID, [json.loads(line) for line in self.lines("spans")])
        steps = {
            r.step_no: (r.usage.input_tokens, r.usage.output_tokens, r.finish_reason)
            for r in after.responses
        }
        calls = {str(i.id): (i.status.value, i.attempts) for i in after.invocations}
        if abandoned:  # reads nothing back, so what the kill has lost stays lost
            assert trace.steps.items() <= steps.items()
            assert {k: v[0] for k, v in trace.calls.items()}.items() <= {
                k: v[0] for k, v in calls.items()
            }.items()
            closed = {str(i.id) for i in before.invocations if i.result is None}
            assert closed <= trace.calls.keys()
        else:
            assert (trace.steps, trace.calls) == (steps, calls)
            assert trace.continued == after.continued
        if before.run.status != after.run.status:  # otherwise the kill came after the end
            assert trace.status == (after.run.status.value, after.run.status_reason)
        assert len(trace.named("chat")) <= len(self.lines("model_calls"))
        assert trace.executed("send") <= len(self.lines("sent"))
        assert trace.executed("save") <= len(self.lines("save_calls"))


class Pool:
    """Runs checks at the same time and reports all failures together."""

    def __init__(self) -> None:
        self._executor = ThreadPoolExecutor(min(8, os.cpu_count() or 2))

    def run(self, checks: dict[str, Callable[[], object]]) -> None:
        futures = {name: self._executor.submit(check) for name, check in checks.items()}
        failures = [
            f"{name}: {type(error).__name__}: {error}"
            for name, future in futures.items()
            if (error := future.exception())
        ]
        assert not failures, "\n\n".join(failures)


@pytest.fixture(scope="module")
def new_case(
    new_database: Callable[..., str], tmp_path_factory: pytest.TempPathFactory
) -> Callable[..., Case]:
    """Pass a case to get a copy of it."""
    root = tmp_path_factory.mktemp("crash")
    numbers = count()
    return lambda source=None, *flags: Case(new_database, root / str(next(numbers)), source, flags)


@pytest.fixture(scope="module")
def baseline(new_case: Callable[..., Case]) -> tuple[Stored, int]:
    """The uninterrupted run, and how many commits it takes."""
    case = new_case()
    commits = case.process()
    stored = case.stored()
    assert stored.run.status is RunStatus.SUCCEEDED
    roles = ["assistant", "tool", "tool", "assistant", "tool", "tool", "assistant"]
    assert [message.role for message in stored.history] == roles
    assert case.lines("model_calls") == [str(n + 1) for n in range(len(TURNS))]
    assert commits is not None
    # Every write of the journal is a commit: status changes, text, responses, tool states.
    assert commits > len(TURNS) * 3
    return stored, commits


def test_recovery_from_a_kill_at_every_commit(
    new_case: Callable[..., Case], baseline: tuple[Stored, int]
) -> None:
    """Before a commit, the work done since the previous one is lost."""
    expected, commits = baseline

    def check(number: int, when: str) -> None:
        case = new_case()
        case.crash_and_check(number, when)
        case.recover_and_check(expected)

    Pool().run(
        {
            f"{when} commit {number}": partial(check, number, when)
            for number in range(1, commits + 1)
            for when in ("before", "after")
        }
    )


# Where the first process dies, and what happens then.
RECOVERIES = [
    ("look", "run"),
    ("save", "run"),
    ("send", "run"),
    ("text", "run"),
    ("save", "cancel"),
    ("send", "cancel"),
    ("text", "cancel"),
    ("send", "decide:succeeded"),
    ("send", "decide:failed"),
    ("send", "decide:pending"),
    ("save", "abandon"),
    ("look", "abandon"),
]


def test_a_kill_at_every_commit_of_the_recovery_itself(new_case: Callable[..., Case]) -> None:
    """Also of cancelling, deciding and giving up. It must end as if only the first had died."""
    pool = Pool()
    interrupted: dict[tuple[str, str], tuple[Case, Stored, int]] = {}

    def prepare(died_in: str, action: str) -> None:
        case = new_case()
        case.crash_and_check(died_in)
        if action.startswith("decide:"):
            case.process()  # to NEEDS_ATTENTION
        reference = new_case(case)
        commits = reference.process(action=action)
        assert commits is not None
        interrupted[died_in, action] = case, reference.stored(), commits

    pool.run({f"{s} {a}": partial(prepare, s, a) for s, a in RECOVERIES})
    statuses = {key: stored.run.status for key, (_, stored, _) in interrupted.items()}
    assert statuses == {
        (died_in, action): RunStatus.CANCELLED
        if action == "cancel"
        else RunStatus.NEEDS_ATTENTION
        if (died_in, action) in {("send", "run"), ("save", "abandon")}
        else RunStatus.FAILED
        if action == "abandon"
        else RunStatus.SUCCEEDED
        for died_in, action in RECOVERIES
    }

    def check(source: Case, expected: Stored, number: int, action: str) -> None:
        # Right before commit n + 1 is the same as after commit n, or later.
        case = new_case(source)
        case.crash_and_check(number, "before", action)
        case.recover_and_check(expected, action)

    pool.run(
        {
            f"died in {died_in}, {action}, commit {number}": partial(
                check, case, expected, number, action
            )
            for (died_in, action), (case, expected, commits) in interrupted.items()
            for number in range(1, commits + 1)
        }
    )


def test_a_process_that_dies_again_and_again_still_finishes(
    new_case: Callable[..., Case], baseline: tuple[Stored, int]
) -> None:
    case = new_case()
    crashes = 0
    # Enough commits to store the longest response after resuming.
    while case.process(kill_at=6) is None:
        crashes += 1
        assert crashes < 20
    assert crashes >= 3
    case.recover_and_check(baseline[0])


def test_a_run_that_never_gets_further_is_given_up(new_case: Callable[..., Case]) -> None:
    case = new_case()
    # Dies right after the first write that follows the ones for the worker lock and the
    # claim. In the end, that write is the one that gives the run up.
    crashes = 0
    while case.stored().run.status in {RunStatus.QUEUED, RunStatus.RUNNING}:
        assert case.process(kill_at=3) is None
        crashes += 1
        assert crashes < 20
    after = case.stored()
    assert (after.run.status, after.run.status_reason) == (RunStatus.FAILED, "recovery_failed")
    assert crashes == 7  # the first start, five resumes, and the one that gave up


# --- approvals, taint and Stop hooks (T1.8) ---


def approvals(case: Case) -> list[tuple[str, str]]:
    async def read(journal: Journal) -> list[tuple[str, str]]:
        async with journal._engine.connect() as conn:
            rows = await conn.execute(text("SELECT status, reason FROM approvals"))
            return [(row.status, row.reason) for row in rows]

    found: list[tuple[str, str]] = case._with_journal(read)
    return found


def expire(case: Case) -> None:
    async def write(journal: Journal) -> None:
        async with journal._engine.begin() as conn:
            await conn.execute(text("UPDATE approvals SET expires_at = now()"))

    case._with_journal(write)


def check_consistent(case: Case) -> Stored:
    """What must hold after every commit of a run whose ``look`` returns untrusted text."""
    stored = case.stored()
    calls = stored.invocations
    looked = any(i.tool_name == "look" and i.result and i.attempts for i in calls)
    assert stored.run.tainted == looked
    waiting = [i for i in calls if i.status is InvocationStatus.AWAITING_APPROVAL]
    pending = [a for a in approvals(case) if a[0] == "pending"]
    paused = stored.run.status is RunStatus.PAUSED
    assert (len(waiting), pending) == (paused, [("pending", AskReason.TAINT)] * paused)
    return stored


@pytest.fixture(scope="module")
def paused(new_case: Callable[..., Case]) -> tuple[Case, Stored, int]:
    """A run that waits for an approval in the middle of its second batch."""
    case = new_case(None, "untrusted")
    commits = case.process()
    assert commits is not None
    stored = check_consistent(case)
    assert stored.run.status is RunStatus.PAUSED
    assert [i.status for i in stored.invocations] == [
        InvocationStatus.SUCCEEDED,
        InvocationStatus.SUCCEEDED,
        InvocationStatus.AWAITING_APPROVAL,
        InvocationStatus.PENDING,
    ]
    return case, stored, commits


def test_a_kill_at_every_commit_up_to_the_pause(
    new_case: Callable[..., Case], paused: tuple[Case, Stored, int]
) -> None:
    _, expected, commits = paused

    def check(number: int, when: str) -> None:
        case = new_case(None, "untrusted")
        case.crash_and_check(number, when)
        check_consistent(case)
        case.process()
        after = check_consistent(case)
        assert after.result() == expected.result()
        assert approvals(case) == [("pending", "taint")]
        assert case.lines("sent") == []

    Pool().run(
        {
            f"{when} commit {number}": partial(check, number, when)
            for number in range(1, commits + 1)
            for when in ("before", "after")
        }
    )


def test_a_restart_while_paused_changes_nothing(
    new_case: Callable[..., Case], paused: tuple[Case, Stored, int]
) -> None:
    case = new_case(paused[0])
    case.process()
    assert case.stored() == paused[1]


def test_a_kill_at_every_commit_after_the_answer(
    new_case: Callable[..., Case], paused: tuple[Case, Stored, int]
) -> None:
    """Approved, denied or expired: the answer counts exactly once."""
    pool = Pool()
    references: dict[str, tuple[Case, Stored, int]] = {}

    def prepare(action: str) -> None:
        source = new_case(paused[0])
        if action == "expire":
            expire(source)
        reference = new_case(source)
        commits = reference.process(action=action)
        assert commits is not None
        stored = check_consistent(reference)
        assert stored.run.status is RunStatus.SUCCEEDED
        assert len(reference.lines("sent")) == (action == "approve")
        status = {"approve": "approved", "deny": "denied", "expire": "expired"}[action]
        assert approvals(reference) == [(status, "taint")]
        references[action] = source, stored, commits

    pool.run({action: partial(prepare, action) for action in ("approve", "deny", "expire")})

    def check(action: str, number: int, when: str) -> None:
        source, expected, _ = references[action]
        case = new_case(source)
        case.crash_and_check(number, when, action)
        before = check_consistent(case)
        [send] = [i for i in before.invocations if i.tool_name == "send"]
        case.process(action=action)  # answers again, if the first answer was lost
        after = check_consistent(case)
        if send.status is InvocationStatus.RUNNING:
            assert action == "approve"
            assert after.run.status is RunStatus.NEEDS_ATTENTION
        else:
            assert after.result() == expected.result()
        assert len(case.lines("sent")) <= (action == "approve")

    pool.run(
        {
            f"{action}, {when} commit {number}": partial(check, action, number, when)
            for action, (_, _, commits) in references.items()
            for number in range(1, commits + 1)
            for when in ("before", "after")
        }
    )


def test_a_stop_hook_insists_three_times_whatever_dies(new_case: Callable[..., Case]) -> None:
    source = new_case(None, "insist")
    source.crash_and_check("text")  # the first answer is being streamed
    reference = new_case(source)
    commits = reference.process()
    assert commits is not None
    expected = reference.stored()
    assert expected.run.status is RunStatus.SUCCEEDED
    assert len(expected.responses) == len(TURNS) + 3
    said = [m.content for m in expected.history if isinstance(m, UserMessage)]
    assert len(said) == 3
    assert all(text.endswith("Go on.") for text in said)

    def check(number: int, when: str) -> None:
        case = new_case(source)
        case.crash_and_check(number, when)
        case.recover_and_check(expected)

    Pool().run(
        {
            f"{when} commit {number}": partial(check, number, when)
            for number in range(1, commits + 1)
            for when in ("before", "after")
        }
    )


@pytest.mark.parametrize("tool", ["save", "send"])
def test_a_program_run_survives_a_kill_at_every_commit(
    new_case: Callable[..., Case], tool: str
) -> None:
    """Its call is made once. Whether one that must not be repeated took effect, the user says."""
    whole = new_case(None, f"program_{tool}")
    commits = whole.process()
    expected = whole.stored()
    assert commits is not None and expected.run.status is RunStatus.SUCCEEDED
    assert [i.tool_name for i in expected.invocations] == [tool]
    assert expected.run.usage.tokens.total == 0
    unclear = []

    def check(kill_at: int | str, when: str) -> None:
        case = new_case(None, f"program_{tool}")
        assert case.process(kill_at, when) is None
        case.process()
        after = case.stored()
        if tool == "send":
            assert len(case.lines("sent")) <= 1
            assert case.lines("sent") or after.run.status is RunStatus.NEEDS_ATTENTION
        else:
            assert len(set(case.lines("save_calls"))) == 1  # always with the same key
        if after.run.status is RunStatus.NEEDS_ATTENTION:
            unclear.append((kill_at, when))
        else:
            assert after.result() == expected.result()
        assert after.run.profile == PROGRAM
        assert not case.lines("model_calls") and not after.history

    checks: list[tuple[int | str, str]] = [(tool, "after")]
    checks += [(number, when) for number in range(1, commits + 1) for when in ("before", "after")]
    Pool().run({f"{when} {number}": partial(check, number, when) for number, when in checks})
    assert bool(unclear) == (tool == "send")
