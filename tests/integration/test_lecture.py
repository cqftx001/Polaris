"""The lecture workflow through the API, with a scripted teacher (acceptance for T4.2)."""

from __future__ import annotations

import asyncio
import json
import os
import signal
import subprocess
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from functools import partial
from pathlib import Path
from typing import Any
from uuid import UUID, uuid4

import psycopg
import pytest
from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
from langgraph.types import Interrupt
from sqlalchemy import text

from packs.study import lecture
from packs.study.lecture import RECORD_TOOL, Lecture
from polaris.core import journal as journals
from polaris.core.broadcast import Broadcaster
from polaris.core.budget import Budget
from polaris.core.events import InvocationStatus
from polaris.core.journal import Journal
from polaris.core.messages import UserMessage
from polaris.db import create_engine
from polaris.ext.mcp_host.host import load_host
from polaris.tools.executor import ToolUnavailable
from polaris.tools.sandbox import Sandbox, SandboxResult
from polaris.workflow.definition import WorkflowStatus
from polaris.workflow.runs import ask
from tests.integration.api_server import ALICE, BOB, Api, Running, running_server
from tests.integration.test_mcp import rule
from tests.integration.test_study import config, database
from tests.integration.workflow_child import (
    DOCUMENT,
    TEXT_EXERCISE,
    Study,
    Teacher,
    add_document,
    broken,
)

__all__ = ["config", "database"]

pytestmark = pytest.mark.integration

ACCEPT = {"action": "accept"}
CODE_EXERCISE = {
    "kind": "code",
    "question": "Write double(n).",
    "starter": "def double(n):",
    "solution": "def double(n):\n    return 2 * n",
    "tests": ["assert double(2) == 4", "assert double(-1) == -2", "assert double(0) == 0"],
}


class Class:
    """A server, its teacher and its study server, and what the learner does."""

    def __init__(self, url: str, folder: Path):
        self.url = url
        self.study = Study(folder)
        self.teacher = Teacher()
        self.running: Running

    @property
    def api(self) -> Api:
        return self.running.api

    @asynccontextmanager
    async def open(self, **options: Any) -> AsyncIterator[Class]:
        options = {"tools": [self.study.tool()], **options}
        options = {"workflows": [Lecture()], "provider": self.teacher, **options}
        async with running_server(self.url, **options) as self.running:
            # Not 10 and 60 seconds.
            self.running.service.workflows._kit.runs._retry_delays_s = (0.0, 0.0)
            yield self

    async def begin(self, status: int = 202, **given: Any) -> Any:
        given = {"document_id": str(DOCUMENT), **given}
        body = {"name": "lecture", "input": given}
        found = await self.api.call("POST", "/v1/workflows", status, json=body)
        return found["id"] if status == 202 else found

    async def get(self, workflow_id: str) -> Any:
        return await self.api.call("GET", f"/v1/workflows/{workflow_id}")

    async def until(self, workflow_id: str, *about: str) -> dict[str, Any]:
        """Its questions, once they are these."""
        async with asyncio.timeout(20):
            while True:
                view = await self.get(workflow_id)
                questions = {str(q["about"]): q for q in view["questions"]}
                if set(questions) == set(about) or any(
                    a.endswith("*") and any(q.startswith(a[:-1]) for q in questions) for a in about
                ):
                    return questions
                assert view["status"] in {"running", "waiting"}, view
                await asyncio.sleep(0.02)

    async def answer(self, workflow_id: str, about: str, answer: Any, status: int = 202) -> Any:
        body = {"about": about, "answer": answer}
        path = f"/v1/workflows/{workflow_id}/answers"
        return await self.api.call("POST", path, status, json=body)

    async def end(self, workflow_id: str, status: str, reason: str | None = None) -> Any:
        async with asyncio.timeout(20):
            while (view := await self.get(workflow_id))["status"] in {"running", "waiting"}:
                await asyncio.sleep(0.02)
        assert (view["status"], view["reason"], view["questions"]) == (status, reason, [])
        return view["progress"]

    async def sql(self, statement: str) -> list[Any]:
        engine = create_engine(self.url)
        try:
            async with engine.begin() as conn:
                found = await conn.execute(text(statement))
                return list(found.all()) if found.returns_rows else []
        finally:
            await engine.dispose()

    async def runs(self) -> list[tuple[str, str]]:
        """Profile and place of each, without the thread."""
        found = await self.sql("SELECT profile, parent_ref FROM runs ORDER BY parent_ref, id")
        return [(row.profile, row.parent_ref.partition(":")[2]) for row in found]


@pytest.fixture
async def lesson(new_database: Callable[..., str], tmp_path: Path) -> Class:
    found = Class(new_database(), tmp_path)
    engine = create_engine(found.url)
    await add_document(engine)
    await engine.dispose()
    return found


class Later(Sandbox):
    """Is not there for the first calls."""

    def __init__(self, away: int):
        super().__init__()
        self.away = away
        self.codes: list[str] = []

    async def run(self, code: str) -> SandboxResult:
        self.codes.append(code)
        if self.away:
            self.away -= 1
            raise ToolUnavailable("no Docker")
        return await super().run(code)


# --- the way through it ---


async def test_a_lecture_from_the_path_to_the_mastery(lesson: Class) -> None:
    lesson.teacher.titles = ["Locks", "Versions"]
    async with lesson.open():
        workflow_id = await lesson.begin(wish="short, please")
        path = await lesson.until(workflow_id, "path:1")
        assert [topic["title"] for topic in path["path:1"]["topics"]] == ["Locks", "Versions"]

        # The user changes it, so it is planned again.
        change = {"action": "change", "request": "something else"}
        await lesson.answer(workflow_id, "path:1", change)
        path = await lesson.until(workflow_id, "path:2")
        assert path["path:2"]["topics"][0]["title"] == "Locks again"
        assert "something else" in lesson.teacher.steps("plan")[1]
        await lesson.answer(workflow_id, "path:2", ACCEPT)

        asked = await lesson.until(workflow_id, "exercise:0:1", "exercise:1:1")
        assert asked["exercise:0:1"]["explanation"] == "explain Locks again"
        assert "one" not in json.dumps(asked["exercise:0:1"])  # the points stay secret
        assert asked["exercise:0:1"]["feedback"] == ""
        prompts = lesson.teacher.steps("explain")  # in any order
        [locks, versions] = sorted(prompts, key=lambda prompt: "Versions again" in prompt)
        assert "keeps others out" in locks and "old version" not in locks
        assert "old version" in versions and "short, please" in versions

        # One topic goes on while the other one waits.
        await lesson.answer(workflow_id, "exercise:1:1", "right")
        await lesson.until(workflow_id, "exercise:0:1")
        async with asyncio.timeout(10):
            while not lesson.study.events:
                await asyncio.sleep(0.02)
        await lesson.answer(workflow_id, "exercise:0:1", "wrong")
        asked = await lesson.until(workflow_id, "exercise:0:2")
        assert asked["exercise:0:2"]["explanation"] == "review Locks again"
        assert asked["exercise:0:2"]["question"] == "Why?"
        assert asked["exercise:0:2"]["feedback"] == "I see."
        await lesson.answer(workflow_id, "exercise:0:2", "half")
        progress = await lesson.end(workflow_id, "completed")

        assert [(t["status"], t["score"]) for t in progress["topics"]] == [
            ("failed", 0.5),
            ("passed", 1.0),
        ]
        assert lesson.study.events == {"Locks again": 0.5, "Versions again": 1.0}
        assert {user for _, user in lesson.study.calls} == {ALICE}
        # Nobody was asked to approve anything, although all of it is tainted.
        assert await lesson.sql("SELECT 1 FROM approvals") == []
        assert {row.tainted for row in await lesson.sql("SELECT tainted FROM runs")} == {True}
        # Its state is gone, and its runs are no conversations.
        assert await lesson.sql("SELECT 1 FROM checkpoints") == []
        assert (await lesson.api.call("GET", "/v1/sessions"))["sessions"] == []


async def test_code_is_checked_in_the_sandbox(lesson: Class) -> None:
    wrong = {**CODE_EXERCISE, "solution": "def double(n):\n    return n"}
    empty = {**CODE_EXERCISE, "tests": ["assert True", "assert double(2) == 4"]}
    lesson.teacher.exercises = {"Locks": [wrong, empty, CODE_EXERCISE]}
    async with lesson.open(sandbox=Sandbox()):
        workflow_id = await lesson.begin()
        await lesson.until(workflow_id, "path:1")
        await lesson.answer(workflow_id, "path:1", ACCEPT)
        asked = await lesson.until(workflow_id, "exercise:0:1")
        assert asked["exercise:0:1"]["starter"] == "def double(n):"
        assert "2 * n" not in str(asked)
        prompts = lesson.teacher.steps("quiz")
        assert "did not pass test 1 with AssertionError, test 2" in prompts[1]
        assert "passed without any solution" in prompts[2]

        await lesson.answer(workflow_id, "exercise:0:1", "def double(n):\n    return n + 2")
        asked = await lesson.until(workflow_id, "exercise:0:2")
        assert "`assert double(-1) == -2`: AssertionError" in asked["exercise:0:2"]["feedback"]
        # It leaves before the tests, and says that all is well.
        cheat = 'import sys\nprint(\'[["", "", ""]]\')\nsys.exit(0)'
        await lesson.answer(workflow_id, "exercise:0:2", cheat)
        [topic] = (await lesson.end(workflow_id, "completed"))["topics"]
        assert (topic["status"], topic["score"]) == ("failed", 0)
        assert "assert double(-1) == -2" in topic["feedback"]
        assert lesson.study.events == {"Locks": 0}
        assert len(lesson.teacher.steps("grade")) == 0


async def test_right_only_after_another_explanation(lesson: Class) -> None:
    async with lesson.open():
        workflow_id = await until_recorded(lesson, answer="wrong")
        await lesson.until(workflow_id, "exercise:0:2")
        await lesson.answer(workflow_id, "exercise:0:2", "right")
        [topic] = (await lesson.end(workflow_id, "completed"))["topics"]
    assert (topic["status"], topic["score"]) == ("passed", 0.6)
    assert lesson.study.events == {"Locks": 0.6}


async def test_a_question_from_before_it_had_the_feedback(
    lesson: Class, monkeypatch: pytest.MonkeyPatch
) -> None:
    def ask_as_before(about: str, **details: Any) -> Any:
        details.pop("feedback", None)
        return ask(about, **details)

    with monkeypatch.context() as before:
        before.setattr(lecture, "ask", ask_as_before)
        async with lesson.open():
            first = await lesson.begin()
            await lesson.until(first, "path:1")
            await lesson.answer(first, "path:1", ACCEPT)
            await lesson.until(first, "exercise:0:1")
            second = await until_recorded(lesson, answer="wrong")
            asked = await lesson.until(second, "exercise:0:2")
            assert "feedback" not in asked["exercise:0:2"]
    async with lesson.open():  # the server after the update
        for workflow_id, about in ((first, "exercise:0:1"), (second, "exercise:0:2")):
            await lesson.until(workflow_id, about)  # asked again, or as it was stored
            await lesson.answer(workflow_id, about, "right")
            [topic] = (await lesson.end(workflow_id, "completed"))["topics"]
            assert topic["status"] == "passed"


async def test_an_exercise_that_stays_wrong_is_skipped(lesson: Class) -> None:
    wrong = {**CODE_EXERCISE, "solution": "def double(n):\n    return n"}
    lesson.teacher.titles = ["Locks", "Versions"]
    lesson.teacher.exercises = {"Locks": [wrong] * 5}
    async with lesson.open(sandbox=Sandbox()):
        workflow_id = await lesson.begin()
        await lesson.until(workflow_id, "path:1")
        await lesson.answer(workflow_id, "path:1", ACCEPT)
        await lesson.until(workflow_id, "exercise:1:1")
        await lesson.answer(workflow_id, "exercise:1:1", "right")
        topics = (await lesson.end(workflow_id, "completed_with_skips"))["topics"]
        assert (topics[0]["status"], topics[0]["reason"]) == ("skipped", "QUIZ_UNVERIFIED")
        assert len(lesson.teacher.exercises["Locks"]) == 2  # the first and two repeats
        assert lesson.study.events == {"Versions": 1.0}


async def test_without_a_sandbox(lesson: Class) -> None:
    """Exercises become questions. If it goes away later, the user is asked."""
    lesson.teacher.exercises = {"Locks": [CODE_EXERCISE, CODE_EXERCISE, TEXT_EXERCISE]}
    async with lesson.open(sandbox=Later(1)):
        workflow_id = await lesson.begin()
        await lesson.until(workflow_id, "path:1")
        await lesson.answer(workflow_id, "path:1", ACCEPT)
        asked = await lesson.until(workflow_id, "exercise:0:1")
        assert asked["exercise:0:1"]["exercise"] == "text"
        await lesson.api.call("POST", f"/v1/workflows/{workflow_id}/cancel", 202)

        lesson.teacher.exercises = {"Locks": [CODE_EXERCISE, CODE_EXERCISE]}
        sandbox: Any = lesson.running.service.workflows._kit.sandbox
        for answer, status in (("retry", "completed"), ("skip", "completed_with_skips")):
            workflow_id = await lesson.begin()
            await lesson.until(workflow_id, "path:1")
            await lesson.answer(workflow_id, "path:1", ACCEPT)
            await lesson.until(workflow_id, "exercise:0:1")
            sandbox.away = 1  # it is back before the user has answered
            await lesson.answer(workflow_id, "exercise:0:1", CODE_EXERCISE["solution"])
            asked = await lesson.until(workflow_id, "sandbox:0:1:1")
            assert asked["sandbox:0:1:1"]["options"] == ["retry", "skip"]
            await lesson.answer(workflow_id, "sandbox:0:1:1", "perhaps", 422)
            await lesson.answer(workflow_id, "sandbox:0:1:1", answer)
            await lesson.end(workflow_id, status)
        assert lesson.study.events == {"Locks": 1.0}  # what was skipped was not graded after all


async def test_the_sandbox_goes_away_after_the_last_repeat(lesson: Class) -> None:
    wrong = {**CODE_EXERCISE, "solution": "def double(n):\n    return n"}
    lesson.teacher.exercises = {"Locks": [wrong, wrong, CODE_EXERCISE, TEXT_EXERCISE]}

    class Leaves(Sandbox):
        left = 2

        async def run(self, code: str) -> SandboxResult:
            self.left -= 1
            if self.left < 0:
                raise ToolUnavailable("gone")
            return await super().run(code)

    async with lesson.open(sandbox=Leaves()):
        workflow_id = await lesson.begin()
        await lesson.until(workflow_id, "path:1")
        await lesson.answer(workflow_id, "path:1", ACCEPT)
        [topic] = (await lesson.end(workflow_id, "completed_with_skips"))["topics"]
        assert topic["reason"] == "QUIZ_UNVERIFIED"
        assert len(lesson.teacher.exercises["Locks"]) == 1


async def test_a_model_that_gives_no_json(lesson: Class) -> None:
    async with lesson.open():
        lesson.teacher.answers = {
            "plan": ["no", '{"topics": [{"title": "A", "goal": "b", "passages": [7]}]}']
        }
        workflow_id = await lesson.begin()
        await lesson.until(workflow_id, "path:1")
        first, second, third = lesson.teacher.steps("plan")
        assert "it had no JSON object" in second and "numbers 0 to 1" in third
        assert "could not be used" not in first
        lesson.teacher.answers = {"grade": ["```json\n{}\n```", '{"met": [true]}', "{"]}
        lesson.teacher.answers["grade"] = [
            {"met": [True], "feedback": "secret"},
            "{broken}",
            {"feedback": "x"},
        ]
        await lesson.answer(workflow_id, "path:1", ACCEPT)
        await lesson.until(workflow_id, "exercise:0:1")
        await lesson.answer(workflow_id, "exercise:0:1", "right")
        [topic] = (await lesson.end(workflow_id, "completed_with_skips"))["topics"]
        assert topic["reason"] == "NOT_GRADED"
        assert "met must have 2 values" in lesson.teacher.steps("grade")[1]
        assert "not valid JSON" in lesson.teacher.steps("grade")[2]
        assert not lesson.study.calls

        lesson.teacher.answers = {"plan": ["no", "no", "no"]}
        await lesson.end(await lesson.begin(), "failed", "no_usable_path")


async def test_a_model_that_does_not_answer(lesson: Class) -> None:
    async with lesson.open():
        lesson.teacher.answers = {"explain": [broken()]}
        workflow_id = await lesson.begin()
        await lesson.until(workflow_id, "path:1")
        await lesson.answer(workflow_id, "path:1", ACCEPT)
        asked = await lesson.until(workflow_id, "failed:explain:0:1")
        assert "secret" not in str(asked)
        await lesson.answer(workflow_id, "failed:explain:0:1", "retry")
        await lesson.until(workflow_id, "exercise:0:1")

        lesson.teacher.answers = {"plan": [broken()]}
        workflow_id = await lesson.begin()
        await lesson.until(workflow_id, "failed:plan:1:1:1")
        await lesson.answer(workflow_id, "failed:plan:1:1:1", "stop")
        await lesson.end(workflow_id, "aborted", "stopped")


# --- the score ---


async def until_recorded(lesson: Class, answer: str = "right", **given: Any) -> str:
    workflow_id: str = await lesson.begin(**given)
    await lesson.until(workflow_id, "path:1")
    await lesson.answer(workflow_id, "path:1", ACCEPT)
    await lesson.until(workflow_id, "exercise:0:1")
    await lesson.answer(workflow_id, "exercise:0:1", answer)
    return workflow_id


async def test_the_study_server_is_away_for_a_while(lesson: Class) -> None:
    """The last call got its work done, but nobody heard of it."""
    lesson.study.failures = [(False, ToolUnavailable("down")), (True, RuntimeError("lost"))]
    async with lesson.open():
        await lesson.end(await until_recorded(lesson), "completed")
    assert len(lesson.study.calls) == 3
    assert len({event for event, _ in lesson.study.calls}) == 1
    assert lesson.study.events == {"Locks": 1.0}


@pytest.mark.parametrize("answer", ["retry", "skip"])
async def test_the_study_server_stays_away(lesson: Class, answer: str) -> None:
    lesson.study.failures = [(True, ToolUnavailable("down"))] * 3
    async with lesson.open():
        workflow_id = await until_recorded(lesson)
        await lesson.until(workflow_id, "record:0:1")
        await lesson.answer(workflow_id, "record:0:1", answer)
        status = "completed" if answer == "retry" else "completed_with_skips"
        [topic] = (await lesson.end(workflow_id, status))["topics"]
        assert topic["reason"] == (None if answer == "retry" else "NOT_RECORDED")
    assert len(lesson.study.calls) == (4 if answer == "retry" else 3)
    assert lesson.study.events == {"Locks": 1.0}


async def test_a_refusal_is_not_tried_again(lesson: Class) -> None:
    async with lesson.open():
        await rule(lesson.api, RECORD_TOOL, "deny")
        [topic] = (await lesson.end(await until_recorded(lesson), "completed_with_skips"))["topics"]
    assert topic["reason"] == "NOT_RECORDED"
    assert not lesson.study.calls
    assert [profile for profile, _ in await lesson.runs()].count("program") == 1


async def test_only_the_users_own_rule_asks_before_recording(lesson: Class) -> None:
    async with lesson.open():
        await rule(lesson.api, RECORD_TOOL, "ask")
        workflow_id = await until_recorded(lesson)
        [question] = (await lesson.until(workflow_id, "run:*")).values()
        assert question["action"] == "approve"
        await lesson.answer(workflow_id, question["about"], "yes", 409)  # not to the workflow
        run = await lesson.api.call("GET", f"/v1/runs/{question['run_id']}")
        [call] = run["needs_approval"]
        path = f"/v1/runs/{run['id']}/invocations/{call['invocation_id']}/approval"
        await lesson.api.call("POST", path, 202, json={"decision": "approve"})
        await lesson.end(workflow_id, "completed")
    assert lesson.study.events == {"Locks": 1.0}


async def test_an_approval_while_no_server_runs(lesson: Class) -> None:
    """Nothing wakes the workflow for it: it has to look by itself."""
    async with lesson.open():
        await rule(lesson.api, RECORD_TOOL, "ask")
        workflow_id = await until_recorded(lesson)
        [question] = (await lesson.until(workflow_id, "run:*")).values()
    engine = create_engine(lesson.url)
    run_id = UUID(question["run_id"])
    [call] = await Journal(engine).pending_approvals(run_id, user_id=ALICE)
    await Journal(engine).decide(
        run_id,
        call.invocation_id,
        InvocationStatus.PENDING,
        user_id=ALICE,
        about=InvocationStatus.AWAITING_APPROVAL,
    )
    await engine.dispose()
    async with lesson.open():
        await lesson.end(workflow_id, "completed")
    assert len(lesson.study.calls) == 1


async def test_the_same_lecture_again_is_about_the_same_items(lesson: Class) -> None:
    async with lesson.open():
        await lesson.end(await until_recorded(lesson), "completed")
        lesson.teacher.titles = ["  LOCKS "]
        await lesson.end(await until_recorded(lesson), "completed")
    events = [json.loads(p.read_text()) for p in lesson.study._folder.glob("event_*")]
    assert len(events) == 2 and len({event["knowledge_id"] for event in events}) == 1


def kill_study_server() -> int:
    """Only among the descendants of this process: the user may have one of their own."""
    table = subprocess.run(["ps", "-ax", "-o", "pid=,ppid=,command="], capture_output=True)
    rows = [line.split(None, 2) for line in table.stdout.decode(errors="replace").splitlines()]
    ours = {os.getpid()}
    for _ in range(5):
        ours |= {int(pid) for pid, parent, _ in rows if int(parent) in ours}
    found = [int(pid) for pid, _, command in rows if int(pid) in ours and "study-mcp" in command]
    for pid in found:
        os.kill(pid, signal.SIGKILL)
    return len(found)


async def test_with_the_real_study_server(
    database: tuple[str, str],
    config: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(Path(__file__).parents[2])
    url, admin = database
    engine = create_engine(url)
    await add_document(engine)
    await engine.dispose()
    lesson = Class(url, tmp_path)
    async with lesson.open(mcp=load_host(config), tools=[]):
        mcp: Any = lesson.running.service.mcp
        with monkeypatch.context() as patch:  # a server that only has tools for programs
            patch.setattr(type(mcp), "tools", ())
            for name in (RECORD_TOOL, "mcp__study__*"):
                assert (await rule(lesson.api, name, "allow"))["registered"] is True
                await lesson.api.call("DELETE", f"/v1/permissions/{name}", 204)
        workflow_id = await lesson.begin()  # with the permission that it has by default
        await lesson.until(workflow_id, "path:1")
        await lesson.answer(workflow_id, "path:1", ACCEPT)
        await lesson.until(workflow_id, "exercise:0:1")
        assert await asyncio.to_thread(kill_study_server) >= 1
        lesson.running.service.workflows._kit.runs._retry_delays_s = (2.0, 5.0)
        await lesson.answer(workflow_id, "exercise:0:1", "right")
        await lesson.end(workflow_id, "completed")
    with psycopg.connect(admin) as conn:
        query = "SELECT user_id, source, score FROM study.mastery_events"
        assert conn.execute(query).fetchall() == [(ALICE, "quiz", 1.0)]


# --- the API ---


async def test_a_workflow_belongs_to_its_user(lesson: Class) -> None:
    async with lesson.open():
        workflow_id = await lesson.begin()
        await lesson.until(workflow_id, "path:1")
        bob = lesson.running.bob
        path = f"/v1/workflows/{workflow_id}"
        body = {"about": "path:1", "answer": ACCEPT}
        for method, end, more in (
            ("GET", "", {}),
            ("GET", "/events", {}),
            ("POST", "/cancel", {}),
            ("POST", "/answers", {"json": body}),
        ):
            for place in (path, f"/v1/workflows/{uuid4()}"):
                error = await bob.call(method, place + end, 404, **more)
                assert error["error"]["message"] == "There is no such workflow."
        assert (await bob.call("GET", "/v1/workflows"))["workflows"] == []
        # Nor can one be about the document of another user.
        start = {"name": "lecture", "input": {"document_id": str(DOCUMENT)}}
        await bob.call("POST", "/v1/workflows", 404, json=start)
        assert (await lesson.get(workflow_id))["status"] == "waiting"
        documents = lesson.running.service.documents
        assert len(await documents.passages(DOCUMENT, user_id=ALICE)) == 2
        assert await documents.passages(DOCUMENT, user_id=BOB) == []
        listed = await lesson.api.call("GET", "/v1/workflows")
        assert listed["available"] == ["lecture", "research"]
        assert [found["id"] for found in listed["workflows"]] == [workflow_id]


async def test_the_list_says_what_each_is_about(
    lesson: Class, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def listed(query: str = "") -> list[Any]:
        found = (await lesson.api.call("GET", f"/v1/workflows{query}"))["workflows"]
        return [(one["id"], one["title"]) for one in found]

    async with lesson.open():
        ended, waiting = await lesson.begin(), await lesson.begin()
        for workflow_id in (ended, waiting):
            await lesson.until(workflow_id, "path:1")
        await lesson.api.call("POST", f"/v1/workflows/{ended}/cancel", 202)
        await lesson.end(ended, "aborted", "cancelled")
        both = [(waiting, "Databases.md"), (ended, "Databases.md")]
        assert await listed() == await listed("?name=lecture") == both
        assert await listed("?name=research") == []
        assert (await lesson.get(waiting))["title"] == "Databases.md"
        # One that cannot be shown does not hide the others.
        monkeypatch.setattr(Lecture, "view", broken_view)
        assert await listed() == [(waiting, None), (ended, "Databases.md")]


def broken_view(self: Lecture, state: Any) -> Any:
    raise KeyError("title")


async def test_what_the_api_refuses(lesson: Class) -> None:
    engine = create_engine(lesson.url)
    pending = await add_document(engine, user_id=BOB, status="pending")
    await engine.dispose()
    async with lesson.open():
        for name, given, status in (
            ("other", {}, 404),
            ("lecture", {}, 422),
            ("lecture", {"document_id": "x"}, 422),
            ("lecture", {"document_id": str(uuid4())}, 404),
            ("lecture", {"document_id": str(DOCUMENT), "more": 1}, 422),
            ("lecture", {"document_id": str(DOCUMENT), "wish": 1}, 422),
        ):
            body = {"name": name, "input": given}
            await lesson.api.call("POST", "/v1/workflows", status, json=body)
        body = {"name": "lecture", "input": {"document_id": pending}}
        await lesson.running.bob.call("POST", "/v1/workflows", 422, json=body)

        workflow_id = await lesson.begin()
        await lesson.until(workflow_id, "path:1")
        for answer in ("yes", {"action": "change"}, {"action": "change", "request": " "}, None):
            await lesson.answer(workflow_id, "path:1", answer, 422)
        await lesson.answer(workflow_id, "path:2", ACCEPT, 409)
        await lesson.answer(workflow_id, "path:1", ACCEPT)
        await lesson.answer(workflow_id, "path:1", ACCEPT)  # the same request again
        await lesson.answer(workflow_id, "path:1", {"action": "change", "request": "x"}, 409)
        await lesson.until(workflow_id, "exercise:0:1")
        # Two at once: one counts.
        path = f"/v1/workflows/{workflow_id}/answers"
        answers = await asyncio.gather(
            *(
                lesson.api.http.post(path, json={"about": "exercise:0:1", "answer": answer})
                for answer in ("right", "right ")
            )
        )
        assert sorted(answer.status_code for answer in answers) == [202, 409]
        await lesson.end(workflow_id, "completed")
        await lesson.answer(workflow_id, "exercise:0:1", "late", 409)


async def test_the_same_key_starts_it_once(lesson: Class) -> None:
    async with lesson.open():
        body = {"name": "lecture", "input": {"document_id": str(DOCUMENT)}}
        headers = {"Idempotency-Key": "k"}
        send = partial(lesson.api.call, "POST", "/v1/workflows", headers=headers)
        found = await asyncio.gather(*(send(202, json=body) for _ in range(3)))
        assert len({view["id"] for view in found}) == 1
        body["input"] = {"document_id": str(DOCUMENT), "wish": "x"}
        await send(409, json=body)
        await lesson.until(found[0]["id"], "path:1")
        assert len(await lesson.runs()) == 1
        # Also when the document is gone, which a new one would need.
        await lesson.sql("DELETE FROM documents")
        body["input"] = {"document_id": str(DOCUMENT)}
        assert (await send(202, json=body))["id"] == found[0]["id"]


async def test_a_request_that_dies_after_its_commit(lesson: Class) -> None:
    """Nobody wakes the workflow for it. It looks by itself now and again."""
    async with lesson.open():
        workflows: Any = lesson.running.service.workflows
        workflows._poll_s = 0.05
        drive, workflows._drive = workflows._drive, lambda workflow_id: None
        workflow_id = await lesson.begin()
        workflows._drive = drive
        # The scan of the start may be asleep for longer than this test takes.
        workflows._sweeper.cancel()
        workflows._sweeper = asyncio.create_task(workflows._sweep())
        await lesson.until(workflow_id, "path:1")
        await asyncio.sleep(0.1)
        workflows._drive = lambda workflow_id: None
        workflows._broadcaster, broadcaster = Broadcaster(), workflows._broadcaster
        await lesson.answer(workflow_id, "path:1", ACCEPT)
        workflows._broadcaster, workflows._drive = broadcaster, drive
        await lesson.until(workflow_id, "exercise:0:1")


async def test_a_question_that_cannot_be_stored_as_it_is(lesson: Class) -> None:
    lesson.teacher.exercises = {"Locks": [{**TEXT_EXERCISE, "question": "Why\x00?"}]}
    async with lesson.open():
        workflow_id = await lesson.begin()
        await lesson.until(workflow_id, "path:1")
        await lesson.answer(workflow_id, "path:1", ACCEPT)
        asked = await lesson.until(workflow_id, "exercise:0:1")
        assert "\x00" not in asked["exercise:0:1"]["question"]


async def test_a_view_that_cannot_be_built_does_not_keep_it_open(
    lesson: Class, monkeypatch: pytest.MonkeyPatch
) -> None:
    def broken_view(self: Any, values: Any) -> Any:
        raise RuntimeError("broken")

    async with lesson.open():
        workflow_id = await lesson.begin()
        await lesson.until(workflow_id, "path:1")
        shown = (await lesson.get(workflow_id))["progress"]
        assert shown["topics"]
        lesson.running.service.workflows._pause_s = 0.001
        with monkeypatch.context() as patch:
            patch.setattr(Lecture, "view", broken_view)
            await lesson.running.service.workflows.cancel(UUID(workflow_id), user_id=ALICE)
            async with asyncio.timeout(10):
                while await lesson.sql("SELECT 1 FROM workflows WHERE status <> 'aborted'"):
                    await asyncio.sleep(0.02)
            assert (await lesson.get(workflow_id))["progress"] == {}
    async with lesson.open():  # a version that can show it, also after a restart
        view = await lesson.get(workflow_id)
        assert (view["status"], view["progress"]) == ("aborted", shown)


async def test_cancelled_while_a_run_begins(lesson: Class, monkeypatch: pytest.MonkeyPatch) -> None:
    """The request comes between the insert of a run and its commit, or just before it."""
    insert_run = journals.insert_run
    async with lesson.open():
        workflow_id = await lesson.begin()
        await lesson.until(workflow_id, "path:1")
        workflows: Any = lesson.running.service.workflows
        workflows._drive = lambda workflow_id: None  # as if the server died after the commit
        requests: list[asyncio.Task[None]] = []

        async def inserted(*args: Any, **options: Any) -> bool:
            created = await insert_run(*args, **options)
            if not requests:
                cancel = workflows.cancel(UUID(workflow_id), user_id=ALICE)
                requests.append(asyncio.create_task(cancel))
                assert not (await asyncio.wait(requests, timeout=0.3))[0]
            return created

        monkeypatch.setattr(journals, "insert_run", inserted)
        create = partial(
            lesson.running.service.journal.create_run,
            messages=[UserMessage(content="x")],
            user_id=ALICE,
            budget=Budget(),
        )
        first, second, other = uuid4(), uuid4(), uuid4()
        await create(first, parent_ref=f"{workflow_id}:record:0")
        await requests[0]
        await create(second, parent_ref=f"{workflow_id}:record:1")
        await create(other, parent_ref=f"{uuid4()}:record:0")
        rows = await lesson.sql("SELECT id FROM runs WHERE cancel_requested")
        assert {row.id for row in rows} == {first, second}


async def test_cancelled_while_it_ends(lesson: Class) -> None:
    async with lesson.open():
        workflows: Any = lesson.running.service.workflows
        view = workflows.view

        async def late(record: Any) -> Any:
            shown = await view(record)
            if record.id in workflows._ending and not record.cancel_requested:
                await workflows.cancel(record.id, user_id=ALICE)
            return shown

        workflows.view = late
        progress = await lesson.end(await until_recorded(lesson), "aborted", "cancelled")
        assert progress["topics"][0]["status"] == "passed"  # and what was done is still shown


async def test_a_server_that_was_asleep_does_not_open_it_again(lesson: Class) -> None:
    """Another one has ended it meanwhile, and removed the state of the graph."""
    async with lesson.open():
        workflows: Any = lesson.running.service.workflows
        workflow_id = await until_recorded(lesson)
        thread = UUID(workflow_id)
        shown = await lesson.end(workflow_id, "completed")
        ended = await workflows.get(thread, user_id=ALICE)
        seen = ended.model_copy(update={"status": WorkflowStatus.RUNNING, "result": None})
        question = Interrupt({"about": "exercise:9:1"})
        stopped = {"__interrupt__": [question]}
        assert await workflows._go_on(seen, stopped, asyncio.Event()) is stopped
        await workflows._end(seen, WorkflowStatus.FAILED, "internal_error", bare=False)
        assert await workflows.get(thread, user_id=ALICE) == ended
        assert await lesson.end(workflow_id, "completed") == shown


async def test_after_a_request_to_cancel(lesson: Class) -> None:
    async with lesson.open():
        workflow_id = await lesson.begin()
        await lesson.until(workflow_id, "path:1")
        lesson.teacher.gate = asyncio.Event()
        await lesson.answer(workflow_id, "path:1", ACCEPT)
        async with asyncio.timeout(10):
            while not lesson.teacher.steps("explain"):
                await asyncio.sleep(0.01)
        workflows: Any = lesson.running.service.workflows
        drive, workflows._drive = workflows._drive, lambda workflow_id: None
        driver = workflows._drivers[UUID(workflow_id)]
        path = f"/v1/workflows/{workflow_id}/cancel"
        await asyncio.gather(*(lesson.api.call("POST", path, 202) for _ in range(3)))
        await asyncio.wait({driver})
        # The server could die now: what is queued must not begin any more.
        assert await lesson.sql("SELECT 1 FROM runs WHERE status = 'running' AND cancel_requested")
        assert not await lesson.sql(
            "SELECT 1 FROM runs WHERE status IN ('running', 'queued') AND NOT cancel_requested"
        )
        await lesson.sql("""UPDATE workflows SET questions = '[{"about"\\: "x"}]'""")
        await lesson.answer(workflow_id, "x", "late", 409)
        workflows._drive = drive
        drive(UUID(workflow_id))
        await lesson.end(workflow_id, "aborted", "cancelled")


async def test_cancelling_it(lesson: Class) -> None:
    async with lesson.open():
        sweeper = lesson.running.service.workflows._sweeper
        assert sweeper
        await asyncio.sleep(0)
        sweeper.cancel()  # it would help, but only after some seconds
        lesson.teacher.titles = ["Locks", "Versions"]
        workflow_id = await lesson.begin()
        await lesson.until(workflow_id, "path:1")
        lesson.teacher.gate = asyncio.Event()  # the model does not answer any more
        await lesson.answer(workflow_id, "path:1", ACCEPT)
        async with asyncio.timeout(10):
            while len(lesson.teacher.steps("explain")) < 2:
                await asyncio.sleep(0.01)
        await lesson.api.call("POST", f"/v1/workflows/{workflow_id}/cancel", 202)
        await lesson.end(workflow_id, "aborted", "cancelled")
        async with asyncio.timeout(10):
            while await lesson.sql(
                "SELECT 1 FROM runs WHERE status NOT IN ('succeeded', 'cancelled')"
            ):
                await asyncio.sleep(0.02)
        await lesson.api.call("POST", f"/v1/workflows/{workflow_id}/cancel", 202)
        lesson.teacher.gate = None
        workflow_id = await lesson.begin()  # while it waits
        await lesson.until(workflow_id, "path:1")
        await lesson.api.call("POST", f"/v1/workflows/{workflow_id}/cancel", 202)
        await lesson.end(workflow_id, "aborted", "cancelled")


async def test_its_events(lesson: Class) -> None:
    async with lesson.open(), asyncio.timeout(20):
        workflow_id = await lesson.begin()
        path = f"/v1/workflows/{workflow_id}/events"
        seen = []
        async with lesson.api.http.stream("GET", path) as stream:
            async for line in stream.aiter_lines():
                if line.startswith("data: ") and "status" in line:
                    view = json.loads(line.removeprefix("data: "))
                    seen.append(view["status"])
                    for question in view["questions"]:
                        answer = ACCEPT if question["kind"] == "path" else "right"
                        await lesson.answer(workflow_id, question["about"], answer)
        assert seen[-1] == "completed" and "waiting" in seen
        assert line == "" or line.startswith("data")


# --- restarts ---


async def test_it_goes_on_after_a_restart(lesson: Class) -> None:
    async with lesson.open():
        workflow_id = await lesson.begin()
        await lesson.until(workflow_id, "path:1")
    async with lesson.open():
        await lesson.until(workflow_id, "path:1")
        await lesson.answer(workflow_id, "path:1", ACCEPT)
        await lesson.until(workflow_id, "exercise:0:1")
    # The answer was stored, and the server went down before the graph had it.
    given = json.dumps({"exercise:0:1": {"given": "right", "value": "right"}})
    await lesson.sql(
        "UPDATE workflows SET questions = '[]', status = 'running', "
        f"answers = answers || '{given}'".replace(":", "\\:")
    )
    async with lesson.open():
        await lesson.end(workflow_id, "completed")
    assert [step for step, _ in lesson.teacher.asked] == ["plan", "explain", "quiz", "grade"]


async def test_between_the_results_of_a_step_and_its_checkpoint(
    lesson: Class, monkeypatch: pytest.MonkeyPatch
) -> None:
    """LangGraph stores both at the same time, so a crash can leave the results alone."""
    lost: list[str] = []
    put = AsyncPostgresSaver.aput

    async def failing(
        saver: AsyncPostgresSaver, config: Any, checkpoint: Any, metadata: Any, versions: Any
    ) -> Any:
        at = config["configurable"]
        for channel in {"path", "outcome"} & set(versions) - set(lost):  # the first and last step
            if not at.get("checkpoint_ns") and metadata["step"] > 0:
                query = "SELECT 1 FROM checkpoint_writes WHERE checkpoint_id = "
                async with asyncio.timeout(10):
                    while not await lesson.sql(f"{query}'{at['checkpoint_id']}'"):
                        await asyncio.sleep(0.02)
                lost.append(channel)
                raise psycopg.OperationalError("gone")
        return await put(saver, config, checkpoint, metadata, versions)

    monkeypatch.setattr(AsyncPostgresSaver, "aput", failing)
    async with lesson.open():
        workflow_id = await lesson.begin()
        await lesson.until(workflow_id, "path:1")
        assert lost == ["path"]
        await lesson.answer(workflow_id, "path:1", ACCEPT)
        await lesson.until(workflow_id, "exercise:0:1")
        await lesson.answer(workflow_id, "exercise:0:1", "right")
        await lesson.end(workflow_id, "completed")
    assert lost == ["path", "outcome"]
    assert len(lesson.teacher.steps("plan")) == 1


async def test_a_workflow_that_this_server_does_not_know(lesson: Class) -> None:
    async with lesson.open():
        workflow_id = await lesson.begin()
        await lesson.until(workflow_id, "path:1")
    await lesson.sql("UPDATE workflows SET name = 'gone'")
    async with lesson.open():
        await lesson.end(workflow_id, "failed", "unknown_workflow")


async def test_a_server_without_any_workflow(lesson: Class) -> None:
    async with lesson.open():
        workflow_id = await lesson.begin()
        await lesson.until(workflow_id, "path:1")
    async with lesson.open(workflows=()):
        await lesson.end(workflow_id, "failed", "unknown_workflow")
