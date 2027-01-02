"""Learning skills from runs: draft, trial, decision, use (T8.1). With a scripted model."""

from __future__ import annotations

import asyncio
import json
import re
import time
from collections.abc import AsyncGenerator, Awaitable, Callable, Sequence
from datetime import UTC, date, datetime, timedelta
from typing import Any
from uuid import UUID, uuid4

import pytest
from alembic import command
from sqlalchemy import text

from polaris.core.budget import TokenUsage
from polaris.core.messages import ToolMessage
from polaris.core.quota import DayUsage, Quota, QuotaOptions
from polaris.db import create_engine
from polaris.ext.skills import Skill
from polaris.memory.curator import Postponed
from polaris.model.mock import Delay, EmitUsage, Fail, MockProvider, Text, ToolCall, Turn
from polaris.model.types import CallPurpose, ModelErrorKind, ModelEvent, ModelRequest, Payer
from polaris.security.permissions import Permission
from polaris.skills.learner import SkillOptions
from polaris.skills.store import Arm, SkillStore, parent_ref
from polaris.tools.registry import ServerPolicy, SideEffect, Tool, ToolArgs, ToolContext
from tests.integration.api_server import (
    ALICE,
    NoArgs,
    Running,
    ScriptedProvider,
    look,
    running_server,
)
from tests.integration.conftest import alembic_config

pytestmark = pytest.mark.integration

OPTIONS = SkillOptions(idle_after=timedelta(hours=1), scan_s=0.05)
BODY = "1. Look with `look`.\n2. Keep it with `keep`.\n3. Say in one sentence what was kept."
USAGE = EmitUsage(90, 10)


class KeepArgs(ToolArgs):
    what: str


def drafted(**change: Any) -> dict[str, Any]:
    return {
        "action": "new",
        "name": "jot-down",
        "description": "Look something up and keep it.",
        "body": BODY,
        "tools": ["look", "keep"],
        "runs": [1, 2, 3],
    } | change


class Teacher(ScriptedProvider):
    """Conversations: "keep <x>" looks and keeps, "read <x>" also reads a web page. With the skill
    in the index, the model loads it first. Only then an answer of a trial says "kept"."""

    def __init__(self, *drafts: dict[str, Any]):
        super().__init__()
        self.drafts = list(drafts)
        self.asked: dict[str, list[Any]] = {"draft": [], "plan": [], "grade": []}
        self.fail: Callable[[ModelRequest], Turn | None] = lambda request: None
        self.payers: list[CallPurpose] = []
        self.before: Callable[[ModelRequest], Awaitable[None]] | None = None
        self.load = {"name": "jot-down"}  # what a model with the skill asks for

    async def stream(self, request: ModelRequest) -> AsyncGenerator[ModelEvent, None]:
        self.requests.append(request)
        assert request.payer
        self.payers.append(request.payer.purpose)
        if self.before:
            await self.before(request)
        turn = self.fail(request) or self.turn(request)
        async for event in MockProvider([[*turn, USAGE]]).stream(request):
            yield event

    def turn(self, request: ModelRequest) -> Turn:
        system = request.messages[0].content
        for kind, words in (
            ("draft", "worth keeping as a skill"),
            ("plan", "You write test tasks"),
            ("grade", "You grade an answer"),
        ):
            if words in system:
                given = json.loads(request.messages[1].content.split("\n", 1)[1].rsplit("\n", 1)[0])
                self.asked[kind].append(given)
                return [Text(json.dumps(getattr(self, kind)(given)))]
        roles = [message.role for message in request.messages]
        asked = len(roles) - 1 - roles[::-1].index("user")
        step = roles[asked:].count("assistant")
        question = request.messages[asked].content
        steps: list[Turn] = [[ToolCall("look")], [ToolCall("keep", {"what": question})]]
        if question.startswith("read"):
            steps.insert(0, [ToolCall("browse")])
        has_skill = "- jot-down:" in system
        if has_skill:
            steps.insert(0, [ToolCall("load_skill", dict(self.load))])
        if question.startswith("chat") or step >= len(steps):
            return [Text(f"I kept it: {question}" if has_skill else "Done.")]
        return steps[step]

    def draft(self, given: Any) -> Any:
        return self.drafts.pop(0) if self.drafts else {"action": "none"}

    def plan(self, given: Any) -> Any:
        return [
            {"question": f"keep planet {name}", "expect": ["It says what was kept."]}
            for name in ("Mars", "Venus", "Saturn")
        ]

    def grade(self, given: Any) -> Any:
        return [{"expectation": 1, "met": "kept" in given["answer"]}]


class School:
    def __init__(self, server: Running, provider: Teacher, kept: list[str]):
        self.server = server
        self.api = server.api
        self.provider = provider
        self.kept = kept

    async def talk(self, *questions: str) -> list[str]:
        """One conversation, which is over then."""
        session = await self.api.session()
        ids = []
        for question in questions:
            ids.append(await self.api.ask(question, session))
            await self.api.wait(ids[-1], "succeeded")
        await self.api.call("POST", f"/v1/sessions/{session}/close")
        return ids

    async def three(self) -> list[str]:
        return [
            *(await self.talk("keep the tides", "chat: say what you kept next time")),
            *(await self.talk("keep the winds")),
            *(await self.talk("keep the rains")),
        ]

    async def skills(self) -> list[dict[str, Any]]:
        listed = await self.api.call("GET", "/v1/skills/learned")
        found: list[dict[str, Any]] = listed["skills"]
        return found

    async def until(self, *statuses: str) -> list[dict[str, Any]]:
        """The status of all versions, the newest first."""
        async with asyncio.timeout(20):
            while True:
                found = await self.skills()
                if [skill["status"] for skill in found] == list(statuses):
                    return found
                await asyncio.sleep(0.02)

    async def decide(self, id_: str, decision: str, status: int = 200) -> Any:
        path = f"/v1/skills/learned/{id_}/decision"
        return await self.api.call("POST", path, status, json={"decision": decision})

    async def looked(self) -> None:
        """Until the background work has been round twice."""
        await asyncio.sleep(0.3)

    async def sql(self, query: str, **values: Any) -> Sequence[Any]:
        async with self.server.service._engine.begin() as conn:
            found = await conn.execute(text(query), values)
            return found.all() if found.returns_rows else []


def keeping(kept: list[str]) -> Tool[KeepArgs]:
    async def keep(args: KeepArgs, ctx: ToolContext) -> str:
        kept.append(args.what)
        return "kept"

    return Tool(
        "keep",
        "Keep something.",
        KeepArgs,
        keep,
        side_effect=SideEffect.LOCAL,
        data_egress=False,
        untrusted_output=False,
    )


class Opened:
    def __init__(self, url: str, provider: Teacher, *tools: Tool[Any], **options: Any):
        self.kept: list[str] = []
        self.provider = provider
        self.running = running_server(
            url,
            provider=provider,
            tools=[keeping(self.kept), *tools],
            skill_learning=OPTIONS,
            **options,
        )

    async def __aenter__(self) -> School:
        return School(await self.running.__aenter__(), self.provider, self.kept)

    async def __aexit__(self, *error: Any) -> None:
        await self.running.__aexit__(*error)


async def test_from_three_conversations_to_a_skill_in_use(new_database: Callable[[], str]) -> None:
    provider = Teacher(drafted())
    async with Opened(new_database(), provider) as school:
        runs = await school.three()
        [draft] = await school.until("ready")

        # What the model was shown: the correction too, and no ids.
        [asked] = provider.asked["draft"]
        assert [run["user"] for run in asked["runs"]] == [
            "keep the tides",
            "keep the rains",
            "keep the winds",
        ]
        assert asked["runs"][0]["then_the_user_wrote"] == "chat: say what you kept next time"
        assert asked["runs"][1]["steps"] == ["look {}", 'keep {"what": "keep the rains"}']
        assert not any(run_id in json.dumps(asked) for run_id in runs)
        # Whoever writes the tasks does not see the draft, whoever grades does not see the side.
        assert "jot-down" not in json.dumps(provider.asked["plan"])
        assert "load_skill" not in json.dumps(provider.asked["grade"])
        assert "jot-down" not in json.dumps(provider.asked["grade"])

        assert draft["comparison"] == {
            "tasks": 3,
            "without": {"passed": 0, "tokens": 300},
            "with_skill": {"passed": 3, "tokens": 400},
            "loaded": 3,
            "verdict": "better",
        }
        assert {s["question"] for s in draft["sources"]} == {
            "keep the tides",
            "keep the winds",
            "keep the rains",
        }
        assert draft["trial"][0]["with_skill"]["met"] == [True]
        # Nothing was really kept in the trial.
        assert sorted(school.kept) == ["keep the rains", "keep the tides", "keep the winds"]
        assert await school.sql("SELECT 1 FROM skill_uses") == []

        # Until the user enables it, no conversation knows it.
        before = await school.talk("chat")
        assert "jot-down" not in provider.requests[-1].messages[0].content
        assert before
        enabled = await school.decide(draft["id"], "enable")
        assert (enabled["status"], enabled["version"]) == ("active", 1)
        assert (await school.decide(draft["id"], "enable")) == enabled
        await school.decide(draft["id"], "reject", 409)

        await school.talk("keep the clouds")
        assert "- jot-down: Look something" in provider.requests[-1].messages[0].content
        assert BODY in [m.content for m in provider.requests[-1].messages]
        [now] = await school.skills()
        assert (now["uses"]["runs"], now["uses"]["succeeded"]) == (1, 1)

        # Another user has none of it.
        assert (await school.server.bob.call("GET", "/v1/skills/learned"))["skills"] == []
        path = f"/v1/skills/learned/{draft['id']}/decision"
        await school.server.bob.call("POST", path, 404, json={"decision": "disable"})
        run = await school.server.bob.ask("keep the snow")
        await school.server.bob.wait(run, "succeeded")
        assert "jot-down" not in provider.requests[-1].messages[0].content

        await school.decide(draft["id"], "disable")
        await school.talk("chat")
        assert "jot-down" not in provider.requests[-1].messages[0].content
        assert CallPurpose.SKILL in provider.payers


async def test_what_has_read_a_web_page_teaches_nothing(new_database: Callable[[], str]) -> None:
    provider = Teacher(drafted())
    async with Opened(new_database(), provider) as school:
        for place in ("Rome", "Oslo", "Bern"):
            await school.talk(f"read {place}")
        # The correction may be about what the page says, so it is not shown either.
        await school.talk("keep the tides", "read Lima")
        await school.talk("keep the winds")
        await school.looked()
        assert provider.asked["draft"] == []
        listed = await school.api.call("GET", "/v1/skills/learned")
        assert listed["material"] == {"usable": 2, "left_out": 4}
        await school.talk("keep the rains")
        await school.until("ready")
        shown = json.dumps(provider.asked["draft"])
        assert not re.search("Rome|Oslo|Bern|Lima|browse", shown)


async def test_a_conversation_that_goes_on_is_not_looked_at(
    new_database: Callable[[], str],
) -> None:
    async with Opened(new_database(), Teacher(drafted())) as school:
        for topic in ("tides", "winds", "rains"):
            await school.api.wait(await school.api.ask(f"keep the {topic}"), "succeeded")
        await school.looked()
        assert school.provider.asked["draft"] == []
        await school.sql("UPDATE sessions SET last_active_at = now() - interval '2 hours'")
        await school.until("ready")


async def test_nothing_to_learn_is_not_asked_again(new_database: Callable[[], str]) -> None:
    async with Opened(new_database(), Teacher()) as school:
        await school.three()
        await school.looked()
        assert len(school.provider.asked["draft"]) == 1
        await school.talk("keep the clouds")
        await school.talk("keep the snow")
        await school.looked()
        assert len(school.provider.asked["draft"]) == 1  # two new ones are too few
        await school.talk("keep the ice")
        await school.looked()
        assert len(school.provider.asked["draft"]) == 2
        assert len(school.provider.asked["draft"][1]["runs"]) == 6
        assert await school.skills() == []


@pytest.mark.parametrize(
    ("change", "reason"),
    [
        ({"runs": [1, 2]}, "few_examples"),
        ({"tools": ["look", "mail"]}, "tools"),  # there is one, but it was not used
        ({"body": BODY + "\n4. Tell them with `mail`."}, "tools"),
        ({"body": BODY + "\n4. Call mcp__x__y."}, "tools"),
        ({"body": BODY + "\n4. 最后调用mail发给用户，再用mcp__x__y工具检查。"}, "tools"),
        ({"description": "Look something up and `mail` it."}, "tools"),
        ({"name": "shipped"}, "duplicate"),
        ({"description": "Water the plants on time."}, "duplicate"),
    ],
)
async def test_the_checks_discard_a_draft_before_it_costs_more(
    new_database: Callable[[], str], change: dict[str, Any], reason: str
) -> None:
    provider = Teacher(drafted(**change))
    shipped = [Skill("shipped", "Water the plants on time.", "Use a can.")]
    async with Opened(new_database(), provider, skills=shipped) as school:
        await school.three()
        [draft] = await school.until("discarded")
        assert (draft["reason"], draft["comparison"]) == (reason, None)
        await school.decide(draft["id"], "enable", 409)
        await school.looked()
        assert provider.asked["plan"] == []


async def test_three_tries_in_one_conversation_are_no_habit(
    new_database: Callable[[], str],
) -> None:
    async with Opened(new_database(), Teacher(drafted())) as school:
        await school.talk("keep the tides", "keep the tides again", "keep the tides once more")
        [draft] = await school.until("discarded")
        assert draft["reason"] == "few_examples"


async def test_an_improvement_and_the_way_back(new_database: Callable[[], str]) -> None:
    better = BODY + "\n4. Check it."
    provider = Teacher(drafted(), drafted(action="update", body=better, runs=[1, 2]))
    async with Opened(new_database(), provider) as school:
        await school.three()
        [first] = await school.until("ready")
        await school.decide(first["id"], "enable")
        # The user has nothing to add, so there is nothing to improve.
        for topic in ("snow", "ice", "hail"):
            await school.talk(f"keep the {topic}")
        await school.looked()
        assert len(provider.asked["draft"]) == 1

        for topic in ("fog", "dew", "frost"):
            await school.talk(f"keep the {topic}", "chat: you did not check it")
        second, first = await school.until("ready", "active")
        assert provider.asked["draft"][1]["skills"] == [
            {"name": "jot-down", "description": first["description"], "text": BODY}
        ]
        assert second["base_id"] == first["id"]
        # Both sides had a skill: the present one and the new one.
        assert second["comparison"]["without"]["passed"] == 3

        enabled = await school.decide(second["id"], "enable")
        assert (enabled["version"], enabled["text"]) == (2, better)
        await school.until("active", "inactive")
        back = await school.decide(first["id"], "enable")
        assert back["version"] == 1
        await school.until("inactive", "active")
        await school.talk("keep the clouds")
        assert BODY in [m.content for m in provider.requests[-1].messages]


async def test_a_rejected_one_does_not_come_back(new_database: Callable[[], str]) -> None:
    provider = Teacher(drafted(), drafted(name="another-name"))
    async with Opened(new_database(), provider) as school:
        await school.three()
        [draft] = await school.until("ready")
        assert (await school.decide(draft["id"], "reject"))["status"] == "rejected"
        await school.decide(draft["id"], "enable", 409)
        await school.three()
        again, _ = await school.until("discarded", "rejected")
        assert again["reason"] == "duplicate"
        assert provider.asked["draft"][1]["rejected"][0]["name"] == "jot-down"


async def test_a_trial_goes_on_after_a_restart(new_database: Callable[[], str]) -> None:
    url = new_database()
    provider = Teacher(drafted())
    reached = asyncio.Event()

    def stop_at_venus(request: ModelRequest) -> Turn | None:
        if any("Venus" in m.content for m in request.messages) and not reached.is_set():
            reached.set()
            return [Delay(600)]  # so that the server is stopped during this call
        return None

    provider.fail = stop_at_venus
    async with Opened(url, provider) as school:
        await school.three()
        async with asyncio.timeout(20):
            await reached.wait()
    planned = len(provider.asked["plan"])
    async with Opened(url, provider) as school:
        await school.until("ready")
        [runs] = await school.sql(
            "SELECT count(*), count(DISTINCT parent_ref) FROM runs WHERE profile = 'skill_trial'"
        )
        assert tuple(runs) == (6, 2)
        assert len(provider.asked["plan"]) == planned == 1
        # Each answer was graded once.
        assert len(provider.asked["grade"]) == 6


async def test_the_model_service_is_down_for_a_while(new_database: Callable[[], str]) -> None:
    provider = Teacher(drafted())
    down = True

    def fail(request: ModelRequest) -> Turn | None:
        trial = any("planet" in m.content for m in request.messages if m.role == "user")
        return [Fail(ModelErrorKind.FATAL)] if down and trial else None

    provider.fail = fail
    async with Opened(new_database(), provider) as school:
        await school.three()
        [draft] = await school.until("testing")
        await school.looked()
        [draft] = await school.until("testing")
        assert all(task["without"] is None for task in draft["trial"])
        await school.decide(draft["id"], "enable", 409)  # not before its trial is over
        down = False
        try_again(school)
        [draft] = await school.until("ready")
        assert draft["comparison"]["tasks"] == 3


async def test_it_leaves_half_of_the_tokens_to_the_user(new_database: Callable[[], str]) -> None:
    provider = Teacher(drafted())
    quota = QuotaOptions(100_000, UTC, 6_000)
    async with Opened(new_database(), provider, quota=quota) as school:
        await school.sql(
            "INSERT INTO token_days (user_id, day, used) "
            "VALUES (:u, (now() AT TIME ZONE 'UTC')::date, 50000)",
            u=ALICE,
        )
        await school.three()
        await school.looked()
        assert provider.asked["draft"] == []
        await school.sql("UPDATE token_days SET used = 0")
        await school.until("ready")


async def test_a_trial_never_waits_for_an_approval(new_database: Callable[[], str]) -> None:
    """The user has a rule to be asked. Nobody is there, so there is nothing to compare."""
    async with Opened(new_database(), Teacher(drafted())) as school:
        await school.talk("keep the tides")
        await school.talk("keep the winds")
        session = await school.api.session()
        await school.api.wait(await school.api.ask("keep the rains", session), "succeeded")
        await school.api.call("PUT", "/v1/permissions/look", json={"permission": "ask"})
        await school.api.call("POST", f"/v1/sessions/{session}/close")
        [draft] = await school.until("ready")
        assert (draft["comparison"]["tasks"], draft["comparison"]["verdict"]) == (0, "unknown")
        trials = await school.sql("SELECT status FROM runs WHERE profile = 'skill_trial'")
        assert [status for (status,) in trials] == ["cancelled"] * 6


async def test_too_many_or_taken_names(new_database: Callable[[], str]) -> None:
    url = new_database()
    async with Opened(url, Teacher(drafted())) as school:
        await school.three()
        [draft] = await school.until("ready")
    shipped = [Skill("jot-down", "Now the server has one.", "x")]
    async with Opened(url, Teacher(), skills=shipped) as school:
        error = await school.decide(draft["id"], "enable", 409)
        assert error["error"]["code"] == "name_taken"
        # It was enabled before that: the one of the server counts.
        await school.sql("UPDATE skill_versions SET status = 'active', version = 1")
        await school.talk("chat")
        system = school.provider.requests[-1].messages[0].content
        assert "Now the server" in system and "Look something" not in system
    many = [Skill(f"s{n}", "d" * 1_000, "x") for n in range(7)] + [Skill("s8", "d" * 940, "x")]
    async with Opened(url, Teacher(), skills=many) as school:
        await school.decide(draft["id"], "disable")
        error = await school.decide(draft["id"], "enable", 409)
        assert error["error"]["code"] == "too_many_skills"


async def test_only_one_version_is_active(new_database: Callable[[], str]) -> None:
    url = new_database()
    async with Opened(url, Teacher(drafted())) as school:
        await school.three()
        [draft] = await school.until("ready")
        copy = (
            "INSERT INTO skill_versions (id, user_id, name, description, text, status, tools, "
            "source_run_ids) SELECT gen_random_uuid(), user_id, name, description, text, status, "
            "tools, source_run_ids FROM skill_versions WHERE id = :i"
        )
        for _ in range(4):
            await school.sql(copy, i=draft["id"])
        ids = [skill["id"] for skill in await school.skills()]
        await asyncio.gather(*(school.decide(id_, "enable") for id_ in ids))
        found = await school.skills()
        assert sorted(skill["version"] for skill in found) == [1, 2, 3, 4, 5]
        assert [skill["status"] for skill in found].count("active") == 1

        # However many drafts come to nothing, what is there to decide about stays on the list.
        many = (
            "INSERT INTO skill_versions (id, user_id, name, description, text, status, tools, "
            "source_run_ids) SELECT gen_random_uuid(), user_id, 'n' || n, 'd', 't', 'discarded', "
            "tools, source_run_ids FROM skill_versions, generate_series(1, 120) n WHERE id = :i"
        )
        await school.sql(many, i=draft["id"])
        found = await school.skills()
        assert len(found) == 1 + 100  # the active one, and so many of the others
        assert {skill["id"] for skill in found} >= set(ids)


async def test_without_learning_what_is_active_stays(new_database: Callable[[], str]) -> None:
    url = new_database()
    async with Opened(url, Teacher(drafted())) as school:
        await school.three()
        [draft] = await school.until("ready")
        await school.decide(draft["id"], "enable")
    provider = Teacher()
    async with running_server(url, provider=provider, tools=[keeping([])]) as server:
        await server.api.wait(await server.api.ask("chat"), "succeeded")
        assert "- jot-down:" in provider.requests[-1].messages[0].content
        assert (await server.api.call("GET", "/v1/skills/learned"))["learning"] is False


# --- found by the first check with Codex ---


async def insert(school: School, status: str, user: str = ALICE, **values: Any) -> str:
    """A version as if it had come about by itself."""
    row = {
        "name": "jot-down",
        "description": "Look something up and keep it.",
        "text": BODY,
        "version": 1 if status in {"active", "inactive"} else None,
        "base": None,
    } | values
    [[id_]] = await school.sql(
        "INSERT INTO skill_versions "
        "(id, user_id, name, description, text, status, version, base_id, tools, source_run_ids) "
        "VALUES (gen_random_uuid(), :user, :name, :description, :text, :status, :version, "
        "CAST(:base AS uuid), '{look,keep}', '{}') RETURNING id",
        user=user,
        status=status,
        **row,
    )
    return str(id_)


async def practice(school: School, *questions: str, scanned: bool = False) -> None:
    """One open conversation for each of them, so that nobody looks at it yet."""
    for question in questions:
        session = await school.api.session()
        run = await school.api.ask(question, session)
        await school.api.wait(run, "succeeded")
        if scanned:  # the user has written something after these
            await school.api.wait(await school.api.ask("chat: hm", session), "succeeded")
            await school.sql("INSERT INTO skill_scans (run_id) VALUES (:id)", id=run)


async def close_all(school: School) -> None:
    await school.sql("UPDATE sessions SET closed_at = now()")


async def test_what_is_new_is_shown_before_what_was_seen(new_database: Callable[[], str]) -> None:
    async with Opened(new_database(), Teacher()) as school:
        await practice(school, *(f"keep old {n}" for n in range(6)), scanned=True)
        await practice(school, "keep new 1", "keep new 2", "keep new 3")
        await close_all(school)
        await school.looked()
        [asked] = school.provider.asked["draft"]
        shown = [run["user"] for run in asked["runs"]]
        assert len(shown) == 6
        assert sorted(shown[:3]) == ["keep new 1", "keep new 2", "keep new 3"]


async def test_more_than_one_look_takes_all_in_turn(new_database: Callable[[], str]) -> None:
    async with Opened(new_database(), Teacher()) as school:
        new = [f"keep number {n}" for n in range(10)]
        await practice(school, *new)
        await close_all(school)
        await school.looked()
        await school.looked()
        first, second = school.provider.asked["draft"]  # and no third time
        shown = [[run["user"] for run in asked["runs"]] for asked in (first, second)]
        assert sorted({*shown[0], *shown[1]}) == new
        assert not set(shown[0]) & set(shown[1][:4])  # what is left comes first
        [[scanned]] = await school.sql("SELECT count(*) FROM skill_scans")
        assert scanned == 10


HALF = QuotaOptions(100_000, UTC, 6_000)


async def use_up_to(school: School, tokens: int) -> None:
    await school.sql("UPDATE token_days SET used = :t", t=tokens)


async def tomorrow(school: School) -> None:
    """All that was used was used yesterday."""
    columns = "user_id, day, used, held"
    await school.sql(
        f"INSERT INTO token_days ({columns}) SELECT user_id, day - 1, used, held FROM token_days"
    )
    await school.sql("UPDATE model_calls SET day = day - 1")
    await school.sql("DELETE FROM token_days WHERE day = (SELECT max(day) FROM token_days)")


@pytest.mark.parametrize("kind", ["an answer", "a grade"])
async def test_each_request_keeps_to_the_share(new_database: Callable[[], str], kind: str) -> None:
    """A request takes 100 tokens. A draft, the tasks, three requests for an answer, its grade."""
    async with Opened(new_database(), Teacher(drafted()), quota=HALF) as school:
        await practice(school, "keep the tides", "keep the winds", "keep the rains")
        await use_up_to(school, 50_000 - (350 if kind == "an answer" else 450))
        before = len(school.provider.payers)
        await close_all(school)

        async def used_up() -> bool:
            return bool((await school.api.call("GET", "/v1/usage"))["used"] >= 50_050)

        await eventually(used_up)
        await school.looked()
        [draft] = await school.until("testing")
        made = school.provider.payers[before:]
        # The last one begins right below a half, and nothing begins after it.
        assert len(made) == (4 if kind == "an answer" else 5)
        used = (await school.api.call("GET", "/v1/usage"))["used"]
        assert used == 50_050
        assert draft["trial"][0]["without"] is None  # not a failure
        trials = "SELECT id, status, status_reason FROM runs WHERE profile = 'skill_trial'"
        [first] = await school.sql(trials)
        await school.looked()
        assert await school.sql(trials) == [first]  # and it is not tried in vain

        # The user can go on.
        await school.api.wait(await school.api.ask("chat"), "succeeded")

        await tomorrow(school)
        [draft] = await school.until("ready")
        assert draft["comparison"]["tasks"] == 3
        runs = await school.sql(trials)
        # No answer is made again: one that was complete only lacked its grade, and one that was
        # cut off in the middle goes on.
        assert len(runs) == 6
        assert len(school.provider.asked["plan"]) == 1
        assert len(school.provider.asked["draft"]) == 1
        assert len(school.provider.asked["grade"]) == 6


def texts(request: ModelRequest) -> str:
    return "\n".join(message.content for message in request.messages)


async def test_a_disabled_skill_leaves_the_conversation(new_database: Callable[[], str]) -> None:
    provider = Teacher()
    better = BODY.replace("one sentence", "two sentences")
    async with Opened(new_database(), provider) as school:
        first = await insert(school, "active")
        session = await school.api.session()

        async def ask(question: str) -> ModelRequest:
            await school.api.wait(await school.api.ask(question, session), "succeeded")
            return provider.requests[-1]

        await ask("keep the tides")
        assert BODY in texts(await ask("chat"))

        await school.decide(first, "disable")
        request = await ask("chat")
        assert BODY not in texts(request)
        [result] = [m for m in request.messages if isinstance(m, ToolMessage) and "skill" in m.name]
        assert "was disabled or changed" in result.content
        assert "jot-down" in request.messages[0].content  # it says what does not apply any more
        assert "- jot-down:" not in request.messages[0].content
        # Only what the model sees is changed.
        stored = await school.api.call("GET", f"/v1/sessions/{session}/messages")
        assert BODY in [m["message"]["content"] for m in stored["messages"]]

        # Another version: the old text stays away, and the new one can be loaded.
        second = await insert(school, "ready", text=better)
        await school.decide(second, "enable")
        assert BODY not in texts(await ask("chat"))
        seen = texts(await ask("keep the winds"))
        assert better in seen and BODY not in seen

        # And back: now the first text is right again, and the second is not.
        await school.decide(first, "enable")
        seen = texts(await ask("chat"))
        assert BODY in seen and better not in seen


async def test_a_run_that_is_taken_up_again_has_no_disabled_skill(
    new_database: Callable[[], str],
) -> None:
    """After an approval as after a crash: the run goes on from the journal."""
    provider = Teacher()
    async with Opened(new_database(), provider) as school:
        id_ = await insert(school, "active")
        await school.api.call("PUT", "/v1/permissions/keep", json={"permission": "ask"})
        run_id = await school.api.ask("keep the tides")
        run = await school.api.wait(run_id, "paused")
        assert BODY in texts(provider.requests[-1])
        await school.decide(id_, "disable")
        path = f"/v1/runs/{run_id}/invocations/{run['needs_approval'][0]['invocation_id']}/approval"
        await school.api.call("POST", path, 202, json={"decision": "approve"})
        await school.api.wait(run_id, "succeeded")
        assert BODY not in texts(provider.requests[-1])
        assert school.kept == ["keep the tides"]


async def test_only_a_text_that_was_given_counts_as_loaded(
    new_database: Callable[[], str],
) -> None:
    provider = Teacher()
    provider.load = {"name": "jot-down", "file": "more.md"}  # there is none
    async with Opened(new_database(), provider) as school:
        await insert(school, "testing")
        [draft] = await school.until("ready")
        assert draft["comparison"]["loaded"] == 0
        await school.decide(draft["id"], "enable")
        await school.talk("keep the tides")
        [skill] = await school.skills()
        assert skill["uses"]["runs"] == 0
        provider.load = {"name": "jot-down"}
        [run_id] = await school.talk("keep the winds")
        [skill] = await school.skills()
        assert skill["uses"]["runs"] == 1
        # The call was cut off after the use was stored, and has failed in the end.
        await school.sql(
            "UPDATE tool_invocations SET status = 'failed' "
            "WHERE run_id = :id AND tool_name = 'load_skill'",
            id=run_id,
        )
        [skill] = await school.skills()
        assert skill["uses"]["runs"] == 0


async def test_a_repeated_call_counts_for_the_text_that_it_gives(
    new_database: Callable[[], str],
) -> None:
    async with Opened(new_database(), Teacher()) as school:
        first = await insert(school, "active")
        [run_id] = await school.talk("keep the tides")
        second = await insert(school, "ready", text=BODY + "\n4. Check it.")
        await school.decide(second, "enable")
        [[call]] = await school.sql("SELECT invocation_id FROM skill_uses")
        ctx = ToolContext(ALICE, UUID(run_id), call)
        await school.server.service.learned_skills.used(UUID(second), ctx)
        uses = {skill["id"]: skill["uses"]["runs"] for skill in await school.skills()}
        assert uses == {first: 0, second: 1}


class Gate:
    """Holds the first request about a task until it is opened."""

    def __init__(self, provider: Teacher, word: str):
        self.word, self.reached, self.open = word, asyncio.Event(), asyncio.Event()
        provider.before = self

    async def __call__(self, request: ModelRequest) -> None:
        if self.word in texts(request):
            self.reached.set()
            await self.open.wait()


def answers(provider: Teacher) -> list[ModelRequest]:
    """The first requests of the runs of a trial, without the skill and with it in turn."""
    return [
        request
        for request in provider.requests
        if len(request.messages) == 2 and request.messages[1].content.startswith("keep planet")
    ]


async def test_what_the_user_changes_does_not_change_a_trial(
    new_database: Callable[[], str],
) -> None:
    provider = Teacher()
    gate = Gate(provider, "Venus")
    async with Opened(new_database(), provider) as school:
        base = await insert(school, "active", version=2)
        old = await insert(school, "inactive", version=1, description="The old one.")
        other = await insert(school, "active", name="other-skill", version=4)
        late = await insert(school, "ready", name="late-skill")
        better = await insert(
            school, "testing", base=base, text=BODY + "\n4. Check.", description="The new one."
        )
        async with asyncio.timeout(20):
            await gate.reached.wait()
        for id_, decision in ((old, "enable"), (other, "disable"), (late, "enable")):
            await school.decide(id_, decision)
        gate.open.set()
        async with asyncio.timeout(20):
            while (draft := {s["id"]: s for s in await school.skills()}[better])["status"] != (
                "ready"
            ):
                await asyncio.sleep(0.02)

        without, with_draft = answers(provider)[::2], answers(provider)[1::2]
        assert len(without) == len(with_draft) == 3
        for request in without:
            assert "- jot-down: Look something up" in texts(request)
        for request in with_draft:
            assert "- jot-down: The new one." in texts(request)
        for request in answers(provider):
            assert "- other-skill:" in texts(request) and "late-skill" not in texts(request)
        # The page can say what was compared.
        assert (draft["base_id"], draft["base_version"]) == (base, 2)
        assert draft["trial_skills"] == [{"name": "other-skill", "version": 4}]


async def test_another_server_setup_begins_the_trial_again(
    new_database: Callable[[], str],
) -> None:
    url = new_database()
    provider = Teacher()
    gate = Gate(provider, "Venus")
    async with Opened(url, provider) as school:
        await insert(school, "testing")
        async with asyncio.timeout(20):
            await gate.reached.wait()
        [draft] = await school.skills()
        assert draft["trial"][0]["with_skill"]
    provider.before = None
    provider.requests.clear()
    shipped = [Skill("shipped", "Water the plants on time.", "Use a can.")]
    async with Opened(url, provider, skills=shipped) as school:
        await school.until("ready")
        [[results, conditions]] = await school.sql(
            "SELECT results_json, conditions_json FROM skill_versions"
        )
        assert conditions["round"] == 1
        ids = [UUID(result["run_id"]) for result in results.values()]
        assert len(set(ids)) == 6
        # All six are from this server, also those of the task that was done before.
        assert sum("Mars" in texts(request) for request in answers(provider)) == 2
        assert len(provider.asked["plan"]) == 1

    async with Opened(url, provider, skills=shipped) as school:  # the same again
        await school.looked()
        [[again]] = await school.sql("SELECT results_json FROM skill_versions")
        assert again == results


async def test_a_trial_from_before_the_conditions_begins_again(
    new_database: Callable[[], str],
) -> None:
    """As it is after the migration: nobody knows what its answers had."""
    url = new_database()
    provider = Teacher()
    gate = Gate(provider, "Venus")
    async with Opened(url, provider) as school:
        await insert(school, "testing")
        async with asyncio.timeout(20):
            await gate.reached.wait()
        await school.sql("UPDATE skill_versions SET conditions_json = NULL")
    provider.before = None
    async with Opened(url, provider) as school:
        [draft] = await school.until("ready")
        assert draft["comparison"]["tasks"] == 3
        [[round_]] = await school.sql("SELECT conditions_json->'round' FROM skill_versions")
        assert round_ == 1


async def test_what_needs_the_user_is_always_on_the_list(new_database: Callable[[], str]) -> None:
    async with Opened(new_database(), Teacher()) as school:
        base = await insert(school, "inactive", name="n0", version=7)
        needed = {
            base,
            await insert(school, "active"),
            await insert(school, "ready", name="n0", base=base),
        }
        await school.sql(
            "INSERT INTO skill_versions (id, user_id, name, description, text, status, version, "
            "tools, source_run_ids, created_at) SELECT gen_random_uuid(), :user, 'old', 'd', 't', "
            "'inactive', n, '{}', '{}', now() + interval '1 hour' FROM generate_series(1, 130) n",
            user=ALICE,
        )
        found = await school.skills()
        assert needed <= {skill["id"] for skill in found}
        assert len(found) == len(needed) + 100
        for skill in found:
            if skill["status"] in {"active", "ready"}:
                await school.decide(skill["id"], "disable" if skill["version"] else "reject")


async def test_a_name_that_the_server_has_taken_ends_the_trial(
    new_database: Callable[[], str],
) -> None:
    shipped = [Skill("jot-down", "Now the server has one.", "x")]
    async with Opened(new_database(), Teacher(), skills=shipped) as school:
        await insert(school, "testing")
        [draft] = await school.until("discarded")
        assert draft["reason"] == "duplicate"


# --- found by the second check with Codex ---


def try_again(school: School) -> None:
    """In the next round, whatever has failed before. An attempt that is just ending postpones
    itself in the old object, so that does not count any more."""
    learner = school.server.service._learner
    assert learner
    learner._later = Postponed(time.monotonic)


class Days:
    """The days go by for the ledger."""

    def __init__(self, school: School):
        self.school, self.passed = school, 0
        self.quota = school.server.service.quota

    async def next(self, used: int, held: int = 0) -> None:
        """Another day, on which the user has used so much already."""
        self.passed += 1
        now = datetime.now(UTC) + timedelta(days=self.passed)
        await self.school.sql(
            "INSERT INTO token_days (user_id, day, used, held) VALUES (:u, :d, :n, :h)",
            u=ALICE,
            d=now.date(),
            n=used,
            h=held,
        )
        self.quota._now = lambda: now
        try_again(self.school)

    async def skip(self, count: int) -> None:
        """Days on which the server is off."""
        self.passed += count

    async def used(self) -> int:
        return (await self.quota.today(user_id=ALICE)).used

    async def took(self, tokens: int) -> bool:
        return await self.used() >= tokens


TRIAL_RUNS = "SELECT id, status, status_reason FROM runs WHERE profile = 'skill_trial'"


async def eventually(true: Callable[[], Awaitable[bool]]) -> None:
    """However slow the computer is. Whoever expects that nothing more happens looks afterwards."""
    async with asyncio.timeout(20):
        while not await true():
            await asyncio.sleep(0.01)


async def paused(school: School) -> None:
    async def one_is() -> bool:
        return "paused" in {status for _, status, _ in await school.sql(TRIAL_RUNS)}

    await eventually(one_is)


async def stalled(school: School, days: int) -> None:
    async def so_often() -> bool:
        [[found]] = await school.sql("SELECT cardinality(stalled_on) FROM skill_versions")
        return bool(found == days)

    await eventually(so_often)


async def scanned(school: School, count: int, failures: int = 0) -> None:
    async def all_are() -> bool:
        [[found]] = await school.sql(
            "SELECT count(*) FROM skill_scans WHERE failures = :n", n=failures
        )
        return bool(found == count)

    await eventually(all_are)


async def test_an_answer_goes_on_the_next_day_where_it_was(
    new_database: Callable[[], str],
) -> None:
    """Each day has tokens for one request, and an answer takes three or four."""
    url = new_database()
    provider = Teacher()
    done = 0
    async with Opened(url, provider, quota=HALF) as school:
        days = Days(school)
        await days.next(50_000)
        await insert(school, "testing")
        for _ in range(8):
            await days.next(49_950)
            await eventually(lambda: days.took(50_050))
            await school.looked()
            done += 1
            assert (await days.used(), len(provider.requests)) == (50_050, done)
        [skill] = await school.skills()
        assert skill["trial"][0]["without"]  # after the tasks, three requests and a grade
        assert {status for _, status, _ in await school.sql(TRIAL_RUNS)} == {"succeeded", "paused"}

    # The rest after a restart, on a day with enough tokens.
    async with Opened(url, provider, quota=HALF) as school:
        days = Days(school)
        days.passed = 20
        await days.next(0)
        [draft] = await school.until("ready")
        assert draft["comparison"]["tasks"] == 3
        # Nothing was asked twice: the tasks, three answers of 3 and three of 4, and six grades.
        assert len(provider.requests) == 1 + 3 * 3 + 3 * 4 + 6
        runs = await school.sql(TRIAL_RUNS)
        assert [status for _, status, _ in runs] == ["succeeded"] * 6
        [[stalled]] = await school.sql("SELECT stalled_on FROM skill_versions")
        assert stalled == []


async def test_a_trial_without_enough_tokens_is_given_up(new_database: Callable[[], str]) -> None:
    """What a request sets aside does not fit into the rest of the day, however often."""
    provider = Teacher()
    async with Opened(new_database(), provider, quota=QuotaOptions(10_000, UTC, 6_000)) as school:
        days = Days(school)

        async def user_works(request: ModelRequest) -> None:
            if "You write test tasks" in texts(request):
                await use_up_to(school, 4_800)

        provider.before = user_works
        await days.next(0)
        await insert(school, "testing")
        await paused(school)
        made = len(provider.requests)
        await days_again(days)
        await stalled(school, 0)  # on this day it has got its tasks
        await days.next(4_900)
        await stalled(school, 1)
        assert [status for _, status, _ in await school.sql(TRIAL_RUNS)] == ["paused"]
        for _ in range(3):  # more tries on one day do not count
            await days_again(days)
        await school.until("testing")
        await days.next(4_900)
        await stalled(school, 2)
        await days.next(4_900)
        [draft] = await school.until("discarded")
        assert draft["reason"] == "tokens"
        assert len(provider.requests) == made  # and none of it has cost anything
        assert [status for _, status, _ in await school.sql(TRIAL_RUNS)] == ["cancelled"]


async def days_again(days: Days) -> None:
    try_again(days.school)
    await days.school.looked()


async def test_a_grade_that_never_fits_ends_too(new_database: Callable[[], str]) -> None:
    """A useless grade each day, and then no tokens for a second one."""
    provider = Teacher()
    provider.grade = lambda given: "?"  # type: ignore[method-assign]
    async with Opened(new_database(), provider, quota=HALF) as school:
        days = Days(school)
        await days.next(50_000 - 450)  # the tasks, three requests for the answer, one grade
        await insert(school, "testing")
        await eventually(lambda: days.took(50_050))
        await days_again(days)
        assert len(provider.requests) == 5
        await stalled(school, 0)  # on this day there is an answer
        for number in (1, 2):
            await days.next(49_950)
            await stalled(school, number)
        await days.next(49_950)
        [draft] = await school.until("discarded")
        assert draft["reason"] == "tokens"
        assert len(provider.requests) == 8
        assert len(await school.sql(TRIAL_RUNS)) == 1  # the answer was made once


async def test_a_paused_run_of_another_setup_is_stopped(new_database: Callable[[], str]) -> None:
    url = new_database()
    provider = Teacher()
    async with Opened(url, provider, quota=HALF) as school:
        days = Days(school)
        await days.next(50_000 - 250)  # the tasks and two requests
        await insert(school, "testing")
        await paused(school)
    longer = QuotaOptions(100_000, UTC, 7_000)  # answers may be longer now
    async with Opened(url, provider, quota=longer) as school:
        await school.until("ready")
        runs = await school.sql(TRIAL_RUNS)
        assert sorted(status for _, status, _ in runs) == ["cancelled"] + ["succeeded"] * 6
        [[round_]] = await school.sql("SELECT conditions_json->'round' FROM skill_versions")
        assert round_ == 1


async def test_a_new_rule_of_the_user_begins_the_trial_again(
    new_database: Callable[[], str],
) -> None:
    provider = Teacher()
    gate = Gate(provider, "Venus")
    async with Opened(new_database(), provider) as school:
        await insert(school, "testing")
        async with asyncio.timeout(20):
            await gate.reached.wait()
        [draft] = await school.skills()
        assert draft["trial"][0]["with_skill"]
        await school.api.call("PUT", "/v1/permissions/look", json={"permission": "deny"})
        gate.open.set()
        [draft] = await school.until("ready")
        [[results, conditions]] = await school.sql(
            "SELECT results_json, conditions_json FROM skill_versions"
        )
        assert conditions["round"] == 1
        for result in results.values():  # also of the first task, which had been allowed to look
            [[denied]] = await school.sql(
                "SELECT count(*) FROM tool_invocations WHERE run_id = :id AND status = 'denied'",
                id=UUID(result["run_id"]),
            )
            assert denied == 1


async def test_a_load_that_a_crash_cut_off_gives_the_present_text(
    new_database: Callable[[], str], monkeypatch: pytest.MonkeyPatch
) -> None:
    url = new_database()
    provider = Teacher()
    better = BODY + "\n4. Check it."
    stored = asyncio.Event()
    used = SkillStore.used

    async def dies(self: SkillStore, version_id: UUID, ctx: ToolContext) -> None:
        await used(self, version_id, ctx)
        stored.set()
        await asyncio.sleep(600)  # the process ends here: the use is stored, the result is not

    async with Opened(url, provider) as school:
        first = await insert(school, "active")
        second = await insert(school, "ready", text=better)
        monkeypatch.setattr(SkillStore, "used", dies)
        run_id = await school.api.ask("keep the tides")
        async with asyncio.timeout(10):
            await stored.wait()
        await school.decide(second, "enable")
        calls = await school.sql("SELECT id, status FROM tool_invocations")
        assert [status for _, status in calls] == ["running"]
    monkeypatch.setattr(SkillStore, "used", used)

    async with Opened(url, provider) as school:
        await school.api.wait(run_id, "succeeded")
        [again] = await school.sql("SELECT id, status FROM tool_invocations WHERE step_no = 1")
        assert tuple(again) == (calls[0][0], "succeeded")  # the same call
        seen = texts(provider.requests[-1])
        assert better in seen
        assert "Automatic note" not in seen
        uses = {skill["id"]: skill["uses"]["runs"] for skill in await school.skills()}
        assert uses == {first: 0, second: 1}

        # Its text is withdrawn once it is really out of use.
        await school.decide(first, "enable")
        [[session]] = await school.sql("SELECT session_id FROM runs")
        await school.api.wait(await school.api.ask("chat", str(session)), "succeeded")
        seen = texts(provider.requests[-1])
        assert better not in seen and "was disabled or changed" in seen


def listed(request: ModelRequest) -> list[str]:
    """The skills that the model can choose from."""
    system = request.messages[0].content
    return [line.split(":")[0][2:] for line in re.findall(r"^- [a-z0-9-]+: .*", system, re.M)]


async def test_both_sides_have_the_same_other_skills(new_database: Callable[[], str]) -> None:
    """The list has room for the draft or for the long one, and for the small one beside both."""
    provider = Teacher()
    shipped = [Skill(f"s{n}", "d" * 1_000, "x") for n in range(7)]
    async with Opened(new_database(), provider, skills=shipped) as school:
        await insert(school, "active", name="long-skill", description="l" * 700)
        await insert(school, "active", name="small-skill", description="A small one.", version=3)
        await insert(school, "testing", description="Look something up. " + "k" * 230)
        [draft] = [skill for skill in await school.until("ready", "active", "active")][:1]
        requests = answers(provider)
        without, with_draft = requests[::2], requests[1::2]
        names = [*(skill.name for skill in shipped), "small-skill"]
        assert [listed(request) for request in without] == [names] * 3
        assert [listed(r) for r in with_draft] == [["jot-down", *names]] * 3
        # The page says what was really there.
        assert draft["trial_skills"] == [{"name": "small-skill", "version": 3}]
        assert draft["trial_left_out"] == [{"name": "long-skill", "version": 1}]


async def test_an_improvement_needs_room_like_its_base(new_database: Callable[[], str]) -> None:
    """The larger one of both decides, also if it is the old one."""
    provider = Teacher()
    shipped = [Skill(f"s{n}", "d" * 1_000, "x") for n in range(7)]
    async with Opened(new_database(), provider, skills=shipped) as school:
        await insert(school, "active", name="other-skill", description="o" * 300)
        base = await insert(school, "active", description="b" * 700)
        await insert(school, "testing", base=base, text=BODY + "\n4. Check.", description="Short.")
        draft, *_ = await school.until("ready", "active", "active")
        names = ["jot-down", *(skill.name for skill in shipped)]
        assert [listed(request) for request in answers(provider)] == [names] * 6
        assert (draft["trial_skills"], draft["base_id"]) == ([], base)
        assert draft["trial_left_out"] == [{"name": "other-skill", "version": 1}]


async def test_no_trial_without_room_for_the_draft(new_database: Callable[[], str]) -> None:
    provider = Teacher()
    many = [Skill(f"s{n}", "d" * 1_000, "x") for n in range(7)] + [Skill("s8", "d" * 940, "x")]
    async with Opened(new_database(), provider, skills=many) as school:
        await insert(school, "testing")
        [draft] = await school.until("discarded")
        assert (draft["reason"], draft["comparison"]) == ("no_room", None)
        assert provider.requests == []


@pytest.mark.parametrize("kind", ["too long", "useless"])
async def test_what_could_not_be_looked_at_has_its_turn_again(
    new_database: Callable[[], str], kind: str
) -> None:
    provider = Teacher(drafted())
    works = False

    def fail(request: ModelRequest) -> Turn | None:
        if works or "worth keeping as a skill" not in request.messages[0].content:
            return None
        return [Fail(ModelErrorKind.CONTEXT_TOO_LONG)] if kind == "too long" else [Text("Hm.")]

    provider.fail = fail
    async with Opened(new_database(), provider) as school:
        await school.three()
        await scanned(school, 3, failures=1)
        asked = len(provider.payers)
        await school.looked()
        assert len(provider.payers) == asked  # not in each round
        query = "SELECT failures, retry_at - now() FROM skill_scans"
        scans = await school.sql(query)
        assert [failures for failures, _ in scans] == [1] * 3
        assert all(timedelta(hours=23) < left <= timedelta(days=1) for _, left in scans)
        await school.sql("UPDATE skill_scans SET retry_at = now()")
        await scanned(school, 3, failures=2)
        scans = await school.sql(query)
        assert [failures for failures, _ in scans] == [2] * 3
        assert all(timedelta(hours=47) < left <= timedelta(days=2) for _, left in scans)
        works = True
        await school.sql("UPDATE skill_scans SET retry_at = now()")
        await school.until("ready")
        assert await school.sql("SELECT DISTINCT retry_at FROM skill_scans") == [(None,)]


async def test_only_what_a_shorter_request_has_shown_is_done(
    new_database: Callable[[], str],
) -> None:
    provider = Teacher()

    def fail(request: ModelRequest) -> Turn | None:
        long = texts(request).count('"number"') > 3
        return [Fail(ModelErrorKind.CONTEXT_TOO_LONG)] if long else None

    provider.fail = fail
    async with Opened(new_database(), provider) as school:
        await practice(school, *(f"keep number {n}" for n in range(6)))
        await close_all(school)
        await scanned(school, 6)
        shown = [{run["user"] for run in asked["runs"]} for asked in provider.asked["draft"]]
        assert [len(runs) for runs in shown] == [3, 3]  # one half after the other
        assert not shown[0] & shown[1]


async def test_what_was_looked_at_stays_so_beside_new_ones(
    new_database: Callable[[], str],
) -> None:
    provider = Teacher()
    provider.fail = lambda request: (
        [Text("Hm.")] if "worth keeping" in request.messages[0].content else None
    )
    async with Opened(new_database(), provider) as school:
        await practice(school, "keep old 1", "keep old 2", scanned=True)
        await practice(school, "keep new 1", "keep new 2", "keep new 3")
        await close_all(school)
        await scanned(school, 3, failures=1)
        scans = await school.sql("SELECT retry_at IS NULL FROM skill_scans")
        assert sorted(done for (done,) in scans) == [False] * 3 + [True] * 2


# --- found by the third check with Codex ---

# A request sets aside more than 6,000 tokens. So with 4,900 used, none fits into the rest of a day
# on which one may still begin.
TIGHT = QuotaOptions(10_000, UTC, 6_000)
NO_ROOM = 4_900


async def stalls(school: School) -> list[Any]:
    [[found]] = await school.sql("SELECT stalled_on FROM skill_versions")
    return list(found)


async def use_when(school: School, word: str, tokens: int = 4_800) -> None:
    """The user takes so many tokens while the model works on a request with this word."""

    async def works(request: ModelRequest) -> None:
        if word in texts(request):
            await use_up_to(school, tokens)

    school.provider.before = works


async def test_only_days_in_a_row_count(new_database: Callable[[], str]) -> None:
    async with Opened(new_database(), Teacher(), quota=TIGHT) as school:
        days = Days(school)
        await days.next(NO_ROOM)
        await insert(school, "testing")
        for _ in range(2):  # the days 1, 5 and 9
            await stalled(school, 1)
            await days.skip(3)
            await days.next(NO_ROOM)
        await days_again(days)
        assert [skill["status"] for skill in await school.skills()] == ["testing"]
        [ninth] = await stalls(school)
        await days.next(NO_ROOM)
        await stalled(school, 2)
        assert await stalls(school) == [ninth, ninth + timedelta(days=1)]
        await days.next(NO_ROOM)
        [draft] = await school.until("discarded")
        assert draft["reason"] == "tokens"
        assert school.provider.requests == []


async def test_a_day_that_the_user_has_used_up_counts_too(
    new_database: Callable[[], str],
) -> None:
    """More than a half is taken before the trial has its turn, so nothing is even asked."""
    async with Opened(new_database(), Teacher(), quota=HALF) as school:
        days = Days(school)
        await days.next(50_000)
        await insert(school, "testing")
        await stalled(school, 1)
        await days_again(days)
        assert len(await stalls(school)) == 1  # however often it looks on this day
        await days.next(80_000)
        await stalled(school, 2)
        await days.next(50_000)
        [draft] = await school.until("discarded")
        assert draft["reason"] == "tokens"
        assert school.provider.requests == []


async def test_a_day_with_an_answer_is_no_day_without_progress(
    new_database: Callable[[], str],
) -> None:
    """After two days without any, the answer is completed. Then there are no tokens to grade it."""
    provider = Teacher()
    async with Opened(new_database(), provider, quota=TIGHT) as school:
        days = Days(school)
        await use_when(school, "keep planet Mars")
        await days.next(0)
        await insert(school, "testing")
        await paused(school)  # after its first step
        await days.next(NO_ROOM)
        await stalled(school, 1)
        await days.next(NO_ROOM)
        await stalled(school, 2)

        asked = len(provider.requests)

        async def last_step(request: ModelRequest) -> None:
            if len(provider.requests) == asked + 2:
                await use_up_to(school, 5_000)

        provider.before = last_step
        await days.next(0)
        await stalled(school, 0)
        await days_again(days)
        assert [status for _, status, _ in await school.sql(TRIAL_RUNS)] == ["succeeded"]
        assert [skill["status"] for skill in await school.skills()] == ["testing"]
        assert await stalls(school) == []
        assert len(provider.requests) == asked + 2

        provider.before = None
        days.quota._options = HALF  # enough for the rest on one day
        await days.next(0)
        [draft] = await school.until("ready")
        assert draft["comparison"]["tasks"] == 3
        assert len(await school.sql(TRIAL_RUNS)) == 6
        assert len(provider.requests) == 1 + 3 * 3 + 3 * 4 + 6  # nothing was asked twice


async def test_progress_before_a_restart_counts_for_its_day(
    new_database: Callable[[], str], monkeypatch: pytest.MonkeyPatch
) -> None:
    url = new_database()
    provider = Teacher()
    today = datetime.now(UTC).date()
    monkeypatch.setattr(Quota, "_today", lambda self: today)

    async def next_day(school: School, used: int) -> None:
        nonlocal today
        await school.sql(
            "INSERT INTO token_days (user_id, day, used) VALUES (:u, :d, :n)",
            u=ALICE,
            d=today + timedelta(days=1),
            n=used,
        )
        today += timedelta(days=1)
        try_again(school)

    async with Opened(url, provider, quota=TIGHT) as school:
        await use_when(school, "keep planet Mars")
        await insert(school, "testing")
        await paused(school)
        for number in (1, 2):
            await next_day(school, NO_ROOM)
            await stalled(school, number)
        # The second step is done on the third day. The server stops during the next one.
        asked, reached = len(provider.requests), asyncio.Event()

        async def hold(request: ModelRequest) -> None:
            if len(provider.requests) == asked + 2:
                reached.set()
                await asyncio.sleep(600)

        provider.before = hold
        await next_day(school, 0)
        async with asyncio.timeout(20):
            await reached.wait()
    provider.before = None
    async with Opened(url, provider, quota=TIGHT) as school:
        # Nothing more fits into this day: the request that was cut off counts for it.
        await use_up_to(school, NO_ROOM)
        # An attempt from before that line has seen another day, so it waits a minute.
        try_again(school)
        await stalled(school, 0)
        await school.looked()
        assert [skill["status"] for skill in await school.skills()] == ["testing"]
        for number in (1, 2):
            await next_day(school, NO_ROOM)
            await stalled(school, number)
        await next_day(school, NO_ROOM)
        await school.until("discarded")


async def test_tokens_that_are_only_held_say_nothing_about_the_day(
    new_database: Callable[[], str],
) -> None:
    """An answer to the user is in progress. When it has ended, the rest may do."""
    async with Opened(new_database(), Teacher(), quota=TIGHT) as school:
        days = Days(school)
        await days.next(0)
        await school.sql("UPDATE token_days SET held = 4900")
        await insert(school, "testing")
        await school.looked()
        assert await stalls(school) == []
        await school.sql("UPDATE token_days SET held = 6000")
        await days_again(days)
        assert await stalls(school) == []
        await school.sql("UPDATE token_days SET held = 0")
        await days_again(days)
        [[steps]] = await school.sql("SELECT count(*) FROM runs WHERE profile = 'skill_trial'")
        assert steps


PEEK = Tool(
    "mcp__demo__peek",
    "Peek.",
    NoArgs,
    look,
    side_effect=SideEffect.NONE,
    data_egress=False,
    untrusted_output=False,
    server=ServerPolicy("demo", Permission.ASK, declared=True),
)


@pytest.mark.parametrize(
    ("rule", "permission", "again"),
    [
        ("mcp__demo__*", "deny", True),  # it was: ask
        ("mcp__demo__peek", "allow", True),
        ("mcp__demo__*", "allow", True),
        ("load_skill", "deny", True),  # the server has no skills, only the user has
        ("mcp__demo__*", "ask", False),  # as before
        ("look", "allow", False),
        ("mail", "allow", False),  # it is simulated, so it was allowed already
        ("mcp__other__*", "deny", False),
    ],
)
async def test_a_permission_that_changes_something_begins_the_trial_again(
    new_database: Callable[[], str], rule: str, permission: str, again: bool
) -> None:
    provider = Teacher()
    gate = Gate(provider, "Venus")
    async with Opened(new_database(), provider, PEEK) as school:
        await insert(school, "testing")
        async with asyncio.timeout(20):
            await gate.reached.wait()
        [before] = await school.sql("SELECT results_json, tasks_json FROM skill_versions")
        assert len(before.results_json) == 2
        body = {"permission": permission}
        await school.api.call("PUT", f"/v1/permissions/{rule}", json=body)
        gate.open.set()
        [draft] = await school.until("ready")
        [after] = await school.sql(
            "SELECT results_json, tasks_json, conditions_json FROM skill_versions"
        )
        assert after.conditions_json["round"] == int(again)
        assert after.tasks_json == before.tasks_json
        old = {result["run_id"] for result in before.results_json.values()}
        kept = old & {result["run_id"] for result in after.results_json.values()}
        assert kept == (set() if again else old)  # all of them or none
        assert draft["comparison"]["loaded"] == (0 if rule == "load_skill" else 3)


async def much_to_show(school: School, count: int = 6) -> None:
    """Long requests, and a long list of skills that are out of use."""
    await practice(school, *(f"keep number {n} {'长' * 900}" for n in range(count)))
    for number in range(30):
        said = f"{number} " + "旧" * 250
        await insert(school, "inactive", name=f"old-{number}", description=said)
        await insert(school, "rejected", name=f"bad-{number}", description=said)


def drafts(provider: Teacher) -> list[int]:
    """How many runs each request for a draft has shown."""
    return [len(asked["runs"]) for asked in provider.asked["draft"]]


async def test_a_request_for_more_than_a_day_has_is_made_shorter(
    new_database: Callable[[], str],
) -> None:
    url = new_database()
    provider = Teacher()
    async with Opened(url, provider) as school:
        await much_to_show(school)
    async with Opened(url, provider, quota=QuotaOptions(30_000, UTC, 6_000)) as school:
        await use_up_to(school, 0)
        await close_all(school)
        await scanned(school, 6)
        # Only what was shown is done, so the rest has had its turn after that.
        assert drafts(provider) == [3, 3]
        shown = [{run["user"][:14] for run in asked["runs"]} for asked in provider.asked["draft"]]
        assert not shown[0] & shown[1]


async def test_a_day_without_tokens_is_no_reason_for_less(new_database: Callable[[], str]) -> None:
    provider = Teacher()
    async with Opened(new_database(), provider, quota=HALF) as school:
        await practice(school, *(f"keep number {n}" for n in range(6)))
        days = Days(school)
        await days.next(50_000)  # a short request would still fit
        await close_all(school)
        await school.looked()
        assert drafts(provider) == []
        assert await school.sql("SELECT * FROM skill_scans") == []  # it has not failed either
        await days.next(49_999)
        await scanned(school, 6)
        assert drafts(provider) == [6]


async def test_what_no_day_has_tokens_for_waits_longer_each_time(
    new_database: Callable[[], str],
) -> None:
    url = new_database()
    provider = Teacher()
    async with Opened(url, provider, quota=QuotaOptions(timezone=UTC)) as school:
        await much_to_show(school, 3)
    asked = len(provider.requests)
    async with Opened(url, provider, quota=QuotaOptions(9_000, UTC, 6_000)) as school:
        await use_up_to(school, 4_500)
        await close_all(school)
        await school.looked()
        assert await school.sql("SELECT * FROM skill_scans") == []  # today it cannot begin at all
        await use_up_to(school, 0)
        await scanned(school, 3, failures=1)
        await school.looked()
        await scanned(school, 3, failures=1)
        await school.sql("UPDATE skill_scans SET retry_at = now()")
        await scanned(school, 3, failures=2)
        assert len(provider.requests) == asked


async def test_which_days_of_a_trial_count(new_database: Callable[[], str]) -> None:
    """What the store makes of the days, without the rest."""
    async with Opened(new_database(), Teacher()) as school:
        store = SkillStore(school.server.service._engine)
        id_ = UUID(await insert(school, "inactive"))  # so that the learner leaves it alone
        first = datetime(2026, 12, 30, tzinfo=UTC).date()

        async def on(*numbers: int) -> list[int]:
            return [await store.stalled(id_, first + timedelta(days=n)) for n in numbers]

        assert await on(0, 0, 1, 1) == [1, 1, 2, 2]  # also from one year to the next
        assert await on(3) == [1]
        assert await on(4, 5) == [2, 3]

        # Failed first, then got further, then failed again, all on one day.
        run = "INSERT INTO runs (id, session_id, user_id, input_hash, status, budget_json, "
        run += "usage_json, parent_ref) VALUES (gen_random_uuid(), :s, :u, '', 'cancelled', "
        run += "'{}', '{\"steps\": 2}', :ref)"
        session = await school.api.session()
        await school.sql(run, s=UUID(session), u=ALICE, ref=parent_ref(id_, Arm.WITH))
        assert await on(5) == [0]
        assert await on(5, 6, 7) == [0, 1, 2]  # those steps count once


# --- found by the fourth check with Codex ---

WIDE = QuotaOptions(64_000, UTC, 6_000)
USER = Payer(ALICE, CallPurpose.ANSWER)


async def after_two_days(school: School) -> Days:
    days = Days(school)
    await days.next(32_000)
    await insert(school, "testing")
    await stalled(school, 1)
    await days.next(32_000)
    await stalled(school, 2)
    return days


@pytest.mark.parametrize("refused", ["before it begins", "by the ledger"])
@pytest.mark.parametrize("took", [1_100, None])
async def test_tokens_that_come_back_in_between_are_no_lack_of_them(
    new_database: Callable[[], str],
    monkeypatch: pytest.MonkeyPatch,
    refused: str,
    took: int | None,
) -> None:
    """The trial is refused because of a request of the user, and that ends before anyone looks why.
    ``took``: None if the service has refused it, so it took nothing."""
    async with Opened(new_database(), Teacher(), quota=WIDE) as school:
        days = await after_two_days(school)
        quota, theirs = days.quota, uuid4()
        reserve, today = quota.reserve, quota.today
        done = asyncio.Event()

        async def begin() -> None:
            await reserve(theirs, USER, None, TokenUsage(input_tokens=7_000))

        async def end() -> None:
            done.set()
            usage = TokenUsage(input_tokens=took) if took else None
            await quota.settle(theirs, usage, estimated=False)

        async def looked_at(*, user_id: str) -> DayUsage:
            found = await today(user_id=user_id)
            if found.used == 26_000 and not done.is_set():
                if not found.held:  # it begins right before the check
                    await begin()
                    found = await today(user_id=user_id)
                await end()
            return found

        async def reserved(
            id_: UUID, payer: Payer, model: str | None, expected: TokenUsage
        ) -> None:
            if payer.share == 1 or done.is_set():
                return await reserve(id_, payer, model, expected)
            await begin()
            try:
                await reserve(id_, payer, model, expected)
            finally:
                await end()

        if refused == "by the ledger":
            monkeypatch.setattr(quota, "reserve", reserved)
        else:
            monkeypatch.setattr(quota, "today", looked_at)
        await days.next(26_000)
        async with asyncio.timeout(20):
            await done.wait()
        await days_again(days)
        assert [skill["status"] for skill in await school.skills()] != ["discarded"]
        [draft] = await school.until("ready")  # on the same day
        assert draft["comparison"]["tasks"] == 3
        assert await stalls(school) == []


async def test_a_day_that_is_used_up_counts_whatever_is_held(
    new_database: Callable[[], str],
) -> None:
    async with Opened(new_database(), Teacher(), quota=WIDE) as school:
        days = await after_two_days(school)
        await days.next(32_000, held=7_000)
        [draft] = await school.until("discarded")
        assert draft["reason"] == "tokens"
        assert school.provider.requests == []


@pytest.mark.parametrize("before", ["0017", "0018"])
async def test_days_from_before_the_upgrade_do_not_count(empty_schema: str, before: str) -> None:
    """0017 counted a day on which the trial got its tasks. From the next day on, it takes three."""
    config = alembic_config(empty_schema)
    await asyncio.to_thread(command.upgrade, config, before)
    first = datetime.now(UTC).date()
    tasks = [{"question": f"keep planet {n}", "expect": ["It was kept."]} for n in "ABC"]
    result = {"run_id": str(uuid4()), "status": "succeeded", "reason": None, "met": [True]}
    results = {"0:without": result | {"loaded": False, "tokens": 300, "steps": 3}}
    engine = create_engine(empty_schema)
    new = text(
        "INSERT INTO skill_versions (id, user_id, name, description, text, status, tools, "
        "source_run_ids, tasks_json, results_json, stalled_on, version) VALUES "
        "(gen_random_uuid(), :u, :n, 'd', :t, :s, '{look}', '{}', CAST(:q AS jsonb), "
        "CAST(:r AS jsonb), ARRAY[CAST(:d AS date)], :v)"
    )
    row = {"u": ALICE, "n": "jot-down", "t": BODY, "d": first}
    row |= {"q": json.dumps(tasks), "r": json.dumps(results)}
    async with engine.begin() as conn:
        await conn.execute(new, row | {"s": "testing", "v": None})
        await conn.execute(new, row | {"n": "old", "s": "inactive", "v": 1})
        await conn.execute(
            text("INSERT INTO token_days (user_id, day, used) VALUES (:u, :d, 5000)"),
            {"u": ALICE, "d": first},
        )
    kept = (
        "SELECT to_jsonb(v) - '{stalled_on,progressed_on,steps_seen}'::text[] FROM skill_versions v"
    )
    async with engine.connect() as conn:
        rows = (await conn.execute(text(kept + " ORDER BY name"))).scalars().all()
    await asyncio.to_thread(command.upgrade, config, "head")
    async with engine.connect() as conn:
        assert (await conn.execute(text(kept + " ORDER BY name"))).scalars().all() == rows
    await engine.dispose()

    async with Opened(empty_schema, Teacher(), quota=TIGHT) as school:
        days = Days(school)
        await school.looked()  # still on the first day
        for number in (1, 2):
            await days.next(NO_ROOM)
            await eventually(lambda: counted(school, days.quota.day))
            [[found]] = await school.sql(TESTED)
            assert len(found) == number
        assert {skill["status"] for skill in await school.skills()} == {"testing", "inactive"}
        await days.next(NO_ROOM)  # the fourth day
        await eventually(lambda: gone(school))
        assert school.provider.requests == []


TESTED = "SELECT stalled_on FROM skill_versions WHERE name = 'jot-down'"


async def counted(school: School, day: date) -> bool:
    [[found]] = await school.sql(TESTED)
    return day in found


async def gone(school: School) -> bool:
    return "testing" not in {skill["status"] for skill in await school.skills()}
