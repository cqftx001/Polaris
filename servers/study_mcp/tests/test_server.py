"""The tools through a real MCP client: in this process with our own clock, and as a process."""

from __future__ import annotations

import asyncio
import inspect
import json
import sys
from collections.abc import AsyncIterator, Callable
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any
from uuid import uuid4

import psycopg
import pytest
from mcp import Client, ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from mcp.types import CallToolResult, TextContent

from study_mcp import store
from study_mcp.server import create_server
from study_mcp.store import Store
from tests.conftest import Database

Rows = Callable[..., list[tuple[object, ...]]]
START = datetime(2026, 1, 1, 12, tzinfo=UTC)


def text(result: CallToolResult) -> str:
    [part] = result.content
    assert isinstance(part, TextContent)
    return part.text


class Study:
    """One server and one client. Each test has users of its own."""

    def __init__(self, url: str) -> None:
        self.now = START
        self.ann, self.ben = f"ann-{uuid4()}", f"ben-{uuid4()}"
        self.server = create_server(Store(url, lambda: self.now))
        self.client: Client

    async def call(
        self, tool: str, user: str | None = None, run: str | None = None, **arguments: Any
    ) -> dict[str, Any]:
        """The structured answer. It has ``code`` if it is an error."""
        meta: Any = {"user_id": user or self.ann} | ({"run_id": run} if run else {})
        result = await self.client.call_tool(tool, arguments, meta=meta)
        assert isinstance(result.structured_content, dict), text(result)
        assert json.loads(text(result)) == result.structured_content
        assert result.is_error == ("code" in result.structured_content)
        return result.structured_content

    async def attempt(self, score: float = 1.0, **changes: Any) -> dict[str, Any]:
        arguments: dict[str, Any] = {
            "event_id": str(uuid4()),
            "knowledge_id": str(uuid4()),
            "title": "B+ 树",
            "source_ref": "mysql.md",
            "score": score,
        }
        return await self.call("record_attempt", **(arguments | changes))


@pytest.fixture
async def study(database: Database) -> AsyncIterator[Study]:
    study = Study(database.url)
    ready, done = asyncio.Event(), asyncio.Event()

    async def connect() -> None:  # opened and closed in one task, as the SDK wants it
        async with Client(study.server) as study.client:
            ready.set()
            await done.wait()

    async with asyncio.TaskGroup() as tasks:
        tasks.create_task(connect())
        await ready.wait()
        yield study
        done.set()


def counts(rows: Rows, user: str) -> list[int]:
    tables = ("knowledge_items", "review_schedule", "mastery_events")
    found = [rows(f"SELECT count(*) FROM study.{t} WHERE user_id = %s", user) for t in tables]
    return [int(str(row[0][0])) for row in found]


async def test_the_same_event_counts_once(study: Study, rows: Rows) -> None:
    event, item = str(uuid4()), str(uuid4())
    first = await study.attempt(0.6, event_id=event, knowledge_id=item)
    assert first == {
        "knowledge_id": item,
        "mastery": 0.6,
        "streak": 1,
        "next_review_at": "2026-01-02T12:00:00+00:00",
    }
    study.now += timedelta(days=3)
    again: dict[str, Any] = {"event_id": event, "knowledge_id": item}
    assert await study.attempt(0.6, **again) == first
    assert await study.attempt(0.6, **again, title=" b+  树 ".replace("b", "B")) == first
    assert counts(rows, study.ann) == [1, 1, 1]
    # Another event for the same item does count.
    assert (await study.attempt(1, knowledge_id=item))["mastery"] == 0.76


@pytest.mark.parametrize(
    "change", [{"score": 0.5}, {"title": "Other"}, {"source_ref": "x"}, {"knowledge_id": "new"}]
)
async def test_other_content_is_a_conflict_that_leaves_nothing(
    study: Study, rows: Rows, change: dict[str, Any]
) -> None:
    same: dict[str, Any] = {"event_id": str(uuid4()), "knowledge_id": str(uuid4())}
    await study.attempt(**same)
    before = rows("SELECT * FROM study.review_schedule WHERE user_id = %s", study.ann)
    if "knowledge_id" in change:
        change = {"knowledge_id": str(uuid4())}
    failed = await study.attempt(**(same | change))
    assert (failed["code"], failed["applied"]) == ("IDEMPOTENCY_CONFLICT", False)
    assert "树" not in str(failed) and "Other" not in str(failed)  # its result counts as trusted
    assert counts(rows, study.ann) == [1, 1, 1]
    assert rows("SELECT * FROM study.review_schedule WHERE user_id = %s", study.ann) == before


async def test_reviews_at_the_same_time_all_count(study: Study, rows: Rows) -> None:
    item = str(uuid4())
    await asyncio.gather(*(study.attempt(1, knowledge_id=item) for _ in range(8)))
    [(streak,)] = rows("SELECT streak FROM study.review_schedule WHERE user_id = %s", study.ann)
    assert streak == 8


async def test_one_event_for_two_items_at_the_same_time(study: Study, rows: Rows) -> None:
    for _ in range(5):
        event = str(uuid4())
        answers = await asyncio.gather(*(study.attempt(event_id=event) for _ in range(4)))
        assert sorted("code" in answer for answer in answers) == [False, True, True, True]
    assert counts(rows, study.ann) == [5, 5, 5]


async def test_a_review_counts_once_in_a_run(study: Study, rows: Rows) -> None:
    first = await study.call("record_review", run="r1", title="MVCC", rating="fuzzy")
    assert (first["title"], first["mastery"], first["streak"]) == ("MVCC", 0.5, 0)
    assert await study.call("record_review", run="r1", title=" mvcc", rating="fuzzy") == first
    by_id = {"knowledge_id": first["knowledge_id"], "rating": "fuzzy"}
    assert await study.call("record_review", run="r1", **by_id) == first

    other = await study.call("record_review", run="r1", title="MVCC", rating="remembered")
    assert (other["code"], other["applied"]) == ("IDEMPOTENCY_CONFLICT", False)
    assert '"fuzzy"' in other["message"]

    second = await study.call("record_review", run="r2", title="MVCC", rating="remembered")
    assert (second["mastery"], second["streak"]) == (0.7, 1)
    # Without a run id nobody can tell a repeat from a second review.
    for _ in range(2):
        await study.call("record_review", title="MVCC", rating="forgot")
    assert counts(rows, study.ann) == [1, 1, 4]


async def test_a_title_can_mean_several_items(study: Study, rows: Rows) -> None:
    await study.attempt(source_ref="a.md")
    await study.attempt(source_ref="b.md")
    asked = await study.call("record_review", title="b+ 树", rating="forgot")
    assert (asked["code"], asked["applied"]) == ("SEVERAL_ITEMS", False)
    assert {item["source_ref"] for item in asked["candidates"]} == {"a.md", "b.md"}
    assert counts(rows, study.ann) == [2, 2, 2]
    assert len((await study.call("get_mastery", title="b+ 树"))["items"]) == 2
    chosen = asked["candidates"][0]["knowledge_id"]
    done = await study.call("record_review", knowledge_id=chosen, rating="forgot")
    assert (done["knowledge_id"], done["mastery"]) == (chosen, 0.6)


async def test_a_look_up_is_never_an_unknown_outcome(
    study: Study, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def lost(self: Any) -> None:
        raise psycopg.OperationalError("the connection is lost")

    monkeypatch.setattr(psycopg.AsyncConnection, "commit", lost)
    assert (await study.call("get_mastery", title="t"))["found"] is False
    assert (await study.call("list_due_reviews"))["reviews"] == []


async def test_a_slow_database_still_gets_an_answer_in_time(
    study: Study, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The client gives up after 10 seconds, and would not know whether it was recorded."""
    connects = 0
    connect = psycopg.AsyncConnection.connect

    async def counted(*args: Any, **options: Any) -> Any:
        nonlocal connects
        connects += 1
        return await connect(*args, **options)

    for _ in range(12):
        await study.attempt()
    monkeypatch.setattr(psycopg.AsyncConnection, "connect", counted)
    for tool, arguments in (
        ("get_mastery", {"title": "B+ 树"}),
        ("record_review", {"title": "new", "rating": "fuzzy"}),
        ("list_due_reviews", {}),
    ):
        connects = 0
        await study.call(tool, **arguments)
        assert connects * store._WORK_WITHIN_S < 9, tool


async def test_a_cut_list_says_so(study: Study) -> None:
    for number in range(11):
        found = await study.call("get_mastery", title="B+ 树")
        assert (len(found["items"]), found["more"]) == (number, False)
        await study.attempt()
    found = await study.call("get_mastery", title="B+ 树")
    assert (len(found["items"]), found["more"]) == (10, True)
    asked = await study.call("record_review", title="B+ 树", rating="fuzzy")
    assert (len(asked["candidates"]), asked["more"]) == (10, True)


async def test_the_due_list_follows_the_clock(study: Study) -> None:
    nothing = {"reviews": [], "due_in_total": 0, "items_in_total": 0, "next_review_at": None}
    assert await study.call("list_due_reviews") == nothing
    await study.call("record_review", title="one", rating="remembered")
    study.now += timedelta(hours=1)
    await study.call("record_review", title="two", rating="forgot")
    study.now += timedelta(hours=22)
    early = await study.call("list_due_reviews")
    assert (early["reviews"], early["next_review_at"]) == ([], "2026-01-02T12:00:00+00:00")
    study.now += timedelta(hours=1)  # exactly 24 hours after the first
    due = await study.call("list_due_reviews")
    assert [(r["title"], r["mastery"]) for r in due["reviews"]] == [("one", 1.0)]
    study.now += timedelta(hours=1)
    due = await study.call("list_due_reviews", limit=1)
    assert ([r["title"] for r in due["reviews"]], due["due_in_total"]) == (["one"], 2)
    # A second pass moves it three days away.
    await study.call("record_review", title="one", rating="remembered")
    found = await study.call("get_mastery", title="ONE")
    assert found["items"][0]["next_review_at"] == "2026-01-05T13:00:00+00:00"
    assert found["items"][0]["due"] is False


async def test_users_do_not_see_each_other(study: Study) -> None:
    event, item = str(uuid4()), str(uuid4())
    await study.attempt(1, event_id=event, knowledge_id=item)
    study.now += timedelta(days=2)
    for arguments in ({"title": "B+ 树"}, {"knowledge_id": item}):
        assert (await study.call("get_mastery", study.ben, **arguments))["found"] is False
    assert (await study.call("list_due_reviews", study.ben))["items_in_total"] == 0
    unknown = await study.call("record_review", study.ben, knowledge_id=item, rating="fuzzy")
    assert (unknown["code"], unknown["applied"]) == ("NOT_FOUND", False)
    # The same ids are free for him, and hers stay as they are.
    his = await study.attempt(0, user=study.ben, event_id=event, knowledge_id=item)
    assert his["mastery"] == 0
    hers = await study.call("get_mastery", knowledge_id=item)
    assert [found["mastery"] for found in hers["items"]] == [1]


@pytest.mark.parametrize(
    "change",
    [
        {"score": -0.1},
        {"score": 1.1},
        {"title": "SECRET" * 40},
        {"source_ref": "SECRET" * 100},
        {"event_id": "SECRET"},
        {"knowledge_id": "SECRET"},
    ],
)
async def test_impossible_values(study: Study, rows: Rows, change: dict[str, Any]) -> None:
    """Refused without quoting them: this result counts as trusted text."""
    arguments: dict[str, Any] = {"title": "SECRET", **change}
    failed = await study.attempt(**arguments)
    assert (failed["code"], failed["applied"]) == ("INVALID_ARGUMENTS", False)
    assert "SECRET" not in str(failed)
    assert counts(rows, study.ann) == [0, 0, 0]


async def test_a_score_that_is_no_number(study: Study, rows: Rows) -> None:
    arguments: dict[str, Any] = {"event_id": str(uuid4()), "knowledge_id": str(uuid4())}
    for score in (float("nan"), float("inf"), None, "SECRET"):
        result = await study.client.call_tool(
            "record_attempt", {**arguments, "title": "t", "source_ref": "", "score": score}
        )
        assert result.is_error
    assert (
        rows("SELECT * FROM study.mastery_events WHERE event_id = %s", arguments["event_id"]) == []
    )


async def test_nothing_usable_was_said(study: Study) -> None:
    for arguments in ({"title": " \u200b"}, {}):
        failed = await study.call("record_review", rating="fuzzy", **arguments)
        assert (failed["code"], failed["applied"]) == ("INVALID_ARGUMENTS", False)


async def test_without_a_user_nothing_is_guessed(database: Database) -> None:
    for default, code in ((None, "NO_USER"), ("someone", None)):
        async with Client(create_server(Store(database.url), default)) as client:
            result = await client.call_tool("list_due_reviews", {})
            assert isinstance(result.structured_content, dict)
            assert result.structured_content.get("code") == code


async def test_a_lost_commit_is_not_called_a_failure(
    study: Study, rows: Rows, monkeypatch: pytest.MonkeyPatch
) -> None:
    commit = psycopg.AsyncConnection.commit

    async def lost(self: Any) -> None:
        await commit(self)
        raise psycopg.OperationalError("the connection is lost")

    same: dict[str, Any] = {"event_id": str(uuid4()), "knowledge_id": str(uuid4())}
    with monkeypatch.context() as patch:
        patch.setattr(psycopg.AsyncConnection, "commit", lost)
        unknown = await study.attempt(**same)
    assert unknown["code"] == "OUTCOME_UNKNOWN" and "applied" not in unknown
    assert (await study.attempt(**same))["streak"] == 1
    assert counts(rows, study.ann) == [1, 1, 1]


async def test_a_locked_item_is_a_definite_failure(
    study: Study, database: Database, rows: Rows, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("study_mcp.store._WORK_WITHIN_S", 0.5)
    item = str(uuid4())
    await study.attempt(knowledge_id=item)
    async with await psycopg.AsyncConnection.connect(database.admin_url) as conn:
        await conn.execute("SELECT * FROM study.review_schedule FOR UPDATE")
        failed = await study.attempt(knowledge_id=item)
        assert (failed["code"], failed["applied"]) == ("DATABASE_ERROR", False)
        assert failed["retryable"] is True
    assert counts(rows, study.ann) == [1, 1, 1]


def params(module: list[str], **env: str) -> StdioServerParameters:
    return StdioServerParameters(command=sys.executable, args=module, env=env)


async def test_it_lists_its_tools_without_a_database() -> None:
    """So that the lock file can be written on any computer."""
    server = params(["-m", "study_mcp.server"], STUDY_DEFAULT_USER="u")
    async with stdio_client(server) as (read, write), ClientSession(read, write) as session:
        await session.initialize()
        tools = {tool.name: tool for tool in (await session.list_tools()).tools}
        assert sorted(tools) == [
            "get_mastery",
            "list_due_reviews",
            "record_attempt",
            "record_review",
        ]
        assert not any("user" in tool.input_schema["properties"] for tool in tools.values())
        for tool in tools.values():  # the same text on every Python version
            assert tool.description == inspect.cleandoc(tool.description or "")
        result = await session.call_tool("list_due_reviews", {})
        assert result.is_error and "STUDY_DATABASE_URL is not set" in text(result)
    server = params(
        ["-m", "study_mcp.server"],
        STUDY_DEFAULT_USER="u",
        STUDY_DATABASE_URL="postgresql://u:PASSWORD@localhost:1/x",
    )
    async with stdio_client(server) as (read, write), ClientSession(read, write) as session:
        await session.initialize()
        result = await session.call_tool("list_due_reviews", {})
        assert "Cannot connect" in text(result) and "PASSWORD" not in text(result)


async def test_a_server_that_dies_before_it_answers(
    database: Database, tmp_path: Path, rows: Rows
) -> None:
    script = str(Path(__file__).with_name("dying_server.py"))
    env = {"STUDY_DATABASE_URL": database.url, "DIED_FILE": str(tmp_path / "died")}
    arguments = {
        "event_id": str(uuid4()),
        "knowledge_id": str(uuid4()),
        "title": "t",
        "source_ref": "",
        "score": 1,
    }
    for attempt in range(2):
        server = params([script], **env)
        async with stdio_client(server) as (read, write), ClientSession(read, write) as session:
            await session.initialize()
            if attempt == 0:
                with pytest.raises(Exception, match="Connection closed"):
                    await session.call_tool("record_attempt", arguments)
            else:
                result = await session.call_tool("record_attempt", arguments)
                assert isinstance(result.structured_content, dict)
                assert result.structured_content["streak"] == 1
    where = "WHERE event_id = %s"
    assert rows(f"SELECT count(*) FROM study.mastery_events {where}", arguments["event_id"]) == [
        (1,)
    ]
