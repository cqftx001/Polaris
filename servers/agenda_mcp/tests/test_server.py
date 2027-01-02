"""The tools of both servers through a real MCP client."""

from __future__ import annotations

import asyncio
import json
import sys
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import replace
from datetime import UTC, date, datetime, timedelta
from typing import Any
from uuid import uuid4
from zoneinfo import ZoneInfo

import pytest
from mcp import Client, ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from mcp.server.mcpserver import MCPServer
from mcp.types import TextContent

from agenda_mcp import mail_server, server
from agenda_mcp.setup import create_account
from agenda_mcp.store import MAX_ITEMS, Item, MailRecord, Store, new_id
from agenda_mcp.times import Slot
from tests.conftest import Database

LA = ZoneInfo("America/Los_Angeles")
START = datetime(2026, 12, 28, 17, tzinfo=UTC)  # Monday, 09:00 in Los Angeles


@asynccontextmanager
async def connected(server: MCPServer) -> AsyncIterator[Client]:
    ready, done = asyncio.Event(), asyncio.Event()
    clients: list[Client] = []

    async def connect() -> None:  # opened and closed in one task, as the SDK wants it
        async with Client(server) as client:
            clients.append(client)
            ready.set()
            await done.wait()

    async with asyncio.TaskGroup() as tasks:
        tasks.create_task(connect())
        await ready.wait()
        yield clients[0]
        done.set()


class Agenda:
    def __init__(self, url: str) -> None:
        self.now = START
        self.ann = f"ann-{uuid4()}"
        self.store = Store(url, lambda: self.now)
        self.clients: dict[str, Client] = {}
        self.run: str | None = None

    async def call(self, tool: str, user: str | None = None, **arguments: Any) -> dict[str, Any]:
        """The structured answer. It has ``code`` if it is an error. ``self.run``: in this run."""
        client = self.clients["mail" if tool == "list_mails" else "agenda"]
        meta: Any = {"user_id": user or self.ann} | ({"run_id": self.run} if self.run else {})
        result = await client.call_tool(tool, arguments, meta=meta)
        found = result.structured_content
        [part] = result.content
        assert isinstance(found, dict) and isinstance(part, TextContent), result
        assert json.loads(part.text) == found and result.is_error == ("code" in found)
        return found

    async def add(self, *items: dict[str, Any], **more: Any) -> dict[str, Any]:
        return await self.call("add_items", items=list(items), **more)

    async def suggest(self, title: str = "美团 二面", key: str = "gmail:1", **slot: Any) -> int:
        times: dict[str, Any] = {"starts_at": START + timedelta(days=2)} | slot
        mail = MailRecord(key, "HR (m.example)", "m.example", "二面", START, "job", "定了二面")
        item = Item(new_id(), "event", title, Slot(**times), None, "suggested", key, "周三二面")
        return await self.store.save_mail(self.ann, mail, [item])


@pytest.fixture
async def agenda(database: Database) -> AsyncIterator[Agenda]:
    agenda = Agenda(database.url)
    async with (
        connected(server.create_server(agenda.store, LA)) as tools,
        connected(mail_server.create_server(agenda.store, LA)) as mail,
    ):
        agenda.clients = {"agenda": tools, "mail": mail}
        yield agenda


INTERVIEW = {"kind": "event", "title": "字节 一面", "date": "2026-12-30", "time": "14:00"}
REVIEW = {"kind": "todo", "title": "复习 Redis", "date": "2026-12-29"}


async def test_adding_and_listing(agenda: Agenda) -> None:
    added = await agenda.add(INTERVIEW, REVIEW, {"kind": "todo", "title": "改简历"})
    assert [item["new"] for item in added["items"]] == [True] * 3
    again = await agenda.add(INTERVIEW | {"title": "字节  一面"}, REVIEW)  # a repeated call
    assert [item["new"] for item in again["items"]] == [False, False]
    assert again["items"][0]["item_id"] == added["items"][0]["item_id"]

    found = await agenda.call("list_agenda")
    assert found["now"] == {
        "date": "2026-12-28",
        "weekday": "周一",
        "time": "09:00",
        "timezone": "America/Los_Angeles",
    }
    assert [item["title"] for item in found["items"]] == ["复习 Redis", "字节 一面"]
    assert "time" not in found["items"][0] and found["items"][1]["weekday"] == "周三"
    assert [item["title"] for item in found["undated"]] == ["改简历"]
    assert not (await agenda.call("list_agenda", user="ben"))["items"]

    agenda.now += timedelta(days=2)
    found = await agenda.call("list_agenda")
    assert [item["title"] for item in found["overdue"]] == ["复习 Redis"]


@pytest.mark.parametrize("status", ["done", "cancelled"])
async def test_a_repeated_call_does_not_bring_back_what_is_over(
    agenda: Agenda, status: str
) -> None:
    """After a crash Polaris makes the same call again, and a model may do it by itself."""
    agenda.run = "run-1"
    undated = {"kind": "todo", "title": "改简历"}
    first = (await agenda.add(REVIEW, undated, INTERVIEW))["items"]
    agenda.run = "run-2"  # the user's next message
    for item in first:
        known = {"item_id": item["item_id"], "title": item["title"]}
        await agenda.call("update_item", **known, status=status)
    agenda.run = "run-1"
    again = (await agenda.add(REVIEW | {"title": "复习  redis"}, undated, INTERVIEW))["items"]
    assert [item["item_id"] for item in again] == [item["item_id"] for item in first]
    assert {(item["new"], item["status"]) for item in again} == {(False, status)}
    # Another time or another user is something else, and so is another message of the user.
    assert (await agenda.add(REVIEW | {"date": "2026-12-31"}))["items"][0]["new"]
    assert (await agenda.add(REVIEW, user=f"ben-{uuid4()}"))["items"][0]["new"]
    # So is one that takes longer or is elsewhere, instead of the one that was cancelled.
    for change in ({"end_time": "16:00"}, {"location": "Zoom"}):
        added = (await agenda.add(INTERVIEW | change, allow_conflict=True))["items"]
        known = {"item_id": added[0]["item_id"], "title": "字节 一面"}
        assert added[0]["new"]
        await agenda.call("update_item", **known, status=status)
    agenda.run = "run-3"
    [new] = (await agenda.add(REVIEW))["items"]
    assert new["new"] and new["status"] == "active" and new["item_id"] != first[0]["item_id"]
    agenda.run = "x" * 201
    assert (await agenda.add(REVIEW))["code"] == "INVALID_META"


async def test_an_overlap_is_not_saved_unasked(agenda: Agenda) -> None:
    await agenda.add(INTERVIEW)
    other = {"kind": "event", "title": "牙医", "date": "2026-12-30", "time": "14:30"}
    refused = await agenda.add(REVIEW, other)
    assert (refused["code"], refused["applied"]) == ("CONFLICT", False)
    assert refused["conflicts"][0]["title"] == "字节 一面"
    assert len((await agenda.call("list_agenda"))["items"]) == 1  # the todo neither
    assert (await agenda.add(other | {"time": "15:00"}))["items"][0]["new"]  # right after it
    assert (await agenda.add(other, allow_conflict=True))["items"][0]["new"]
    both = other | {"title": "a", "date": "2027-01-03"}
    assert (await agenda.add(both, both | {"title": "b"}))["code"] == "CONFLICT"
    two = await asyncio.gather(
        *(agenda.add(INTERVIEW | {"title": t, "date": "2027-01-04"}) for t in "xy")
    )
    assert sorted("code" in answer for answer in two) == [False, True]


async def test_changing_an_item(agenda: Agenda) -> None:
    added = await agenda.add(INTERVIEW | {"end_time": "15:30", "location": "Zoom"})
    item = added["items"][0]
    known = {"item_id": item["item_id"], "title": item["title"]}
    moved = (await agenda.call("update_item", **known, date="2026-12-31"))["item"]
    assert (moved["date"], moved["time"], moved["end_time"]) == ("2026-12-31", "14:00", "15:30")
    moved = (await agenda.call("update_item", **known, time="23:00"))["item"]
    assert (moved["time"], moved["end_time"]) == ("23:00", "00:30")
    renamed = await agenda.call("update_item", **known, new_title="字节 二面", location="")
    assert "location" not in renamed["item"]
    assert (await agenda.call("update_item", **known, status="done"))["code"] == "OTHER_TITLE"
    known["title"] = "字节 二面"
    assert (await agenda.call("update_item", **known))["code"] == "INVALID_ARGUMENTS"
    assert (await agenda.call("update_item", "ben", **known, status="done"))["code"] == "NOT_FOUND"
    for _ in range(2):
        done = await agenda.call("update_item", **known, status="done")
        assert done["item"]["status"] == "done"
    assert not (await agenda.call("list_agenda"))["items"]
    assert (await agenda.call("list_agenda", include_done=True))["items"]
    await agenda.add(INTERVIEW | {"date": "2026-12-31", "time": "23:30"})
    assert (await agenda.call("update_item", **known, status="active"))["code"] == "CONFLICT"


async def test_wrong_arguments_save_nothing(agenda: Agenda) -> None:
    for change in (
        {"date": "2026-02-30"},
        {"date": "Wednesday"},
        {"date": None},
        {"time": "2pm"},
        {"title": " "},
        {"title": "x" * 201},
        {"time": None, "end_time": "15:00"},
        {"kind": "todo", "end_time": "15:00"},
    ):
        answer = await agenda.add(REVIEW, INTERVIEW | change)
        assert (answer["code"], answer["applied"]) == ("INVALID_ARGUMENTS", False), change
    assert (await agenda.add())["code"] == "INVALID_ARGUMENTS"
    assert (await agenda.call("list_agenda", from_date="2026-01-01", to_date="2027-01-01"))["code"]
    assert not (await agenda.call("list_agenda"))["items"]


async def test_suggestions_wait_for_the_user(agenda: Agenda) -> None:
    assert await agenda.suggest() == 1
    assert await agenda.suggest(title="美团 面试提醒", key="gmail:2") == 0  # the same one again
    listed = await agenda.call("list_agenda")
    assert listed["items"] == []
    [found] = listed["suggestions"]
    assert found["from_mail"] == {
        "sender": "HR (m.example)",
        "subject": "二面",
        "quote": "周三二面",
    }
    known = {
        name: found.get(name)
        for name in ("item_id", "title", "date", "time", "end_time", "location")
    }
    early = {"item_id": found["item_id"], "title": found["title"], "status": "done"}
    assert (await agenda.call("update_item", **early))["code"] == "NOT_ACCEPTED"
    for wrong, code in (
        ({"title": "别的"}, "OTHER_TITLE"),
        ({"date": "2026-12-31"}, "NOT_AS_LISTED"),
        ({"time": "08:00"}, "NOT_AS_LISTED"),
        ({"location": "x"}, "NOT_AS_LISTED"),
    ):
        answer = await agenda.call("review_suggestion", **(known | wrong), decision="accept")
        assert answer["code"] == code

    await agenda.add(INTERVIEW | {"time": "09:30"})
    refused = await agenda.call("review_suggestion", **known, decision="accept")
    assert refused["code"] == "CONFLICT"
    for _ in range(2):
        accepted = await agenda.call(
            "review_suggestion", **known, decision="accept", allow_conflict=True
        )
        assert accepted["item"]["status"] == "active"
    late = await agenda.call("review_suggestion", **known, decision="dismiss")
    assert late["code"] == "ALREADY_REVIEWED"


async def test_a_dismissed_one_does_not_come_back(agenda: Agenda) -> None:
    await agenda.suggest()
    [found] = (await agenda.call("list_agenda"))["suggestions"]
    known = {
        name: found.get(name)
        for name in ("item_id", "title", "date", "time", "end_time", "location")
    }
    await agenda.call("review_suggestion", **known, decision="dismiss")
    assert await agenda.suggest(key="gmail:2") == 0
    assert (await agenda.call("list_agenda"))["suggestions"] == []


async def test_two_deadlines_of_one_sender(agenda: Agenda) -> None:
    due: dict[str, Any] = {"starts_at": START + timedelta(days=2), "all_day": True}
    assert await agenda.suggest(title="亚马逊 测评", **due) == 1
    assert await agenda.suggest(title="谷歌 测评", key="gmail:2", **due) == 1
    assert await agenda.suggest(title="谷歌 测评", key="gmail:3", **due) == 0
    mail = MailRecord("gmail:4", "HR", "m.example", "x", START, "job", "x")
    at = Slot(START + timedelta(days=2))
    todos = [Item(new_id(), "todo", t, at, None, "suggested", "gmail:4", "q") for t in "ab"]
    assert await agenda.store.save_mail(agenda.ann, mail, todos[:1]) == 1
    other = replace(todos[1], mail_key="gmail:5")
    assert await agenda.store.save_mail(agenda.ann, replace(mail, mail_key="gmail:5"), [other]) == 1


async def test_free_time(agenda: Agenda) -> None:
    await agenda.add(
        INTERVIEW | {"date": "2026-12-28", "time": "10:00", "end_time": "11:30"},
        INTERVIEW | {"date": "2026-12-29", "time": "20:30"},
    )
    agenda.now += timedelta(minutes=30)
    found = await agenda.call("list_agenda", to_date="2026-12-29", free_minutes=60)
    assert found["free"] == [
        {"date": "2026-12-28", "from": "11:30", "to": "21:00"},
        {"date": "2026-12-29", "from": "09:00", "to": "20:30"},
    ]


async def test_free_time_when_the_list_is_cut(agenda: Agenda) -> None:
    due = Slot(datetime(2026, 12, 29, 8, 30, tzinfo=UTC))
    todos = [Item(new_id(), "todo", f"t{n}", due) for n in range(MAX_ITEMS + 5)]
    await agenda.store.add(agenda.ann, todos)
    await agenda.add(
        INTERVIEW | {"time": "09:00", "end_time": "20:30"},
        INTERVIEW | {"title": "取消了", "date": "2026-12-31"},
        INTERVIEW | {"title": "整天", "date": "2026-12-31", "time": None},
    )
    found = await agenda.call("list_agenda", from_date="2026-12-31", to_date="2026-12-31")
    [item] = [item for item in found["items"] if item["title"] == "取消了"]
    known = {"item_id": item["item_id"], "title": item["title"]}
    await agenda.call("update_item", **known, status="cancelled")
    for done in (False, True):
        found = await agenda.call(
            "list_agenda",
            from_date="2026-12-29",
            to_date="2026-12-31",
            free_minutes=30,
            include_done=done,
        )
        assert found["more"] and "字节 一面" not in str(found["items"])
        assert found["free"] == [
            {"date": "2026-12-29", "from": "09:00", "to": "21:00"},
            {"date": "2026-12-30", "from": "20:30", "to": "21:00"},
            {"date": "2026-12-31", "from": "09:00", "to": "21:00"},
        ]


async def test_mails_of_a_day(agenda: Agenda) -> None:
    await agenda.suggest()
    ad = MailRecord("gmail:9", "Shop", "s.example", "5 折", START, "ad")
    await agenda.store.save_mail(agenda.ann, ad, [])
    assert (await agenda.call("list_mails"))["mails"] == []  # yesterday
    found = await agenda.call("list_mails", from_date="2026-12-28")
    assert [mail["category"] for mail in found["mails"]] == ["job", "ad"]
    assert found["mails"][0]["summary"] == "定了二面"
    assert found["mails"][0]["items"][0]["status"] == "suggested"
    jobs = await agenda.call(
        "list_mails", from_date="2026-12-22", to_date="2026-12-28", category="job"
    )
    assert len(jobs["mails"]) == 1
    assert (await agenda.call("list_mails", user="ben", from_date="2026-12-28"))["mails"] == []


async def test_briefings_of_earlier_days(agenda: Agenda) -> None:
    assert not (await agenda.call("get_briefing", date="2026-12-27"))["found"]
    assert await agenda.store.save_briefing(agenda.ann, date(2026, 12, 27), "昨天")
    assert not await agenda.store.save_briefing(agenda.ann, date(2026, 12, 27), "again")
    assert (await agenda.call("get_briefing", date="2026-12-27"))["briefing"] == "昨天"
    await agenda.add(INTERVIEW)
    assert "周三 14:00 字节 一面" in (await agenda.call("get_briefing"))["briefing"]


async def test_without_a_database_or_tables(empty: Database) -> None:
    create_account(empty.admin_url, empty.url)
    for url, code in ((None, "NOT_CONFIGURED"), (empty.url, "NOT_SET_UP")):
        async with connected(server.create_server(Store(url), LA)) as client:
            meta: Any = {"user_id": "u"}
            result = await client.call_tool("list_agenda", {}, meta=meta)
            assert result.structured_content and result.structured_content["code"] == code
            result = await client.call_tool("list_agenda", {})
            assert result.structured_content and result.structured_content["code"] == "NO_USER"


@pytest.mark.parametrize(
    ("module", "tools"),
    [
        (
            "server",
            {"list_agenda", "add_items", "update_item", "review_suggestion", "get_briefing"},
        ),
        ("mail_server", {"list_mails"}),
    ],
)
async def test_as_a_process(module: str, tools: set[str]) -> None:
    parameters = StdioServerParameters(command=sys.executable, args=["-m", f"agenda_mcp.{module}"])
    async with stdio_client(parameters) as streams, ClientSession(*streams) as session:
        await session.initialize()
        assert {tool.name for tool in (await session.list_tools()).tools} == tools
