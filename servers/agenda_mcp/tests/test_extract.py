"""What the code makes of the answers of a model, good and bad ones."""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import replace
from datetime import UTC, datetime
from typing import Any
from zoneinfo import ZoneInfo

import httpx2
import pytest

from agenda_mcp.extract import ModelSettings, ModelUnavailable, Reader, load_model_settings
from agenda_mcp.mail import Mail

LA = ZoneInfo("America/Los_Angeles")
NOW = datetime(2026, 12, 28, 16, tzinfo=UTC)  # Monday, 08:00 in Los Angeles
MAIL = Mail(
    "k", "字节 (b.example)", "b.example", "一面邀请", NOW, "周三下午 2:00 视频面试\n不见不散"
)
ITEM = {
    "kind": "event",
    "title": "字节 一面",
    "date": "2026-12-30",
    "time": "14:00",
    "end_time": None,
    "timezone": None,
    "location": None,
    "quote": "周三下午2:00  视频面试",
}

Answer = str | httpx2.Response


def says(*items: dict[str, Any], category: str = "job") -> str:
    return json.dumps({"category": category, "summary": "一面。", "items": items})


class Model:
    def __init__(self, *answers: Answer) -> None:
        self.answers = list(answers)
        self.asked: list[dict[str, Any]] = []

    def __call__(self, request: httpx2.Request) -> httpx2.Response:
        self.asked.append(json.loads(request.content))
        answer = self.answers.pop(0)
        if isinstance(answer, httpx2.Response):
            return answer
        usage = {"prompt_tokens": 10, "completion_tokens": 2}
        found = {"choices": [{"message": {"content": answer}}], "usage": usage}
        return httpx2.Response(200, json=found)

    def reader(self) -> Reader:
        client = httpx2.AsyncClient(transport=httpx2.MockTransport(self))
        return Reader(client, ModelSettings("http://m", "tiny", "key"), LA, waits=(0, 0))


async def test_a_good_answer() -> None:
    model = Model(f"```json\n{says(ITEM)}\n```")
    record, [item] = await model.reader().read(MAIL, NOW)
    assert (record.category, record.summary, record.model) == ("job", "一面。", "tiny")
    assert (record.input_tokens, record.output_tokens) == (10, 2)
    assert item.slot.starts_at == datetime(2026, 12, 30, 22, tzinfo=UTC)
    assert (item.status, item.mail_key) == ("suggested", "k")
    question = model.asked[0]["messages"][1]["content"]
    assert "2026-12-28 08:00 (周一)" in question and "2026-12-30 周三" in question


async def test_a_time_in_another_zone() -> None:
    item = ITEM | {"timezone": "Asia/Shanghai"}
    _, [found] = await Model(says(item)).reader().read(MAIL, NOW)
    assert found.slot.starts_at == datetime(2026, 12, 30, 6, tzinfo=UTC)


@pytest.mark.parametrize(
    "wrong",
    [
        {"quote": "周四上午面试"},
        {"date": "2026-02-30"},
        {"date": None},
        {"date": "2029-01-01"},
        {"time": "2pm"},
        {"timezone": "Beijing"},
        {"kind": "party"},
        {"title": None},
    ],
)
async def test_an_invented_item_is_left_out(wrong: dict[str, Any]) -> None:
    model = Model(says(ITEM | wrong), says(ITEM | wrong, ITEM))
    record, items = await model.reader().read(MAIL, NOW)
    assert len(items) == 1 and record.status == "done" and record.error == "left out: 1"
    assert "items.0" in model.asked[1]["messages"][-1]["content"]
    assert record.input_tokens == 20


async def test_no_usable_answer() -> None:
    refused = httpx2.Response(400, json={"error": {"code": "data_inspection_failed"}})
    for answers in (("hm", "{}"), (refused,)):
        record, items = await Model(*answers).reader().read(MAIL, NOW)
        assert (record.status, record.category, items) == ("failed", None, [])


async def test_what_is_over_is_left_out() -> None:
    item = ITEM | {"date": "2026-12-28", "time": "06:00"}
    record, items = await Model(says(item)).reader().read(MAIL, NOW)
    assert (items, record.error) == ([], None)


async def test_an_ad_has_nothing_to_do() -> None:
    record, items = await Model(says(ITEM, category="ad")).reader().read(MAIL, NOW)
    assert (record.category, record.summary, items) == ("ad", None, [])


async def test_a_security_mail_is_no_todo() -> None:
    check = ITEM | {"kind": "todo", "date": None, "time": None}
    model = Model(says(check, check | {"quote": "not in it"}, category="security"))
    record, items = await model.reader().read(MAIL, NOW)
    assert (record.category, record.summary, record.error, items) == (
        "security",
        "一面。",
        None,
        [],
    )
    assert len(model.asked) == 1
    due = check | {"date": "2026-12-30"}  # "or your account will be closed"
    _, items = await Model(says(due, check, category="security")).reader().read(MAIL, NOW)
    assert len(items) == 1


async def test_a_login_code_goes_to_nobody() -> None:
    model = Model()
    mail = Mail("k", "x", "x", "code", NOW, "[验证码]", has_code=True)
    record, _ = await model.reader().read(mail, NOW)
    assert (record.category, record.model, model.asked) == ("code", None, [])


async def test_an_invitation_with_a_code_is_read() -> None:
    for text in (
        "周三下午 2:00 Zoom, Passcode: [验证码]",
        "Wednesday at 3pm PT? Teams call, passcode: [验证码]",
        "周五下午三点电话沟通，接入 passcode [验证码]",
    ):
        model = Model(says())
        await model.reader().read(replace(MAIL, subject="x", body=text, has_code=True), NOW)
        assert model.asked, text


async def test_when_no_model_answers() -> None:
    busy: Callable[[], httpx2.Response] = lambda: httpx2.Response(503)  # noqa: E731
    record, _ = await Model(busy(), busy(), says()).reader().read(MAIL, NOW)
    assert record.status == "done"
    with pytest.raises(ModelUnavailable, match="503"):
        await Model(busy(), busy(), busy()).reader().read(MAIL, NOW)
    for status, text, for_all in ((403, "额度", True), (400, "设置", False)):
        with pytest.raises(ModelUnavailable, match=text) as error:
            await Model(httpx2.Response(status)).reader().read(MAIL, NOW)
        assert error.value.for_all is for_all


async def test_every_request_is_counted_before_it_is_sent() -> None:
    model = Model()
    counted = 0

    async def permit() -> None:
        nonlocal counted
        assert len(model.asked) == counted
        if counted == limit:
            raise ModelUnavailable("上限", for_all=True)
        counted += 1

    busy: Callable[[], httpx2.Response] = lambda: httpx2.Response(503)  # noqa: E731
    wrong = ITEM | {"date": None}
    limit = 6
    # The most that one mail can take: two answers, each at the third try.
    model.answers = [busy(), busy(), says(wrong), busy(), busy(), says(ITEM)]
    record, _ = await model.reader().read(MAIL, NOW, permit)
    assert (record.status, counted) == ("done", 6)
    cases: list[tuple[list[Answer], int, int]] = [
        ([busy(), busy(), busy()], 9, 3),  # no answer at all
        ([httpx2.Response(403)], 9, 1),
        ([busy(), busy(), says()], 2, 2),  # the limit holds also between two tries
        ([says(wrong), says(ITEM)], 1, 1),
    ]
    for answers, most, sent in cases:
        model.asked, model.answers, counted, limit = [], list(answers), 0, most
        with pytest.raises(ModelUnavailable):
            await model.reader().read(MAIL, NOW, permit)
        assert (counted, len(model.asked)) == (sent, sent)


def test_settings() -> None:
    polaris = {"DASHSCOPE_BASE_URL": "https://d/v1/", "DASHSCOPE_API_KEY": "SECRET"}
    model = load_model_settings(polaris | {"AGENDA_MODEL": "m"})
    assert (model.url, model.key, model.thinking) == ("https://d/v1", "SECRET", None)
    assert "SECRET" not in repr(model)
    own = polaris | {"AGENDA_MODEL": "m", "AGENDA_MODEL_BASE_URL": "http://localhost"}
    assert load_model_settings(own | {"AGENDA_MODEL_THINKING": "off"}).thinking is False
    assert load_model_settings(own).key is None  # the key of DashScope stays there
    for env in ({}, polaris, polaris | {"AGENDA_MODEL": "m", "AGENDA_MODEL_THINKING": "x"}):
        with pytest.raises(ValueError):
            load_model_settings(env)
