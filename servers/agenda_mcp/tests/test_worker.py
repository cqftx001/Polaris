"""The worker with an invented mailbox, model and clock."""

from __future__ import annotations

import asyncio
from collections.abc import Callable, Sequence
from datetime import UTC, datetime, timedelta
from pathlib import Path
from uuid import uuid4
from zoneinfo import ZoneInfo

import pytest

from agenda_mcp import samples
from agenda_mcp.briefing import compose
from agenda_mcp.errors import NotApplied
from agenda_mcp.extract import ModelUnavailable, Permit, Reader
from agenda_mcp.mail import Folder, Mail
from agenda_mcp.store import MAX_ATTEMPTS, Item, MailRecord, Store, new_id
from agenda_mcp.times import Slot
from agenda_mcp.worker import Worker
from tests.conftest import Database

LA = ZoneInfo("America/Los_Angeles")
EARLY = datetime(2026, 12, 28, 15, 59, tzinfo=UTC)  # Monday, 07:59 in Los Angeles


class Box:
    def __init__(self) -> None:
        self.arrived: dict[str, datetime] = {}

    async def list(self, start: datetime, end: datetime) -> Sequence[str]:
        return [key for key, at in self.arrived.items() if start <= at < end]

    async def fetch(self, key: str) -> Mail:
        return Mail(key, f"HR {key}", "h.example", f"主题 {key}", self.arrived[key], "")


class FakeReader(Reader):
    def __init__(self) -> None:
        self.read_keys: list[str] = []
        self.fails: set[str] = set()
        self.down = False
        self.refuses: set[str] = set()
        self.breaks: set[str] = set()
        self.requests = 1  # for each mail

    async def read(
        self, mail: Mail, now: datetime, permit: Permit | None = None
    ) -> tuple[MailRecord, list[Item]]:
        assert permit
        for _ in range(self.requests):
            await permit()
        if self.down:
            raise ModelUnavailable("额度用完了")
        if mail.key in self.refuses:
            raise ModelUnavailable("超时")
        if mail.key in self.breaks:
            raise KeyError("SECRET")
        self.read_keys.append(mail.key)
        fields = (mail.key, mail.sender, mail.sender_id, mail.subject, mail.received_at)
        if mail.key in self.fails:
            return MailRecord(*fields, status="failed", model="m", error="bad"), []
        slot = Slot(now + timedelta(days=1, hours=len(self.read_keys)))
        item = Item(new_id(), "event", mail.key, slot, None, "suggested", mail.key, "原话")
        return MailRecord(*fields, "job", f"摘要 {mail.key}", model="m"), [item]


class Setting:
    def __init__(self, url: str) -> None:
        self.now = EARLY
        self.user = f"ann-{uuid4()}"
        self.store = Store(url, lambda: self.now)
        self.box, self.reader = Box(), FakeReader()
        self.notified: list[str] = []
        self.worker = self.new_worker()

    def new_worker(self, requests_per_day: int = 100) -> Worker:
        async def notify(text: str) -> None:
            self.notified.append(text)

        return Worker(
            self.store,
            self.user,
            LA,
            self.box,
            self.reader,
            requests_per_day=requests_per_day,
            notify=notify,
        )

    async def later(self, **time: float) -> None:
        self.now += timedelta(**time)
        await self.worker.tick()


@pytest.fixture
def setting(database: Database) -> Setting:
    return Setting(database.url)


async def test_one_briefing_a_day(setting: Setting) -> None:
    setting.box.arrived["a"] = EARLY - timedelta(hours=20)
    await setting.worker.tick()
    assert setting.reader.read_keys == ["a"] and not setting.notified  # it is not eight yet
    setting.box.arrived["b"] = EARLY - timedelta(hours=19)
    await setting.later(minutes=1)
    [text] = setting.notified  # mail is read first, although the last time was a minute ago
    assert "昨天的邮件（12/27，共 2 封）" in text and "摘要 b" in text
    assert "【待确认" in text and "“原话”" in text and "12月28日 周一" in text
    await setting.later(hours=1)
    setting.worker = setting.new_worker()  # started again
    await setting.later(hours=1)
    assert len(setting.notified) == 1 and setting.reader.read_keys == ["a", "b"]
    await setting.later(days=3)  # the computer was off for two days
    assert len(setting.notified) == 2 and "12月31日" in setting.notified[1]


async def test_mail_of_the_days_that_were_missed(setting: Setting) -> None:
    await setting.worker.tick()
    for days in (1, 3, 9):
        setting.box.arrived[str(days)] = EARLY + timedelta(days=10 - days)
    setting.box.arrived["before"] = EARLY - timedelta(days=5)  # from before the first start
    await setting.later(days=10)
    assert setting.reader.read_keys == ["1", "3"]  # a week at most


async def test_a_mail_that_cannot_be_read(setting: Setting) -> None:
    setting.box.arrived = {"bad": EARLY, "good": EARLY}
    setting.now += timedelta(seconds=1)
    setting.reader.fails = {"bad"}
    for _ in range(MAX_ATTEMPTS + 2):
        await setting.later(hours=1)
    assert setting.reader.read_keys.count("bad") == MAX_ATTEMPTS
    assert setting.reader.read_keys.count("good") == 1
    await setting.later(days=1)
    assert "请自己看一下的邮件：主题 bad" in setting.notified[-1]


async def test_one_mail_does_not_stop_the_others(
    setting: Setting, caplog: pytest.LogCaptureFixture
) -> None:
    keys = ("slow", "breaks", "a", "gone", "b")
    setting.box.arrived = {key: EARLY - timedelta(hours=1) for key in keys}
    setting.reader.refuses, setting.reader.breaks = {"slow"}, {"breaks"}
    fetch = setting.box.fetch

    async def fails(key: str) -> Mail:
        if key == "gone":
            raise IndexError("SECRET")
        return await fetch(key)

    setting.box.fetch = fails  # type: ignore[method-assign]
    await setting.worker.tick()
    assert setting.reader.read_keys == ["a", "gone", "b"]
    assert await setting.store.mail_state(setting.user) == (setting.now, None)
    assert "KeyError" in caplog.text and "SECRET" not in caplog.text
    await setting.later(minutes=1)
    assert setting.notified  # and the worker goes on


async def test_a_wrong_setting_blames_no_mail(setting: Setting) -> None:
    keys = "abcd"
    setting.box.arrived = {key: EARLY - timedelta(hours=1) for key in keys}
    setting.reader.refuses = set(keys)
    for _ in range(MAX_ATTEMPTS + 1):
        await setting.later(hours=1)
    assert "超时" in setting.notified[0]
    setting.reader.refuses = set()
    await setting.later(days=2)  # not lost, although it is not yesterday's any more
    assert sorted(setting.reader.read_keys) == list(keys)


async def test_some_that_never_get_an_answer_hold_up_nothing(setting: Setting) -> None:
    setting.reader.refuses = set("abc")
    setting.box.arrived = {key: EARLY - timedelta(hours=1) for key in "abcde"}
    await setting.worker.tick()
    assert setting.reader.read_keys == []  # it could be the model
    setting.box.arrived["f"] = setting.now
    await setting.later(hours=1)
    assert setting.reader.read_keys == ["d", "e", "f"]
    for number in range(MAX_ATTEMPTS):
        setting.box.arrived[f"g{number}"] = setting.now
        await setting.later(hours=1)
    await setting.later(hours=1)
    assert await setting.store.mail_state(setting.user) == (setting.now, None)
    await setting.later(days=1)
    assert "主题 a；主题 b；主题 c" in setting.notified[-1]


async def test_an_old_mail_is_tried_again(setting: Setting) -> None:
    await setting.worker.tick()
    setting.box.arrived = {"old": EARLY + timedelta(days=1)}
    setting.reader.fails = {"old"}
    await setting.later(days=5)  # the computer was off
    setting.reader.fails = set()
    await setting.later(hours=1)
    assert setting.reader.read_keys == ["old", "old"]
    assert await setting.store.oldest_to_retry(setting.user) is None


async def test_a_defect_in_the_mailbox_is_in_the_briefing(setting: Setting) -> None:
    async def fails(start: datetime, end: datetime) -> Sequence[str]:
        raise KeyError("SECRET")

    setting.box.list = fails  # type: ignore[method-assign]
    await setting.later(minutes=1)
    assert "程序出错（KeyError）" in setting.notified[0]


async def test_yesterday_when_the_clocks_change(setting: Setting) -> None:
    for day, hours in (("2026-03-09", 23), ("2026-11-02", 25)):  # of the day before
        setting.now = datetime.fromisoformat(f"{day}T12:00").replace(tzinfo=LA)
        midnight = setting.now.replace(hour=0)
        yesterday = (midnight - timedelta(days=1)).astimezone(UTC)
        assert midnight.astimezone(UTC) - yesterday == timedelta(hours=hours)
        for number, at in enumerate((yesterday - timedelta(minutes=30), yesterday)):
            key = f"{day}-{number}"
            mail = MailRecord(key, "HR", "h", "x", at, "job", f"摘要 {number}")
            await setting.store.save_mail(setting.user, mail, [])
        await setting.store.mail_checked(setting.user, setting.now)
        text = await compose(setting.store, setting.user, LA)
        assert "共 1 封" in text and "摘要 1" in text


async def test_without_a_model_nothing_is_lost(setting: Setting) -> None:
    setting.box.arrived["a"] = EARLY - timedelta(hours=20)
    setting.reader.down = True
    await setting.later(minutes=1)
    assert "现在读不了新邮件，额度用完了" in setting.notified[0]  # and there is a briefing
    setting.reader.down = False
    await setting.later(hours=1)
    assert setting.reader.read_keys == ["a"]
    assert await setting.store.mail_state(setting.user) == (setting.now, None)


async def test_the_limit_for_a_day(setting: Setting) -> None:
    setting.worker = setting.new_worker(requests_per_day=3)
    setting.box.arrived = {key: EARLY - timedelta(hours=1) for key in "abc"}
    await setting.worker.tick()
    assert setting.reader.read_keys == ["a", "b"]
    assert "上限" in str((await setting.store.mail_state(setting.user))[1])
    await setting.later(days=1, hours=1)
    assert setting.reader.read_keys == ["a", "b", "c"]


async def test_requests_that_come_to_nothing_count_as_well(
    setting: Setting, rows: Callable[..., list[tuple[object, ...]]]
) -> None:
    """A mail can take several, and nothing is stored about one that gets no answer."""
    setting.worker = setting.new_worker(requests_per_day=7)  # the last one is not enough for b
    setting.box.arrived = {key: EARLY - timedelta(hours=1) for key in "ab"}
    setting.reader.requests, setting.reader.down = 2, True
    await setting.worker.poll()
    setting.reader.down = False
    await setting.worker.poll()
    assert setting.reader.read_keys == ["a"]  # there were four before it
    assert "上限（7 次）" in str((await setting.store.mail_state(setting.user))[1])
    count = "SELECT count(*) FROM agenda.model_requests WHERE user_id = %s"
    assert rows(count, setting.user) == [(6,)]
    assert await setting.store.take_model_request(f"ben-{uuid4()}", 1)  # each user has their own
    # Two programs at the same time, such as the worker and `make agenda-once`.
    setting.now += timedelta(days=1)
    asked = (setting.store.take_model_request(setting.user, 3) for _ in range(6))
    assert sorted(await asyncio.gather(*asked)) == [False] * 3 + [True] * 3


async def test_a_mail_is_not_begun_that_cannot_be_finished(setting: Setting) -> None:
    """The requests of yesterday leave the last 24 hours one by one. A mail that needs two would
    take each of them in vain, and hold up all the others."""
    setting.worker = setting.new_worker(requests_per_day=4)
    for _ in range(4):
        assert await setting.store.take_model_request(setting.user, 4)
        setting.now += timedelta(hours=1)
    setting.reader.requests = 2
    setting.box.arrived = {"a": setting.now - timedelta(minutes=1)}
    for _ in range(24):
        setting.now += timedelta(hours=1)
        await setting.worker.poll()
    assert setting.reader.read_keys == ["a"]


async def test_a_mail_that_takes_the_last_requests_comes_last(setting: Setting) -> None:
    setting.worker = setting.new_worker(requests_per_day=3)
    setting.box.arrived = {key: EARLY - timedelta(hours=1) for key in "ab"}
    setting.reader.requests = 4  # with failures in between, more than there may be
    await setting.worker.poll()
    setting.reader.requests = 1
    setting.now += timedelta(days=1)
    await setting.worker.poll()
    assert setting.reader.read_keys == ["b", "a"]


async def test_without_a_count_there_is_no_request(
    setting: Setting, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def fails(user_id: str, limit: int) -> bool:
        raise NotApplied("DATABASE_ERROR", "x")

    monkeypatch.setattr(setting.store, "take_model_request", fails)
    setting.box.arrived["a"] = EARLY - timedelta(hours=1)
    with pytest.raises(NotApplied):
        await setting.worker.poll()
    assert setting.reader.read_keys == []
    monkeypatch.undo()
    await setting.worker.poll()
    assert setting.reader.read_keys == ["a"]  # it is not taken for a mail that cannot be read


async def test_only_one_worker(setting: Setting, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("agenda_mcp.worker.TICK_S", 0.05)
    setting.box.arrived["a"] = EARLY - timedelta(hours=1)
    first = asyncio.create_task(setting.worker.run())
    while not setting.reader.read_keys:  # noqa: ASYNC110
        await asyncio.sleep(0.02)
    other = setting.new_worker()
    assert await other._lock() is None
    first.cancel()
    await asyncio.gather(first, return_exceptions=True)
    lock = await other._lock()
    assert lock
    await lock.close()


async def test_an_empty_briefing(setting: Setting) -> None:
    setting.now += timedelta(days=6)  # Sunday
    text = await compose(setting.store, setting.user, LA)
    assert text == "1月3日 周日 简报\n\n【今天】没有安排\n\n【到下周日（1/10）】没有安排"


async def test_security_mails_are_at_the_top(setting: Setting) -> None:
    async def alert(name: str, hours: int) -> None:
        at = setting.now - timedelta(hours=hours)
        mail = MailRecord(name, "Bank (b.example)", "b", "Alert", at, "security", f"登录 {name}")
        await setting.store.save_mail(setting.user, mail, [])

    async def top() -> list[str]:
        text = await compose(setting.store, setting.user, LA)
        return text.split("\n\n")[1].splitlines()

    await alert("yesterday", 20)
    await alert("today", 2)
    await alert("late", 60)  # it arrived days ago and is read only now
    alerts = await top()
    assert alerts[0] == "【账号安全提醒】"
    assert alerts[1] == "- 12/28 05:59 Bank (b.example)：登录 today"
    assert alerts[2] == "- 12/27 11:59 Bank (b.example)：登录 yesterday"
    assert "登录 late" in alerts[3] and "不要点邮件里的链接" in alerts[4]
    setting.now += timedelta(days=1)
    assert len(await top()) == 5  # what was read yesterday, too
    setting.now += timedelta(days=1)
    assert await top() == ["【今天】没有安排"]
    for number in range(20):
        await alert(f"n{number}", 1)
    alerts = await top()
    assert len(alerts) == 18 and "还有更多" in alerts[16]


async def test_a_security_mail_that_is_read_after_the_briefing(setting: Setting) -> None:
    setting.now += timedelta(hours=3)  # the model answers again at 10:59, after eight days off
    at = setting.now - timedelta(days=6, hours=12)
    mail = MailRecord("a", "Bank (b.example)", "b", "Alert", at, "security", "新登录")
    await setting.store.save_mail(setting.user, mail, [])
    for hours, shown in ((21, True), (24, False)):  # the next two briefings
        setting.now += timedelta(hours=hours, minutes=1)
        text = await compose(setting.store, setting.user, LA)
        assert ("新登录" in text) is shown


async def test_old_tables_are_in_the_briefing(
    setting: Setting, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("agenda_mcp.store.REVISION", "9999")
    setting.box.arrived["a"] = EARLY - timedelta(hours=20)
    await setting.worker.poll()
    assert setting.reader.read_keys == []  # nothing is paid for that cannot be saved
    assert "make agenda-setup" in await compose(setting.store, setting.user, LA)
    monkeypatch.undo()
    await setting.worker.poll()
    assert setting.reader.read_keys == ["a"]


async def test_the_invented_mails(tmp_path: Path) -> None:
    now = datetime.now(LA)
    count = samples.write(tmp_path, now)
    folder = Folder(tmp_path)
    keys = await folder.list(now - timedelta(days=2), now)
    assert len(keys) == count
    mails = {key.split("-", 2)[2]: await folder.fetch(key) for key in keys}
    assert mails["code.eml"].has_code and "482913" not in mails["code.eml"].body
    text = mails["interview.eml"].body
    assert "SECRET99" not in text and "138 1234" not in text and "下午 2:00-3:00" in text
    parcel = mails["parcel.eml"]
    assert "9400" not in parcel.subject + parcel.body and "9:00pm" in parcel.body
