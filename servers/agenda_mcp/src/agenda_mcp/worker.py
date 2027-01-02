"""``agenda-mcp-worker``: reads new mail from time to time and writes the briefing at eight.

It is a process of its own because an MCP server only runs while a client uses it, and because
only this process may have access to the mailbox (Plan.md §15.4, §15.7).
"""

from __future__ import annotations

import argparse
import asyncio
import logging
import os
import subprocess
import sys
import traceback
from collections.abc import Awaitable, Callable
from contextlib import suppress
from datetime import date, datetime, time, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import httpx2
import psycopg

from agenda_mcp import gmail_login, samples
from agenda_mcp.briefing import compose
from agenda_mcp.errors import MaybeApplied, NotApplied
from agenda_mcp.extract import ModelUnavailable, Permit, Reader, load_model_settings
from agenda_mcp.mail import Mail, Mailbox, MailboxError, open_mailbox
from agenda_mcp.store import Connection, MailRecord, Store
from agenda_mcp.times import day_start, load_timezone, parse_time

logger = logging.getLogger("agenda_mcp.worker")

TICK_S = 30.0
_MAX_CATCH_UP = timedelta(days=7)  # after the computer was off for long
_FAILURES_TO_STOP = 3  # one after the other: then it is the model, not the mail

Notify = Callable[[str], Awaitable[None]]


class Worker:
    def __init__(
        self,
        store: Store,
        user_id: str,
        zone: ZoneInfo,
        mailbox: Mailbox | None,
        reader: Reader | None,
        *,
        briefing_at: time = time(8),
        poll_every: timedelta = timedelta(minutes=30),
        requests_per_day: int = 200,
        notify: Notify | None = None,
    ):
        self._store = store
        self._user = user_id
        self._zone = zone
        self._mailbox = mailbox
        self._reader = reader
        self._briefing_at = briefing_at
        self._poll_every = poll_every
        self._requests_per_day = requests_per_day
        self._notify = notify
        self._next_poll: datetime | None = None
        self._unanswered: set[str] = set()
        self._briefed: date | None = None

    async def run(self) -> None:
        """Looks at the clock often instead of sleeping until eight: a computer that was asleep
        then writes the briefing when it wakes up."""
        while True:
            lock = await self._lock()
            if lock:
                try:
                    while True:
                        await lock.execute("SELECT 1")  # lost with the connection
                        await self.tick()
                        await asyncio.sleep(TICK_S)
                except psycopg.Error as error:
                    logger.warning("lost the database (%s)", type(error).__name__)
                finally:
                    with suppress(psycopg.Error):
                        await lock.close()
            await asyncio.sleep(TICK_S)

    async def _lock(self) -> Connection | None:
        """One worker per user: two would pay for each mail twice."""
        try:
            conn = await self._store.connect()
        except NotApplied as error:
            logger.warning("%s", error)
            return None
        try:
            await conn.set_autocommit(True)
            rows = await conn.execute(
                "SELECT pg_try_advisory_lock(hashtextextended('agenda-worker:' || %s, 0)) AS got",
                (self._user,),
            )
            row = await rows.fetchone()
            if row and row["got"]:
                return conn
            logger.warning("another worker is running for this user; waiting for it to stop")
        except psycopg.Error as error:
            logger.warning("the database reported an error (%s)", type(error).__name__)
        await conn.close()
        return None

    async def tick(self) -> None:
        try:
            now = self._store.clock()
            local = now.astimezone(self._zone)
            brief = local.time() >= self._briefing_at and self._briefed != local.date()
            if brief and await self._store.briefing(self._user, local.date()):
                self._briefed, brief = local.date(), False
            if brief or self._next_poll is None or now >= self._next_poll:
                self._next_poll = now + self._poll_every
                try:
                    await self.poll()
                except (NotApplied, MaybeApplied) as error:  # there can still be a briefing
                    logger.warning("mail was not read: %s", error)
            if brief:
                await self.brief()
                self._briefed = local.date()
        except (NotApplied, MaybeApplied) as error:
            logger.warning("not done: %s", error)  # the next tick tries again
        except Exception as error:  # its text could quote a mail
            logger.error("a defect: %s in %s", type(error).__name__, _place(error))

    async def poll(self) -> int:
        """Read what is new since yesterday morning, or since the last time if that is longer
        ago. How many suggestions there are because of it."""
        if not self._mailbox or not self._reader:
            return 0
        now = self._store.clock()
        checked_at, _ = await self._store.mail_state(self._user)
        yesterday = now.astimezone(self._zone).date() - timedelta(days=1)
        start = day_start(yesterday, self._zone)
        if checked_at:
            again = await self._store.oldest_to_retry(self._user) or start
            start = max(min(start, checked_at, again), now - _MAX_CATCH_UP)
        problem = None
        try:
            if not await self._store.is_current():  # a mail could not be saved, but costs tokens
                raise MailboxError("数据库的表不是最新的，请运行 make agenda-setup")
            found = await self._read(self._mailbox, self._reader, start, now)
        except (MailboxError, ModelUnavailable) as error:
            logger.warning("mail cannot be read: %s", error)
            problem = str(error)
        except (NotApplied, MaybeApplied):
            raise
        except Exception as error:  # its text could quote a mail
            logger.error("a defect: %s in %s", type(error).__name__, _place(error))
            problem = f"程序出错（{type(error).__name__}）"
        if problem:
            # The first time, remember where to go on. It would be yesterday again otherwise.
            await self._store.mail_checked(self._user, None if checked_at else start, problem)
            return 0
        await self._store.mail_checked(self._user, now)
        return found

    async def _read(self, mailbox: Mailbox, reader: Reader, start: datetime, end: datetime) -> int:
        keys = await mailbox.list(start, end)
        finished = await self._store.finished_mails(self._user, keys)
        new = [key for key in keys if key not in finished]
        # What got no answer the last time comes last, so that it cannot hold up the others.
        new.sort(key=lambda key: key in self._unanswered)
        suggested = 0
        unanswered: list[tuple[Mail, ModelUnavailable]] = []
        in_a_row, answers = 0, False
        for key in new:
            mail = await _fetch(mailbox, key, end)
            try:
                record, items = await reader.read(mail, end, self._permit())
            except ModelUnavailable as error:
                if error.for_all:
                    self._unanswered.add(key)  # it may have taken the last request
                    raise
                unanswered.append((mail, error))
                in_a_row += 1
                if in_a_row == _FAILURES_TO_STOP:
                    break
                continue
            except (NotApplied, MaybeApplied):  # the request could not be counted
                raise
            except Exception as error:
                logger.error("a defect: %s in %s", type(error).__name__, _place(error))
                record, items = _failed(mail, type(error).__name__), []
            else:
                if record.model:
                    in_a_row, answers = 0, True
            suggested += await self._store.save_mail(self._user, record, items)
        self._unanswered = {mail.key for mail, _ in unanswered}
        if answers:  # to other mails, so it was because of these: it counts as an attempt
            for mail, reason in unanswered:
                await self._store.save_mail(self._user, _failed(mail, str(reason)), [])
        if unanswered and (not answers or in_a_row == _FAILURES_TO_STOP):
            raise unanswered[-1][1]
        if new:
            logger.info("read %d mails, %d new suggestions", len(new), suggested)
        return suggested

    def _permit(self) -> Permit:
        """For one mail. It can take several requests, and one that fails may cost something too.

        It only begins if there is room for a second answer. Otherwise the same mail could take
        the last request again and again, and never be finished.
        """
        limit = self._requests_per_day
        first = True

        async def permit() -> None:
            nonlocal first
            most = max(limit - 1, 1) if first else limit
            first = False
            if not await self._store.take_model_request(self._user, most):
                raise ModelUnavailable(
                    f"24 小时内对模型的请求到了设定的上限（{limit} 次）", for_all=True
                )

        return permit

    async def brief(self) -> None:
        day = self._store.clock().astimezone(self._zone).date()
        text = await compose(self._store, self._user, self._zone)
        if await self._store.save_briefing(self._user, day, text):
            logger.info("the briefing of %s is ready", day)
            if self._notify:
                await self._notify(text)


async def _fetch(mailbox: Mailbox, key: str, now: datetime) -> Mail:
    try:
        return await mailbox.fetch(key)
    except MailboxError:
        raise
    except Exception as error:
        logger.error("a defect: %s in %s", type(error).__name__, _place(error))
        return Mail(key, "?", "?", "（无法读取的邮件）", now, "", unreadable=True)


def _failed(mail: Mail, reason: str) -> MailRecord:
    return MailRecord(
        mail.key,
        mail.sender,
        mail.sender_id,
        mail.subject,
        mail.received_at,
        status="failed",
        model="?",
        error=reason,
    )


def _place(error: Exception) -> str:
    last = traceback.extract_tb(error.__traceback__)[-1]
    return f"{Path(last.filename).name}:{last.lineno}"


async def notify_mac(text: str) -> None:
    """Without any content: a notification can show up on a locked screen."""
    script = 'display notification "在 Polaris 里问“今天的简报”，或运行 make agenda-briefing"'
    script += ' with title "今天的简报好了"'
    try:
        process = await asyncio.create_subprocess_exec(
            "osascript", "-e", script, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL
        )
        await process.wait()
    except OSError:
        logger.warning("there is no osascript here, so no notification")


def _whole(name: str, default: int, highest: int) -> int:
    value = os.environ.get(name) or str(default)
    if not (value.isascii() and value.isdigit() and 1 <= int(value) <= highest):
        raise ValueError(f"{name} must be a whole number from 1 to {highest}")
    return int(value)


async def _work(command: str) -> None:
    store = Store(os.environ.get("AGENDA_DATABASE_URL"))
    zone = load_timezone(os.environ.get("AGENDA_TIMEZONE"))
    user_id = os.environ.get("AGENDA_DEFAULT_USER")
    if not user_id:
        raise ValueError("AGENDA_DEFAULT_USER is required: whose mail and agenda it is")
    if command == "briefing":
        print(await compose(store, user_id, zone))
        return
    try:
        briefing_at = parse_time(os.environ.get("AGENDA_BRIEFING_TIME") or "08:00")
    except NotApplied:
        raise ValueError("AGENDA_BRIEFING_TIME must be a time as HH:MM") from None
    notify = os.environ.get("AGENDA_NOTIFY") or "off"
    if notify not in ("on", "off"):
        raise ValueError("AGENDA_NOTIFY must be on or off")
    async with httpx2.AsyncClient(timeout=120) as client:
        mailbox = open_mailbox(os.environ.get("AGENDA_MAILBOX"), client)
        reader = Reader(client, load_model_settings(), zone) if mailbox else None
        if command == "check":
            await samples.check(Reader(client, load_model_settings(), zone), zone)
            return
        worker = Worker(
            store,
            user_id,
            zone,
            mailbox,
            reader,
            briefing_at=briefing_at,
            poll_every=timedelta(minutes=_whole("AGENDA_POLL_MINUTES", 30, 1440)),
            requests_per_day=_whole("AGENDA_MAILS_PER_DAY", 200, 10_000),
            notify=notify_mac if notify == "on" else None,
        )
        if command == "once":
            if not mailbox:
                raise ValueError("AGENDA_MAILBOX is not set, so there is no mail to read")
            await worker.poll()
            print(await compose(store, user_id, zone))
            return
        logger.info("mail: %s; briefing at %s, %s", bool(mailbox), f"{briefing_at:%H:%M}", zone)
        await worker.run()


def main() -> int:
    parser = argparse.ArgumentParser(prog="agenda-mcp-worker")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("run", help="read mail from time to time and write the daily briefing")
    commands.add_parser("once", help="read new mail now and show how things are")
    commands.add_parser("briefing", help="show how things are, without reading mail")
    commands.add_parser("check", help="ask the model about invented mails and compare")
    invent = commands.add_parser("samples", help="write invented mails into a folder")
    invent.add_argument("folder", type=Path)
    login = commands.add_parser("gmail-login", help="let this computer read your Gmail")
    login.add_argument("client_file", type=Path, help="the JSON file of the OAuth client")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    logging.getLogger("httpx2").setLevel(logging.WARNING)
    try:
        if args.command == "samples":
            zone = load_timezone(os.environ.get("AGENDA_TIMEZONE"))
            count = samples.write(args.folder, datetime.now(zone))
            print(f"{count} invented mails are in {args.folder}")
        elif args.command == "gmail-login":
            gmail_login.login(args.client_file)
        else:
            asyncio.run(_work(args.command))
    except (ValueError, NotApplied, ModelUnavailable, gmail_login.LoginError) as error:
        print(f"agenda-mcp-worker: {error}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == "__main__":
    sys.exit(main())
