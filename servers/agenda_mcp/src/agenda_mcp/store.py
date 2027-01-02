"""The tables. Every query filters by the user.

A call uses a connection of its own: calls are rare, and so there is nothing to repair after the
database was restarted. Writes of one user wait for each other, so that two calls at the same
time cannot both find a time free or an item missing.
"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncGenerator, Callable, Collection, Sequence
from contextlib import asynccontextmanager
from dataclasses import dataclass, replace
from datetime import UTC, date, datetime, timedelta
from typing import Any
from uuid import UUID, uuid4, uuid5

import psycopg
from psycopg.rows import DictRow, dict_row

from agenda_mcp.errors import MaybeApplied, NotApplied
from agenda_mcp.times import DEFAULT_LENGTH, Slot
from agenda_mcp.titles import title_key

MAX_ITEMS = 100  # of one answer
MAX_ATTEMPTS = 3  # to read one mail
# Never change it: ids of items are made from it.
_AGENDA_NS = UUID("0b8a2c1e-9d1f-4f0a-8e57-6c2b7f3d4a90")
# A suggestion that nobody looked at in time stays visible for a while.
_STALE_AFTER = timedelta(days=1)

# For one transaction, without its commit. The client waits 10 seconds, so it normally gets a
# definite answer.
_WORK_WITHIN_S = 4.0
_OPTIONS = "-c search_path=agenda -c statement_timeout=3500 -c timezone=UTC"
_SETUP = "Run `make agenda-setup` in the Polaris repository."

Connection = psycopg.AsyncConnection[DictRow]


@dataclass(frozen=True)
class Item:
    item_id: UUID
    kind: str  # "event" or "todo"
    title: str
    slot: Slot
    location: str | None = None
    status: str = "active"
    mail_key: str | None = None
    quote: str | None = None
    sender: str | None = None  # of the mail
    subject: str | None = None


@dataclass(frozen=True)
class Changes:
    """``None``: leave it as it is."""

    title: str | None = None
    slot: Callable[[Item], Slot] | None = None
    location: str | None = None
    status: str | None = None


@dataclass(frozen=True)
class MailRecord:
    """What is kept of a mail. Its text is not."""

    mail_key: str
    sender: str
    sender_id: str
    subject: str
    received_at: datetime
    category: str | None = None  # None: it could not be read
    summary: str | None = None
    status: str = "done"
    model: str | None = None
    input_tokens: int = 0
    output_tokens: int = 0
    error: str | None = None


REVISION = "0003"  # the last migration


def driver_url(url: str) -> str:
    """Also accept the other usual forms."""
    scheme, rest = url.split("://", 1) if "://" in url else ("", url)
    usual = scheme in {"postgres", "postgresql+psycopg"}
    return f"postgresql://{rest}" if usual else url


def now_utc() -> datetime:
    return datetime.now(UTC)


_ITEMS = """SELECT i.*, m.sender, m.subject
            FROM items i LEFT JOIN mails m USING (user_id, mail_key)
            WHERE i.user_id = %(user)s"""


def _item(row: DictRow) -> Item:
    return Item(
        row["item_id"],
        row["kind"],
        row["title"],
        Slot(row["starts_at"], row["ends_at"], row["all_day"]),
        row["location"],
        row["status"],
        row["mail_key"],
        row["quote"],
        row["sender"],
        row["subject"],
    )


class Store:
    def __init__(self, url: str | None, clock: Callable[[], datetime] = now_utc):
        self._url = url
        self.clock = clock

    @asynccontextmanager
    async def _transaction(self, *, writer: str | None = None) -> AsyncGenerator[Connection]:
        """Commits at the end if there is a ``writer``, the user whose data changes.

        ``NotApplied`` for every failure before that.
        """
        if not self._url:
            raise NotApplied("NOT_CONFIGURED", f"AGENDA_DATABASE_URL is not set. {_SETUP}")
        conn: Connection | None = None
        try:
            async with asyncio.timeout(_WORK_WITHIN_S):  # not the commit: it must not be cut off
                conn = await self.connect()
                if writer is not None:
                    await conn.execute(
                        "SELECT pg_advisory_xact_lock(hashtextextended('agenda:' || %s, 0))",
                        (writer,),
                    )
                yield conn
            if writer is not None:
                await self._commit(conn)
        except TimeoutError:
            raise NotApplied("DATABASE_ERROR", "The database took too long.") from None
        except (psycopg.errors.UndefinedTable, psycopg.errors.InsufficientPrivilege):
            raise NotApplied("NOT_SET_UP", f"The agenda tables are missing. {_SETUP}") from None
        except psycopg.Error as error:
            message = f"The database reported an error ({type(error).__name__})."
            raise NotApplied("DATABASE_ERROR", message) from None
        finally:
            if conn:
                await conn.close()  # rolls back whatever is not committed

    async def connect(self) -> Connection:
        try:
            return await psycopg.AsyncConnection.connect(
                driver_url(self._url or ""), options=_OPTIONS, row_factory=dict_row
            )
        except psycopg.Error as error:  # its text can quote the URL
            raise NotApplied(
                "DATABASE_UNAVAILABLE",
                f"Cannot connect to the database ({type(error).__name__}). Is it running? {_SETUP}",
            ) from None

    async def _commit(self, conn: Connection) -> None:
        try:
            await conn.commit()
        except psycopg.Error as error:
            raise MaybeApplied(type(error).__name__) from None

    # --- Items ---

    async def add(
        self, user_id: str, items: Sequence[Item], *, allow_conflict: bool = False
    ) -> list[tuple[Item, bool]]:
        """All of them or none. ``False``: there was the same active item already, or one with this
        id, whatever became of it. So a call that is repeated adds nothing: see ``id_in_run``."""
        now = self.clock()
        added = []
        async with self._transaction(writer=user_id) as conn:
            for item in items:
                same = await self._by_id(conn, user_id, item.item_id)
                if same := same or await self._same(conn, user_id, item):
                    added.append((same, False))
                    continue
                if not allow_conflict:
                    await self._check_free(conn, user_id, item)
                await self._insert(conn, user_id, item, now)
                added.append((item, True))
        return added

    async def _by_id(self, conn: Connection, user_id: str, item_id: UUID) -> Item | None:
        rows = await conn.execute(
            f"{_ITEMS} AND i.item_id = %(id)s", {"user": user_id, "id": item_id}
        )
        row = await rows.fetchone()
        return _item(row) if row else None

    async def _same(self, conn: Connection, user_id: str, item: Item) -> Item | None:
        rows = await conn.execute(
            f"""{_ITEMS} AND i.status = 'active' AND i.kind = %(kind)s AND i.title_key = %(key)s
                AND i.starts_at IS NOT DISTINCT FROM %(start)s LIMIT 1""",
            {
                "user": user_id,
                "kind": item.kind,
                "key": title_key(item.title),
                "start": item.slot.starts_at,
            },
        )
        row = await rows.fetchone()
        return _item(row) if row else None

    async def _insert(self, conn: Connection, user_id: str, item: Item, now: datetime) -> None:
        await conn.execute(
            """INSERT INTO items (user_id, item_id, kind, title, title_key, starts_at, ends_at,
                                  all_day, location, status, mail_key, quote, created_at,
                                  updated_at)
               VALUES (%(user)s, %(id)s, %(kind)s, %(title)s, %(key)s, %(start)s, %(end)s,
                       %(all_day)s, %(location)s, %(status)s, %(mail)s, %(quote)s, %(now)s,
                       %(now)s)""",
            {
                "user": user_id,
                "id": item.item_id,
                "kind": item.kind,
                "title": item.title,
                "key": title_key(item.title),
                "start": item.slot.starts_at,
                "end": item.slot.ends_at,
                "all_day": item.slot.all_day,
                "location": item.location,
                "status": item.status,
                "mail": item.mail_key,
                "quote": item.quote,
                "now": now,
            },
        )

    async def _check_free(self, conn: Connection, user_id: str, item: Item) -> None:
        if found := await self._overlapping(conn, user_id, item):
            raise NotApplied(
                "CONFLICT",
                f"Nothing was saved: {item.title!r} overlaps with something else. Tell the user, "
                "and only repeat the call with allow_conflict if they want both.",
                conflicts=found,
            )

    async def _overlapping(self, conn: Connection, user_id: str, item: Item) -> list[Item]:
        slot = item.slot
        if item.kind != "event" or slot.all_day or not slot.starts_at:
            return []
        rows = await conn.execute(
            f"""{_ITEMS} AND i.status = 'active' AND i.kind = 'event' AND NOT i.all_day
                AND i.item_id <> %(id)s AND i.starts_at < %(end)s
                AND coalesce(i.ends_at, i.starts_at + %(length)s) > %(start)s
                ORDER BY i.starts_at LIMIT 10""",
            {
                "user": user_id,
                "id": item.item_id,
                "start": slot.starts_at,
                "end": slot.ends_at or slot.starts_at + DEFAULT_LENGTH,
                "length": DEFAULT_LENGTH,
            },
        )
        return [_item(row) for row in await rows.fetchall()]

    async def _locked(self, conn: Connection, user_id: str, item_id: UUID, title: str) -> Item:
        """The title has to match: it is what the person who approves the call can see."""
        item = await self._by_id(conn, user_id, item_id)
        if not item:
            raise NotApplied("NOT_FOUND", "There is no item with this id.")
        if title_key(item.title) != title_key(title):
            raise NotApplied("OTHER_TITLE", "The item with this id has another title.")
        return item

    async def _write(self, conn: Connection, user_id: str, item: Item) -> None:
        await conn.execute(
            """UPDATE items SET title = %(title)s, title_key = %(key)s, starts_at = %(start)s,
                                ends_at = %(end)s, all_day = %(all_day)s,
                                location = %(location)s, status = %(status)s, updated_at = %(now)s
               WHERE user_id = %(user)s AND item_id = %(id)s""",
            {
                "user": user_id,
                "id": item.item_id,
                "title": item.title,
                "key": title_key(item.title),
                "start": item.slot.starts_at,
                "end": item.slot.ends_at,
                "all_day": item.slot.all_day,
                "location": item.location,
                "status": item.status,
                "now": self.clock(),
            },
        )

    async def update(
        self,
        user_id: str,
        item_id: UUID,
        title: str,
        changes: Changes,
        *,
        allow_conflict: bool = False,
    ) -> Item:
        async with self._transaction(writer=user_id) as conn:
            old = await self._locked(conn, user_id, item_id, title)
            if old.status in {"suggested", "dismissed"}:
                raise NotApplied(
                    "NOT_ACCEPTED", "This is only a suggestion. Use review_suggestion first."
                )
            new = replace(
                old,
                title=changes.title or old.title,
                slot=changes.slot(old) if changes.slot else old.slot,
                location=old.location if changes.location is None else changes.location or None,
                status=changes.status or old.status,
            )
            takes_time = new.slot != old.slot or old.status != "active"
            if new.status == "active" and takes_time and not allow_conflict:
                await self._check_free(conn, user_id, new)
            await self._write(conn, user_id, new)
            return new

    async def review(
        self,
        user_id: str,
        item_id: UUID,
        title: str,
        differs: Callable[[Item], str | None],
        accept: bool,
        *,
        allow_conflict: bool = False,
    ) -> Item:
        """The user's answer to a suggestion. The same answer twice is fine."""
        wanted = "active" if accept else "dismissed"
        async with self._transaction(writer=user_id) as conn:
            old = await self._locked(conn, user_id, item_id, title)
            if what := differs(old):
                raise NotApplied("NOT_AS_LISTED", f"The item with this id has another {what}.")
            if old.status == wanted:
                return old
            if old.status != "suggested":
                raise NotApplied("ALREADY_REVIEWED", f"This item is {old.status} already.")
            if accept and not allow_conflict:
                await self._check_free(conn, user_id, old)
            new = replace(old, status=wanted)
            await self._write(conn, user_id, new)
            return new

    async def between(
        self, user_id: str, start: datetime, end: datetime, *, finished: bool = False
    ) -> list[Item]:
        """What takes place or is due then, in this order. One more than MAX_ITEMS: there are
        more."""
        statuses = ["active", "done"] if finished else ["active"]
        return await self._select(
            user_id,
            """AND i.status = ANY(%(statuses)s) AND i.starts_at < %(end)s
               AND (i.starts_at >= %(start)s OR i.ends_at > %(start)s)""",
            statuses=statuses,
            start=start,
            end=end,
        )

    async def busy(
        self, user_id: str, start: datetime, end: datetime
    ) -> list[tuple[datetime, datetime]]:
        """When events take place then. All of them: a list that is cut would show free time where
        there is none."""
        async with self._transaction() as conn:
            rows = await conn.execute(
                """SELECT starts_at, coalesce(ends_at, starts_at + %(length)s) AS ends_at
                   FROM items
                   WHERE user_id = %(user)s AND status = 'active' AND kind = 'event'
                     AND NOT all_day AND starts_at < %(end)s
                     AND coalesce(ends_at, starts_at + %(length)s) > %(start)s
                   ORDER BY starts_at""",
                {"user": user_id, "start": start, "end": end, "length": DEFAULT_LENGTH},
            )
            return [(row["starts_at"], row["ends_at"]) for row in await rows.fetchall()]

    async def overdue(self, user_id: str) -> list[Item]:
        return await self._select(
            user_id,
            "AND i.status = 'active' AND i.kind = 'todo' AND i.starts_at < %(now)s",
            now=self.clock(),
        )

    async def undated(self, user_id: str) -> list[Item]:
        return await self._select(user_id, "AND i.status = 'active' AND i.starts_at IS NULL")

    async def suggestions(self, user_id: str) -> list[Item]:
        return await self._select(
            user_id,
            """AND i.status = 'suggested'
               AND (i.starts_at IS NULL OR i.starts_at > %(since)s)""",
            since=self.clock() - _STALE_AFTER,
        )

    async def _select(self, user_id: str, condition: str, **values: Any) -> list[Item]:
        async with self._transaction() as conn:
            rows = await conn.execute(
                f"""{_ITEMS} {condition}
                    ORDER BY i.starts_at, i.created_at, i.item_id LIMIT {MAX_ITEMS + 1}""",
                {"user": user_id, **values},
            )
            return [_item(row) for row in await rows.fetchall()]

    # --- Mail ---

    async def finished_mails(self, user_id: str, keys: Collection[str]) -> set[str]:
        """Those that need no more work."""
        async with self._transaction() as conn:
            rows = await conn.execute(
                """SELECT mail_key FROM mails WHERE user_id = %s AND mail_key = ANY(%s)
                   AND (status = 'done' OR attempts >= %s)""",
                (user_id, list(keys), MAX_ATTEMPTS),
            )
            return {row["mail_key"] for row in await rows.fetchall()}

    async def take_model_request(self, user_id: str, limit: int) -> bool:
        """Counts a request to the model before it is sent, whatever comes of it. False, and not
        counted: there were ``limit`` in the last 24 hours."""
        now = self.clock()
        async with self._transaction(writer=user_id) as conn:
            taken = await conn.execute(
                """INSERT INTO model_requests (user_id, sent_at)
                   SELECT %(user)s, %(now)s
                   WHERE (SELECT count(*) FROM model_requests
                          WHERE user_id = %(user)s AND sent_at > %(since)s) < %(limit)s
                   RETURNING 1""",
                {
                    "user": user_id,
                    "now": now,
                    "since": now - timedelta(days=1),
                    "limit": limit,
                },
            )
            return await taken.fetchone() is not None

    async def save_mail(self, user_id: str, mail: MailRecord, items: Sequence[Item]) -> int:
        """The mail and what is suggested because of it, together. How many are new."""
        now = self.clock()
        new = 0
        async with self._transaction(writer=user_id) as conn:
            saved = await conn.execute(
                """INSERT INTO mails (user_id, mail_key, sender, sender_id, subject,
                                      received_at, category, summary, status, attempts, model,
                                      input_tokens, output_tokens, error, updated_at)
                   VALUES (%(user)s, %(key)s, %(sender)s, %(sender_id)s, %(subject)s, %(received)s,
                           %(category)s, %(summary)s, %(status)s, 1, %(model)s, %(input)s,
                           %(output)s, %(error)s, %(now)s)
                   ON CONFLICT (user_id, mail_key) DO UPDATE
                   SET sender = excluded.sender, sender_id = excluded.sender_id,
                       subject = excluded.subject, received_at = excluded.received_at,
                       category = excluded.category, summary = excluded.summary,
                       status = excluded.status, attempts = mails.attempts + 1,
                       model = excluded.model, error = excluded.error,
                       input_tokens = mails.input_tokens + excluded.input_tokens,
                       output_tokens = mails.output_tokens + excluded.output_tokens,
                       updated_at = excluded.updated_at
                   WHERE mails.status = 'failed'
                   RETURNING 1""",
                {
                    "user": user_id,
                    "key": mail.mail_key,
                    "sender": mail.sender,
                    "sender_id": mail.sender_id,
                    "subject": mail.subject,
                    "received": mail.received_at,
                    "category": mail.category,
                    "summary": mail.summary,
                    "status": mail.status,
                    "model": mail.model,
                    "input": mail.input_tokens,
                    "output": mail.output_tokens,
                    "error": mail.error,
                    "now": now,
                },
            )
            if await saved.fetchone() is None:  # done before
                return 0
            for item in items:
                if not await self._known(conn, user_id, item, mail.sender_id):
                    await self._insert(conn, user_id, item, now)
                    new += 1
        return new

    async def _known(self, conn: Connection, user_id: str, item: Item, sender_id: str) -> bool:
        """The same thing from an earlier mail or from the user, whatever became of it.

        A reminder must not bring back what the user dismissed. A model does not always choose
        the same title, so for an event the same sender and time are enough. Not for a todo: a
        sender can set two deadlines for the same time.
        """
        rows = await conn.execute(
            """SELECT 1 FROM items i LEFT JOIN mails m USING (user_id, mail_key)
               WHERE i.user_id = %(user)s AND i.kind = %(kind)s
                 AND i.starts_at IS NOT DISTINCT FROM %(start)s
                 AND (i.title_key = %(key)s
                      OR (m.sender_id = %(sender_id)s AND i.kind = 'event' AND NOT i.all_day
                          AND i.mail_key <> %(mail)s))
               LIMIT 1""",
            {
                "user": user_id,
                "kind": item.kind,
                "start": item.slot.starts_at,
                "key": title_key(item.title),
                "sender_id": sender_id,
                "mail": item.mail_key,
            },
        )
        return await rows.fetchone() is not None

    async def mails_between(
        self, user_id: str, start: datetime, end: datetime, category: str | None = None
    ) -> list[tuple[MailRecord, list[Item]]]:
        """One more than MAX_ITEMS: there are more."""
        async with self._transaction() as conn:
            values = {"user": user_id, "start": start, "end": end, "category": category}
            of_that_time = "received_at >= %(start)s AND received_at < %(end)s"
            rows = await conn.execute(
                f"""SELECT * FROM mails WHERE user_id = %(user)s AND {of_that_time}
                    AND (%(category)s::text IS NULL OR category = %(category)s)
                    ORDER BY received_at, mail_key LIMIT {MAX_ITEMS + 1}""",
                values,
            )
            mails = await rows.fetchall()
            rows = await conn.execute(
                f"{_ITEMS} AND m.{of_that_time.replace('AND ', 'AND m.')} ORDER BY i.starts_at",
                values,
            )
            items = [_item(row) for row in await rows.fetchall()]
        return [
            (
                MailRecord(**{name: row[name] for name in MailRecord.__dataclass_fields__}),
                [item for item in items if item.mail_key == row["mail_key"]],
            )
            for row in mails
        ]

    async def security_mails(self, user_id: str, since: datetime, limit: int) -> list[MailRecord]:
        """What arrived or was read since then, the newest first. After a break the worker reads
        mail that is up to a week old, and the next briefing is up to a day later still: so there
        is no limit to its age here."""
        async with self._transaction() as conn:
            rows = await conn.execute(
                """SELECT * FROM mails WHERE user_id = %(user)s AND category = 'security'
                     AND (received_at >= %(since)s OR updated_at >= %(since)s)
                   ORDER BY received_at DESC, mail_key LIMIT %(limit)s""",
                {"user": user_id, "since": since, "limit": limit},
            )
            return [
                MailRecord(**{name: row[name] for name in MailRecord.__dataclass_fields__})
                for row in await rows.fetchall()
            ]

    async def is_current(self) -> bool:
        """Are the tables those that this code needs?"""
        async with self._transaction() as conn:
            rows = await conn.execute("SELECT version_num FROM alembic_version")
            row = await rows.fetchone()
            return row is not None and row["version_num"] == REVISION

    async def oldest_to_retry(self, user_id: str) -> datetime | None:
        async with self._transaction() as conn:
            rows = await conn.execute(
                """SELECT min(received_at) AS at FROM mails
                   WHERE user_id = %s AND status = 'failed' AND attempts < %s""",
                (user_id, MAX_ATTEMPTS),
            )
            row = await rows.fetchone()
            return row["at"] if row else None

    async def troubled_mails(self, user_id: str, since: datetime) -> list[str]:
        """The subjects of what could not be read, or not all of it, whenever it arrived."""
        async with self._transaction() as conn:
            rows = await conn.execute(
                """SELECT subject FROM mails
                   WHERE user_id = %s AND updated_at >= %s AND error IS NOT NULL
                   ORDER BY received_at LIMIT 11""",
                (user_id, since),
            )
            return [row["subject"] for row in await rows.fetchall()]

    async def mail_checked(
        self, user_id: str, until: datetime | None, error: str | None = None
    ) -> None:
        """All mail before ``until`` is dealt with. ``None``: as far as before."""
        async with self._transaction(writer=user_id) as conn:
            await conn.execute(
                """INSERT INTO mail_checks (user_id, checked_at, error)
                   VALUES (%(user)s, %(at)s, %(error)s)
                   ON CONFLICT (user_id) DO UPDATE
                   SET checked_at = coalesce(excluded.checked_at, mail_checks.checked_at),
                       error = excluded.error""",
                {"user": user_id, "at": until, "error": error},
            )

    async def mail_state(self, user_id: str) -> tuple[datetime | None, str | None]:
        """Until when all mail is read, and what has been the problem since then."""
        async with self._transaction() as conn:
            rows = await conn.execute(
                "SELECT checked_at, error FROM mail_checks WHERE user_id = %s", (user_id,)
            )
            row = await rows.fetchone()
            return (row["checked_at"], row["error"]) if row else (None, None)

    # --- Briefings ---

    async def save_briefing(self, user_id: str, day: date, body: str) -> bool:
        """False if that day has one."""
        async with self._transaction(writer=user_id) as conn:
            rows = await conn.execute(
                """INSERT INTO briefings (user_id, day, body, created_at)
                   VALUES (%s, %s, %s, %s) ON CONFLICT DO NOTHING RETURNING 1""",
                (user_id, day, body, self.clock()),
            )
            return await rows.fetchone() is not None

    async def briefing(self, user_id: str, day: date) -> str | None:
        async with self._transaction() as conn:
            rows = await conn.execute(
                "SELECT body FROM briefings WHERE user_id = %s AND day = %s", (user_id, day)
            )
            row = await rows.fetchone()
            return str(row["body"]) if row else None


def new_id() -> UUID:
    return uuid4()


def id_in_run(run_id: str, kind: str, title: str, slot: Slot, location: str | None) -> UUID:
    """The same for the same item within one run, so that it is added once even if it was finished
    or cancelled in between. In another run the user may want it once more."""
    times = [at.astimezone(UTC).isoformat() if at else "" for at in (slot.starts_at, slot.ends_at)]
    parts = (run_id, kind, *times, str(slot.all_day), location or "", title_key(title))
    return uuid5(_AGENDA_NS, "\n".join(parts))
