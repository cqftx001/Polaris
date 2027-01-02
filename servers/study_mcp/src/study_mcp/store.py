"""The tables, and the one write that must count exactly once (Plan.md §14.5).

Every query filters by the user. A call uses a connection of its own: calls are rare, and so
there is nothing to repair after the database was restarted.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
from collections.abc import AsyncGenerator, Callable
from contextlib import asynccontextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any
from uuid import UUID, uuid5

import psycopg
from psycopg.rows import DictRow, dict_row
from psycopg.types.json import Jsonb

from study_mcp import rules
from study_mcp.errors import MaybeApplied, NotApplied
from study_mcp.titles import title_key

# Never change it: ids of items and reviews are made from it.
STUDY_NS = UUID("5c2f6d0e-6a0b-4b53-9c55-0d6a3c1f7b21")
MAX_CANDIDATES = 10

# For one transaction, without its commit. No tool uses more than two, and the client waits 10
# seconds, so it normally gets a definite answer.
_WORK_WITHIN_S = 4.0
_OPTIONS = "-c search_path=study -c statement_timeout=3500 -c timezone=UTC"
_SETUP = "Run `make study-setup` in the Polaris repository."

Connection = psycopg.AsyncConnection[DictRow]


@dataclass(frozen=True)
class Item:
    knowledge_id: UUID
    title: str
    source_ref: str | None

    def view(self) -> dict[str, Any]:
        view = {"knowledge_id": str(self.knowledge_id), "title": self.title}
        return view | ({"source_ref": self.source_ref} if self.source_ref else {})


@dataclass(frozen=True)
class Event:
    """Something that counts once. The same id with another ``content`` is a conflict."""

    event_id: UUID
    source: str  # "quiz" or "self"
    score: float
    content: dict[str, Any]
    extra: dict[str, Any]  # for the result, which is kept with the event

    @property
    def payload_hash(self) -> str:
        payload = {"source": self.source, "score": self.score, **self.content}
        text = json.dumps(payload, sort_keys=True, ensure_ascii=False)
        return hashlib.sha256(text.encode()).hexdigest()


def new_item(user_id: str, title: str) -> Item:
    """For a title that nobody gave an id. The same title always gets the same one."""
    return Item(uuid5(STUDY_NS, f"{user_id}:{title_key(title)}"), title, None)


def driver_url(url: str) -> str:
    """Also accept the other usual forms."""
    scheme, rest = url.split("://", 1) if "://" in url else ("", url)
    usual = scheme in {"postgres", "postgresql+psycopg"}
    return f"postgresql://{rest}" if usual else url


def _now() -> datetime:
    return datetime.now(UTC)


class Store:
    def __init__(self, url: str | None, clock: Callable[[], datetime] = _now):
        self._url = url
        self._clock = clock

    @asynccontextmanager
    async def _transaction(self, *, write: bool = False) -> AsyncGenerator[Connection]:
        """Commits at the end if it is to write. ``NotApplied`` for every failure before that."""
        if not self._url:
            raise NotApplied("NOT_CONFIGURED", f"STUDY_DATABASE_URL is not set. {_SETUP}")
        conn: Connection | None = None
        try:
            async with asyncio.timeout(_WORK_WITHIN_S):  # not the commit: it must not be cut off
                conn = await self._connect(self._url)
                yield conn
            if write:
                await self._commit(conn)
        except TimeoutError:
            raise NotApplied("DATABASE_ERROR", "The database took too long.") from None
        except (psycopg.errors.UndefinedTable, psycopg.errors.InsufficientPrivilege):
            raise NotApplied("NOT_SET_UP", f"The study tables are missing. {_SETUP}") from None
        except psycopg.Error as error:
            message = f"The database reported an error ({type(error).__name__})."
            raise NotApplied("DATABASE_ERROR", message) from None
        finally:
            if conn:
                await conn.close()  # rolls back whatever is not committed

    async def _connect(self, url: str) -> Connection:
        try:
            return await psycopg.AsyncConnection.connect(
                driver_url(url), options=_OPTIONS, row_factory=dict_row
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

    async def record(self, user_id: str, item: Item, event: Event) -> dict[str, Any]:
        """Count the event, or return what it did when it was counted before."""
        async with self._transaction(write=True) as conn:
            return await self._record(conn, user_id, item, event)

    async def _record(
        self, conn: Connection, user_id: str, item: Item, event: Event
    ) -> dict[str, Any]:
        """Locks the item first and then the event, always, so there can be no deadlock.

        Everything written here is undone if the event turns out to be a conflict.
        """
        key = {"user": user_id, "id": item.knowledge_id}
        now = self._clock()
        await conn.execute(
            """INSERT INTO knowledge_items
                   (user_id, knowledge_id, title, title_key, source_ref, created_at)
               VALUES (%(user)s, %(id)s, %(title)s, %(title_key)s, %(source_ref)s, %(now)s)
               ON CONFLICT DO NOTHING""",
            {
                **key,
                "title": item.title,
                "title_key": title_key(item.title),
                "source_ref": item.source_ref,
                "now": now,
            },
        )
        # A placeholder to lock. If it is new, this is the first event of the item.
        new = await conn.execute(
            """INSERT INTO review_schedule
                   (user_id, knowledge_id, mastery, streak, next_review_at, updated_at)
               VALUES (%(user)s, %(id)s, 0, 0, %(now)s, %(now)s)
               ON CONFLICT DO NOTHING RETURNING 1""",
            {**key, "now": now},
        )
        old = None
        if await new.fetchone() is None:
            locked = await conn.execute(
                """SELECT mastery, streak FROM review_schedule
                   WHERE user_id = %(user)s AND knowledge_id = %(id)s FOR UPDATE""",
                key,
            )
            row = await locked.fetchone()
            assert row
            old = rules.Progress(row["mastery"], row["streak"])
        now = self._clock()  # waiting for the lock may have taken a while

        progress = rules.after(old, event.score)
        due = rules.next_review(progress.streak, now)
        result = {
            **event.extra,
            "knowledge_id": str(item.knowledge_id),
            "mastery": round(progress.mastery, 3),
            "streak": progress.streak,
            "next_review_at": due.isoformat(timespec="seconds"),
        }
        added = await conn.execute(
            """INSERT INTO mastery_events (user_id, event_id, knowledge_id, source, score,
                                           payload_hash, result_json, created_at)
               VALUES (%(user)s, %(event_id)s, %(id)s, %(source)s, %(score)s,
                       %(hash)s, %(result)s, %(now)s)
               ON CONFLICT DO NOTHING RETURNING 1""",
            {
                **key,
                "event_id": event.event_id,
                "source": event.source,
                "score": event.score,
                "hash": event.payload_hash,
                "result": Jsonb(result),
                "now": now,
            },
        )
        if await added.fetchone() is None:
            return await self._repeated(conn, user_id, event)
        await conn.execute(
            """UPDATE review_schedule
               SET mastery = %(mastery)s, streak = %(streak)s,
                   next_review_at = %(due)s, updated_at = %(now)s
               WHERE user_id = %(user)s AND knowledge_id = %(id)s""",
            {
                **key,
                "mastery": progress.mastery,
                "streak": progress.streak,
                "due": due,
                "now": now,
            },
        )
        return result

    async def _repeated(self, conn: Connection, user_id: str, event: Event) -> dict[str, Any]:
        found = await conn.execute(
            """SELECT payload_hash, result_json FROM mastery_events
               WHERE user_id = %s AND event_id = %s""",
            (user_id, event.event_id),
        )
        row = await found.fetchone()
        assert row
        result: dict[str, Any] = row["result_json"]
        if row["payload_hash"] != event.payload_hash:
            raise NotApplied(
                "IDEMPOTENCY_CONFLICT",
                "This was already recorded with other content. The first one stays.",
                recorded=result,
            )
        return result

    async def find(
        self, user_id: str, *, knowledge_id: UUID | None = None, title: str | None = None
    ) -> list[tuple[Item, dict[str, Any]]]:
        """By id, or else by title, each with its mastery.

        Several items can have the same title. One more than MAX_CANDIDATES: there are more.
        """
        now = self._clock()
        query = """SELECT i.knowledge_id, i.title, i.source_ref,
                          s.mastery, s.streak, s.next_review_at
                   FROM knowledge_items i JOIN review_schedule s USING (user_id, knowledge_id)
                   WHERE i.user_id = %s"""
        async with self._transaction() as conn:
            if knowledge_id:
                rows = await conn.execute(
                    f"{query} AND i.knowledge_id = %s", (user_id, knowledge_id)
                )
            else:
                rows = await conn.execute(
                    f"{query} AND i.title_key = %s ORDER BY i.created_at, i.knowledge_id LIMIT %s",
                    (user_id, title_key(title or ""), MAX_CANDIDATES + 1),
                )
            return [
                (
                    Item(row["knowledge_id"], row["title"], row["source_ref"]),
                    {
                        "mastery": round(row["mastery"], 3),
                        "streak": row["streak"],
                        "next_review_at": row["next_review_at"].isoformat(timespec="seconds"),
                        "due": row["next_review_at"] <= now,
                    },
                )
                for row in await rows.fetchall()
            ]

    async def due(self, user_id: str, limit: int) -> dict[str, Any]:
        """The most overdue first."""
        now = self._clock()
        async with self._transaction() as conn:
            counted = await conn.execute(
                """SELECT count(*) FILTER (WHERE next_review_at <= %(now)s) AS due,
                          count(*) AS items,
                          min(next_review_at) FILTER (WHERE next_review_at > %(now)s) AS next
                   FROM review_schedule WHERE user_id = %(user)s""",
                {"user": user_id, "now": now},
            )
            totals = await counted.fetchone()
            assert totals
            rows = await conn.execute(
                """SELECT i.knowledge_id, i.title, i.source_ref, s.mastery, s.next_review_at
                   FROM review_schedule s JOIN knowledge_items i USING (user_id, knowledge_id)
                   WHERE s.user_id = %s AND s.next_review_at <= %s
                   ORDER BY s.next_review_at, i.knowledge_id LIMIT %s""",
                (user_id, now, limit),
            )
            reviews = [
                {
                    **Item(row["knowledge_id"], row["title"], row["source_ref"]).view(),
                    "mastery": round(row["mastery"], 3),
                    "due_since": row["next_review_at"].isoformat(timespec="seconds"),
                }
                for row in await rows.fetchall()
            ]
        upcoming = totals["next"]
        return {
            "reviews": reviews,
            "due_in_total": totals["due"],
            "items_in_total": totals["items"],
            "next_review_at": upcoming.isoformat(timespec="seconds") if upcoming else None,
        }
