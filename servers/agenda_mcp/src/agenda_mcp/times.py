"""Dates as people say them, in the user's time zone. The database has points in time."""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from datetime import UTC, date, datetime, time, timedelta
from zoneinfo import ZoneInfo

from agenda_mcp.errors import NotApplied

MAX_DAYS = 62  # to look at in one call
WEEKDAYS = ("周一", "周二", "周三", "周四", "周五", "周六", "周日")
DEFAULT_LENGTH = timedelta(hours=1)  # of an event that does not say when it ends
DAY_STARTS, DAY_ENDS = time(9), time(21)  # where free time is looked for
_END_OF_DAY = time(23, 59)


def load_timezone(name: str | None) -> ZoneInfo:
    """``AGENDA_TIMEZONE``, or else the one of this computer."""
    if not name:
        link = os.path.realpath("/etc/localtime")
        name = link.split("zoneinfo/")[-1] if "zoneinfo/" in link else "UTC"
        name = re.sub(r"^(posix|right)/", "", name)
    try:
        return ZoneInfo(name)
    except (KeyError, ValueError, OSError):
        raise ValueError("AGENDA_TIMEZONE must be the name of a time zone") from None


@dataclass(frozen=True)
class Slot:
    starts_at: datetime | None = None
    ends_at: datetime | None = None
    all_day: bool = False


def parse_date(value: str) -> date:
    try:
        if re.fullmatch(r"\d{4}-\d\d-\d\d", value, re.ASCII):
            found = date.fromisoformat(value)
            if 2000 <= found.year < 2200:
                return found
    except ValueError:
        pass
    raise NotApplied("INVALID_ARGUMENTS", "A date must be a real one, as YYYY-MM-DD.")


def parse_time(value: str) -> time:
    try:
        if re.fullmatch(r"\d\d:\d\d", value, re.ASCII):
            return time.fromisoformat(value)
    except ValueError:
        pass
    raise NotApplied("INVALID_ARGUMENTS", "A time must be from 00:00 to 23:59, as HH:MM.")


def make_slot(
    kind: str, day: str | None, start: str | None, end: str | None, zone: ZoneInfo
) -> Slot:
    if day is None:
        if kind == "event" or start or end:
            raise NotApplied("INVALID_ARGUMENTS", "A date is needed.")
        return Slot()
    on = parse_date(day)
    if end and (kind == "todo" or not start):
        raise NotApplied("INVALID_ARGUMENTS", "Only an event with a time can have an end.")
    if not start:
        return Slot(at(on, time() if kind == "event" else _END_OF_DAY, zone), None, True)
    starts_at = at(on, parse_time(start), zone)
    if not end:
        return Slot(starts_at)
    ends_at = at(on, parse_time(end), zone)
    if ends_at <= starts_at:  # past midnight
        ends_at = at(on + timedelta(days=1), parse_time(end), zone)
    return Slot(starts_at, ends_at)


def at(day: date, clock: time, zone: ZoneInfo) -> datetime:
    return datetime.combine(day, clock, zone).astimezone(UTC)


def days(first: str | None, last: str | None, today: date, length: int) -> tuple[date, date]:
    """Both included. Without a ``last`` one it is ``length`` days."""
    begin = parse_date(first) if first else today
    end = parse_date(last) if last else begin + timedelta(days=length - 1)
    if not 0 <= (end - begin).days < MAX_DAYS:
        raise NotApplied("INVALID_ARGUMENTS", f"Ask for 1 to {MAX_DAYS} days.")
    return begin, end


def day_start(day: date, zone: ZoneInfo) -> datetime:
    return at(day, time(), zone)


def week_end(day: date) -> date:
    """The Sunday. At the weekend the one after, since the week to look at is the next."""
    return day + timedelta(days=6 - day.weekday() + (7 if day.weekday() >= 5 else 0))


def free_slots(
    busy: list[tuple[datetime, datetime]],
    first: date,
    last: date,
    now: datetime,
    length: timedelta,
    zone: ZoneInfo,
) -> list[dict[str, str]]:
    """Between DAY_STARTS and DAY_ENDS of each day, from now on."""
    found = []
    for offset in range((last - first).days + 1):
        day = first + timedelta(days=offset)
        begin, close = max(at(day, DAY_STARTS, zone), now), at(day, DAY_ENDS, zone)
        for start, end in [*sorted(busy), (close, close)]:
            until = min(start, close)
            if until - begin >= length:
                found.append(
                    {
                        "date": day.isoformat(),
                        "from": f"{begin.astimezone(zone):%H:%M}",
                        "to": f"{until.astimezone(zone):%H:%M}",
                    }
                )
            begin = max(begin, end)
    return found
