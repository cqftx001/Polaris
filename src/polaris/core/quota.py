"""The tokens that a user may use in a day (T7.5).

A ledger in PostgreSQL. Before a request goes to the model, ``Quota`` sets aside what it may take
at most, by an estimate. Afterwards it counts what the request has really taken instead:

    used + held + estimate <= limit     or the request is not sent
    held -> used                        when it has ended, however it ended

Work that the user has not asked for can have a ``share``. Then it only begins while

    used + held < share * limit

``token_days`` has the sums, one row per user and day. The check and the change are one UPDATE,
so requests at the same time cannot pass it together. ``model_calls`` has one row per request, so
a request is counted once, and the sums can be checked against it.

A process that dies leaves requests that nobody will count. The next one takes them as used in
full: the provider may have billed them, and nobody knows.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, date, datetime, time, timedelta, tzinfo
from decimal import Decimal
from uuid import UUID, uuid4

from sqlalchemy import Row, Text, func, insert, literal, select, update
from sqlalchemy.dialects.postgresql import insert as upsert
from sqlalchemy.ext.asyncio import AsyncConnection, AsyncEngine

from polaris.core._base import DomainModel
from polaris.core.budget import Pricing, TokenUsage
from polaris.db import model_calls, token_days
from polaris.model.types import CallPurpose, CallStatus, Payer, QuotaExceeded

logger = logging.getLogger(__name__)

# Long enough for a report and the thoughts before it. What an answer does not take is free again
# when it has ended, so this only matters for the last calls of a day.
MAX_OUTPUT_TOKENS = 16_000


@dataclass(frozen=True)
class QuotaOptions:
    daily_tokens: int | None = None  # for each user. None: they are only counted
    timezone: tzinfo | None = None  # where the day begins. None: the one of this computer
    # How long an answer can get if there are daily tokens, and what is set aside for it.
    output_tokens: int = MAX_OUTPUT_TOKENS


class DayUsage(DomainModel):
    day: date
    limit: int | None
    used: int
    held: int  # set aside for requests that have not ended
    by_purpose: dict[CallPurpose, int]  # of what is used
    cost_usd: Decimal | None  # None: no prices are configured
    resets_at: datetime


@dataclass(frozen=True)
class Standing:
    """Of the ledger at one moment. If it is the same later, no request has begun or ended."""

    day: date
    used: int
    held: int
    calls: int  # requests that were let through on this day, also those that took nothing


class Quota:
    def __init__(
        self,
        engine: AsyncEngine,
        options: QuotaOptions | None = None,
        pricing: Pricing | None = None,
        *,
        now: Callable[[], datetime] = lambda: datetime.now(UTC),
    ):
        self._engine = engine
        self._options = options or QuotaOptions()
        self._pricing = pricing
        self._now = now
        self._holder = uuid4()  # this process, to tell its requests from those of a dead one

    @property
    def holder(self) -> UUID:
        return self._holder

    @property
    def max_output_tokens(self) -> int | None:
        return self._options.output_tokens if self._options.daily_tokens is not None else None

    @property
    def limit(self) -> int | None:
        return self._options.daily_tokens

    @property
    def day(self) -> date:
        """Today, as the ledger counts it."""
        return self._today()

    def largest(self, share: float) -> int | None:
        """What a request with this ``Payer.share`` may take at most. One that keeps to it fits
        into each day on which it may begin: before that, less than the share is taken. With more,
        it would depend on what else the user does. None: no limit."""
        limit = self._options.daily_tokens
        if limit is None or share >= 1:
            return limit
        return limit - int(share * limit)

    async def reserve(
        self, id_: UUID, payer: Payer, model: str | None, expected: TokenUsage
    ) -> None:
        """Set them aside for a request that is about to be sent. Raises QuotaExceeded."""
        day, tokens = self._today(), expected.total
        mine = (token_days.c.user_id == payer.user_id) & (token_days.c.day == day)
        limit = self._options.daily_tokens
        change = update(token_days).where(mine).values(held=token_days.c.held + tokens)
        if limit is not None:
            taken = token_days.c.used + token_days.c.held
            change = change.where(taken + tokens <= limit)
            if payer.share < 1:
                change = change.where(taken < int(payer.share * limit))
        async with self._engine.begin() as conn:
            row = upsert(token_days).values(user_id=payer.user_id, day=day)
            await conn.execute(row.on_conflict_do_nothing())
            if (await conn.execute(change)).rowcount != 1:
                raise QuotaExceeded("the tokens of today that this call may take are used up")
            await conn.execute(
                insert(model_calls).values(
                    id=id_,
                    user_id=payer.user_id,
                    day=day,
                    purpose=payer.purpose,
                    run_id=payer.run_id,
                    model=model,
                    status=CallStatus.HELD,
                    reserved=tokens,
                    # Until it is known. If this process dies, the next one needs them for the cost.
                    input_tokens=expected.input_tokens,
                    output_tokens=expected.output_tokens,
                    holder=self._holder,
                )
            )

    async def settle(self, id_: UUID, usage: TokenUsage | None, *, estimated: bool) -> None:
        """Count what the request has taken, on the day on which it began. None: nothing.

        Harmless for a request that is not known, or counted already. If another process has
        given this one up for dead, its guess is replaced.
        """
        async with self._engine.begin() as conn:
            query = select(model_calls).where(model_calls.c.id == id_).with_for_update()
            call = (await conn.execute(query)).one_or_none()
            if call is None or call.status not in {CallStatus.HELD, CallStatus.LOST}:
                return
            await self._count(conn, call, usage, estimated)

    async def _count(
        self,
        conn: AsyncConnection,
        call: Row[tuple[object, ...]],
        usage: TokenUsage | None,
        estimated: bool,
    ) -> None:
        charged = usage.total if usage else 0
        held = call.reserved if call.status == CallStatus.HELD else 0
        await conn.execute(
            update(token_days)
            .where(token_days.c.user_id == call.user_id, token_days.c.day == call.day)
            .values(
                held=token_days.c.held - held,
                used=token_days.c.used - (call.charged or 0) + charged,
            )
        )
        await conn.execute(
            update(model_calls)
            .where(model_calls.c.id == call.id)
            .values(
                status=CallStatus.SETTLED if usage else CallStatus.RELEASED,
                input_tokens=usage.input_tokens if usage else None,
                output_tokens=usage.output_tokens if usage else None,
                charged=charged,
                estimated=estimated,
                cost_usd=self._pricing.cost(usage) if self._pricing and usage else None,
                settled_at=func.now(),
            )
        )

    async def give_up_lost(self) -> int:
        """A pool member keeps its holder advisory lock for the life of its connection.
        Only charge abandoned reservations. A late settlement can still correct the estimate.
        """
        cost = None
        if prices := self._pricing:
            cost = (
                prices.usd_per_million_input * model_calls.c.input_tokens
                + prices.usd_per_million_output * model_calls.c.output_tokens
            ) / 1_000_000
        lost = (
            update(model_calls)
            .where(
                model_calls.c.status == CallStatus.HELD,
                model_calls.c.holder != self._holder,
                func.pg_try_advisory_xact_lock(
                    func.hashtextextended(model_calls.c.holder.cast(Text), 71)
                ),
            )
            .values(
                status=CallStatus.LOST,
                charged=model_calls.c.reserved,
                estimated=True,
                cost_usd=cost,
                settled_at=func.now(),
            )
            .returning(model_calls.c.user_id, model_calls.c.day, model_calls.c.reserved)
            .cte("lost")
        )
        by_day = (
            select(
                lost.c.user_id,
                lost.c.day,
                func.sum(lost.c.reserved).label("tokens"),
                func.count().label("calls"),
            )
            .group_by(lost.c.user_id, lost.c.day)
            .cte("by_day")
        )
        change = (
            update(token_days)
            .where(token_days.c.user_id == by_day.c.user_id, token_days.c.day == by_day.c.day)
            .values(
                held=token_days.c.held - by_day.c.tokens,
                used=token_days.c.used + by_day.c.tokens,
            )
            .returning(by_day.c.calls)
        )
        async with self._engine.begin() as conn:
            calls = sum((await conn.execute(change)).scalars())
        if calls:
            logger.warning("%d model calls of a dead process count as used in full", calls)
        return calls

    async def standing(self, *, user_id: str) -> Standing:
        day = self._today()
        sums = token_days.c
        row = select(sums.used, sums.held).where(sums.user_id == user_id, sums.day == day)
        calls = select(func.count()).where(
            model_calls.c.user_id == user_id, model_calls.c.day == day
        )
        async with self._engine.connect() as conn:
            query = row.add_columns(calls.scalar_subquery())  # one statement, so they agree
            found = (await conn.execute(query)).one_or_none()
        return Standing(day, *found) if found else Standing(day, 0, 0, 0)

    async def today(self, *, user_id: str) -> DayUsage:
        day = self._today()
        sums = select(token_days.c.used, token_days.c.held).where(
            token_days.c.user_id == user_id, token_days.c.day == day
        )
        calls = (
            select(
                model_calls.c.purpose,
                func.sum(model_calls.c.charged).label("tokens"),
                func.coalesce(func.sum(model_calls.c.cost_usd), literal(0)).label("cost"),
            )
            .where(
                model_calls.c.user_id == user_id,
                model_calls.c.day == day,
                model_calls.c.charged > 0,
            )
            .group_by(model_calls.c.purpose)
        )
        async with self._engine.connect() as conn:
            await conn.execution_options(isolation_level="REPEATABLE READ")  # they must agree
            row = (await conn.execute(sums)).one_or_none()
            parts = (await conn.execute(calls)).all()
        return DayUsage(
            day=day,
            limit=self._options.daily_tokens,
            used=row.used if row else 0,
            held=row.held if row else 0,
            by_purpose={CallPurpose(part.purpose): int(part.tokens) for part in parts},
            cost_usd=sum((part.cost for part in parts), Decimal(0)) if self._pricing else None,
            resets_at=self._midnight_after(day),
        )

    def _today(self) -> date:
        return self._now().astimezone(self._options.timezone).date()

    def _midnight_after(self, day: date) -> datetime:
        midnight = datetime.combine(day + timedelta(days=1), time.min)
        zone = self._options.timezone
        return midnight.replace(tzinfo=zone) if zone else midnight.astimezone()
