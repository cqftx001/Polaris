"""Finds what a skill can be learned from: runs of the user in which the same tools were used.

This part is SQL and needs no model, so it can look every minute. A run counts if

- it is a conversation that has succeeded, and its session is over or quiet by now, so that a
  correction by the user would be there;
- it has never read untrusted content. A skill counts as trusted from then on, so nothing that a
  document, a mail or a web page says may get into it, not even in the words of the model;
- at least two tool calls in it have worked. With less there is no procedure to write down.
"""

from __future__ import annotations

import json
from collections import defaultdict
from collections.abc import Collection, Sequence
from dataclasses import dataclass
from datetime import timedelta
from typing import Any
from uuid import UUID

from sqlalchemy import (
    ColumnElement,
    Integer,
    Interval,
    case,
    cast,
    exists,
    func,
    literal,
    or_,
    select,
)
from sqlalchemy.dialects.postgresql import aggregate_order_by
from sqlalchemy.dialects.postgresql import insert as upsert
from sqlalchemy.ext.asyncio import AsyncConnection, AsyncEngine

from polaris.core._base import DomainModel
from polaris.core.events import InvocationStatus, RunStatus
from polaris.core.profiles import CHAT
from polaris.db import (
    messages,
    runs,
    sessions,
    skill_scans,
    skill_uses,
    skill_versions,
    tool_invocations,
)
from polaris.skills.status import SkillStatus
from polaris.tools.registry import READ_MEMORY_TOOL, READ_TOOL, SEARCH_MEMORY_TOOL, SKILL_TOOL

MIN_RUNS = 3  # with the same tools, that no model has looked at yet
MIN_CALLS = 2
MAX_EXAMPLES = 6  # that a model gets to see
_WINDOW = timedelta(days=30)

# They say nothing about how a task is done.
_ASIDE = (
    SKILL_TOOL, READ_TOOL, SEARCH_MEMORY_TOOL, READ_MEMORY_TOOL, "remember", "forget"
)  # fmt: skip

_QUESTION_CHARS = 1_000
_ANSWER_CHARS = 1_000
_FOLLOW_UP_CHARS = 600
_ARGUMENTS_CHARS = 200
_MAX_STEPS = 8


@dataclass(frozen=True)
class Group:
    """Runs of one user with the same tools, the newest first."""

    user_id: str
    tools: frozenset[str]
    run_ids: tuple[UUID, ...]
    new: tuple[UUID, ...]  # those of them that make it worth a look


@dataclass(frozen=True)
class Example:
    run_id: UUID
    session_id: UUID
    question: str
    steps: tuple[tuple[str, str, bool], ...]  # tool, arguments, whether it worked
    answer: str
    follow_up: str  # what the user wrote next in the same conversation, maybe a correction

    def shown(self, number: int) -> dict[str, Any]:
        """For the model. Without ids."""
        return {
            "number": number,
            "user": _cut(self.question, _QUESTION_CHARS),
            "steps": [
                f"{tool} {_cut(arguments, _ARGUMENTS_CHARS)}{'' if worked else ' (failed)'}"
                for tool, arguments, worked in self.steps[:_MAX_STEPS]
            ],
            "answer": _cut(self.answer, _ANSWER_CHARS),
            "then_the_user_wrote": _cut(self.follow_up, _FOLLOW_UP_CHARS),
        }


class Counted(DomainModel):
    """The runs of the last 30 days with enough tool calls."""

    usable: int
    left_out: int  # because they have read untrusted content


class Material:
    def __init__(self, engine: AsyncEngine, idle_after: timedelta = timedelta(minutes=30)):
        self._engine = engine
        self._idle_after = idle_after

    async def due(self) -> list[Group]:
        """Groups with enough runs that no model has looked at."""
        steps = _calls().subquery()
        scan = exists().where(skill_scans.c.run_id == runs.c.id)
        scanned = scan.where(skill_scans.c.retry_at.is_(None))
        # Left out completely, also as an example: it may be the one that no model can read.
        waiting = scan.where(skill_scans.c.retry_at > func.now())
        # An active skill was used and the user had nothing to add: nothing to learn there.
        covered = (
            exists()
            .where(
                skill_uses.c.run_id == runs.c.id,
                tool_invocations.c.id == skill_uses.c.invocation_id,
                tool_invocations.c.status == InvocationStatus.SUCCEEDED,
                skill_versions.c.id == skill_uses.c.version_id,
                skill_versions.c.status == SkillStatus.ACTIVE,
            )
            .correlate(runs)
        ) & (func.coalesce(_next_question(runs.c.session_id, runs.c.input_msg_id), "") == "")
        query = (
            select(runs.c.id, runs.c.user_id, steps.c.tools, (~scanned & ~covered).label("new"))
            .join_from(runs, sessions, sessions.c.id == runs.c.session_id)
            .join(steps, steps.c.run_id == runs.c.id)
            .where(*_conversations(), ~runs.c.tainted, self._over(), ~waiting)
            .order_by(runs.c.user_id, runs.c.input_msg_id.desc())
        )
        async with self._engine.connect() as conn:
            rows = (await conn.execute(query)).all()
        found: dict[tuple[str, frozenset[str]], list[Any]] = defaultdict(list)
        for row in rows:
            found[row.user_id, frozenset(row.tools)].append(row)
        return [
            Group(user_id, tools, tuple(row.id for row in group), new)
            for (user_id, tools), group in found.items()
            if len(new := tuple(row.id for row in group if row.new)) >= MIN_RUNS
        ]

    async def examples(
        self,
        run_ids: Sequence[UUID],
        *,
        user_id: str,
        new: Collection[UUID] = (),
        limit: int = MAX_EXAMPLES,
    ) -> list[Example]:
        """The ``new`` ones come first, and among them those after which the user wrote something.
        The others fill up what is left. Only mark as scanned what is returned here: with more new
        ones than fit, the rest has its turn the next time."""
        if not run_ids:
            return []
        answers = messages.alias()
        answer = (
            select(answers.c.content_json["content"].astext)
            .where(answers.c.run_id == runs.c.id, answers.c.role == "assistant")
            .order_by(answers.c.id.desc())
            .limit(1)
        )
        follow_up = _next_question(runs.c.session_id, runs.c.input_msg_id)
        query = (
            select(
                runs.c.id,
                runs.c.session_id,
                messages.c.content_json["content"].astext.label("question"),
                func.coalesce(answer.scalar_subquery(), "").label("answer"),
                func.coalesce(follow_up, "").label("follow_up"),
            )
            .join_from(runs, messages, messages.c.id == runs.c.input_msg_id)
            # Checked again: whatever gets out of here can become part of a skill.
            .where(runs.c.id.in_(run_ids), runs.c.user_id == user_id, ~runs.c.tainted)
            .order_by(runs.c.input_msg_id.desc())
        )
        made = (
            select(
                tool_invocations.c.run_id,
                tool_invocations.c.tool_name,
                tool_invocations.c.args_json,
                tool_invocations.c.status,
            )
            .where(
                tool_invocations.c.run_id.in_(run_ids), tool_invocations.c.tool_name.not_in(_ASIDE)
            )
            .order_by(tool_invocations.c.step_no, tool_invocations.c.call_index)
        )
        async with self._engine.connect() as conn:
            rows = (await conn.execute(query)).all()
            calls = (await conn.execute(made)).all()
        steps: dict[UUID, list[tuple[str, str, bool]]] = defaultdict(list)
        for call in calls:
            arguments = json.dumps(call.args_json, ensure_ascii=False)
            worked = call.status == InvocationStatus.SUCCEEDED
            steps[call.run_id].append((call.tool_name, arguments, worked))
        found = [
            Example(
                row.id,
                row.session_id,
                row.question,
                tuple(steps[row.id]),
                row.answer,
                row.follow_up,
            )
            for row in rows
        ]
        return sorted(found, key=lambda e: (e.run_id not in new, not e.follow_up))[:limit]

    async def count(self, *, user_id: str) -> Counted:
        """So that the user can see why nothing was found."""
        steps = _calls().subquery()
        query = (
            select(
                func.count().filter(~runs.c.tainted).label("usable"),
                func.count().filter(runs.c.tainted).label("left_out"),
            )
            .join_from(runs, steps, steps.c.run_id == runs.c.id)
            .where(*_conversations(), runs.c.user_id == user_id)
        )
        async with self._engine.connect() as conn:
            row = (await conn.execute(query)).one()
        return Counted(usable=row.usable, left_out=row.left_out)

    def _over(self) -> ColumnElement[bool]:
        quiet = sessions.c.last_active_at <= func.now() - self._idle_after
        now = runs.alias()
        active = exists().where(
            now.c.session_id == sessions.c.id,
            now.c.parent_ref.is_(None),
            now.c.status.not_in([status for status in RunStatus if status.terminal]),
        )
        return or_(sessions.c.closed_at.is_not(None), quiet) & ~active


async def mark_scanned(conn: AsyncConnection, run_ids: Collection[UUID]) -> None:
    rows = [{"run_id": run_id} for run_id in run_ids]
    done = upsert(skill_scans).on_conflict_do_update(
        index_elements=[skill_scans.c.run_id], set_={"retry_at": None}
    )
    await conn.execute(done, rows)


def _days(count: ColumnElement[Any]) -> ColumnElement[timedelta]:
    return func.make_interval(0, 0, 0, cast(count, Integer), type_=Interval)


async def mark_failed(conn: AsyncConnection, run_ids: Collection[UUID]) -> None:
    """A model was asked about these and gave no usable answer. They have their turn again after a
    day, then after 2, 4 and so on, until they are too old. What was looked at before stays so."""
    rows = [{"run_id": run_id, "failures": 1} for run_id in run_ids]
    new = upsert(skill_scans).values(retry_at=func.now() + _days(literal(1)))
    again = new.on_conflict_do_update(
        index_elements=[skill_scans.c.run_id],
        set_={
            "failures": skill_scans.c.failures + 1,
            "retry_at": func.now() + _days(func.power(2, skill_scans.c.failures)),
        },
        where=skill_scans.c.retry_at.is_not(None),
    )
    await conn.execute(again, rows)


def _conversations() -> tuple[ColumnElement[bool], ...]:
    return (
        runs.c.profile == CHAT,
        runs.c.parent_ref.is_(None),
        runs.c.status == RunStatus.SUCCEEDED,
        runs.c.created_at > func.now() - _WINDOW,
    )


def _calls() -> Any:
    """For each run with enough of them, the tools whose calls have worked."""
    name = tool_invocations.c.tool_name
    return (
        select(
            tool_invocations.c.run_id, func.array_agg(aggregate_order_by(name, name)).label("tools")
        )
        .where(
            tool_invocations.c.status == InvocationStatus.SUCCEEDED,
            tool_invocations.c.tool_name.not_in(_ASIDE),
        )
        .group_by(tool_invocations.c.run_id)
        .having(func.count() >= MIN_CALLS)
    )


def _next_question(session_id: Any, after: Any) -> Any:
    """The next message of the user in this conversation. Empty if its run has read something
    untrusted, as it could be about that."""
    later, its_run = messages.alias(), runs.alias()
    said = later.c.content_json["content"].astext
    return (
        select(case((its_run.c.tainted, ""), else_=said))
        .join(its_run, its_run.c.id == later.c.run_id)
        .where(
            later.c.session_id == session_id,
            later.c.id > after,
            later.c.role == "user",
        )
        .order_by(later.c.id)
        .limit(1)
        .correlate(runs)
        .scalar_subquery()
    )


def _cut(text: str, limit: int) -> str:
    return text if len(text) <= limit else f"{text[:limit]} [...]"
