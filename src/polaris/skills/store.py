"""The versions of the skills that were learned, and what became of them.

The text of a version never changes. An improvement is another version, and to go back means to
enable an older one again. Only ``decide`` makes a version active, and only the user calls it.

Every method takes the ``user_id``, except for those of the background work.
"""

from __future__ import annotations

import logging
from collections import defaultdict
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass
from datetime import date, timedelta
from enum import StrEnum
from typing import Any
from uuid import UUID, uuid4

from pydantic import AwareDatetime
from sqlalchemy import Integer, RowMapping, func, insert, literal, select, update
from sqlalchemy.dialects.postgresql import JSONB, distinct_on
from sqlalchemy.dialects.postgresql import insert as upsert
from sqlalchemy.ext.asyncio import AsyncEngine

from polaris.core._base import DomainModel
from polaris.core.budget import BudgetUsage
from polaris.core.events import InvocationStatus, RunStatus
from polaris.core.loop import OUT_OF_DAILY_TOKENS
from polaris.db import messages, model_calls, runs, skill_uses, skill_versions, tool_invocations
from polaris.ext.skills import MAX_INDEX_CHARS, Skill
from polaris.model.types import CallStatus
from polaris.skills.material import mark_failed, mark_scanned
from polaris.skills.status import Problem, SkillStatus
from polaris.tools.registry import ToolContext

logger = logging.getLogger(__name__)

MAX_LISTED = 100  # of those that nobody has to decide about
MAX_WAITING = 3  # drafts that the user has not decided about. No new ones until they do
_LATEST = 10  # runs that say whether a skill still works
_ENOUGH = 5
_WORKS = 0.6


class SkillNotFound(LookupError):
    pass


class SkillConflict(RuntimeError):
    """``code``: conflict, name_taken or too_many_skills."""

    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code


class Decision(StrEnum):
    ENABLE = "enable"  # a draft, or an older version again
    REJECT = "reject"  # a draft
    DISABLE = "disable"


_OPEN = (SkillStatus.TESTING, SkillStatus.READY, SkillStatus.ACTIVE)
# A use is stored before its call ends, so the call can still fail.
_WORKED = (tool_invocations.c.id == skill_uses.c.invocation_id) & (
    tool_invocations.c.status == InvocationStatus.SUCCEEDED
)
_FROM = {
    Decision.ENABLE: {SkillStatus.READY, SkillStatus.INACTIVE},
    Decision.REJECT: {SkillStatus.READY},
    Decision.DISABLE: {SkillStatus.ACTIVE},
}
_TO = {
    Decision.ENABLE: SkillStatus.ACTIVE,
    Decision.REJECT: SkillStatus.REJECTED,
    Decision.DISABLE: SkillStatus.INACTIVE,
}


class Task(DomainModel):
    """Something to try a draft with."""

    question: str
    expect: tuple[str, ...]  # what a good answer has, by which it is graded


class Result(DomainModel):
    """What came of a task, with or without the draft."""

    run_id: UUID
    status: RunStatus
    reason: str | None
    # One for each expectation. Empty if the run has not succeeded. None: it says nothing about the
    # skill, e.g. as the model service was down, or the grade could not be used.
    met: tuple[bool, ...] | None
    loaded: bool  # the model has loaded the draft
    tokens: int
    steps: int

    @property
    def passed(self) -> bool | None:
        return None if self.met is None else bool(self.met) and all(self.met)


class Arm(StrEnum):
    """The two sides of a trial."""

    WITHOUT = "without"
    WITH = "with"


def parent_ref(version_id: UUID, arm: Arm) -> str:
    """Of the runs of a trial."""
    return f"skill:{version_id}:{arm}"


class Conditions(DomainModel):
    """What stays the same for all runs of a trial, or their results could not be compared."""

    skills: tuple[UUID, ...]  # the learned versions that both sides have, with the base of a draft
    left_out: tuple[UUID, ...] = ()  # active ones that neither side has: no room beside the draft
    setup: str  # a hash of what the server gives them, see ``skills.trial.setup_of``
    round: int = 0  # how often the trial has begun again, as the setup was another one


class Source(DomainModel):
    """A run that the skill was learned from."""

    run_id: UUID
    session_id: UUID
    question: str


class Uses(DomainModel):
    """Conversations that have loaded this version."""

    runs: int = 0
    succeeded: int = 0
    failed: int = 0
    other: int = 0  # not ended, stopped by the user, or out of daily tokens
    tokens: int | None = None  # of a run that has succeeded, on average
    warning: bool = False  # it often fails lately


class SkillVersion(DomainModel):
    id: UUID
    user_id: str
    name: str
    description: str
    text: str
    version: int | None
    status: SkillStatus
    reason: Problem | None
    base_id: UUID | None
    tools: tuple[str, ...]
    source_run_ids: tuple[UUID, ...]
    tasks: tuple[Task, ...] | None
    results: dict[str, Result]  # by number of the task and arm, see ``skills.trial``
    conditions: Conditions | None = None  # None: not tried yet, or before these were stored
    created_at: AwareDatetime
    decided_at: AwareDatetime | None
    activated_at: AwareDatetime | None

    @property
    def compared_with(self) -> set[UUID]:
        """The versions that its trial is about, besides itself, and those that it had to leave
        out."""
        fixed = self.conditions
        others = (*fixed.skills, *fixed.left_out) if fixed else ()
        return {*others, *([self.base_id] if self.base_id else [])}

    @property
    def skill(self) -> Skill:
        return Skill(self.name, self.description, self.text)


@dataclass(frozen=True)
class Draft:
    name: str
    description: str
    text: str
    tools: tuple[str, ...]
    source_run_ids: tuple[UUID, ...]
    base_id: UUID | None = None


class SkillStore:
    def __init__(self, engine: AsyncEngine):
        self._engine = engine

    # --- for the background work ---

    async def add(
        self,
        draft: Draft | None,
        scanned: Collection[UUID],
        *,
        user_id: str,
        problem: Problem | None = None,
    ) -> UUID | None:
        """Store what came of looking at these runs, together with the mark that it is done."""
        id_ = uuid4() if draft else None
        async with self._engine.begin() as conn:
            await mark_scanned(conn, scanned)
            if draft:
                await conn.execute(
                    insert(skill_versions).values(
                        id=id_,
                        user_id=user_id,
                        name=draft.name,
                        description=draft.description,
                        text=draft.text,
                        status=SkillStatus.DISCARDED if problem else SkillStatus.TESTING,
                        reason=problem,
                        base_id=draft.base_id,
                        tools=list(draft.tools),
                        source_run_ids=list(draft.source_run_ids),
                    )
                )
        return id_

    async def look_failed(self, run_ids: Collection[UUID]) -> None:
        """No model could say whether there is something to learn from these runs."""
        async with self._engine.begin() as conn:
            await mark_failed(conn, run_ids)

    async def in_trial(self) -> list[SkillVersion]:
        """Of all users, the oldest first."""
        testing = skill_versions.c.status == SkillStatus.TESTING
        query = select(skill_versions).where(testing).order_by(skill_versions.c.created_at)
        async with self._engine.connect() as conn:
            return [_version(row) for row in (await conn.execute(query)).mappings()]

    async def save_tasks(
        self, id_: UUID, tasks: Sequence[Task], conditions: Conditions, day: date | None
    ) -> None:
        """The trial begins, or begins again: there are no results yet. ``day``: on which the tasks
        were made. None: they are the same again, which is no progress."""
        await self._change(
            id_,
            tasks_json=[task.model_dump(mode="json") for task in tasks],
            conditions_json=conditions.model_dump(mode="json"),
            results_json={},
            **_progress(day),
        )

    async def save_result(self, id_: UUID, key: str, result: Result, day: date) -> None:
        added = skill_versions.c.results_json.op("||")(
            literal({key: result.model_dump(mode="json")}, JSONB)
        )
        await self._change(id_, results_json=added, **_progress(day))

    async def stalled(self, id_: UUID, day: date) -> int:
        """There are no tokens left on this day for the next request of its trial. Returns for how
        many days in a row, up to this one, that was so and the trial got no further: 0 if it did
        on this day.

        Tasks and results say themselves when they were stored. The steps of the runs are counted
        here, so it does not matter who has seen them, or whether the server stopped after that."""
        own = skill_versions.c.id == id_
        mine = runs.c.parent_ref.in_([parent_ref(id_, arm) for arm in Arm])
        counted = select(func.sum(runs.c.usage_json["steps"].astext.cast(Integer))).where(mine)
        async with self._engine.begin() as conn:
            query = select(
                skill_versions.c.user_id,
                skill_versions.c.stalled_on,
                skill_versions.c.progressed_on,
                skill_versions.c.steps_seen,
            )
            before = (await conn.execute(query.where(own).with_for_update())).one()
            steps = (await conn.execute(counted)).scalar_one() or 0
            progressed = before.progressed_on
            if steps > before.steps_seen:
                last = select(func.max(model_calls.c.day)).where(
                    model_calls.c.user_id == before.user_id,
                    model_calls.c.run_id.in_(select(runs.c.id).where(mine)),
                    model_calls.c.status == CallStatus.SETTLED,
                )
                found = (await conn.execute(last)).scalar_one() or day
                progressed = max(progressed or found, found)
            stalled = {day, *before.stalled_on}
            row: list[date] = []
            while day in stalled and (progressed is None or day > progressed):
                row.insert(0, day)
                day -= timedelta(days=1)
            new = {"stalled_on": row, "progressed_on": progressed, "steps_seen": steps}
            if any(getattr(before, name) != value for name, value in new.items()):
                await conn.execute(update(skill_versions).where(own).values(new))
        return len(row)

    async def open_trials(self, id_: UUID) -> list[UUID]:
        """The runs of its trial that have not ended."""
        query = select(runs.c.id).where(
            runs.c.parent_ref.in_([parent_ref(id_, arm) for arm in Arm]),
            runs.c.status.not_in([status for status in RunStatus if status.terminal]),
        )
        async with self._engine.connect() as conn:
            return list((await conn.execute(query)).scalars())

    async def finish_trial(self, id_: UUID, problem: Problem | None = None) -> None:
        status = SkillStatus.DISCARDED if problem else SkillStatus.READY
        await self._change(id_, status=status, reason=problem)

    async def _change(self, id_: UUID, **values: Any) -> None:
        change = update(skill_versions).where(
            skill_versions.c.id == id_, skill_versions.c.status == SkillStatus.TESTING
        )
        async with self._engine.begin() as conn:
            await conn.execute(change.values(**values))

    # --- for runs ---

    async def get(self, id_: UUID, *, user_id: str) -> SkillVersion:
        own = (skill_versions.c.id == id_, skill_versions.c.user_id == user_id)
        async with self._engine.connect() as conn:
            row = (await conn.execute(select(skill_versions).where(*own))).mappings().first()
        if row is None:
            raise SkillNotFound(f"skill version {id_} does not exist")
        return _version(row)

    async def by_id(self, ids: Collection[UUID], *, user_id: str) -> dict[UUID, SkillVersion]:
        """Whatever their status is. The text of a version never changes."""
        own = (skill_versions.c.id.in_(ids), skill_versions.c.user_id == user_id)
        async with self._engine.connect() as conn:
            rows = (await conn.execute(select(skill_versions).where(*own))).mappings().all()
        return {row["id"]: _version(row) for row in rows}

    async def with_status(self, *statuses: SkillStatus, user_id: str) -> list[SkillVersion]:
        """By name."""
        query = (
            select(skill_versions)
            .where(skill_versions.c.user_id == user_id, skill_versions.c.status.in_(statuses))
            .order_by(skill_versions.c.name, skill_versions.c.created_at)
        )
        async with self._engine.connect() as conn:
            return [_version(row) for row in (await conn.execute(query)).mappings()]

    async def used(self, version_id: UUID, ctx: ToolContext) -> None:
        """Repeating this for the same call, after a crash, counts once: for the version whose
        text it gives then."""
        row = {
            "invocation_id": ctx.invocation_id,
            "run_id": ctx.run_id,
            "version_id": version_id,
        }
        async with self._engine.begin() as conn:
            await conn.execute(
                upsert(skill_uses)
                .values(row)
                .on_conflict_do_update(
                    index_elements=[skill_uses.c.invocation_id], set_={"version_id": version_id}
                )
            )

    async def loaded_in(self, run_ids: Collection[UUID]) -> set[UUID]:
        """The versions that these runs have loaded."""
        query = (
            select(skill_uses.c.version_id)
            .join(tool_invocations, _WORKED)
            .where(skill_uses.c.run_id.in_(run_ids))
        )
        async with self._engine.connect() as conn:
            return set((await conn.execute(query)).scalars())

    async def withdrawn(self, session_id: UUID, current: Collection[UUID]) -> dict[UUID, str]:
        """The calls in this conversation that have loaded a version which is not one of the
        ``current`` ones, with the name of the skill. Not a call that was cut off by a crash: the
        model has never got its text, and when it is repeated, it gives the present one."""
        query = (
            select(skill_uses.c.invocation_id, skill_versions.c.name)
            .join_from(skill_uses, runs, runs.c.id == skill_uses.c.run_id)
            .join(tool_invocations, _WORKED)
            .join(skill_versions, skill_versions.c.id == skill_uses.c.version_id)
            .where(runs.c.session_id == session_id, skill_versions.c.id.not_in(current))
        )
        async with self._engine.connect() as conn:
            return {id_: name for id_, name in await conn.execute(query)}

    # --- for the user ---

    async def list_all(self, *, user_id: str) -> list[SkillVersion]:
        """The newest first. All that the user can still do something about, and the versions that
        these are to improve. Of the others ``MAX_LISTED``, and rather those that were in use."""
        mine = select(skill_versions).where(skill_versions.c.user_id == user_id)
        open_ = skill_versions.c.status.in_(_OPEN)
        bases = select(skill_versions.c.base_id).where(
            skill_versions.c.user_id == user_id, open_, skill_versions.c.base_id.is_not(None)
        )
        needed = open_ | skill_versions.c.id.in_(bases)
        gone = skill_versions.c.status.in_([SkillStatus.REJECTED, SkillStatus.DISCARDED])
        others = (
            mine.where(~needed)
            .order_by(gone, skill_versions.c.created_at.desc(), skill_versions.c.id)
            .limit(MAX_LISTED)
        )
        async with self._engine.connect() as conn:
            await conn.execution_options(isolation_level="REPEATABLE READ")  # none is in neither
            rows = [
                *(await conn.execute(mine.where(needed))).mappings(),
                *(await conn.execute(others)).mappings(),
            ]
        found = [_version(row) for row in rows]
        return sorted(found, key=lambda version: version.created_at, reverse=True)

    async def decide(
        self, id_: UUID, decision: Decision, *, user_id: str, shipped: Sequence[Skill]
    ) -> SkillVersion:
        """``shipped``: the skills of the server, which every user has. The same decision again
        changes nothing."""
        async with self._engine.begin() as conn:
            # All of the user, so that two requests cannot enable two versions, or too many skills.
            mine = select(skill_versions).where(skill_versions.c.user_id == user_id)
            locked = await conn.execute(mine.order_by(skill_versions.c.id).with_for_update())
            all_ = {row["id"]: _version(row) for row in locked.mappings()}
            version = all_.get(id_)
            if version is None:
                raise SkillNotFound(f"skill version {id_} does not exist")
            if version.status is _TO[decision]:
                return version
            if version.status not in _FROM[decision]:
                raise SkillConflict("conflict", f"it is {version.status}")
            values: dict[str, Any] = {"status": _TO[decision]}
            if version.decided_at is None:
                values["decided_at"] = func.now()
            if decision is Decision.ENABLE:
                same = [other for other in all_.values() if other.name == version.name]
                _check_room(version, all_.values(), shipped)
                await conn.execute(
                    update(skill_versions)
                    .where(
                        skill_versions.c.id.in_([other.id for other in same]),
                        skill_versions.c.status == SkillStatus.ACTIVE,
                    )
                    .values(status=SkillStatus.INACTIVE)
                )
                newest = max((other.version or 0 for other in same), default=0)
                values |= {
                    "version": version.version or newest + 1,
                    "activated_at": func.now(),
                }
            change = update(skill_versions).where(skill_versions.c.id == id_).values(**values)
            changed = await conn.execute(change.returning(skill_versions))
            return _version(changed.mappings().one())

    async def sources(
        self, versions: Sequence[SkillVersion], *, user_id: str
    ) -> dict[UUID, Source]:
        """By run."""
        wanted = {run_id for version in versions for run_id in version.source_run_ids}
        query = (
            select(runs.c.id, runs.c.session_id, messages.c.content_json["content"].astext)
            .join_from(runs, messages, messages.c.id == runs.c.input_msg_id)
            .where(runs.c.id.in_(wanted), runs.c.user_id == user_id)
        )
        async with self._engine.connect() as conn:
            rows = (await conn.execute(query)).all()
        return {
            run_id: Source(run_id=run_id, session_id=session_id, question=question[:200])
            for run_id, session_id, question in rows
        }

    async def uses(self, *, user_id: str) -> dict[UUID, Uses]:
        """By version."""
        query = (
            select(
                skill_uses.c.version_id, runs.c.id, runs.c.status, runs.c.status_reason,
                runs.c.usage_json,
            )
            .ext(distinct_on(skill_uses.c.version_id, runs.c.created_at, runs.c.id))
            .join_from(skill_uses, runs, runs.c.id == skill_uses.c.run_id)
            .join(tool_invocations, _WORKED)
            .where(runs.c.user_id == user_id)
            .order_by(skill_uses.c.version_id, runs.c.created_at.desc(), runs.c.id)
        )  # fmt: skip
        async with self._engine.connect() as conn:
            rows = (await conn.execute(query)).all()
        found: dict[UUID, list[Any]] = defaultdict(list)
        for row in rows:
            found[row.version_id].append(row)
        return {id_: _uses(of_version) for id_, of_version in found.items()}


def _check_room(
    version: SkillVersion, all_: Collection[SkillVersion], shipped: Sequence[Skill]
) -> None:
    if any(skill.name == version.name for skill in shipped):
        raise SkillConflict("name_taken", "a skill of the server has this name")
    others = [
        other.skill
        for other in all_
        if other.status is SkillStatus.ACTIVE and other.name != version.name
    ]
    if sum(len(skill.entry) for skill in [*shipped, *others, version.skill]) > MAX_INDEX_CHARS:
        raise SkillConflict("too_many_skills", "the list of the skills would be too long")


def _uses(rows: Sequence[Any]) -> Uses:
    """``rows``: the runs, the newest first."""
    ended = [
        row.status == RunStatus.SUCCEEDED
        for row in rows
        if row.status == RunStatus.SUCCEEDED
        or (row.status == RunStatus.FAILED and row.status_reason != OUT_OF_DAILY_TOKENS)
    ]
    worked = [
        BudgetUsage.model_validate(row.usage_json).tokens.total
        for row in rows
        if row.status == RunStatus.SUCCEEDED
    ]
    latest = ended[:_LATEST]
    return Uses(
        runs=len(rows),
        succeeded=len(worked),
        failed=len(ended) - len(worked),
        other=len(rows) - len(ended),
        tokens=round(sum(worked) / len(worked)) if worked else None,
        warning=len(latest) >= _ENOUGH and sum(latest) < _WORKS * len(latest),
    )


def _progress(day: date | None) -> dict[str, Any]:
    return {"progressed_on": day, "stalled_on": []} if day else {}


# How a trial comes along is only for ``SkillStore.stalled``.
_INTERNAL = {"stalled_on", "progressed_on", "steps_seen"}


def _version(row: RowMapping | Mapping[str, Any]) -> SkillVersion:
    names = {"tasks_json": "tasks", "results_json": "results", "conditions_json": "conditions"}
    return SkillVersion.model_validate(
        {names.get(key, key): value for key, value in row.items() if key not in _INTERNAL}
    )
