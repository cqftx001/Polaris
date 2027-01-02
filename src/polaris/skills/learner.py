"""Learns skills in the background, for all users, one thing at a time.

    runs with the same tools -> draft -> checks -> trial -> the user decides -> active

Nothing here makes a skill active. All state is in the database, so a crash only costs the call that
was in progress. What fails is tried again after a time that doubles.

It keeps out of the way of the user: no request to the model begins once half of the tokens of the
day are taken, and there are no new drafts while three wait for a decision. The ledger enforces the
first for each request, see ``Payer.share``. The checks here only spare work that could not begin.
"""

from __future__ import annotations

import asyncio
import logging
import time
from collections.abc import Callable, Coroutine, Sequence
from dataclasses import dataclass
from datetime import date, timedelta
from typing import Any
from uuid import UUID, uuid4

from polaris.core.journal import RunRecord
from polaris.core.loop import AgentLoop
from polaris.core.profiles import CHAT
from polaris.core.quota import Quota, Standing
from polaris.ext.skills import MAX_INDEX_CHARS, Skill, skill_index, skill_tool
from polaris.memory.curator import Postponed
from polaris.memory.writing import Writer
from polaris.model.types import QuotaExceeded
from polaris.observability import tracing
from polaris.security.rules import Rules
from polaris.skills.drafting import Known, LookFailed, LookTooLarge, draft_skill
from polaris.skills.material import Group, Material
from polaris.skills.status import Problem, SkillStatus
from polaris.skills.store import MAX_WAITING, Arm, Conditions, SkillStore, SkillVersion, Task
from polaris.skills.trial import TRIAL, Trials, key, read_ref, setup_for
from polaris.tools.registry import ToolContext, ToolRegistry

logger = logging.getLogger(__name__)

SHARE = 0.5  # of the daily tokens. The rest is for the user

# Days in a row, as the ledger counts them, on which a trial has run out of tokens and got no
# further: no tasks, no step of an answer, no result. Then it is given up. See
# ``SkillStore.stalled``.
MAX_STALLS = 3

_WITHDRAWN = (
    "[Automatic note: the user has disabled these skills or chosen another version of them during "
    "this conversation: {names}. What the conversation so far, or the record of it, says from "
    "their earlier text does not apply any more. Only follow one that is in the list of skills, "
    "after loading it again.]"
)


class _NotToday(QuotaExceeded):
    """Too much is taken already, so nothing was even asked."""


@dataclass(frozen=True)
class SkillOptions:
    idle_after: timedelta = timedelta(minutes=30)
    scan_s: float = 60.0


class SkillLearner:
    """``await learner.run()`` until cancelled."""

    def __init__(
        self,
        material: Material,
        store: SkillStore,
        trials: Trials,
        writer: Writer,
        quota: Quota,
        options: SkillOptions,
        *,
        shipped: Sequence[Skill],
        tools: ToolRegistry,
        setup: str,
        rules: Rules,
        clock: Callable[[], float] = time.monotonic,
    ):
        """``shipped``: the skills of the server. ``tools``: those of the loop for
        trials, which have the same names as in a conversation. ``setup``: see
        ``skills.trial.setup_of``. ``rules``: those of the users."""
        self._material = material
        self._store = store
        self._trials = trials
        self._writer = writer
        self._quota = quota
        self._options = options
        self._shipped = shipped
        self._registry = tools
        self._setup = setup
        self._rules = rules
        self._later = Postponed(clock)
        self._wanted = asyncio.Event()

    def wake(self) -> None:
        """The user has ended a session."""
        self._wanted.set()

    async def run(self) -> None:
        while True:
            self._wanted.clear()
            await self.round()
            try:
                async with asyncio.timeout(self._options.scan_s):
                    await self._wanted.wait()
            except TimeoutError:
                pass

    async def round(self) -> None:
        """Everything that is due now."""
        for work in (self._draft, self._try):
            try:
                await work()
            except Exception:  # most likely the database
                logger.exception("could not learn skills, will try again")

    async def _draft(self) -> None:
        for group in await self._material.due():
            with self._later.unless_waiting((group.user_id, group.tools)) as due:
                if due and await self._has_room(group.user_id):
                    await self._or_pause(self._look_at(group), group.user_id)

    async def _has_room(self, user_id: str) -> bool:
        waiting = await self._store.with_status(
            SkillStatus.TESTING, SkillStatus.READY, user_id=user_id
        )
        return len(waiting) < MAX_WAITING and await self._affordable(user_id)

    async def _affordable(self, user_id: str) -> bool:
        today = await self._quota.today(user_id=user_id)
        return today.limit is None or today.used + today.held < int(SHARE * today.limit)

    async def _or_pause(self, work: Coroutine[Any, Any, None], user_id: str) -> None:
        """If the tokens for it run out in the middle, that is no failure. What is done is stored,
        and it goes on in the first round in which there are some again."""
        try:
            await work
        except _NotToday:
            return
        except QuotaExceeded:
            if await self._affordable(user_id):
                raise  # this request is too large for what is left, so not in each round
            logger.info("learning skills pauses: its share of the tokens of today is used")

    async def _look_at(self, group: Group) -> None:
        user_id = group.user_id
        examples = await self._material.examples(group.run_ids, user_id=user_id, new=group.new)
        shown = [example.run_id for example in examples]
        if not set(shown) & set(group.new):
            return
        learned = await self._store.with_status(
            SkillStatus.TESTING,
            SkillStatus.READY,
            SkillStatus.ACTIVE,
            SkillStatus.INACTIVE,
            user_id=user_id,
        )
        uses = await self._store.loaded_in(shown)
        # Not one that has an improvement waiting already.
        improved = {version.base_id for version in learned if version.version is None}
        improvable = [
            version
            for version in learned
            if version.status is SkillStatus.ACTIVE
            and version.id in uses
            and version.id not in improved
        ]
        rejected = await self._store.with_status(SkillStatus.REJECTED, user_id=user_id)
        try:
            with tracing.skill_work("draft_skill", uuid4()):
                look = await draft_skill(
                    self._writer,
                    examples,
                    Known(self._shipped, learned, rejected),
                    improvable,
                    user_id=user_id,
                    tools=self._registry.names,
                )
        except (LookFailed, LookTooLarge) as error:
            if isinstance(error, LookTooLarge) and not await self._affordable(user_id):
                raise  # today nothing may begin, whatever its size
            logger.warning("could not look for a skill, will try again in some days: %s", error)
            await self._store.look_failed(
                [example.run_id for example in error.seen if example.run_id in group.new]
            )
            return
        seen = [example.run_id for example in look.seen]
        await self._store.add(look.draft, seen, user_id=user_id, problem=look.problem)
        logger.info(
            "looked for a skill in %d runs: %s",
            len(seen),
            look.problem or ("a draft" if look.draft else "none"),
        )

    async def _try(self) -> None:
        for version in await self._store.in_trial():
            with self._later.unless_waiting(version.id) as due:
                if due:
                    await self._or_pause(self._or_give_up(version), version.user_id)

    async def _or_give_up(self, version: SkillVersion) -> None:
        """A trial that the tokens of a day never get any further would keep its place for good,
        and pay for the same again each day."""
        before = await self._quota.standing(user_id=version.user_id)
        try:
            await self._go_on_with(version)
        except QuotaExceeded:
            if not await self._is_over(before, version.user_id):
                raise
            if await self._store.stalled(version.id, before.day) < MAX_STALLS:
                raise
            await self._give_up(version, Problem.TOKENS)

    async def _is_over(self, before: Standing, user_id: str) -> bool:
        """Whether what was refused since ``before`` stays so until midnight.

        Either the share is used, and not only held. Then nothing begins any more on this day. Or
        no other request has held anything in all that time, so the one that was refused is too
        large for what is left. If one has, its tokens may be free again by now, and nobody knows
        what was refused because of them: then this says no, and the next round finds out."""
        after = await self._quota.standing(user_id=user_id)
        limit = self._quota.limit
        if after.day != before.day or limit is None:
            return False
        return after.used >= int(SHARE * limit) or (before.held == 0 and after == before)

    async def _must_afford(self, user_id: str) -> None:
        if not await self._affordable(user_id):
            raise _NotToday("the share of the tokens of today is used")

    async def _give_up(self, version: SkillVersion, problem: Problem) -> None:
        await self._trials.stop(version)
        await self._store.finish_trial(version.id, problem)
        logger.info("the trial of a skill is given up: %s", problem)

    async def _go_on_with(self, version: SkillVersion) -> None:
        if any(skill.name == version.name for skill in self._shipped):  # new since the draft
            await self._give_up(version, Problem.DUPLICATE)
            return
        setup = await self._setup_for(version.user_id)
        before = version.conditions
        if version.tasks is None or before is None or before.setup != setup:
            round_ = 0 if version.tasks is None else (before.round if before else 0) + 1
            conditions = await self._conditions(version, setup, round_)
            if conditions is None:
                await self._give_up(version, Problem.NO_ROOM)
                return
        else:
            conditions = before
        if version.tasks is None:
            await self._must_afford(version.user_id)
            examples = await self._material.examples(
                version.source_run_ids, user_id=version.user_id
            )
            tasks = await self._trials.plan(examples, version)
            if tasks is None:
                await self._store.finish_trial(version.id, Problem.NO_TASKS)
                return
            version = await self._begin(version, tasks, conditions, self._quota.day)
        elif conditions is not before:
            # The answers so far had other conditions, so they cannot be compared with new ones.
            logger.info("the trial of a skill begins again: its runs get something else now")
            await self._trials.stop(version)
            version = await self._begin(version, version.tasks, conditions, None)
        for number in range(len(version.tasks or ())):
            for arm in Arm:
                if key(number, arm) in version.results:
                    continue
                await self._must_afford(version.user_id)  # else it goes on here another time
                result = await self._trials.answer(version, number, arm)
                if await self._setup_for(version.user_id) != setup:
                    return  # maybe in the middle of this answer. The next round begins again
                await self._store.save_result(version.id, key(number, arm), result, self._quota.day)
        await self._store.finish_trial(version.id)
        logger.info("a draft of a skill waits for the user")

    async def _setup_for(self, user_id: str) -> str:
        rules = await self._rules.list_all(user_id=user_id)
        return setup_for(self._setup, self._registry, rules)

    async def _conditions(
        self, version: SkillVersion, setup: str, round_: int
    ) -> Conditions | None:
        """Fixes what both sides have, whatever the user enables or disables from now on.

        The list of the skills is limited, and the draft may take more of it than its base, or
        than nothing. So only those are in it for which both sides have room. None: there is not
        even room for the draft, or its base."""
        active = await self._store.with_status(SkillStatus.ACTIVE, user_id=version.user_id)
        others = [other for other in active if other.name != version.name]
        tried = [version]
        if version.base_id:  # also if another version is active by now
            tried.append(await self._store.get(version.base_id, user_id=version.user_id))
        largest = max(tried, key=lambda one: len(one.skill.entry))
        both = _fitting([largest, *others], self._shipped)
        if largest not in both:
            return None
        kept = tuple(other.id for other in others if other in both)
        return Conditions(
            skills=(*kept, *([version.base_id] if version.base_id else [])),
            left_out=tuple(other.id for other in others if other not in both),
            setup=setup,
            round=round_,
        )

    async def _begin(
        self,
        version: SkillVersion,
        tasks: Sequence[Task],
        conditions: Conditions,
        day: date | None,
    ) -> SkillVersion:
        await self._store.save_tasks(version.id, tasks, conditions, day)
        return version.model_copy(
            update={"tasks": tuple(tasks), "conditions": conditions, "results": {}}
        )


class Shelf:
    """Gives each run the skills that its user has. See ``Worker``."""

    def __init__(self, store: SkillStore, shipped: Sequence[Skill]):
        self._store = store
        self._shipped = tuple(shipped)

    async def equip(self, loop: AgentLoop, run: RunRecord) -> AgentLoop:
        """Each time that the run is taken up, so one that is disabled is gone then, and so is its
        text from the conversation so far. In a trial, both sides keep what they began with."""
        if run.profile == CHAT and run.parent_ref is None:
            learned = await self._store.with_status(SkillStatus.ACTIVE, user_id=run.user_id)
        elif run.profile == TRIAL:
            assert run.parent_ref
            learned = await self._in_trial(*read_ref(run.parent_ref), run.user_id)
        else:
            return loop
        # In a trial they all fit, see ``SkillLearner._conditions``.
        learned = _fitting(learned, self._shipped)
        withdrawn: dict[UUID, str] = {}
        if run.session_id:
            current = [version.id for version in learned]
            withdrawn = await self._store.withdrawn(run.session_id, current)
        if not learned and not withdrawn:
            return loop
        ids = {version.name: version.id for version in learned}

        async def loaded(skill: Skill, ctx: ToolContext) -> None:
            if run.profile == CHAT and skill.name in ids:
                await self._store.used(ids[skill.name], ctx)

        skills = [*self._shipped, *(version.skill for version in learned)]
        index = skill_index(skills)
        if withdrawn:  # a summary, or an answer, may still have something from their text
            note = _WITHDRAWN.format(names=", ".join(sorted(set(withdrawn.values()))))
            index = f"{index}\n\n{note}".strip()
        return loop.with_skills(index, skill_tool(skills, loaded) if skills else None, withdrawn)

    async def _in_trial(self, version_id: UUID, arm: Arm, user_id: str) -> list[SkillVersion]:
        draft = await self._store.get(version_id, user_id=user_id)
        fixed = draft.conditions.skills if draft.conditions else ()
        found = await self._store.by_id(fixed, user_id=user_id)
        learned = list(found.values())
        if arm is Arm.WITH:
            learned = [draft, *(other for other in learned if other.name != draft.name)]
        # The draft has the place of its base, so the lists of both sides differ in nothing else.
        return sorted(learned, key=lambda version: version.name)


def _fitting(learned: Sequence[SkillVersion], shipped: Sequence[Skill]) -> list[SkillVersion]:
    """The first ones that the list of the skills has room for. The server may have got new skills
    since the user has enabled theirs."""
    names = {skill.name for skill in shipped}
    size = sum(len(skill.entry) for skill in shipped)
    fitting = []
    for version in learned:
        size += len(version.skill.entry)
        if version.name in names or size > MAX_INDEX_CHARS:
            logger.warning("a learned skill is left out: its name is taken, or too many")
            size -= len(version.skill.entry)
            continue
        fitting.append(version)
    return fitting
