"""Archiving conversations, daily notes and vectors (T3.2)."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncGenerator, AsyncIterator, Callable
from datetime import UTC, date, datetime, timedelta
from itertools import chain
from typing import Any
from uuid import UUID, uuid4
from zoneinfo import ZoneInfo

import pytest

from polaris.context.compaction import ContextLimits
from polaris.core.budget import Budget
from polaris.core.events import RunStatus
from polaris.core.messages import SystemMessage
from polaris.core.sessions import SessionBusy, SessionNotFound
from polaris.db import create_engine
from polaris.ext.hooks import Compaction
from polaris.memory.archive import HOOK_TIMEOUT_S, Archiver
from polaris.memory.curator import Curator, MemoryOptions
from polaris.memory.episodes import Episode, Episodes
from polaris.memory.facts import Facts
from polaris.memory.kinds import FactKind
from polaris.memory.writing import Writer
from polaris.model.embedding import EmbeddingGateway
from polaris.model.gateway import ModelGateway, RetryPolicy
from polaris.model.mock import EmitUsage, Fail, MockEmbedder, MockProvider, Text, Turn
from polaris.model.types import Finish, ModelErrorKind, ModelEvent, ModelProviderError, ModelRequest
from polaris.observability import tracing
from tests.integration.api_server import SCRIPTS, Running, running_server
from tests.integration.test_compaction import ANN, DONE, EVE, Setup, look
from tests.integration.test_search import gateway
from tests.integration.test_tracing import spans  # noqa: F401

pytestmark = pytest.mark.integration

ZONE = ZoneInfo("Asia/Shanghai")
OPTIONS = MemoryOptions(ZONE)
LATER = datetime(2027, 1, 5, tzinfo=UTC)
SUMMARY: Turn = [Text("- They talked."), EmitUsage(50, 7)]
NOTE: Turn = [Text("## Learned\n\nMVCC"), EmitUsage(60, 8)]
RETRYABLE, REJECTED = ModelErrorKind.RETRYABLE, ModelErrorKind.REJECTED


class Memory(Setup):
    """``written``: what the model answers for episodes and daily notes. SUMMARY or NOTE if
    there is nothing in it. ``learned``: the same for facts, usually none are found."""

    def __init__(self, engine: Any, embedder: MockEmbedder | None = None):
        super().__init__(engine)
        self.written: list[Turn] = []
        self.asked: list[str] = []
        self.learned: list[Turn | Callable[[], Turn]] = []
        self.questions: list[str] = []
        self.pause_learning: Callable[[], Any] | None = None
        self.pause: Callable[[], Any] | None = None  # awaited during the call
        self.episodes = Episodes(engine)
        self.facts = Facts(engine)
        self.embedder = embedder
        self.today = datetime(2020, 1, 1, tzinfo=UTC)  # so that no day is over
        self.time = 0.0
        self.archiver = self.new_archiver()
        self.curator = self.new_curator()
        self.hooks.on_pre_compact("memory", self.archiver.before_compaction, timeout_s=5)

    def writer(self) -> Writer:
        return Writer(ModelGateway(self, RetryPolicy(max_attempts=1)))

    def new_archiver(self) -> Archiver:
        return Archiver(self.engine, self.episodes, self.writer(), local_day=OPTIONS.local_day)

    def new_curator(self) -> Curator:
        embeddings = None
        if self.embedder:
            embeddings = EmbeddingGateway(self.embedder, policy=RetryPolicy(max_attempts=1))
        return Curator(
            self.engine,
            self.archiver,
            self.writer(),
            embeddings,
            OPTIONS,
            now=lambda: self.today,
            clock=lambda: self.time,
        )

    async def stream(self, request: ModelRequest) -> AsyncGenerator[ModelEvent, None]:
        system = request.messages[0]
        assert isinstance(system, SystemMessage)
        if "what a personal assistant knows" in system.content:
            self.questions.append(request.messages[1].content)
            if self.pause_learning:
                await self.pause_learning()
            answer = self.learned.pop(0) if self.learned else [Text("[]")]
            turn = answer() if callable(answer) else answer
            async for event in MockProvider([turn]).stream(request):
                yield event
            return
        kinds = {"long-term memory": SUMMARY, "study diary": NOTE}
        for words, usual in kinds.items():
            if words in system.content:
                self.asked.append(request.messages[1].content)
                if self.pause:
                    await self.pause()
                turn = self.written.pop(0) if self.written else usual
                async for event in MockProvider([turn]).stream(request):
                    yield event
                return
        async for event in super().stream(request):
            yield event

    async def talk(self, *questions: str, user: str = ANN) -> UUID:
        session = await self.new_session(user)
        for question in questions:
            await self.ask(session, question, DONE, user=user)
        return session

    async def quiet(self, session: UUID, minutes: int = 31) -> None:
        await self.sql(
            "UPDATE sessions SET last_active_at = now() - make_interval(mins => :m) WHERE id = :s",
            m=minutes,
            s=session,
        )

    async def stored(self, session: UUID) -> list[Episode]:
        rows = await self.sql(
            "SELECT id, user_id FROM episodes WHERE session_id = :s ORDER BY first_msg_id",
            s=session,
        )
        return [await self.episodes.get(id_, user_id=user) for id_, user in rows]

    async def ids(self, session: UUID) -> list[int]:
        rows = await self.sql(
            "SELECT id FROM messages WHERE session_id = :s ORDER BY id", s=session
        )
        return [row.id for row in rows]

    async def on(self, day: str, session: UUID) -> None:
        """As if the messages and episodes of the session were from this moment."""
        await self.sql(
            "UPDATE messages SET created_at = :d WHERE session_id = :s", d=day, s=session
        )


@pytest.fixture
async def memory(new_database: Callable[[], str]) -> AsyncIterator[Memory]:
    engine = create_engine(new_database())
    yield Memory(engine)
    await engine.dispose()


# --- before a compaction ---


async def test_the_episode_is_there_although_the_summary_fails(memory: Memory) -> None:
    """The acceptance test of T3.2: what the compaction wants to leave out is archived first."""
    memory.readable = False  # so that every compaction needs a summary
    session = await memory.talk("I mix up MVCC and locks")
    before = await memory.ids(session)
    summaries: list[int] = []
    usual = Setup.stream

    async def no_summary(self: Setup, request: ModelRequest) -> AsyncGenerator[ModelEvent, None]:
        if not request.tools:
            summaries.append(len(await memory.stored(session)))
            raise ModelProviderError(ModelErrorKind.FATAL, "no")
        async for event in usual(self, request):
            yield event

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(Setup, "stream", no_summary)
        run_id = await memory.ask(session, "and now?", *map(look, range(7)), DONE)
    assert summaries  # it was asked for, and each time the episode was there already
    assert set(summaries) == {1}
    assert await memory.compactions(run_id) == []
    [episode] = await memory.stored(session)
    assert (episode.first_msg_id, episode.last_msg_id) == (before[0], before[-1])
    assert len(memory.asked) == 1  # nothing new to archive the other times
    assert "I mix up MVCC and locks" in memory.asked[0]
    assert "and now?" not in memory.asked[0]

    # The run was too long to be archived before it ended. Now it is.
    await memory.sessions.close(session, user_id=ANN)
    await memory.curator.round()
    first, second = await memory.stored(session)
    assert first == episode
    after = await memory.ids(session)
    assert (second.first_msg_id, second.last_msg_id) == (after[len(before)], after[-1])
    assert "and now?" in memory.asked[1]


@pytest.mark.parametrize("failure", ["model", "timeout", "database"])
async def test_without_an_episode_the_context_stays(
    memory: Memory, monkeypatch: pytest.MonkeyPatch, failure: str
) -> None:
    memory.readable = False
    session = await memory.talk("first")
    if failure == "model":
        memory.written = [[Fail(RETRYABLE)]] * 20
    elif failure == "timeout":
        memory.hooks._pre_compact.clear()
        memory.hooks.on_pre_compact("memory", memory.archiver.before_compaction, timeout_s=0.05)
        memory.pause = lambda: asyncio.sleep(5)
    else:

        async def broken(*args: Any, **kwargs: Any) -> None:
            raise RuntimeError("no database")

        monkeypatch.setattr(memory.episodes, "archive", broken)
    run_id = await memory.ask(session, "second", *map(look, range(7)), DONE)
    assert await memory.compactions(run_id) == []
    assert memory.summaries == []
    assert "first" in memory.seen()
    assert await memory.stored(session) == []
    assert memory.asked


async def test_runs_that_are_not_part_of_a_conversation(memory: Memory) -> None:
    """They have nothing to archive, so their compaction goes on at once."""
    alone, sub = uuid4(), uuid4()
    session = await memory.talk("q")
    for run_id, ref in ((alone, None), (sub, "t:n:s")):
        await memory.sql(
            "INSERT INTO runs (id, session_id, parent_ref, user_id, input_hash, status,"
            " budget_json, usage_json) VALUES (:r, :s, :p, 'ann', 'h', 'running', '{}', '{}')",
            r=run_id,
            s=session if ref else None,
            p=ref,
        )
        assert await memory.archiver.before_compaction(Compaction(run_id, ())) is None
    assert memory.asked == []


# --- ended and quiet sessions ---


async def test_when_a_session_is_due(memory: Memory) -> None:
    fresh, quiet, closed, busy, empty = [
        await memory.talk(*questions) for questions in (["f"], ["q"], ["c"], ["b"], [])
    ]
    await memory.start(busy, "still running")
    for session in (quiet, busy, empty):
        await memory.quiet(session)
    await memory.quiet(fresh, minutes=29)
    await memory.sessions.close(closed, user_id=ANN)
    for _ in range(2):
        await memory.curator.round()
    assert len(memory.asked) == 2
    for session, episodes in ((fresh, 0), (quiet, 1), (closed, 1), (busy, 0), (empty, 0)):
        assert len(await memory.stored(session)) == episodes

    # The hook of the active run archives what is before its question.
    assert await memory.archiver.archive(busy, user_id=ANN) == 1
    [episode] = await memory.stored(busy)
    assert episode.last_msg_id == (await memory.ids(busy))[1]


async def test_only_new_messages_are_archived(memory: Memory) -> None:
    session = await memory.talk("first")
    assert await memory.archiver.archive(session, user_id=ANN) == 1
    assert await memory.archiver.archive(session, user_id=ANN) == 0
    await memory.ask(session, "second", DONE)
    assert await memory.archiver.archive(session, user_id=ANN) == 1
    assert "second" in memory.asked[1]
    assert "first" not in memory.asked[1]
    with pytest.raises(SessionNotFound):
        await memory.archiver.archive(session, user_id=EVE)


async def test_all_at_once(memory: Memory) -> None:
    """The hook, the user and the scan meet: each message is in one episode."""
    sessions = [await memory.talk("one", "two") for _ in range(3)]
    memory.pause = lambda: asyncio.sleep(0.05)  # so that all have read the messages
    for session in sessions:
        await memory.sessions.close(session, user_id=ANN)
        made = await asyncio.gather(
            memory.archiver.archive(session, user_id=ANN),
            memory.new_archiver().archive(session, user_id=ANN),
            memory.curator.round(),
        )
        assert made[0] + made[1] <= 1
        [episode] = await memory.stored(session)
        ids = await memory.ids(session)
        assert (episode.first_msg_id, episode.last_msg_id) == (ids[0], ids[-1])


async def test_a_run_that_starts_meanwhile(memory: Memory) -> None:
    session = await memory.talk("one")

    async def start() -> None:
        memory.pause = None
        await memory.ask(session, "two", DONE)

    memory.pause = start
    assert await memory.archiver.archive(session, user_id=ANN) == 1
    assert await memory.archiver.archive(session, user_id=ANN) == 1
    first, second = await memory.stored(session)
    ids = await memory.ids(session)
    assert [first.last_msg_id, second.first_msg_id] == ids[1:3]


async def test_those_who_share_an_archiver_do_not_pay_twice(memory: Memory) -> None:
    session = await memory.talk("one")
    memory.pause = lambda: asyncio.sleep(0.05)
    calls = (memory.archiver.archive(session, user_id=ANN) for _ in range(3))
    assert sorted(await asyncio.gather(*calls)) == [0, 0, 1]
    assert len(memory.asked) == 1


async def test_the_hook_waits_for_all_parts(memory: Memory) -> None:
    """Another one archives the first part of two, and then fails."""
    memory.limits = ContextLimits()
    session = await memory.talk("数" * 12_000, "B" + "数" * 12_000)
    first, _, last, *_ = await memory.ids(session)

    async def other() -> None:
        memory.pause = None
        await memory.episodes.archive(
            session,
            user_id=ANN,
            watermark=None,
            first_msg_id=first,
            last_msg_id=last - 1,
            day=date(2026, 12, 25),
            summary="theirs",
        )

    memory.pause = other
    assert await memory.archiver.archive(session, user_id=ANN) == 1
    episodes = await memory.stored(session)
    assert [episode.summary for episode in episodes] == ["theirs", "- They talked."]


async def test_a_session_that_goes_on_during_the_scan(memory: Memory) -> None:
    slow, session = await memory.talk("a"), await memory.talk("b")
    await memory.quiet(slow, minutes=60)
    await memory.quiet(session)

    async def go_on() -> None:
        memory.pause = None
        await memory.ask(session, "c", DONE)

    memory.pause = go_on
    await memory.curator.round()
    [episode] = await memory.stored(session)
    assert episode.last_msg_id == (await memory.ids(session))[1]


async def test_a_model_that_never_ends(memory: Memory, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("polaris.memory.writing._DEADLINE_S", 0.05)
    stuck, session = await memory.talk("a"), await memory.talk("b")
    for closed in (stuck, session):
        await memory.sessions.close(closed, user_id=ANN)

    async def hangs() -> None:
        memory.pause = None
        await asyncio.sleep(60)

    memory.pause = hangs
    async with asyncio.timeout(5):
        await memory.curator.round()
    assert [len(await memory.stored(s)) for s in (stuck, session)] == [0, 1]


async def test_a_crash_before_the_episode_is_stored(memory: Memory) -> None:
    session = await memory.talk("one")

    async def dies() -> None:
        raise asyncio.CancelledError  # as if the process had ended here

    memory.pause = dies
    with pytest.raises(asyncio.CancelledError):
        await memory.archiver.archive(session, user_id=ANN)
    memory.pause = None
    assert await memory.archiver.archive(session, user_id=ANN) == 1
    assert len(await memory.stored(session)) == 1


async def test_a_long_conversation_becomes_several_episodes(memory: Memory) -> None:
    memory.limits = ContextLimits()
    session = await memory.talk("数" * 12_000, "B" + "数" * 12_000, "C" + "数" * 12_000)
    memory.written = [SUMMARY, [Fail(RETRYABLE)]]
    with pytest.raises(ModelProviderError):
        await memory.archiver.archive(session, user_id=ANN)
    assert len(await memory.stored(session)) == 1  # what is done stays
    assert await memory.archiver.archive(session, user_id=ANN) == 2
    ids = await memory.ids(session)
    episodes = await memory.stored(session)
    assert [(e.first_msg_id, e.last_msg_id) for e in episodes] == [
        (ids[0], ids[1]),
        (ids[2], ids[3]),
        (ids[4], ids[5]),
    ]


@pytest.mark.parametrize(
    "turns",
    [
        [[Fail(REJECTED)]],
        [[Fail(ModelErrorKind.CONTEXT_TOO_LONG)]],
        [[Text(" ")], [Text("数" * 9_000)]],
    ],
)
async def test_a_conversation_the_model_does_not_summarize(
    memory: Memory, turns: list[Turn]
) -> None:
    session = await memory.talk("what is\na lock", "x" * 900)
    calls = len(turns)
    memory.written = list(turns)
    assert await memory.archiver.archive(session, user_id=ANN) == 1
    assert len(memory.asked) == calls
    [episode] = await memory.stored(session)
    assert episode.summary.splitlines()[1:] == ["- what is a lock", "- " + "x" * 500]


async def test_an_unusable_summary_gets_a_second_chance(memory: Memory) -> None:
    session = await memory.talk("q")
    memory.written = [[Text(" ")]]
    await memory.archiver.archive(session, user_id=ANN)
    [episode] = await memory.stored(session)
    assert episode.summary == "- They talked."


async def test_one_session_that_fails_does_not_hold_up_the_others(memory: Memory) -> None:
    bad, good = await memory.talk("bad"), await memory.talk("good")
    await memory.quiet(bad, minutes=90)  # its turn is first
    await memory.quiet(good)
    memory.written = [[Fail(RETRYABLE)]]
    await memory.curator.round()
    assert [len(await memory.stored(s)) for s in (bad, good)] == [0, 1]
    await memory.curator.round()
    assert len(memory.asked) == 2  # not at once again
    memory.time = 61
    await memory.curator.round()
    assert len(await memory.stored(bad)) == 1


async def test_ending_and_reopening_a_session(memory: Memory) -> None:
    session = await memory.talk("one")
    closed = await memory.sessions.close(session, user_id=ANN)
    assert closed.closed_at
    assert await memory.sessions.close(session, user_id=ANN) == closed
    with pytest.raises(SessionNotFound):
        await memory.sessions.close(session, user_id=EVE)

    run_id = await memory.start(session, "two", DONE)
    assert (await memory.sessions.get(session, user_id=ANN)).closed_at is None
    with pytest.raises(SessionBusy):
        await memory.sessions.close(session, user_id=ANN)
    await memory.work(run_id)
    await memory.curator.round()
    assert memory.asked == []  # it is open again


async def test_a_rejected_run_does_not_spoil_the_episode(memory: Memory) -> None:
    session = await memory.talk("what is MVCC")

    async def refused() -> None:
        run_id = await memory.start(session, "BADWORD", [Fail(REJECTED)])
        await memory.work(run_id, RunStatus.FAILED)

    await refused()
    await memory.ask(session, "what is a gap lock", DONE)
    assert await memory.archiver.archive(session, user_id=ANN) == 1
    [text] = memory.asked
    assert "BADWORD" not in text
    assert "MVCC" in text
    assert "gap lock" in text
    ids = await memory.ids(session)
    [episode] = await memory.stored(session)
    assert (episode.first_msg_id, episode.last_msg_id) == (ids[0], ids[-1])

    await refused()  # there is nothing else
    assert await memory.archiver.archive(session, user_id=ANN) == 1
    assert len(memory.asked) == 1
    assert "BADWORD" not in (await memory.stored(session))[-1].summary


async def test_a_question_before_a_rejected_one_is_kept(memory: Memory) -> None:
    async def failed(session: UUID, question: str, kind: ModelErrorKind) -> None:
        run_id = await memory.start(session, question, [Fail(kind)])
        await memory.work(run_id, RunStatus.FAILED)

    for before in ([], ["what is MVCC"]):
        session = await memory.talk(*before)
        await failed(session, "what is a lock", ModelErrorKind.FATAL)
        await failed(session, "BADWORD", REJECTED)
        assert await memory.archiver.archive(session, user_id=ANN) == 1
        [episode] = await memory.stored(session)
        assert episode.summary.endswith("\n- what is a lock")
        assert episode.summary.startswith("- They talked." if before else "There is no summary.")
    assert len(memory.asked) == 1


async def test_a_filtered_answer_is_a_refusal(memory: Memory) -> None:
    session = await memory.talk("q")
    memory.written = [[Text("- They"), Finish("content_filter")]]
    assert await memory.archiver.archive(session, user_id=ANN) == 1
    assert len(memory.asked) == 1
    [episode] = await memory.stored(session)
    assert episode.summary.startswith("There is no summary.")


# --- vectors ---


async def test_vectors_are_added_later(memory: Memory) -> None:
    session = await memory.talk("q")
    await memory.archiver.archive(session, user_id=ANN)
    old = (await memory.facts.add("likes Java", user_id=ANN, kind=FactKind.PREFERENCE)).fact
    assert old
    await memory.facts.supersede(old.id, "likes Go", user_id=ANN, kind=old.kind)
    await memory.facts.add("likes Go", user_id=EVE, kind=old.kind)
    await memory.curator.round()  # no embedding service

    lost = ModelProviderError(RETRYABLE, "")
    memory.embedder = MockEmbedder(lost, lost)  # for episodes and facts
    curator = memory.new_curator()
    await curator.round()
    assert len(memory.embedder.requests) == 2
    memory.time = 61
    await curator.round()
    assert sorted(chain(*memory.embedder.requests[2:])) == ["- They talked.", "likes Go"]
    query = "SELECT count(*) FROM {} WHERE embedding_model = 'mock-embedding@1024'"
    assert (await memory.sql(query.format("episodes")))[0][0] == 1
    assert (await memory.sql(query.format("memory_facts")))[0][0] == 2
    requests = len(memory.embedder.requests)
    await curator.round()
    assert len(memory.embedder.requests) == requests


async def test_a_text_that_gets_no_vector_does_not_block_the_others(memory: Memory) -> None:
    for text in ("one", "bad", "two"):
        await memory.facts.add(text, user_id=ANN, kind=FactKind.PROFILE)

    class Picky(MockEmbedder):
        async def embed(self, texts: Any) -> Any:
            if "bad" in texts:
                self.requests.append(list(texts))
                raise ModelProviderError(REJECTED, "")
            return await super().embed(texts)

    memory.embedder = Picky()
    curator = memory.new_curator()
    for _ in range(2):
        await curator.round()
    assert memory.embedder.requests == [["one", "bad", "two"], ["one"], ["bad"], ["two"]]


async def test_facts_without_a_service_wait_longer_each_time(memory: Memory) -> None:
    await memory.facts.add("likes Go", user_id=ANN, kind=FactKind.PREFERENCE)
    memory.embedder = MockEmbedder(*[ModelProviderError(RETRYABLE, "")] * 9)
    curator = memory.new_curator()
    for minute in range(11):  # tried at 0, 1, 3 and 7
        memory.time = 61 * minute
        await curator.round()
    assert len(memory.embedder.requests) == 4


# --- daily notes ---


async def test_the_note_of_a_day(memory: Memory) -> None:
    """Midnight is that of the user's time zone."""
    before, after, other = [
        await memory.talk(question, user=user)
        for question, user in (("a", ANN), ("b", ANN), ("c", EVE))
    ]
    await memory.on("2026-12-25T15:59:00Z", before)  # 23:59 in Shanghai
    await memory.on("2026-12-25T16:01:00Z", after)
    await memory.on("2026-12-25T15:00:00Z", other)
    for session, user in ((before, ANN), (after, ANN), (other, EVE)):
        await memory.archiver.archive(session, user_id=user)
    memory.asked.clear()

    first, second = date(2026, 12, 25), date(2026, 12, 26)
    assert await memory.episodes.list_by_day(second, user_id=ANN) == await memory.stored(after)
    memory.today = datetime(2026, 12, 25, 15, 59, tzinfo=UTC)
    await memory.curator.round()
    assert memory.asked == []  # the day is not over
    memory.today += timedelta(minutes=2)
    for _ in range(2):
        await memory.curator.round()
    assert len(memory.asked) == 2
    note = await memory.episodes.daily_note(first, user_id=ANN)
    assert note
    assert note.body == "## Learned\n\nMVCC"
    assert await memory.episodes.daily_note(second, user_id=ANN) is None
    assert await memory.episodes.daily_note(first, user_id=EVE)

    # One that arrives late makes a new version, also if that happens during the call.
    # The day of an episode is that of its last message.
    late = await memory.talk("late", "later")
    await memory.on("2026-12-24T10:00:00Z", late)
    await memory.sql(
        "UPDATE messages SET created_at = '2026-12-25T10:00:00Z' WHERE id = :i",
        i=(await memory.ids(late))[-1],
    )
    again = await memory.talk("again")
    await memory.on("2026-12-25T10:00:00Z", again)
    memory.written = [[Text("late one")]]
    await memory.archiver.archive(late, user_id=ANN)
    assert [episode.day for episode in await memory.stored(late)] == [first]

    async def arrives() -> None:
        memory.pause = None
        memory.written.insert(0, [Text("again")])
        await memory.archiver.archive(again, user_id=ANN)

    memory.asked.clear()
    memory.pause = arrives
    for _ in range(3):
        await memory.curator.round()
    days = [text for text in memory.asked if 'source="day"' in text]
    assert len(days) == 2
    assert "late one" in days[0]
    assert "again" not in days[0]
    assert "again" in days[1]


async def test_a_day_the_model_does_not_write_about(memory: Memory) -> None:
    memory.today = LATER
    session = await memory.talk("q")
    await memory.on("2026-12-25T10:00:00Z", session)
    await memory.archiver.archive(session, user_id=ANN)
    memory.written = [[Fail(REJECTED)]]
    await memory.curator.round()
    note = await memory.episodes.daily_note(date(2026, 12, 25), user_id=ANN)
    assert note
    assert note.body == "- They talked."


async def test_a_day_that_fails_is_tried_again(memory: Memory) -> None:
    memory.today = LATER
    session = await memory.talk("q")
    await memory.on("2026-12-25T10:00:00Z", session)
    await memory.archiver.archive(session, user_id=ANN)
    memory.written = [[Fail(RETRYABLE)]]
    day = date(2026, 12, 25)
    for moment, there in ((0, False), (30, False), (61, True)):
        memory.time = moment
        await memory.curator.round()
        assert bool(await memory.episodes.daily_note(day, user_id=ANN)) is there


# --- traces ---


async def test_traces_have_numbers_and_no_content(
    memory: Memory,
    spans: Callable[[], list[dict[str, Any]]],  # noqa: F811
    caplog: pytest.LogCaptureFixture,
) -> None:
    session = await memory.talk("a secret question")
    await memory.on("2026-12-25T10:00:00Z", session)
    await memory.sessions.close(session, user_id=ANN)
    memory.embedder = MockEmbedder()
    memory.today = LATER
    with caplog.at_level("INFO"):
        await memory.new_curator().round()
    found = {span["name"]: span for span in spans()}
    archived = found["archive_session"]
    assert archived["trace_id"] == session.hex
    assert archived["attributes"] == {
        "polaris.session.id": str(session),
        "polaris.archive.messages": 2,
        "polaris.archive.episodes": 1,
        "polaris.archive.plain_episodes": 0,
    }
    assert {"write_daily_note", "embed_memories"} <= set(found)
    chats = [span for span in spans() if span["name"].startswith("chat")][1:]
    # The second one does not say it, so that is an estimate.
    assert [span["attributes"]["gen_ai.usage.output_tokens"] for span in chats] == [7, 2, 8]
    assert "50 input and 7 output tokens" in caplog.text
    for text in ("secret", "They talked", "MVCC"):
        assert text not in str(spans()) + caplog.text


async def test_the_hook_is_in_the_trace_of_the_run(
    memory: Memory,
    spans: Callable[[], list[dict[str, Any]]],  # noqa: F811
) -> None:
    run_id, session = uuid4(), await memory.talk("q")
    with tracing.execution(run_id, epoch=1, crashes=0):
        await memory.archiver.archive(session, user_id=ANN)
    [archived] = [span for span in spans() if span["name"] == "archive_session"]
    assert archived["trace_id"] == run_id.hex
    assert archived["parent"]


# --- the server ---


@pytest.fixture
def scripts(monkeypatch: pytest.MonkeyPatch) -> None:
    """The scripted model answers by the text of the request, here also that for memory."""
    from polaris.memory import writing

    monkeypatch.setattr(writing, "untrusted", lambda text, source: f"write {source}")
    monkeypatch.setitem(SCRIPTS, "write conversation", [SUMMARY])
    monkeypatch.setitem(SCRIPTS, "write day", [NOTE])
    monkeypatch.setitem(SCRIPTS, "write summary", [[Text("[]")]])


async def closed_session(server: Running) -> str:
    session = await server.api.session()
    run = await server.api.ask("hang", session)
    path = f"/v1/sessions/{session}/close"
    await server.api.call("POST", path, 409)
    await server.api.call("POST", f"/v1/runs/{run}/cancel", 202)
    await server.api.wait(run, "cancelled")
    await server.bob.call("POST", path, 404)
    body = await server.api.call("POST", path)
    assert body["closed_at"]
    assert await server.api.call("POST", path) == body
    return session


async def test_the_api(new_database: Callable[..., str], scripts: None) -> None:
    async with running_server(
        new_database(), embeddings=gateway(), memory=MemoryOptions(ZONE)
    ) as server:
        [hook] = server.service.worker._loop.hooks._pre_compact
        assert hook.timeout_s == HOOK_TIMEOUT_S
        await closed_session(server)  # wakes the job, which would else wait a minute
        rows: list[Any] = []
        async with asyncio.timeout(10):
            while not rows:
                await asyncio.sleep(0.02)
                rows = await server.service.episodes.by_words(["talked"], user_id="alice")
        body = "# Tuesday"
        for past in (date(2026, 12, 24), date(2026, 12, 25)):
            await server.service.episodes.save_daily_note(past, body, user_id="alice", episodes=1)
        listed = (await server.api.call("GET", "/v1/daily-notes"))["notes"]
        assert [note["day"] for note in listed] == ["2026-12-25", "2026-12-24"]
        assert "body" not in listed[0]
        note = await server.api.call("GET", "/v1/daily-notes/2026-12-25")
        assert note == {**listed[0], "body": body}
        assert (await server.bob.call("GET", "/v1/daily-notes"))["notes"] == []
        for api, day, status in (
            (server.bob, "2026-12-25", 404),
            (server.api, "2026-12-23", 404),
            (server.api, "tomorrow", 422),
        ):
            await api.call("GET", f"/v1/daily-notes/{day}", status)


async def test_without_memory(new_database: Callable[..., str]) -> None:
    async with running_server(new_database()) as server:
        await closed_session(server)
        assert server.service._curator is None
        assert not server.service.worker._loop.hooks._pre_compact
        assert (await server.api.call("GET", "/v1/daily-notes"))["notes"] == []


async def test_budgets_do_not_count_the_archive(memory: Memory) -> None:
    memory.readable = False
    session = await memory.talk("one")
    memory.written = [[Text("- ok"), EmitUsage(400_000, 1)]]
    memory.turns = [*map(look, range(7)), DONE]
    run_id, _ = await memory.sessions.start_run(
        session, "two", user_id=ANN, budget=Budget(max_steps=50, max_total_tokens=100_000)
    )
    assert (await memory.work(run_id)).status is RunStatus.SUCCEEDED
    assert len(await memory.stored(session)) == 1
