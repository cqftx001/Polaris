"""Episodes and facts in the database (T3.1)."""

from __future__ import annotations

import asyncio
import inspect
from array import array
from collections.abc import AsyncIterator, Awaitable, Callable
from datetime import date
from typing import Any
from uuid import UUID, uuid4

import pytest
from sqlalchemy import func, insert, select, text, update
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncEngine

from polaris.core.sessions import SessionNotFound
from polaris.db import EMBEDDING_DIMENSIONS, create_engine, memory_facts, memory_tombstones
from polaris.db import episodes as episode_rows
from polaris.db import sessions as session_rows
from polaris.memory.episodes import MAX_SUMMARY_CHARS, Episode, EpisodeNotFound, Episodes
from polaris.memory.facts import Change, Fact, FactNotFound, Facts, Outcome, lock
from polaris.memory.kinds import FactKind
from polaris.memory.rows import CANDIDATES, Embedding
from polaris.rag.terms import query_terms

pytestmark = pytest.mark.integration

ALICE, BOB = "alice", "bob"
TODAY = date(2026, 12, 26)


@pytest.fixture
async def engine(new_database: Callable[..., str]) -> AsyncIterator[AsyncEngine]:
    engine = create_engine(new_database())
    yield engine
    await engine.dispose()


@pytest.fixture
def episodes(engine: AsyncEngine) -> Episodes:
    return Episodes(engine)


@pytest.fixture
def facts(engine: AsyncEngine) -> Facts:
    return Facts(engine)


def towards(axis: int, model: str = "m", lean: float = 0.0) -> Embedding:
    vector = array("f", [0.0] * EMBEDDING_DIMENSIONS)
    vector[axis] = 1.0
    vector[axis + 1] = lean
    return Embedding(model, vector)


async def new_session(engine: AsyncEngine, user: str = ALICE) -> UUID:
    id_ = uuid4()
    async with engine.begin() as conn:
        await conn.execute(insert(session_rows).values(id=id_, user_id=user))
    return id_


async def watermark(engine: AsyncEngine, session: UUID) -> int | None:
    query = select(session_rows.c.archived_upto_msg_id).where(session_rows.c.id == session)
    async with engine.connect() as conn:
        found: int | None = (await conn.execute(query)).scalar_one()
    return found


async def archived(
    episodes: Episodes,
    session: UUID,
    summary: str = "聊了 MVCC",
    *,
    user: str = ALICE,
    after: int | None = None,
    upto: int = 5,
    embedding: Embedding | None = None,
) -> Episode | None:
    return await episodes.archive(
        session,
        user_id=user,
        watermark=after,
        first_msg_id=(after or 0) + 1,
        last_msg_id=upto,
        day=TODAY,
        summary=summary,
        embedding=embedding,
    )


async def add(facts: Facts, content: str, *, user: str = ALICE, **more: Any) -> Change:
    return await facts.add(content, user_id=user, **{"kind": FactKind.PREFERENCE, **more})


async def stored(facts: Facts, content: str, *, user: str = ALICE, **more: Any) -> Fact:
    change = await add(facts, content, user=user, **more)
    assert change.outcome is Outcome.ADDED
    assert change.fact
    return change.fact


async def updated(facts: Facts, old: Fact, content: str, **more: Any) -> Change:
    return await facts.supersede(old.id, content, **{"user_id": ALICE, "kind": old.kind, **more})


async def current(facts: Facts, user: str = ALICE) -> list[str]:
    return [fact.content for fact in await facts.list_current(user_id=user, limit=100)]


async def count(engine: AsyncEngine, table: Any) -> int:
    async with engine.connect() as conn:
        return (await conn.execute(select(func.count()).select_from(table))).scalar_one()


# --- users ---


@pytest.mark.parametrize("repository", [Episodes, Facts])
def test_every_method_needs_the_user(repository: type) -> None:
    methods = [
        method
        for name, method in inspect.getmembers(repository, inspect.isfunction)
        if not name.startswith("_")
    ]
    assert len(methods) >= 9
    for method in methods:
        user = inspect.signature(method).parameters["user_id"]
        assert user.kind is inspect.Parameter.KEYWORD_ONLY
        assert user.default is inspect.Parameter.empty


async def test_episodes_of_another_user(engine: AsyncEngine, episodes: Episodes) -> None:
    hers, his = await new_session(engine), await new_session(engine, BOB)
    for user in (ALICE, BOB):  # his note is the later one
        await episodes.save_daily_note(TODAY, f"note of {user}", user_id=user, episodes=1)
    with pytest.raises(SessionNotFound):
        await archived(episodes, hers, user=BOB)
    assert await watermark(engine, hers) is None

    one = await archived(episodes, hers, embedding=towards(0))
    other = await archived(episodes, his, user=BOB, embedding=towards(0))
    assert one
    assert other
    for user, own, foreign in ((ALICE, one, other), (BOB, other, one)):
        assert await episodes.get(own.id, user_id=user) == own
        with pytest.raises(EpisodeNotFound):
            await episodes.get(foreign.id, user_id=user)
        assert await episodes.list_by_day(TODAY, user_id=user) == [own]
        assert await episodes.by_words(["mvcc"], user_id=user) == [own]
        assert await episodes.nearest(towards(0), user_id=user) == [own]
        assert await episodes.without_vector("new", user_id=user, limit=9) == [own]
        assert not await episodes.set_vector(foreign.id, towards(5, "new"), user_id=user)
        note = await episodes.daily_note(TODAY, user_id=user)
        assert note
        assert note.body == f"note of {user}"
        assert len(await episodes.list_daily_notes(user_id=user, limit=9)) == 1
    assert await episodes.daily_note(TODAY, user_id="carol") is None


async def test_facts_of_another_user(facts: Facts) -> None:
    one = await stored(facts, "喜欢 Python", embedding=towards(0))
    other = await stored(facts, "喜欢 Python", user=BOB, embedding=towards(0))
    for user, own, foreign in ((ALICE, one, other), (BOB, other, one)):
        assert await facts.get(own.id, user_id=user) == own
        for method in (facts.get, facts.history, facts.confirm, facts.forget):
            with pytest.raises(FactNotFound):
                await method(foreign.id, user_id=user)
        change = await updated(facts, foreign, "喜欢 Go", user_id=user)
        assert change == Change(Outcome.STALE, None)
        assert await facts.list_current(user_id=user, limit=9) == [own]
        assert await facts.history(own.id, user_id=user) == [own]
        assert await facts.by_words(["python"], user_id=user) == [own]
        assert await facts.nearest(towards(0), user_id=user) == [own]
        assert await facts.without_vector("new", user_id=user, limit=9) == [own]
        assert not await facts.set_vector(foreign.id, towards(5, "new"), user_id=user)

    # What one of them forgets, the other one keeps, and may learn.
    await facts.forget(one.id, user_id=ALICE)
    assert await facts.get(other.id, user_id=BOB) == other
    await stored(facts, "喜欢 Go", user=BOB)
    await facts.forget((await stored(facts, "喜欢 Go")).id, user_id=ALICE)
    assert (await add(facts, "喜欢 Go", user=BOB)).outcome is Outcome.CONFIRMED
    await stored(facts, "喜欢 Python", user="carol")
    # Nor does the wish of one to remember it again count for the other.
    await facts.forget(other.id, user_id=BOB)
    await stored(facts, "喜欢 Python", explicit=True)
    assert (await add(facts, "喜欢 Python", user=BOB)).outcome is Outcome.FORGOTTEN


async def test_the_database_refuses_rows_across_users(
    engine: AsyncEngine, episodes: Episodes, facts: Facts
) -> None:
    session = await new_session(engine)
    assert await archived(episodes, session)
    hers = await stored(facts, "喜欢 Python")
    his = await stored(facts, "喜欢 Go", user=BOB)
    statements = [
        update(episode_rows).values(user_id=BOB),
        update(memory_facts).where(memory_facts.c.id == hers.id).values(superseded_by=his.id),
        insert(memory_tombstones).values(
            id=uuid4(), user_id=BOB, fact_id=hers.id, content_norm_hash="h"
        ),
        # A vector without its model could be compared with those of any other.
        update(memory_facts).values(embedding=list(towards(0).vector)),
        update(episode_rows).values(embedding_model="m"),
    ]
    for statement in statements:
        with pytest.raises(IntegrityError):
            async with engine.begin() as conn:
                await conn.execute(statement)


# --- episodes ---


async def test_archiving_moves_the_watermark(engine: AsyncEngine, episodes: Episodes) -> None:
    session = await new_session(engine)
    first = await archived(episodes, session, " 聊了\x00 MVCC ", upto=5)
    assert first
    assert first.summary == "聊了\ufffd MVCC"
    assert (first.day, first.first_msg_id, first.last_msg_id) == (TODAY, 1, 5)
    assert await watermark(engine, session) == 5

    # Those who read the session before that come too late, also with more messages.
    assert await archived(episodes, session, upto=9) is None
    assert await archived(episodes, session, after=3, upto=9) is None
    assert await watermark(engine, session) == 5
    second = await archived(episodes, session, after=5, upto=6)
    assert await episodes.list_by_day(TODAY, user_id=ALICE) == [first, second]
    assert await episodes.list_by_day(date(2026, 12, 25), user_id=ALICE) == []


async def test_archiving_refuses_nonsense(engine: AsyncEngine, episodes: Episodes) -> None:
    session = await new_session(engine)
    await archived(episodes, session, upto=5)
    for first, last in ((4, 9), (5, 9), (3, 3), (8, 7)):
        with pytest.raises(ValueError, match="watermark"):
            await episodes.archive(
                session,
                user_id=ALICE,
                watermark=5,
                first_msg_id=first,
                last_msg_id=last,
                day=TODAY,
                summary="s",
            )
    for summary in (" ", "x" * (MAX_SUMMARY_CHARS + 1)):
        with pytest.raises(ValueError, match="characters"):
            await archived(episodes, session, summary, after=5, upto=6)
    assert await watermark(engine, session) == 5
    with pytest.raises(SessionNotFound):
        await archived(episodes, uuid4())


async def test_two_archive_the_same_messages(engine: AsyncEngine, episodes: Episodes) -> None:
    for _ in range(5):
        session = await new_session(engine)
        found = await asyncio.gather(*(archived(episodes, session) for _ in range(4)))
        assert sum(episode is not None for episode in found) == 1
    assert await count(engine, episode_rows) == 5


async def test_a_daily_note_is_replaced(episodes: Episodes) -> None:
    for body in ("one", "two"):
        await episodes.save_daily_note(TODAY, body, user_id=ALICE, episodes=1)
    await episodes.save_daily_note(date(2026, 12, 25), "before", user_id=ALICE, episodes=1)
    note = await episodes.daily_note(TODAY, user_id=ALICE)
    assert note
    assert (note.day, note.body) == (TODAY, "two")
    listed = await episodes.list_daily_notes(user_id=ALICE, limit=9)
    assert [item.day for item in listed] == [TODAY, date(2026, 12, 25)]


# --- finding ---


async def test_words_and_vectors(engine: AsyncEngine, episodes: Episodes) -> None:
    session = await new_session(engine)
    summaries = {
        "Redis 的持久化, Redis 的淘汰, Redis 的锁, Redis 的集群, Redis": towards(0),
        "复习了 MVCC 和行锁, 又问了 Redis": towards(0, lean=0.5),
        "聊了周末的安排": towards(7),
        "复习了行锁": towards(0, "old"),
        "复习了索引": None,
    }
    upto = None
    for summary, embedding in summaries.items():
        last = (upto or 0) + 1
        assert await archived(
            episodes, session, summary, after=upto, upto=last, embedding=embedding
        )
        upto = last
    first, second, third, fourth, fifth = await episodes.list_by_day(TODAY, user_id=ALICE)

    # All the words once beat one of them five times.
    words = query_terms("Redis 的行锁")
    assert (await episodes.by_words(words, user_id=ALICE))[0] == second
    assert set(await episodes.by_words(["redis"], user_id=ALICE)) == {first, second}
    assert await episodes.by_words([], user_id=ALICE) == []

    # Only vectors of the same model are compared.
    assert await episodes.nearest(towards(0), user_id=ALICE) == [first, second, third]
    assert await episodes.without_vector("m", user_id=ALICE, limit=9) == [fourth, fifth]
    assert await episodes.without_vector("m", user_id=ALICE, limit=1) == [fourth]
    for episode in (fourth, fifth):
        assert await episodes.set_vector(episode.id, towards(20), user_id=ALICE)
    assert await episodes.without_vector("m", user_id=ALICE, limit=9) == []
    assert set((await episodes.nearest(towards(20), user_id=ALICE))[:2]) == {fourth, fifth}


async def test_the_number_of_candidates_is_limited(facts: Facts) -> None:
    for number in range(CANDIDATES + 1):
        await add(facts, f"redis {number}", embedding=towards(number))
    assert len(await facts.by_words(["redis"], user_id=ALICE)) == CANDIDATES
    assert len(await facts.nearest(towards(0), user_id=ALICE)) == CANDIDATES
    assert len(await facts.list_current(user_id=ALICE, limit=3)) == 3


# --- facts ---


async def test_the_same_fact_again(engine: AsyncEngine, facts: Facts) -> None:
    a, b, c = uuid4(), uuid4(), uuid4()
    fact = await stored(facts, "喜欢 Python", source_episode_ids=[a, b])
    await stored(facts, "喜欢 Go")
    assert await current(facts) == ["喜欢 Go", "喜欢 Python"]
    again = await add(facts, "喜欢Python。", kind=FactKind.PROFILE, source_episode_ids=[b, c])
    assert again.outcome is Outcome.CONFIRMED
    assert again.fact
    assert again.fact.confirmed_at > fact.confirmed_at
    changed = {"confirmed_at": again.fact.confirmed_at, "source_episode_ids": (a, b, c)}
    assert again.fact == fact.model_copy(update=changed)
    assert await current(facts) == ["喜欢 Python", "喜欢 Go"]
    assert await count(engine, memory_facts) == 2

    confirmed = await facts.confirm(fact.id, user_id=ALICE)
    assert confirmed.confirmed_at > again.fact.confirmed_at
    assert confirmed.source_episode_ids == (a, b, c)


async def test_versions(facts: Facts) -> None:
    first = await stored(facts, "喜欢 Java", embedding=towards(0), source_episode_ids=[uuid4()])
    source = uuid4()
    change = await updated(
        facts, first, "喜欢 Python", embedding=towards(0), source_episode_ids=[source]
    )
    assert change.outcome is Outcome.UPDATED
    second = change.fact
    assert second
    assert (second.version, second.source_episode_ids) == (2, (source,))
    # Only the kind differs, e.g. a weak topic that is mastered now.
    change = await updated(facts, second, "喜欢 Python", kind=FactKind.PROFILE)
    third = change.fact
    assert third
    assert (change.outcome, third.version, third.kind) == (Outcome.UPDATED, 3, FactKind.PROFILE)
    assert (await updated(facts, third, "喜欢python")).outcome is Outcome.CONFIRMED

    assert await current(facts) == ["喜欢 Python"]
    assert await facts.by_words(["java"], user_id=ALICE) == []
    assert await facts.nearest(towards(0), user_id=ALICE) == []  # the third has no vector yet
    assert [f.id for f in await facts.without_vector("m", user_id=ALICE, limit=9)] == [third.id]
    assert not await facts.set_vector(first.id, towards(3), user_id=ALICE)
    for fact in (first, second, third):
        history = await facts.history(fact.id, user_id=ALICE)
        assert [f.id for f in history] == [third.id, second.id, first.id]
        assert [f.superseded_by for f in history] == [None, third.id, second.id]
    assert (await facts.get(first.id, user_id=ALICE)).content == "喜欢 Java"

    # Someone who still knows an old version has to read again.
    assert await updated(facts, second, "喜欢 Rust") == Change(Outcome.STALE, None)
    with pytest.raises(FactNotFound):
        await facts.confirm(second.id, user_id=ALICE)
    # An old content may come back as a fact of its own.
    await stored(facts, "喜欢 Java")


async def test_an_update_to_what_another_fact_says(engine: AsyncEngine, facts: Facts) -> None:
    a, b, c = uuid4(), uuid4(), uuid4()
    old = await stored(facts, "喜欢 Java", source_episode_ids=[a])
    other = await stored(facts, "喜欢 Python", source_episode_ids=[b])
    change = await updated(facts, old, "喜欢Python", source_episode_ids=[c])
    assert change.outcome is Outcome.MERGED
    assert change.fact
    assert change.fact.id == other.id
    assert change.fact.source_episode_ids == (b, a, c)
    assert await current(facts) == ["喜欢 Python"]
    history = await facts.history(old.id, user_id=ALICE)
    assert [f.id for f in history] == [other.id, old.id]
    assert await count(engine, memory_facts) == 2


async def test_forgetting(engine: AsyncEngine, facts: Facts) -> None:
    first = await stored(facts, "喜欢 Java", embedding=towards(0))
    second = (await updated(facts, first, "喜欢 Python")).fact
    assert second
    kept = await stored(facts, "喜欢 Go")
    # The one who asks may have seen the old version.
    await facts.forget(first.id, user_id=ALICE)
    assert await current(facts) == ["喜欢 Go"]
    for fact in (first, second):
        for method in (facts.get, facts.history, facts.confirm, facts.forget):
            with pytest.raises(FactNotFound):
                await method(fact.id, user_id=ALICE)
        assert (await updated(facts, fact, "喜欢 Rust")).outcome is Outcome.STALE
        assert not await facts.set_vector(fact.id, towards(1), user_id=ALICE)
    assert await facts.by_words(["java", "python"], user_id=ALICE) == []
    assert await facts.nearest(towards(0), user_id=ALICE) == []
    async with engine.connect() as conn:
        rows = (await conn.execute(select(memory_tombstones))).all()
    assert {(r.fact_id, r.embedding_model) for r in rows} == {(first.id, "m"), (second.id, None)}
    assert all((r.embedding is None) == (r.embedding_model is None) for r in rows)

    # Neither version comes back by itself, in no way.
    for content in ("喜欢 Java", "喜欢python。"):
        assert await add(facts, content) == Change(Outcome.FORGOTTEN, None)
        assert await updated(facts, kept, content) == Change(Outcome.FORGOTTEN, None)
    assert await facts.list_current(user_id=ALICE, limit=9) == [kept]

    # The user's wish brings back this one, and not the other.
    assert (await add(facts, "喜欢 Python", explicit=True)).outcome is Outcome.ADDED
    assert (await add(facts, "喜欢 Python")).outcome is Outcome.CONFIRMED
    assert (await add(facts, "喜欢 Java")).outcome is Outcome.FORGOTTEN
    change = await updated(facts, kept, "喜欢 Java", explicit=True)
    assert change.outcome is Outcome.UPDATED
    assert await count(engine, memory_tombstones) == 0


async def test_forgetting_a_merged_fact(facts: Facts) -> None:
    old = await stored(facts, "喜欢 Java")
    other = await stored(facts, "喜欢 Python")
    await updated(facts, old, "喜欢 Python")
    await facts.forget(other.id, user_id=ALICE)
    assert await current(facts) == []
    assert (await add(facts, "喜欢 Java")).outcome is Outcome.FORGOTTEN


# --- at the same time ---


async def in_order(
    engine: AsyncEngine, user: str, *calls: Callable[[], Awaitable[Any]]
) -> list[Any]:
    """All wait for the lock of the user, and get it in this order."""
    waiting = text(
        "SELECT count(*) FROM pg_locks WHERE locktype = 'advisory' AND NOT granted "
        "AND database = (SELECT oid FROM pg_database WHERE datname = current_database())"
    )
    tasks: list[asyncio.Future[Any]] = []
    async with engine.begin() as holder, engine.connect() as watcher:
        await lock(holder, user)
        for number, call in enumerate(calls, 1):
            tasks.append(asyncio.ensure_future(call()))
            async with asyncio.timeout(4):
                while (await watcher.execute(waiting)).scalar_one() < number:
                    await asyncio.sleep(0.01)
    return await asyncio.gather(*tasks)


async def test_adding_the_same_at_once(engine: AsyncEngine, facts: Facts) -> None:
    changes = await asyncio.gather(*(add(facts, "喜欢 Python") for _ in range(5)))
    outcomes = sorted(change.outcome for change in changes)
    assert outcomes == [Outcome.ADDED, *[Outcome.CONFIRMED] * 4]
    assert await count(engine, memory_facts) == 1


@pytest.mark.parametrize("forget_first", [True, False])
@pytest.mark.parametrize("update_to", [None, "喜欢 Java", "喜欢 Python"])
async def test_forgetting_while_it_is_learned(
    engine: AsyncEngine, facts: Facts, forget_first: bool, update_to: str | None
) -> None:
    fact = await stored(facts, "喜欢 Java")

    async def learn() -> Change:
        if update_to:
            return await updated(facts, fact, update_to)
        return await add(facts, fact.content)

    async def forget() -> None:
        await facts.forget(fact.id, user_id=ALICE)

    await in_order(engine, ALICE, *((forget, learn) if forget_first else (learn, forget)))
    assert await current(facts) == []


async def test_updating_at_once(engine: AsyncEngine, facts: Facts) -> None:
    fact = await stored(facts, "喜欢 Java")
    changes = await in_order(
        engine,
        ALICE,
        lambda: updated(facts, fact, "喜欢 Python"),
        lambda: updated(facts, fact, "喜欢 Go"),
    )
    assert [change.outcome for change in changes] == [Outcome.UPDATED, Outcome.STALE]
    assert await current(facts) == ["喜欢 Python"]
