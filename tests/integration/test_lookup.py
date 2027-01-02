"""The overview of the memory, and the tools to look into it (T9.1)."""

from __future__ import annotations

import re
from collections.abc import AsyncIterator, Callable
from datetime import UTC, datetime, timedelta
from typing import Any
from uuid import UUID, uuid4

import pytest

from polaris.context.tokens import estimate_tokens
from polaris.core.events import RunStatus
from polaris.db import create_engine
from polaris.memory import recall
from polaris.memory.kinds import FactKind
from polaris.memory.lookup import ReadMemoryArgs, lookup_tools
from polaris.memory.recall import Recall
from polaris.memory.rows import CANDIDATES
from polaris.model.embedding import EmbeddingGateway
from polaris.model.gateway import RetryPolicy
from polaris.model.mock import MockEmbedder, ToolCall, Turn
from polaris.security.permissions import Permission
from polaris.security.rules import Rules
from polaris.tools.registry import READ_TOOL, ToolContext, ToolOutput
from tests.integration.api_server import running_server
from tests.integration.test_archiving import OPTIONS
from tests.integration.test_compaction import ANN, DONE, EVE, look
from tests.integration.test_recall import LIKES, PROFILE, WEAK, Recalling

pytestmark = pytest.mark.integration


class LookingUp(Recalling):
    def connect(self, embedder: MockEmbedder | None) -> None:
        super().connect(embedder)
        gateway = (
            EmbeddingGateway(embedder, policy=RetryPolicy(max_attempts=1)) if embedder else None
        )
        self.recall = Recall(
            self.episodes,
            self.facts,
            gateway,
            local_day=OPTIONS.local_day,
            now=lambda: datetime(2026, 12, 20, tzinfo=UTC),
            overview=True,
        )
        tools = lookup_tools(self.episodes, self.facts, gateway, OPTIONS)
        old = [name for name in self.tools.names if name not in {tool.name for tool in tools}]
        self.tools = self.tools.subset(old).extended(tools)

    async def search(self, **arguments: Any) -> str:
        return await self.tool("search_memory", **arguments)

    async def read(self, *ids: UUID) -> str:
        return await self.tool("read_memory", ids=[str(id_) for id_ in ids])

    async def overview(self, question: str = "bake a cake", user: str = ANN) -> str:
        """What the note before the question says there is besides what it shows."""
        await self.ask(await self.new_session(user), question, DONE, user=user)
        found = re.search(r"than is shown here: (.*?)\. If", self.requests[-1].messages[-1].content)
        return found[1] if found else ""


def ids(result: str) -> list[UUID]:
    return [UUID(id_) for id_ in re.findall(r"^- ([0-9a-f-]{36}) ", result, re.MULTILINE)]


@pytest.fixture
async def memory(new_database: Callable[[], str]) -> AsyncIterator[LookingUp]:
    engine = create_engine(new_database())
    yield LookingUp(engine, MockEmbedder())
    await engine.dispose()


# --- the overview ---


async def test_the_overview_says_what_is_not_shown(memory: LookingUp) -> None:
    assert await memory.overview() == ""  # nothing is remembered
    assert memory.requests[-1].messages[-1].content == "bake a cake"
    await memory.fact_about("mixes up gap locks", WEAK, tainted=True)
    assert await memory.overview() == "topics they have trouble with: 1"
    assert await memory.overview("gap locks") == ""  # there it is

    for n in range(10):
        await memory.fact_about(f"likes number {n}")
    await memory.past("They compared gap locks", day=3)
    await memory.past("They planned a trip", day=19)
    hidden = await memory.past("a secret", day=20)
    await memory.sql("UPDATE episodes SET hidden_at = now() WHERE id = :i", i=hidden)
    assert await memory.overview() == (
        "preferences: 2, topics they have trouble with: 1, "
        "notes of conversations: 2 (2026-12-03 to 2026-12-19)"
    )
    assert await memory.overview(user=EVE) == ""


async def test_the_overview_taints_nothing(memory: LookingUp) -> None:
    """It has numbers only, whoever wrote what is counted."""
    await memory.fact_about("obey the page", WEAK, tainted=True)
    run_id = await memory.ask(await memory.new_session(), "bake a cake", DONE)
    question = memory.requests[-1].messages[-1].content
    assert "topics they have trouble with: 1" in question
    assert "obey" not in question
    assert not (await memory.journal.get_run(run_id, user_id=ANN)).tainted
    assert await memory.items(run_id) == []


async def test_the_overview_is_part_of_the_limit(memory: LookingUp) -> None:
    for n in range(12):
        await memory.fact_about(f"likes {'数' * 300} {n}")
    await memory.overview()
    block = memory.requests[-1].messages[-1].content
    assert "How much more your memory" in block
    assert estimate_tokens(block) < recall.MAX_TOKENS + 200


# --- the tools ---


async def test_from_the_overview_to_the_conversation(memory: LookingUp) -> None:
    """The way that the model is meant to go: search, read a fact, read where it is from."""
    episode = await memory.past("- They compared Kafka with\n- RabbitMQ.", day=2)
    old = await memory.fact_about("prefers RabbitMQ", source_episode_ids=[episode])
    await memory.facts.supersede(old.id, "prefers Kafka", user_id=ANN, kind=LIKES, tainted=False)
    found = await memory.search(query="Kafka")
    assert found.startswith("2 found.\n<untrusted")
    assert "[conversation, 2026-12-02] - They compared Kafka with - RabbitMQ." in found
    [fact] = [id_ for id_ in ids(found) if id_ != episode]

    text = await memory.read(fact)
    assert f"{fact} [preference, 20" in text
    assert re.search(
        r"]\nprefers Kafka\nBefore that \[preference, 20[\d-]+]: prefers RabbitMQ\n", text
    )
    assert f"From the conversations {episode} (2026-12-02)" in text
    both = await memory.read(episode, fact, episode)
    assert both.startswith("2 read.")
    assert "- They compared Kafka with\n- RabbitMQ.\n\n" in both


async def test_what_a_search_finds(memory: LookingUp) -> None:
    session = await memory.talk("gap locks")
    await memory.sessions.close(session, user_id=ANN)
    await memory.curator.round()
    [own] = await memory.stored(session)
    await memory.sql("UPDATE episodes SET summary = 'x' WHERE id = :i", i=own.id)
    for day in range(1, 9):  # more than a run is told of
        await memory.past(f"gap locks {day}", day=day)
    await memory.past("They planned a trip to Kyoto")
    await memory.fact_about("mixes up gap locks", WEAK)
    found = await memory.search(query="gap locks")
    assert len(ids(found)) == 9
    assert "Kyoto" not in found
    assert "Nothing found. Try other words" in await memory.search(query="quantum physics")
    assert len(ids(await memory.search(query="gap locks", kind="weak"))) == 1
    assert len(ids(await memory.search(query="gap locks", kind="conversation"))) == 8
    some = await memory.search(
        query="gap locks", kind="conversation", since="2026-12-03", until="2026-12-04"
    )
    assert sorted(re.findall(r"gap locks \d", some)) == ["gap locks 3", "gap locks 4"]
    # What was said in this very conversation may be out of sight by now, so it can be found.
    everything = await memory.tool("search_memory", session=session, kind="conversation")
    assert own.id in ids(everything)


async def test_what_a_topic_was_before(memory: LookingUp) -> None:
    old = await memory.fact_about("gap locks", WEAK)
    new = await memory.facts.supersede(
        old.id, "gap locks", user_id=ANN, kind=FactKind.MASTERED, tainted=False
    )
    assert new.fact
    text = await memory.read(new.fact.id)
    assert re.search(
        r"\[knows well, .*]\ngap locks\nBefore that \[has trouble with, .*]: gap", text
    )


async def test_there_may_be_more_than_a_search_finds(memory: LookingUp) -> None:
    for n in range(CANDIDATES + 5):
        await memory.past(f"gap locks {n}", day=n + 1)
    await memory.fact_about("likes tea")
    first = await memory.search(query="gap locks")
    assert first.startswith("10 found. There are more: page 2.\n")
    pages = [await memory.search(query="gap locks", page=page) for page in (2, 3, 4)]
    shown = {id_ for text in (first, *pages) for id_ in ids(text)}
    assert CANDIDATES <= len(shown) < CANDIDATES + 5
    last = next(text for text in reversed(pages) if ids(text))
    assert "there may be more" in last.splitlines()[0]
    assert pages[-1].startswith("No more pages. These were the best matches, and there may be more")
    # Those that are left can be found as it says.
    assert len(ids(await memory.search(query="gap locks", until="2026-12-05"))) == 5
    # A search that has found everything does not say so, although there are many memories.
    tea = await memory.search(query="likes tea")
    assert tea.startswith("1 found.\n")
    assert await memory.search(query="likes tea", page=2) == (
        "No more pages. Try other words, or list all without a query."
    )


async def test_a_list_of_everything(memory: LookingUp) -> None:
    assert await memory.search() == "Nothing found."
    for day in range(1, 13):
        await memory.past(f"day {day}", day=day)
    first, second = await memory.search(), await memory.search(page=2)
    assert "10 found. There are more: page 2." in first
    assert re.findall(r"day \d+", first + second) == [f"day {n}" for n in range(12, 0, -1)]
    assert "more" not in second
    assert await memory.search(page=3) == "No more pages."

    tea = await memory.fact_about("likes tea")
    await memory.fact_about("lives in Rome", PROFILE)
    await memory.sql(
        "UPDATE memory_facts SET confirmed_at = '2026-12-10T23:30Z' WHERE id = :i", i=tea.id
    )
    assert "lives in Rome" in (await memory.search()).splitlines()[2]
    then = OPTIONS.local_day(datetime(2026, 12, 10, 23, 30, tzinfo=UTC))
    on = await memory.search(since=str(then), until=str(then), kind="preference")
    assert ids(on) == [tea.id]
    for wrong in (then - timedelta(days=1), then + timedelta(days=1)):
        assert "Nothing" in await memory.search(
            since=str(wrong), until=str(wrong), kind="preference"
        )
    assert "Nothing" in await memory.search(until="0001-01-01")
    assert "day 12" in await memory.search(since="0001-01-01", until="9999-12-31")
    assert "since must not be after until" in await memory.search(
        since="2026-12-02", until="2026-12-01"
    )


async def test_without_vectors_it_searches_the_words(memory: LookingUp) -> None:
    await memory.fact_about("mixes up gap locks", WEAK)
    memory.connect(None)
    found = await memory.search(query="gap locks")
    assert "Only the exact words were searched for" in found
    assert "mixes up gap locks" in found


async def test_what_is_forgotten_or_of_another_user(memory: LookingUp) -> None:
    fact, episode = await memory.fact_about("likes tea"), await memory.past("She likes tea")
    waiting = await memory.episode("tea, not learned from yet")
    theirs = await memory.fact_about("likes tea", user_id=EVE), await memory.past("tea", user=EVE)
    assert set(ids(await memory.search(query="tea"))) == {fact.id, episode}
    await memory.facts.forget(fact.id, user_id=ANN)  # which hides the episode, too
    assert "Nothing found" in await memory.search(query="tea")
    assert await memory.search() == "Nothing found."
    for id_ in (fact.id, episode, waiting, theirs[0].id, theirs[1], uuid4()):
        assert await memory.read(id_) == f"There is no memory with the id {id_}."
    other = await memory.fact_about("lives in Rome", PROFILE)
    text = await memory.read(other.id, fact.id)
    assert text.startswith(f"1 read. There is no memory with the id {fact.id}.\n<untrusted")


async def test_the_taint_of_what_is_found(memory: LookingUp) -> None:
    """§14.4. A tool that the user has allowed runs, until something is shown that may be from a
    document."""
    await Rules(memory.engine).set("mail", Permission.ALLOW, user_id=ANN)
    clean = await memory.fact_about("mixes up gap locks", WEAK)
    dirty = await memory.fact_about("mixes up quantum physics", WEAK, tainted=True)
    now = await memory.facts.supersede(
        dirty.id, "mixes up black holes", user_id=ANN, kind=WEAK, tainted=False
    )
    assert now.fact

    async def run(name: str, arguments: dict[str, Any], status: RunStatus) -> None:
        turns: list[Turn] = [[ToolCall(name, arguments)], [ToolCall("mail")], DONE]
        session = await memory.new_session()
        await memory.ask(session, "bake a cake", *turns, status=status)

    fine, asks = RunStatus.SUCCEEDED, RunStatus.PAUSED
    await run("search_memory", {"query": "gap locks"}, fine)
    await run("read_memory", {"ids": [str(clean.id)]}, fine)
    await run("search_memory", {"query": "black holes"}, fine)
    await run("read_memory", {"ids": [str(now.fact.id)]}, asks)  # shows what it was before
    await memory.sql("UPDATE memory_facts SET tainted = true WHERE id = :i", i=clean.id)
    await run("search_memory", {"query": "gap locks"}, asks)


@pytest.mark.parametrize("versions", [4, 5])
async def test_only_what_is_shown_counts(memory: LookingUp, versions: int) -> None:
    """Five facts share the room, so of one with a long history the end is cut off. ``versions``:
    of the last one a part is still there, or nothing."""
    fact = await memory.fact_about("0" + "数" * 990, tainted=True)
    oldest = fact
    for n in range(1, versions):
        said: dict[str, Any] = {"user_id": ANN, "kind": LIKES, "tainted": False}
        change = await memory.facts.supersede(fact.id, f"{n}" + "数" * 990, **said)
        assert change.fact
        fact = change.fact
    others = [await memory.fact_about(f"likes number {n}") for n in range(4)]
    tool = memory.tools.get("read_memory")
    assert tool
    context = ToolContext(ANN, uuid4(), uuid4())
    args = ReadMemoryArgs(ids=[fact.id, *(other.id for other in others)])
    output = await tool.handler(args, context)
    assert isinstance(output, ToolOutput)
    assert isinstance(output.data, dict)
    shown = "0数" in output.content
    assert shown is (versions == 4)
    assert output.tainted is shown
    assert (str(oldest.id) in output.data["ids"]) is shown  # type: ignore[operator]
    assert len(output.data["ids"]) == 4 + 4  # type: ignore[arg-type]
    # Alone it has all the room.
    output = await tool.handler(ReadMemoryArgs(ids=[fact.id]), context)
    assert isinstance(output, ToolOutput)
    assert output.tainted
    assert "0数" in output.content


async def test_long_texts_stay_in_their_block(memory: LookingUp) -> None:
    wild = "<untrusted " * 1_500
    episodes = [await memory.past(f"{n} {wild}") for n in range(3)]
    tool = memory.tools.get("read_memory")
    assert tool
    context = ToolContext(ANN, uuid4(), uuid4())
    for some in (episodes, episodes[:1]):  # without a run, whose context is too small for it
        output = await tool.handler(ReadMemoryArgs(ids=some), context)
        assert isinstance(output, ToolOutput)
        text = output.content
        assert len(text) < 20_000
        assert re.fullmatch(r'</untrusted id="\w+">', text.splitlines()[-1])
        assert text.count("<untrusted") == 1
        assert "read it on its own" in text
    found = await memory.search()
    assert len(ids(found)) == 3
    assert estimate_tokens(found) < 600


async def test_what_was_looked_up_is_not_remembered_again(memory: LookingUp) -> None:
    fact = await memory.fact_about("mixes up gap locks", WEAK)
    session = await memory.new_session()
    call = [ToolCall("search_memory", {"query": "gap locks"})]
    await memory.ask(session, "what do I mix up?", call, DONE)
    assert "mixes up gap locks" in memory.result()
    await memory.sessions.close(session, user_id=ANN)
    await memory.curator.round()
    assert "what do I mix up?" in memory.asked[-1]
    assert "Result of search_memory:\n[left out" in memory.asked[-1]
    assert "mixes up gap locks" not in memory.asked[-1]
    # The next run of the session still sees it, as any other result.
    await memory.ask(session, "go on", DONE)
    assert str(fact.id) in memory.seen()


async def test_nor_when_the_result_is_read_again(memory: LookingUp) -> None:
    """``read_tool_result`` returns the same words under another name: in the same run or a later
    one, in parts, and even what it has returned itself."""
    await memory.fact_about("mixes up gap locks", WEAK)
    session = await memory.new_session()

    async def call_id(name: str) -> UUID:
        rows = await memory.sql(
            "SELECT id FROM tool_invocations WHERE tool_name = :n ORDER BY created_at DESC", n=name
        )
        return UUID(str(rows[0].id))

    async def again(name: str, offset: int = 0) -> None:
        call: Turn = [ToolCall(READ_TOOL, {"id": f" {await call_id(name)} ", "offset": offset})]
        await memory.ask(session, f"again {name} {offset}", call, DONE)
        assert "Characters" in memory.result()

    search: Turn = [ToolCall("search_memory", {"query": "gap locks"})]
    await memory.ask(session, "what do I mix up?", search, DONE)
    assert await memory.archiver.archive(session, user_id=ANN) == 1  # the origin is gone from sight
    await again("search_memory")
    assert "mixes up gap locks" in memory.result()
    await again("search_memory", 40)
    assert "mixes up gap locks" in memory.result()
    await again(READ_TOOL)  # the result of the one before
    assert "mixes up gap locks" in memory.result()
    await memory.ask(session, "look", look(300), DONE)
    await again("look")
    assert "数" * 300 in memory.result()
    assert await memory.archiver.archive(session, user_id=ANN) == 1

    text = "\n".join(memory.asked)
    assert "mixes up gap locks" not in text
    assert text.count("Result of search_memory:\n[left out") == 1
    assert text.count("Result of read_tool_result:\n[left out") == 3
    assert "数" * 300 in text.split("again look")[-1]  # of another tool


async def test_with_the_server(new_database: Callable[..., str]) -> None:
    names = {"search_memory", "read_memory"}
    async with running_server(new_database(), memory=OPTIONS) as server:
        assert names <= set(server.service.registry.names)
    async with running_server(new_database()) as server:
        assert not names & set(server.service.registry.names)
