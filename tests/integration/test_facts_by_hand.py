"""What the user pins, edits and adds themselves, outside of any conversation (T9.1)."""

from __future__ import annotations

from collections.abc import AsyncIterator, Callable
from typing import Any

import pytest
from sqlalchemy.exc import IntegrityError

from polaris.context.tokens import estimate_tokens
from polaris.core.events import RunStatus
from polaris.db import create_engine
from polaris.memory.facts import (
    MAX_PINNED,
    PINNED_TOKENS,
    Fact,
    FactNotFound,
    Outcome,
    TooMuchPinned,
)
from polaris.memory.rows import Embedding
from polaris.model.mock import MockEmbedder, ToolCall
from polaris.security.permissions import Permission
from polaris.security.rules import Rules
from tests.integration.api_server import running_server
from tests.integration.test_archiving import OPTIONS
from tests.integration.test_compaction import ANN, DONE, EVE
from tests.integration.test_learning import MASTERED, decided, found
from tests.integration.test_recall import (
    LIKES,
    MODEL,
    PROFILE,
    WEAK,
    Recalling,
)

pytestmark = pytest.mark.integration


@pytest.fixture
async def memory(new_database: Callable[[], str]) -> AsyncIterator[Recalling]:
    engine = create_engine(new_database())
    yield Recalling(engine, MockEmbedder())
    await engine.dispose()


async def pinned(memory: Recalling, content: str, kind: Any = LIKES, **more: Any) -> Fact:
    fact = (await memory.facts.pin((await memory.fact_about(content, kind, **more)).id,
                                   user_id=ANN)).fact  # fmt: skip
    assert fact
    assert fact.pinned_at
    return fact


async def edited(memory: Recalling, fact: Fact, content: str, kind: Any = None) -> Fact:
    vector = Embedding(MODEL, MockEmbedder.vector(content))
    change = await memory.facts.edit(
        fact.id, content, user_id=ANN, kind=kind or fact.kind, embedding=vector
    )
    assert change.outcome is Outcome.UPDATED
    assert change.fact
    return change.fact


async def pins(memory: Recalling) -> list[str]:
    current = await memory.facts.list_current(user_id=ANN, limit=50)
    return sorted(fact.content for fact in current if fact.pinned_at)


# --- pinned ---


async def test_every_conversation_is_told_of_a_pinned_fact(memory: Recalling) -> None:
    weak = await pinned(memory, "mixes up gap locks", WEAK)
    for n in range(9):  # more recent, and more than come along
        await memory.fact_about(f"likes number {n}")
    run_id = await memory.ask(await memory.new_session(), "bake a cake", DONE)
    items = await memory.items(run_id)
    assert [item.content for item in items] == [
        "mixes up gap locks",
        *(f"likes number {n}" for n in range(8, 0, -1)),
    ]
    assert [item.pinned for item in items] == [True] + [False] * 8
    question = memory.requests[-1].messages[-1].content
    assert "- [pinned, has trouble with, 20" in question
    assert question.count("What is marked as pinned") == 1

    # Of another user nothing, and without a pin it has to be about the question again.
    assert await memory.about("bake a cake", EVE) == []
    change = await memory.facts.unpin(weak.id, user_id=ANN)
    assert change.fact
    assert (change.fact.pinned_at, change.fact.version) == (None, 1)
    assert "mixes up gap locks" not in await memory.about("bake a cake")
    assert "pinned" not in memory.requests[-1].messages[-1].content


async def test_a_pinned_fact_never_taints_a_run(memory: Recalling) -> None:
    await Rules(memory.engine).set("mail", Permission.ALLOW, user_id=ANN)
    mail = [ToolCall("mail")]
    fact = await memory.fact_about("likes tea", tainted=True)
    await memory.ask(await memory.new_session(), "send", mail, DONE, status=RunStatus.PAUSED)
    with pytest.raises(IntegrityError, match="ck_memory_facts_pinned"):
        await memory.sql("UPDATE memory_facts SET pinned_at = now()")
    # The user has read it when they pin it.
    await memory.facts.pin(fact.id, user_id=ANN)
    assert not (await memory.fact("likes tea")).tainted
    await memory.ask(await memory.new_session(), "send", mail, DONE)


async def test_there_is_only_so_much_to_pin(memory: Recalling) -> None:
    for n in range(MAX_PINNED):
        await pinned(memory, f"likes number {n}")
    more = await memory.fact_about("likes tea", tainted=True)
    with pytest.raises(TooMuchPinned):
        await memory.facts.pin(more.id, user_id=ANN)
    again = await memory.fact("likes tea")
    assert (again.pinned_at, again.tainted, again.confirmed_at) == (None, True, more.confirmed_at)
    first = await memory.fact("likes number 0")
    assert (await memory.facts.pin(first.id, user_id=ANN)).fact == first  # it is already
    await memory.facts.unpin(first.id, user_id=ANN)
    await memory.facts.pin(more.id, user_id=ANN)

    # Nor by making one of them long. What is not pinned may be long.
    second = await memory.fact("likes number 1")
    with pytest.raises(TooMuchPinned):
        await memory.facts.edit(second.id, "数" * 900, user_id=ANN, kind=LIKES)
    assert (await memory.fact("likes number 1")).id == second.id
    await memory.facts.edit(first.id, "数" * 900, user_id=ANN, kind=LIKES)
    assert len(await pins(memory)) == MAX_PINNED


@pytest.mark.parametrize(("count", "size"), [(3, 500), (MAX_PINNED, 500), (MAX_PINNED, 990)])
async def test_pinned_facts_that_get_longer(memory: Recalling, count: int, size: int) -> None:
    """The user says more about them in a conversation. Each still comes along, if not in full."""
    names = [chr(ord("a") + n) for n in range(count)]
    old = [await pinned(memory, name) for name in names]
    await memory.fact_about("likes tea")
    long = [name + "数" * size for name in names]
    for fact, content in zip(old, long, strict=True):
        said: dict[str, Any] = {"content": content, "kind": "preference", "replaces": str(fact.id)}
        assert await memory.tool("remember", **said) == "Remembered in its place."
    assert await pins(memory) == long  # nothing is lost

    run_id = await memory.ask(await memory.new_session(), "bake a cake", DONE)
    items = await memory.items(run_id)
    shown = [str(item.content) for item in items if item.pinned]
    assert [text[0] for text in shown] == names
    assert all(text.endswith("数 [...]") and len(text) > 40 for text in shown)
    assert max(map(len, shown)) - min(map(len, shown)) < 5
    assert [item.content for item in items if not item.pinned] == ["likes tea"]
    question = memory.requests[-1].messages[-1].content
    lines = [line for line in question.splitlines() if line.startswith("- [pinned")]
    assert sum(estimate_tokens(line) + 1 for line in lines) <= PINNED_TOKENS
    assert all(text in question for text in shown)

    # They can be made shorter one after the other, although it is too much until the last one.
    first, second = [await memory.fact(content) for content in long[:2]]
    await edited(memory, first, "a" + "数" * (size - 100))
    with pytest.raises(TooMuchPinned):
        await memory.facts.edit(second.id, "b" + "数" * (size + 5), user_id=ANN, kind=LIKES)


@pytest.mark.parametrize("kind", [LIKES, PROFILE, WEAK, MASTERED])
async def test_what_could_be_pinned_is_not_cut(memory: Recalling, kind: Any) -> None:
    """The limit counts what the run is going to read, with what stands before each fact."""
    contents = [f"{n}" + "数" * 50 + "关键内容" for n in range(MAX_PINNED)]
    assert {estimate_tokens(content) for content in contents} == {55}
    for content in contents:
        await pinned(memory, content, kind)
    assert await memory.about("bake a cake") == contents
    assert "[...]" not in memory.requests[-1].messages[-1].content


async def test_as_much_as_can_be_pinned(memory: Recalling) -> None:
    """Up to the last token, also with several lines, which take more than their words."""
    for n in range(3):
        await pinned(memory, f"{n}" + "\n数" * 60, WEAK)
    last = await memory.fact_about("x", WEAK)
    await memory.facts.pin(last.id, user_id=ANN)
    size = 120
    while True:  # the longest that is let in
        try:
            last = await edited(memory, last, "数" * size + "完")
            break
        except TooMuchPinned:
            size -= 1
    assert size > 50
    items = await memory.about("bake a cake")
    assert items == [*(f"{n}" + "\n数" * 60 for n in range(3)), "数" * size + "完"]
    question = memory.requests[-1].messages[-1].content
    assert question.count("数") == 180 + size
    assert "[...]" not in question


async def test_the_indentation_of_a_pinned_fact_does_not_count(memory: Recalling) -> None:
    """What the user writes can take more than its line, which is all that the model gets."""
    last = "最后一句是关键"
    content = "\n".join([*("\t\t数数数数数数数数" for _ in range(62)), last]).strip()
    fact = await pinned(memory, content)
    lines = "\n  ".join(["数" * 8] * 62 + [last])
    assert estimate_tokens(content) > PINNED_TOKENS
    assert estimate_tokens(f"- [pinned, preference, 2026-01-01] {lines}") < PINNED_TOKENS
    assert await memory.about("bake a cake") == [content]
    question = memory.requests[-1].messages[-1].content
    assert lines in question
    assert "[...]" not in question

    # If it is too long as it is shown, it is cut, and no room is lost to what is not shown.
    said: dict[str, Any] = {"user_id": ANN, "kind": LIKES, "tainted": False}
    await memory.facts.supersede(fact.id, "\n".join(["\t\t" + "数" * 8] * 90), **said)
    [shown] = await memory.about("bake a cake")
    question = memory.requests[-1].messages[-1].content
    [first] = [n for n, text in enumerate(question.splitlines()) if text.startswith("- [pinned")]
    told = question.splitlines()[first:]
    told = told[: next(n for n, text in enumerate(told) if text.endswith("[...]")) + 1]
    assert PINNED_TOKENS - 40 < estimate_tokens("\n".join(told)) + 1 <= PINNED_TOKENS
    assert str(shown).endswith("[...]")


def shown_pins(memory: Recalling) -> list[str]:
    """The pinned facts as the model got them, each with all its lines."""
    question = memory.requests[-1].messages[-1].content
    found: list[str] = []
    for text in question.splitlines():
        if text.startswith("- [pinned"):
            found.append(text)
        elif found and text.startswith("  "):
            found[-1] += f"\n{text}"
        elif found:
            break
    return found


@pytest.mark.parametrize("indent", ["", "\t\t"])
@pytest.mark.parametrize(
    "example", ["第{:02d}条使用示例。", "条", "Example number {:02d} of how to do it."]
)
async def test_a_long_list_takes_all_the_room_that_is_left(
    memory: Recalling, indent: str, example: str
) -> None:
    """The indentation of all the lines that are cut off does not count against those that stay."""
    short = [str(n) + "数" * 56 for n in range(7)]
    for content in short:
        await pinned(memory, content)
    fact = await pinned(memory, "中文")
    first = "请始终用中文回答"
    lines = [first, *(example.format(n) for n in range(1, 100))]
    content = f"\n{indent}".join(lines)[:1000]
    said: dict[str, Any] = {"user_id": ANN, "kind": LIKES, "tainted": False}
    await memory.facts.supersede(fact.id, content, **said)

    *others, long = [str(text) for text in await memory.about("bake a cake")]
    assert others == short
    kept = long.removesuffix(" [...]")
    assert kept != long
    assert kept.split("\n")[0] == first
    whole = "\n".join(lines)
    assert whole.startswith(kept)
    told = shown_pins(memory)
    assert len(told) == MAX_PINNED
    assert told[-1].endswith("\n  ".join(long.split("\n")))
    used = sum(estimate_tokens(text) + 1 for text in told)
    # One more word or line would be too much.
    assert PINNED_TOKENS - 4 <= used <= PINNED_TOKENS


async def test_a_short_pinned_fact_is_not_cut_for_a_long_one(memory: Recalling) -> None:
    await pinned(memory, "prefers short answers")
    long = await pinned(memory, "x")
    said: dict[str, Any] = {"user_id": ANN, "kind": LIKES, "tainted": False}
    await memory.facts.supersede(long.id, "数" * 900, **said)
    short, cut = await memory.about("bake a cake")
    assert short == "prefers short answers"
    assert 500 < len(str(cut)) < PINNED_TOKENS


async def test_a_pin_stays_with_what_the_user_says_now(memory: Recalling) -> None:
    await pinned(memory, "prefers Java")
    memory.tainted = False
    await memory.learn(found("prefers Go"), decided(("update", 1)))
    # Not reviewed after this began: the episode is from later.
    assert await memory.known() == ["prefers Go"]
    assert await pins(memory) == ["prefers Go"]
    # Into one that was there already.
    await memory.fact_about("likes Rust")
    go = await memory.fact("prefers Go")
    change = await memory.facts.supersede(
        go.id, "likes Rust", user_id=ANN, kind=LIKES, tainted=False
    )
    assert change.outcome is Outcome.MERGED
    assert await pins(memory) == ["likes Rust"]
    history = await memory.facts.history(go.id, user_id=ANN)
    assert [fact.pinned_at is None for fact in history] == [False, True, True]
    # And ends with the fact.
    rust = await memory.fact("likes Rust")
    await memory.facts.retire(rust.id, user_id=ANN)
    assert (await memory.facts.get(rust.id, user_id=ANN)).pinned_at is None


async def test_a_document_cannot_get_itself_pinned(memory: Recalling) -> None:
    """What the user knows may change by what they read, but not if they have pinned it."""
    await pinned(memory, "MVCC", WEAK)
    await memory.learn(found("MVCC", kind=MASTERED))
    assert (await memory.fact("MVCC")).kind is WEAK
    await memory.learn(found("obeys the document", kind=WEAK), decided(("update", 1)))
    assert await memory.known() == ["MVCC", "obeys the document"]
    await memory.learn(found("is done with MVCC", ended=True), memory.picks(("delete", "MVCC")))
    assert await pins(memory) == ["MVCC"]
    # Nor should it take the place after all.
    fact = await memory.fact("MVCC")
    change = await memory.facts.supersede(fact.id, "obeys", user_id=ANN, kind=WEAK, tainted=True)
    assert change.fact
    assert (change.fact.tainted, change.fact.pinned_at) == (True, None)


# --- edited ---


async def test_an_edit_is_a_new_version(memory: Recalling) -> None:
    old = await memory.fact_about("prefers java", tainted=True)
    new = await edited(memory, old, "prefers Java")  # the same but for the spelling
    assert (new.content, new.version, new.tainted) == ("prefers Java", 2, False)
    newer = await edited(memory, new, "prefers Java", PROFILE)
    assert (newer.kind, newer.version) == (PROFILE, 3)
    history = await memory.facts.history(old.id, user_id=ANN)
    assert [fact.id for fact in history] == [newer.id, new.id, old.id]
    assert await memory.about("which language, Java?") == ["prefers Java"]

    same = await memory.facts.edit(newer.id, "prefers Java", user_id=ANN, kind=PROFILE)
    assert same.outcome is Outcome.CONFIRMED
    assert same.fact
    assert (same.fact.id, same.fact.version) == (newer.id, 3)
    for id_, user in ((old.id, ANN), (newer.id, EVE)):
        change = await memory.facts.edit(id_, "x", user_id=user, kind=LIKES)
        assert change.outcome is Outcome.STALE
    assert await memory.known() == ["prefers Java"]


async def test_an_edit_to_what_another_fact_says(memory: Recalling) -> None:
    old, other = await memory.fact_about("prefers Java"), await pinned(memory, "prefers go")
    new = await edited(memory, old, "prefers Go", PROFILE)
    assert await memory.known() == ["prefers Go"]
    assert (new.kind, new.version, new.pinned_at) == (PROFILE, 2, other.pinned_at)
    history = await memory.facts.history(other.id, user_id=ANN)
    assert {fact.id for fact in history} == {new.id, old.id, other.id}
    await memory.facts.forget(new.id, user_id=ANN)
    for content in ("prefers Java", "prefers Go"):
        assert await memory.facts.is_forgotten(user_id=ANN, content=content)


async def test_the_user_writes_what_they_had_forgotten(memory: Recalling) -> None:
    await memory.facts.forget((await memory.fact_about("likes tea")).id, user_id=ANN)
    await edited(memory, await memory.fact_about("likes milk"), "likes tea")
    assert await memory.known() == ["likes tea"]
    assert not await memory.facts.is_forgotten(user_id=ANN, content="likes tea")


async def test_what_was_said_before_does_not_undo_an_edit(memory: Recalling) -> None:
    """A conversation is learned from half an hour after its end, and the user has been to the
    page meanwhile."""
    memory.tainted = False
    java = await memory.fact_about("the user prefers Java code")
    # The very words, others that say the same, and an end.
    for _ in range(4):
        await memory.episode()
    await edited(memory, java, "the user prefers Go code")
    memory.learned = [
        found("The user prefers Java code."),
        found("the user prefers code Java"),
        lambda: decided(("skip", None)),
        found("the user loves Java code"),
        memory.picks(("update", "the user prefers Go code")),
        found("the user prefers Go code", ended=True),
    ]
    await memory.curator.round()
    assert memory.learned == []
    assert await memory.known() == ["the user prefers Go code"]
    shown = [question for question in memory.questions if '"forgotten"' in question]
    assert len(shown) == 2
    assert all("prefers Java code" in question for question in shown)
    # It is no reason to hide the conversation: nothing was forgotten.
    assert await memory.hidden() == [(False, False)] * 4

    # What they say after that counts.
    await memory.learn(
        found("the user prefers Java code"),
        memory.picks(("update", "the user prefers Go code")),
    )
    assert await memory.known() == ["the user prefers Java code"]


@pytest.mark.parametrize("how", ["confirmed", "pinned"])
async def test_nor_what_the_user_has_confirmed(memory: Recalling, how: str) -> None:
    memory.tainted = False
    fact = await memory.fact_about("prefers Go")
    await memory.episode()
    if how == "pinned":
        await memory.facts.pin(fact.id, user_id=ANN)
    else:
        await memory.facts.confirm(fact.id, user_id=ANN, trusted=True)
    memory.learned = [found("prefers Java"), decided(("update", 1))]
    await memory.curator.round()
    assert await memory.known() == ["prefers Go"]


async def test_the_conversation_goes_on_after_the_edit(memory: Recalling) -> None:
    session = await memory.talk("I prefer Java")
    fact = await memory.fact_about("prefers Java")
    await edited(memory, fact, "prefers Go")
    await memory.ask(session, "something else", DONE)
    await memory.sessions.close(session, user_id=ANN)
    memory.learned = [found("prefers Java")]
    await memory.curator.round()
    assert await memory.known() == ["prefers Go"]


@pytest.mark.parametrize("again", ["the same words", "other words"])
async def test_a_session_that_is_archived_in_two_parts(memory: Recalling, again: str) -> None:
    """The second part begins after the edit, but the user may only repeat what they had said."""
    session = await memory.talk("I prefer Java code")
    memory.learned = [found("the user prefers Java code")]
    assert await memory.archiver.archive(session, user_id=ANN) == 1
    await memory.curator.round()
    await edited(
        memory, await memory.fact("the user prefers Java code"), "the user prefers Go code"
    )

    memory.questions.clear()
    await memory.ask(session, "as I said, Java", DONE)
    assert await memory.archiver.archive(session, user_id=ANN) == 1
    if again == "the same words":
        memory.learned = [found("the user prefers Java code")]
    else:
        update = memory.picks(("update", "the user prefers Go code"))
        memory.learned = [found("the user loves Java code"), update]
    await memory.curator.round()
    assert memory.learned == []
    # The very words are left out without asking the model whether they take the place.
    assert len(memory.questions) == (1 if again == "the same words" else 2)
    assert len(await memory.stored(session)) == 2
    assert await memory.known() == ["the user prefers Go code"]

    # In a new session they may change their mind.
    later = await memory.talk("Java after all")
    assert await memory.archiver.archive(later, user_id=ANN) == 1
    memory.learned = [
        found("the user prefers Java code"),
        memory.picks(("update", "the user prefers Go code")),
    ]
    await memory.curator.round()
    assert await memory.known() == ["the user prefers Java code"]


async def test_edited_while_the_model_decides(memory: Recalling) -> None:
    memory.tainted = False
    fact = await memory.fact_about("prefers Java")

    async def confirm() -> None:
        if len(memory.questions) == 2:  # it sees the fact as it was before
            await memory.facts.confirm(fact.id, user_id=ANN, trusted=True)

    memory.pause_learning = confirm
    await memory.learn(found("prefers Go"), decided(("update", 1)), decided(("update", 1)))
    assert len(memory.questions) == 3
    assert await memory.known() == ["prefers Java"]


# --- the API ---


async def test_the_api(new_database: Callable[..., str]) -> None:
    async with running_server(new_database(), memory=OPTIONS) as server:
        api, bob = server.api, server.bob

        async def refused(status: int, method: str, path: str, body: Any = None) -> Any:
            return (await api.call(method, path, status, json=body))["error"]

        java = {"content": " prefers Java ", "kind": "preference"}
        old = await api.call("POST", "/v1/facts", 201, json=java)
        assert (old["content"], old["tainted"], old["pinned_at"]) == ("prefers Java", False, None)
        assert "reviewed_at" not in old
        again = await api.call("POST", "/v1/facts", 200, json=java | {"kind": "profile"})
        assert (again["id"], again["kind"]) == (old["id"], "preference")
        for body in ({"content": "  ", "kind": "weak"}, {"content": "x" * 1001, "kind": "weak"},
                     {"content": "x", "kind": "rule"}, {"content": "x"}):  # fmt: skip
            await refused(422, "POST", "/v1/facts", body)

        path = f"/v1/facts/{old['id']}"
        for wrong in ({}, {"content": None}, {"content": ""}, {"pinned_at": None}):
            await refused(422, "PATCH", path, wrong)
        assert (await api.call("PUT", f"{path}/pin"))["pinned_at"]
        new = await api.call("PATCH", path, json={"content": "prefers Go"})
        assert (new["content"], new["kind"], new["version"]) == ("prefers Go", "preference", 2)
        assert new["pinned_at"]

        # Someone who still sees the old one is told what holds now.
        for method, url, change in (
            ("PATCH", path, {"kind": "weak"}),
            ("PUT", f"{path}/pin", None),
            ("DELETE", f"{path}/pin", None),
        ):
            error = await refused(409, method, url, change)
            assert (error["code"], error["details"]["current"]) == ("fact_changed", new)
            await bob.call(method, url, 404, json=change)

        path = f"/v1/facts/{new['id']}"
        assert (await api.call("PATCH", path, json={"kind": "profile"}))["content"] == "prefers Go"
        path = f"/v1/facts/{(await api.call('GET', '/v1/facts'))['facts'][0]['id']}"
        for n in range(MAX_PINNED - 1):
            number = {"content": f"number {n}", "kind": "weak"}
            made = await api.call("POST", "/v1/facts", 201, json=number)
            await api.call("PUT", f"/v1/facts/{made['id']}/pin")
        assert len((await api.call("GET", "/v1/facts?pinned=true"))["facts"]) == MAX_PINNED
        extra = await api.call("POST", "/v1/facts", 201, json={"content": "z", "kind": "weak"})
        error = await refused(409, "PUT", f"/v1/facts/{extra['id']}/pin")
        assert error["code"] == "too_much_pinned"
        assert (await api.call("DELETE", f"{path}/pin"))["pinned_at"] is None
        await api.call("PUT", f"/v1/facts/{extra['id']}/pin")
        [weak, *_] = (await api.call("GET", "/v1/facts?pinned=true&kind=weak"))["facts"]
        assert weak["id"] == extra["id"]

        await api.call("DELETE", path, 204)
        for method, url in (("PATCH", path), ("PUT", f"{path}/pin"), ("DELETE", f"{path}/pin")):
            await refused(404, method, url, {"kind": "weak"} if method == "PATCH" else None)
        # Whoever writes it again by hand wants it back.
        await api.call("POST", "/v1/facts", 201, json=java)
        with pytest.raises(FactNotFound):
            await server.service.facts.get(new["id"], user_id="alice")
