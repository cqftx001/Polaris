"""What the parts of ``polaris.skills`` decide without a database (T8.1)."""

from __future__ import annotations

import json
from dataclasses import replace
from datetime import UTC, datetime
from types import SimpleNamespace
from typing import Any, cast
from uuid import UUID, uuid4

import pytest

from polaris.context.compaction import ContextLimits
from polaris.core.budget import BudgetUsage, TokenUsage
from polaris.core.events import RunStatus
from polaris.core.loop import OUT_OF_DAILY_TOKENS, AgentLoop
from polaris.core.quota import Quota, QuotaOptions
from polaris.ext.skills import Skill, parse, render
from polaris.memory.writing import Writer
from polaris.model.gateway import ModelGateway
from polaris.model.mock import EmitUsage, Fail, MockProvider, Text, Turn
from polaris.model.openai_compat import OpenAICompatProvider, ProviderConfig
from polaris.model.types import CallPurpose, ModelErrorKind, ModelRequest, QuotaExceeded
from polaris.rag.terms import query_terms
from polaris.security.permissions import Permission
from polaris.security.rules import Rule
from polaris.skills.drafting import (
    _SIZES,
    Known,
    LookFailed,
    LookTooLarge,
    _is_known,
    _named_tools,
    _question,
    draft_skill,
    read_draft,
)
from polaris.skills.material import Example
from polaris.skills.status import SkillStatus
from polaris.skills.store import Arm, Draft, Result, SkillVersion, Task, _uses, parent_ref
from polaris.skills.trial import (
    Verdict,
    compare,
    key,
    read_grades,
    read_ref,
    read_tasks,
    setup_for,
    setup_of,
    simulated,
)
from polaris.tools.executor import ToolExecutor
from polaris.tools.registry import (
    ServerPolicy,
    SideEffect,
    Tool,
    ToolArgs,
    ToolContext,
    ToolRegistry,
)

BODY = "1. Look with `look`.\n2. Save it with `save_note`.\n3. Say in one sentence what was saved."


def answer(**change: Any) -> str:
    return json.dumps(
        {
            "action": "new",
            "name": "jot-down",
            "description": "Look something up and save it.",
            "body": BODY,
            "tools": ["look"],
            "runs": [1, 2, 3],
        }
        | change
    )


def version(**change: Any) -> SkillVersion:
    fields: dict[str, Any] = {
        "id": uuid4(),
        "user_id": "ann",
        "name": "jot-down",
        "description": "Look something up and save it.",
        "text": BODY,
        "version": None,
        "status": SkillStatus.READY,
        "reason": None,
        "base_id": None,
        "tools": ("look",),
        "source_run_ids": (),
        "tasks": None,
        "results": {},
        "created_at": datetime.now(UTC),
        "decided_at": None,
        "activated_at": None,
    }
    return SkillVersion(**(fields | change))


def test_what_is_written_can_be_read_again() -> None:
    odd = 'Use when: "x" # not a comment\n--- or 中文'
    assert parse(render("a-b", odd, BODY)) == ("a-b", " ".join(odd.split()), BODY)


def test_a_usable_draft() -> None:
    read = read_draft(f"Here it is:\n```json\n{answer()}\n```", 3, [])
    assert (read.name, read.body, read.runs) == ("jot-down", BODY, [1, 2, 3])
    assert read_draft('{"action": "none"}', 3, []).action == "none"
    assert read_draft(answer(action="update"), 3, ["jot-down"]).action == "update"


@pytest.mark.parametrize(
    "change",
    [
        {"name": "Jot Down"},
        {"name": "../x"},
        {"description": ""},
        {"description": "x" * 301},
        {"body": "Do it."},
        {"body": "x" * 6_001},
        {"runs": [1, 4]},
        {"runs": [0]},
        {"action": "update"},  # nothing can be improved
        {"action": "delete"},
    ],
)
def test_an_unusable_draft_is_asked_for_again(change: dict[str, Any]) -> None:
    with pytest.raises(ValueError):
        read_draft(answer(**change), 3, [])


def test_the_tools_that_a_text_names() -> None:
    tools = {"look", "send", "save_note", "mcp__mail__send"}
    text = (
        "Look at it, then `send` it or save_note. Never mcp__mail__send, mcp__new__tool, my_name."
    )
    assert _named_tools(text, tools) == {"send", "save_note", "mcp__mail__send", "mcp__new__tool"}


@pytest.mark.parametrize(
    ("text", "named"),
    [
        ("先用run_python算一遍", {"run_python"}),
        ("用run_python工具，再调用mcp__mail__send发送", {"run_python", "mcp__mail__send"}),
        ("最后调用mail发给用户", {"mail"}),
        ("用mail工具发送", {"mail"}),
        ("call mail, then the look tool", {"mail", "look"}),
        ("`mail(to)` or look(x)", {"mail", "look"}),
        ("用mcp__new__tool查一下", {"mcp__new__tool"}),  # there is none
        ("run_python_2 and my_run_python are other names", set()),
        ("mcp__a__get-all", {"mcp__a__get-all"}),  # and not mcp__a__get
        # Words, and not tools.
        ("Look at the mail and remember it. 看一下mail里的内容。", set()),
        ("the call is about mail", set()),
    ],
)
def test_the_tools_that_a_chinese_text_names(text: str, named: set[str]) -> None:
    tools = {
        "run_python", "mail", "look", "remember", "mcp__mail__send", "mcp__a__get",
        "mcp__a__get-all",
    }  # fmt: skip
    assert _named_tools(text, tools) == named


def test_what_is_known_already() -> None:
    draft = Draft("jot-down", "Look something up and save it.", BODY, (), ())
    nothing = Known([], [], [])
    assert not _is_known(draft, nothing)
    other = replace(draft, name="other", description="Plan a week of training.")
    assert _is_known(replace(other, name="jot-down"), Known([], [version()], []))  # the name
    assert _is_known(replace(draft, name="keep"), Known([], [version()], []))  # what it is for
    assert _is_known(replace(draft, name="keep"), Known([], [], [version()]))  # it was rejected
    assert _is_known(draft, Known([Skill("jot-down", "x", "y")], [], []))
    assert not _is_known(other, Known([], [version()], []))
    # An improvement is like the one that it improves.
    base = version(status=SkillStatus.ACTIVE, version=1)
    better = replace(draft, base_id=base.id, text=BODY + "\n4. Check it.")
    assert not _is_known(better, Known([], [base], [version(base_id=base.id)]))
    assert _is_known(replace(better, text=BODY), Known([], [base], []))


def test_an_improvement_that_was_rejected_does_not_come_again() -> None:
    base = version(status=SkillStatus.ACTIVE, version=1)
    text = BODY + "\n4. Check it."
    rejected = version(status=SkillStatus.REJECTED, base_id=base.id, text=text)
    known = Known([], [base], [rejected])
    better = Draft("jot-down", rejected.description, text, (), (), base.id)
    assert _is_known(better, known)
    assert _is_known(replace(better, text=text.replace("\n", "\n\n") + "\n"), known)
    # Another description does not make it another improvement.
    assert _is_known(replace(better, description="Something else."), known)
    # One that says something else is welcome, although it is for the same.
    assert not _is_known(replace(better, text=text + "\n5. Ask if it is unclear."), known)


def tasks(*questions: str, expect: Any = ("It was saved.",)) -> str:
    return json.dumps([{"question": q, "expect": list(expect)} for q in questions])


def test_tasks_are_new_and_can_be_graded() -> None:
    asked = [set(query_terms("Look up the tides and note them down"))]
    found = read_tasks(tasks("the moon", "the sun", "a comet", "one too many"), asked)
    assert [task.question for task in found] == ["the moon", "the sun", "a comet"]
    for bad in (
        tasks("the moon", "the sun"),
        tasks("the moon", "the sun", " "),
        tasks("a", "b", "c", expect=()),
        tasks("a", "b", "c", expect=["x"] * 5),
        tasks("a", "b", "c", expect=[" "]),
        tasks("the moon", "the sun", "Note down the tides, look them up"),
        tasks("the moon", "the moon", "the moon"),
        tasks("the moon", "the sun", "The  Moon?"),
        tasks("the moon", "?", "?"),  # without any words
    ):
        with pytest.raises(ValueError):
            read_tasks(bad, asked)


def test_grades() -> None:
    assert read_grades(
        '[{"expectation": 2, "met": false}, {"expectation": 1, "met": true}]', 2
    ) == (
        True,
        False,
    )
    twice = [{"expectation": 1, "met": True}, {"expectation": 2, "met": True}]
    for bad in (
        '[{"expectation": 1, "met": true}]',
        '[{"expectation": 1, "met": "yes"}]',
        "[]",
        json.dumps([*twice, {"expectation": 1, "met": False}]),
        json.dumps([*twice, {"expectation": 2, "met": True}]),
        json.dumps([*twice, {"expectation": 3, "met": True}]),
        json.dumps([{"expectation": 0, "met": True}, *twice]),
    ):
        with pytest.raises(ValueError):
            read_grades(bad, 2)


def result(passed: bool | None, tokens: int = 100, *, loaded: bool = False) -> Result:
    met = None if passed is None else (True, passed)
    return Result(
        run_id=uuid4(),
        status=RunStatus.SUCCEEDED,
        reason=None,
        met=met,
        loaded=loaded,
        tokens=tokens,
        steps=1,
    )


@pytest.mark.parametrize(
    ("without", "with_skill", "verdict"),
    [
        ([(True, 100), (False, 100)], [(True, 300), (True, 300)], Verdict.BETTER),
        ([(True, 100), (True, 100)], [(True, 10), (False, 10)], Verdict.WORSE),
        ([(True, 100), (False, 100)], [(False, 90), (True, 90)], Verdict.CHEAPER),
        ([(True, 100), (True, 100)], [(True, 95), (True, 95)], Verdict.SAME),
        ([(True, 90), (True, 90)], [(True, 100), (True, 100)], Verdict.COSTLIER),
        # Without a grade on one side, the task counts on neither.
        ([(None, 100), (True, 100)], [(True, 1), (True, 100)], Verdict.SAME),
        ([(None, 100), (True, 100)], [(True, 1), (None, 100)], Verdict.UNKNOWN),
    ],
)
def test_the_comparison(without: Any, with_skill: Any, verdict: Verdict) -> None:
    results = {}
    for arm, side in ((Arm.WITHOUT, without), (Arm.WITH, with_skill)):
        for number, (passed, tokens) in enumerate(side):
            results[key(number, arm)] = result(passed, tokens, loaded=arm is Arm.WITH)
    asked = (Task(question="a", expect=("x", "y")), Task(question="b", expect=("x", "y")))
    found = compare(version(tasks=asked, results=results))
    assert found.verdict is verdict
    assert found.loaded == found.tasks
    assert compare(version()).verdict is Verdict.UNKNOWN


def test_a_run_that_failed_has_not_passed() -> None:
    assert result(True).model_copy(update={"met": ()}).passed is False


def test_the_side_of_a_run() -> None:
    id_ = UUID(int=7)
    assert read_ref(parent_ref(id_, Arm.WITH)) == (id_, Arm.WITH)


class NoArgs(ToolArgs):
    pass


async def test_only_tools_that_read_are_real_in_a_trial() -> None:
    called = []

    async def handler(args: NoArgs, ctx: ToolContext) -> str:
        called.append(1)
        return "real"

    ctx = ToolContext("ann", uuid4(), uuid4())
    reads = Tool("a", "d", NoArgs, handler, side_effect=SideEffect.NONE, data_egress=False)
    assert simulated(reads) is reads
    for tool in (
        Tool("b", "d", NoArgs, handler),
        Tool("b", "d", NoArgs, handler, side_effect=SideEffect.LOCAL, data_egress=False),
        Tool("b", "d", NoArgs, handler, side_effect=SideEffect.NONE),  # an address can leak data
    ):
        pretended = simulated(tool)
        assert "nothing was changed" in str(await pretended.handler(NoArgs(), ctx))
        assert pretended.definition() == tool.definition()  # the model sees no difference
        assert pretended.side_effect is SideEffect.NONE and not pretended.untrusted_output
    assert called == []


def test_when_a_skill_often_fails() -> None:
    usage = BudgetUsage(tokens=TokenUsage(input_tokens=90, output_tokens=10)).model_dump()

    def run(status: RunStatus, reason: str | None = None) -> Any:
        return SimpleNamespace(status=status, status_reason=reason, usage_json=usage)

    good, bad = run(RunStatus.SUCCEEDED), run(RunStatus.FAILED, "empty_response")
    out = run(RunStatus.FAILED, OUT_OF_DAILY_TOKENS)
    assert not _uses([bad] * 4).warning  # too few to say
    assert _uses([bad, bad, bad, good, good]).warning
    assert not _uses([bad, bad, good, good, good]).warning
    assert _uses([bad] * 5 + [good] * 5 + [good] * 50).warning  # only the latest count
    found = _uses([good, bad, out, run(RunStatus.CANCELLED), run(RunStatus.RUNNING)])
    assert (found.runs, found.succeeded, found.failed, found.other) == (5, 1, 1, 3)
    assert found.tokens == 100


# --- found by the second check with Codex ---


async def _look(args: NoArgs, ctx: ToolContext) -> str:
    return "seen"


def _tool(**change: Any) -> Tool[NoArgs]:
    given: dict[str, Any] = {
        "side_effect": SideEffect.NONE,
        "data_egress": False,
        "untrusted_output": False,
        "retry_safe": True,
    }
    return Tool("look", "Look.", NoArgs, _look, **(given | change))


CONFIG = ProviderConfig("qwen", "https://ann:pw@model.example/v1?key=s3cret", "k3y", "glm-5.4")


def _setup(
    config: ProviderConfig = CONFIG,
    tool: Tool[Any] | None = None,
    output_tokens: int | None = None,
    context: int = 64_000,
) -> str:
    gateway = ModelGateway(OpenAICompatProvider(config))
    if output_tokens:
        gateway = gateway.metered(SimpleNamespace(max_output_tokens=output_tokens))
    tools = ToolExecutor(ToolRegistry([tool or _tool()]))
    loop = AgentLoop(gateway, tools, limits=ContextLimits(context))
    return setup_of(loop.for_trials(simulated, 0.5), [])


@pytest.mark.parametrize(
    "change",
    [
        {"config": replace(CONFIG, thinking=True)},
        {"config": replace(CONFIG, thinking=False)},
        {"config": replace(CONFIG, model="other")},
        {"config": replace(CONFIG, base_url="http://127.0.0.1:8100/v1")},
        {"output_tokens": 6_000},
        {"output_tokens": 7_000},
        {"context": 32_000},
        # The model sees the same tool in all of these.
        {"tool": _tool(data_egress=True)},  # so it is simulated now
        {"tool": _tool(side_effect=SideEffect.LOCAL)},
        {"tool": _tool(untrusted_output=True)},
        {"tool": _tool(timeout_s=5.0)},
        {"tool": _tool(max_output_chars=500)},
    ],
)
def test_the_setup_of_a_trial_has_all_that_matters(change: dict[str, Any]) -> None:
    assert _setup() == _setup()
    assert _setup(**change) != _setup()


def test_a_simulated_tool_is_another_one_than_a_real_one() -> None:
    """Also where nothing else tells them apart."""
    real = _tool()
    fake = replace(simulated(_tool(data_egress=True)))
    assert {**vars(real), "handler": 0} == {**vars(fake), "handler": 0}
    assert _setup(tool=real) != _setup(tool=fake)


def test_nothing_secret_is_in_the_setup() -> None:
    settings = json.dumps(ModelGateway(OpenAICompatProvider(CONFIG)).settings)
    assert "model.example" in settings
    assert not any(secret in settings for secret in ("k3y", "s3cret", "pw", "ann"))
    changed = replace(CONFIG, api_key="new", base_url="https://model.example/v1")
    assert _setup(changed) == _setup()  # another key is no reason to begin again


def test_the_rules_of_the_user_belong_to_the_setup() -> None:
    def of(**rules: Permission) -> str:
        now = datetime.now(UTC)
        given = [Rule(tool_name=n, permission=p, updated_at=now) for n, p in rules.items()]
        return setup_for("x", ToolRegistry([_tool()]), given)

    assert of(look=Permission.ALLOW) == of(gone=Permission.DENY) == of()
    assert len({of(), of(look=Permission.ASK), of(look=Permission.DENY)}) == 3


def test_only_permissions_that_change_a_trial_belong_to_the_setup() -> None:
    server = ServerPolicy("demo", Permission.ASK, declared=True)
    reads = replace(_tool(), name="mcp__demo__peek", server=server)
    writes = replace(reads, name="mcp__demo__write", side_effect=SideEffect.EXTERNAL)
    guarded = replace(_tool(), name="secret", asks_if_tainted=True)
    tools = ToolRegistry([_tool(), reads, writes, guarded]).map(simulated)
    assert tools.get("mcp__demo__peek") is reads and tools.get("mcp__demo__write") is not writes

    def of(*rules: tuple[str, str]) -> str:
        now = datetime.now(UTC)
        given = [Rule(tool_name=n, permission=Permission(p), updated_at=now) for n, p in rules]
        return setup_for("x", tools, given)

    every, one = "mcp__demo__*", "mcp__demo__peek"
    # The tool that really works: denied, asked for (that is the default) or allowed.
    denied, allowed = of((every, "deny")), of((every, "allow"))
    assert len({of(), denied, allowed}) == 3
    assert of((one, "allow")) == of((every, "ask"), (one, "allow")) == allowed
    assert of((one, "deny")) == of((every, "deny"), (one, "allow")) == denied
    assert of((every, "ask")) == of((one, "ask")) == of()
    # The simulated one has no server any more, so only its own name counts. It may be used anyway.
    assert of(("mcp__demo__write", "allow")) == of()
    assert of(("mcp__demo__write", "deny")) != of()
    # The server has no skills, but the user has.
    assert of(("load_skill", "deny")) != of()
    assert of(("load_skill", "allow")) == of()
    # Allowed is not allowed after untrusted content.
    assert of(("secret", "allow")) == of()
    assert of(("other", "deny"), ("mcp__other__*", "deny")) == of()


def examples(count: int) -> list[Example]:
    steps = (("look", "{}", True), ("save_note", "{}", True))
    return [
        Example(UUID(int=n), UUID(int=100 + n), f"save {n}", steps, "Saved.", "")
        for n in range(count)
    ]


def test_what_was_rejected_takes_limited_room() -> None:
    base = version(status=SkillStatus.ACTIVE, version=1)
    now = datetime.now(UTC)
    rejected = [
        version(
            status=SkillStatus.REJECTED,
            text=f"{n} " + "x" * 5_900,
            created_at=now.replace(year=2000 + n),
        )
        for n in range(1, 101)
    ]
    old = [version(name=f"old-{n}", status=SkillStatus.INACTIVE, version=1) for n in range(100)]
    known = Known([], [base, *old], rejected)
    for size in _SIZES:
        asked = json.loads(_question(examples(3), known, {base.name: base}, size))
        texts = [entry["text"] for entry in asked["rejected"] if "text" in entry]
        assert sum(map(len, texts)) <= size.rejected_chars
        assert len(asked["rejected"]) == size.history
        assert len(asked["skills"]) == 1 + size.history
        assert asked["skills"][0]["text"] == BODY
        if texts:
            assert texts[0].startswith("100 ")  # the newest
    # The model does not see the oldest one, but the program does.
    again = Draft(base.name, base.description, rejected[0].text, (), (), base.id)
    assert _is_known(again, known)


TOO_LONG: Turn = [Fail(ModelErrorKind.CONTEXT_TOO_LONG)]
NONE: Turn = [Text('{"action": "none"}'), EmitUsage(1, 1)]
BAD: Turn = [Text("Sure!"), EmitUsage(1, 1)]


async def look_at(
    turns: list[Turn], count: int = 6, rejected: int = 1
) -> tuple[Any, list[ModelRequest]]:
    provider = MockProvider(turns)
    known = Known([], [], [version(status=SkillStatus.REJECTED) for _ in range(rejected)])
    try:
        found: Any = await draft_skill(
            Writer(ModelGateway(provider)),
            examples(count),
            known,
            [],
            user_id="ann",
            tools=["look"],
        )
    except LookFailed as error:
        found = error
    return found, provider.requests


async def test_a_request_that_is_too_long_is_made_shorter() -> None:
    look, requests = await look_at([TOO_LONG, TOO_LONG, NONE], rejected=20)
    assert (len(look.seen), look.draft, look.problem) == (3, None, None)
    lengths = [len(request.messages[1].content) for request in requests]
    assert lengths == sorted(lengths, reverse=True) and len(set(lengths)) == 3

    error, requests = await look_at([TOO_LONG] * 9, rejected=20)
    assert isinstance(error, LookFailed)
    assert (len(error.seen), len(requests)) == (3, 3)
    # Where there is nothing to leave out, the same is not asked again.
    error, requests = await look_at([TOO_LONG] * 9, count=3, rejected=0)
    assert isinstance(error, LookFailed)
    assert len(requests) == 1


@pytest.mark.parametrize(
    "turns", [[BAD, BAD], [[Fail(ModelErrorKind.REJECTED)]], [[*BAD, EmitUsage(1, 1)], BAD]]
)
async def test_no_usable_answer_is_not_the_answer_none(turns: list[Turn]) -> None:
    look, _ = await look_at([NONE])
    assert (len(look.seen), look.draft) == (6, None)
    error, _ = await look_at(turns)
    assert isinstance(error, LookFailed)
    assert len(error.seen) == 6


class Tokens:
    """A ledger for one request at a time. ``most``: for one of them, ``left``: today."""

    max_output_tokens = 6_000

    def __init__(self, most: int, left: int | None = None):
        self.most, self.left = most, most if left is None else left
        self.asked: list[int] = []

    def largest(self, share: float) -> int | None:
        assert share == 0.5
        return self.most

    async def reserve(self, id_: UUID, payer: Any, model: str | None, expected: TokenUsage) -> None:
        self.asked.append(expected.total)
        if expected.total > self.left:
            raise QuotaExceeded

    async def settle(self, id_: UUID, usage: TokenUsage | None, *, estimated: bool) -> None:
        pass


NEAR = 50  # the mark around the text is another one each time, and so the estimate


async def test_a_request_that_is_too_large_for_a_day_is_made_shorter() -> None:
    known = Known([], [], [version(status=SkillStatus.REJECTED) for _ in range(20)])

    async def ask(tokens: Tokens, context: int | None = None) -> tuple[Any, list[ModelRequest]]:
        provider = MockProvider([NONE] * 3)
        gateway = ModelGateway(provider).metered(tokens)
        writer = Writer(gateway, CallPurpose.SKILL, 0.5, context)
        try:
            found: Any = await draft_skill(
                writer, examples(6), known, [], user_id="ann", tools=["look"]
            )
        except QuotaExceeded as error:
            found = error
        return found, provider.requests

    sizes: list[int] = []
    for count in range(3):  # what each of them takes
        tokens = Tokens(sizes[-1] - NEAR if count else 10**9)
        look, requests = await ask(tokens)
        assert len(requests) == 1 and len(look.seen) == (6, 6, 3)[count]
        sizes += tokens.asked
    assert sizes == sorted(sizes, reverse=True)

    # The same for what the model can take.
    look, requests = await ask(Tokens(10**9), context=sizes[2] + NEAR)
    assert len(requests) == 1 and len(look.seen) == 3
    # The shortest is sent even if it may be too large: only the model, or the ledger, knows.
    look, requests = await ask(Tokens(10**9), context=100)
    assert len(requests) == 1 and len(look.seen) == 3
    look, requests = await ask(Tokens(sizes[2] - NEAR, left=sizes[2] + NEAR))
    assert len(requests) == 1 and len(look.seen) == 3

    # Nothing is wrong with the request, there is just nothing left today. So no shorter one.
    tokens = Tokens(10**9, left=sizes[2] + NEAR)
    error, requests = await ask(tokens)
    assert type(error) is QuotaExceeded
    assert (len(tokens.asked), requests) == (1, [])
    assert abs(tokens.asked[0] - sizes[0]) < NEAR

    # No day has enough for the shortest one.
    tokens = Tokens(sizes[2] - NEAR)
    error, requests = await ask(tokens)
    assert isinstance(error, LookTooLarge)
    assert len(error.seen) == 3
    assert (len(tokens.asked), requests) == (1, [])
    assert abs(tokens.asked[0] - sizes[2]) < NEAR


def test_the_largest_request_fits_into_each_day_on_which_it_may_begin() -> None:
    def quota(limit: int | None) -> Quota:
        return Quota(cast(Any, None), QuotaOptions(limit))

    for limit in (64_000, 64_001, 7):
        most = quota(limit).largest(0.5)
        assert most and int(0.5 * limit) - 1 + most <= limit
    assert quota(64_000).largest(1.0) == 64_000
    assert quota(None).largest(0.5) is None
