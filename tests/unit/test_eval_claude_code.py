"""The judge that is asked through the ``claude`` program. A script stands for the program."""

from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path
from typing import Any

import pytest

from eval import common, e1
from eval.claude_code import ClaudeCode
from eval.report import but_judge
from polaris.core.messages import SystemMessage, UserMessage
from polaris.model.gateway import ModelGateway
from polaris.model.types import ModelErrorKind, ModelProviderError, ModelRequest

MODEL = "claude-sonnet-5-6"
PLAN = {"loggedIn": True, "authMethod": "claude.ai", "apiProvider": "firstParty"}
USED = {
    "input_tokens": 3,
    "cache_creation_input_tokens": 100,
    "cache_read_input_tokens": 20,
    "output_tokens": 7,
}
BEGUN = {
    "type": "system",
    "subtype": "init",
    "tools": [],
    "mcp_servers": [],
    "apiKeySource": "none",
}
ANSWERED = {"type": "assistant", "message": {"model": MODEL}}
RESULT = {
    "type": "result",
    "subtype": "success",
    "is_error": False,
    "result": '{"verdicts": [true]}',
    "usage": USED,
}
NAME = f"claude-code/{MODEL}"
ASK = ModelRequest([SystemMessage(content="Judge."), UserMessage(content="题目")], temperature=0)


def limit(**info: Any) -> dict[str, Any]:
    return {"type": "rate_limit_event", "rate_limit_info": info}


def program(folder: Path, status: dict[str, Any], events: list[dict[str, Any]]) -> str:
    """Notes how it was called, and prints what it is told to."""
    path = folder / "claude"
    out = "\n".join(json.dumps(event) for event in events)
    path.write_text(f"""#!{sys.executable}
import json, os, sys
status = sys.argv[1:] == ["auth", "status"]
call = dict(arguments=sys.argv[1:], env=dict(os.environ), files=os.listdir(), cwd=os.getcwd(),
            given=sys.stdin.read())
with open({str(folder / "calls")!r}, "a") as file:
    file.write(json.dumps(call) + "\\n")
print({json.dumps(status)!r} if status else {out!r})
""")
    path.chmod(0o755)
    return str(path)


def calls(folder: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in (folder / "calls").read_text().splitlines()]


async def test_it_is_asked_with_nothing_but_the_request(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    kept_out = (
        "ANTHROPIC_API_KEY",
        "ANTHROPIC_AUTH_TOKEN",
        "ANTHROPIC_BASE_URL",
        "CLAUDE_CODE_USE_BEDROCK",
        "DASHSCOPE_API_KEY",
    )
    for name in kept_out:
        monkeypatch.setenv(name, "secret")
    monkeypatch.setenv(
        "POLARIS_CLAUDE_PROGRAM",
        program(tmp_path, PLAN, [BEGUN, limit(status="allowed"), ANSWERED, RESULT]),
    )
    monkeypatch.setenv("POLARIS_JUDGE_MODEL", NAME)
    chat = common.chat_gateway("POLARIS_JUDGE_MODEL")
    assert chat.model == NAME
    for _ in range(2):
        answer = await chat.complete(ASK)
        assert answer.content == '{"verdicts": [true]}'
        assert (answer.usage.input_tokens, answer.usage.output_tokens) == (123, 7)
    status, first, _ = calls(tmp_path)  # how it is signed in is asked once
    assert status["arguments"] == ["auth", "status"]
    asked = first["arguments"]
    for option, value in {
        "--model": MODEL,
        "--system-prompt": "Judge.",
        "--tools": "",
        "--setting-sources": "",
    }.items():
        assert asked[asked.index(option) + 1] == value
    assert {"--print", "--strict-mcp-config", "--no-session-persistence"} <= {*asked}
    assert first["given"] == "题目"
    assert first["files"] == [] and first["cwd"] != str(tmp_path)
    assert not {*kept_out} & {*first["env"]}


@pytest.mark.parametrize(
    "status",
    [
        {"loggedIn": False, "authMethod": "none", "apiProvider": "firstParty"},
        {**PLAN, "authMethod": "api_key"},
        {**PLAN, "apiProvider": "bedrock"},
        {**PLAN, "apiKeySource": "ANTHROPIC_API_KEY"},
        {},
    ],
)
async def test_without_a_plan_nothing_is_asked(tmp_path: Path, status: dict[str, Any]) -> None:
    judge = ClaudeCode(NAME, program(tmp_path, status, [BEGUN, ANSWERED, RESULT]))
    with pytest.raises(ModelProviderError, match="signed in"):
        await ModelGateway(judge).complete(ASK)
    assert len(calls(tmp_path)) == 1


@pytest.mark.parametrize(
    ("events", "why"),
    [
        ([{**BEGUN, "tools": ["Bash"]}, ANSWERED, RESULT], "tools"),
        ([{**BEGUN, "mcp_servers": [{"name": "x"}]}, ANSWERED, RESULT], "tools"),
        ([{**BEGUN, "apiKeySource": "user"}, ANSWERED, RESULT], "API key"),
        ([BEGUN, limit(status="rejected"), ANSWERED, RESULT], "limit of the Claude plan"),
        # This would be billed beside the plan.
        ([BEGUN, limit(status="allowed", isUsingOverage=True), RESULT], "limit of the Claude"),
        ([BEGUN, {**ANSWERED, "message": {"model": "claude-other"}}, RESULT], "in place of"),
        ([BEGUN, {**RESULT, "is_error": True, "result": "You've hit your limit"}], "hit your"),
        ([BEGUN, {**RESULT, "subtype": "error_during_execution"}], "error_during|verdicts"),
        ([BEGUN, {**ANSWERED, "message": {"model": "<synthetic>"}}, RESULT], "without an answer"),
        ([BEGUN, RESULT], "without an answer"),
        ([ANSWERED, RESULT], "without an answer"),
        ([BEGUN, ANSWERED], "without an answer"),
        ([{"no": "event"}], "something else"),
        ([], "without an answer"),
    ],
)
async def test_the_first_problem_ends_it_for_good(
    tmp_path: Path, events: list[dict[str, Any]], why: str
) -> None:
    judge = ModelGateway(ClaudeCode(NAME, program(tmp_path, PLAN, events)))
    for _ in range(2):
        with pytest.raises(ModelProviderError, match=why) as raised:
            await judge.complete(ASK)
        assert raised.value.kind is ModelErrorKind.FATAL
    assert len(calls(tmp_path)) == 2  # it was not asked again


async def test_a_limit_does_not_wait_for_the_end(tmp_path: Path) -> None:
    path = tmp_path / "claude"
    path.write_text(f"""#!{sys.executable}
import sys, time
if sys.argv[1] == "auth":
    print({json.dumps(json.dumps(PLAN))})
else:
    print({json.dumps(json.dumps(limit(status="rejected")))}, flush=True)
    time.sleep(60)
""")
    path.chmod(0o755)
    with pytest.raises(ModelProviderError, match="limit"):
        async with asyncio.timeout(20):
            await ModelGateway(ClaudeCode(NAME, str(path))).complete(ASK)


async def test_it_does_not_wait_for_ever(tmp_path: Path) -> None:
    path = tmp_path / "claude"
    path.write_text(f"#!{sys.executable}\nimport time; time.sleep(60)\n")
    path.chmod(0o755)
    with pytest.raises(ModelProviderError, match="no answer within"):
        await ModelGateway(ClaudeCode(NAME, str(path), timeout_s=0.5)).complete(ASK)


def test_what_is_missing_is_found_before_anything_is_paid_for(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("POLARIS_CLAUDE_PROGRAM", str(tmp_path / "none"))
    for name, why in ((NAME, "is not there"), ("claude-code/", "name of a model")):
        monkeypatch.setenv("POLARIS_JUDGE_MODEL", name)
        with pytest.raises(ValueError, match=why):
            common.chat_gateway("POLARIS_JUDGE_MODEL")


def test_a_run_and_its_report_name_the_way(tmp_path: Path) -> None:
    judge = ClaudeCode(NAME, program(tmp_path, PLAN, []))
    e1.record(tmp_path / "run", judge=ModelGateway(judge).model)
    models = json.loads((tmp_path / "run" / "config.json").read_text())["models"]
    assert models == {"judge": NAME}
    with pytest.raises(ValueError, match="another judge"):
        e1.record(tmp_path / "run", judge=MODEL)
    assert "不能设" in but_judge(models)
    assert but_judge({"judge": "qwen/qwen4-max"}) == but_judge({}) == ""
