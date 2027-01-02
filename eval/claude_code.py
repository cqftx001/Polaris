"""A judge that is asked through the ``claude`` program, on the plan that the user is signed in
with, and never through an API key. Only for the evaluations: the server does not know it.

``POLARIS_JUDGE_MODEL=claude-code/<model>`` chooses it. The program gets no tools, no settings, no
memory and no project: it runs in an empty folder, with the system prompt of the request only, and
its first event has to confirm that. Anything that goes wrong stops it for good, a limit of the
plan as well. The step can be run again later, as what is judged is kept.

What this cannot know beforehand is whether the account pays for use beyond its plan. That is a
setting of the account and has to be off. The first event that says so ends everything.

The program has no option for the temperature, nor for the length of an answer:
``max_output_tokens`` is ignored here.
"""

from __future__ import annotations

import asyncio
import json
import os
import shutil
import tempfile
from collections.abc import AsyncGenerator
from contextlib import aclosing
from typing import Any

from polaris.core.messages import SystemMessage, UserMessage
from polaris.model.types import (
    Finish,
    ModelErrorKind,
    ModelEvent,
    ModelProviderError,
    ModelRequest,
    TextDelta,
    Usage,
)

PREFIX = "claude-code/"
TIMEOUT_S = 300.0
_LINE_BYTES = 16 * 2**20

# Only these get through, so no key and no address of another service does.
_KEPT = ("HOME", "USER", "LOGNAME", "PATH", "LANG", "TMPDIR", "SHELL")
_SET = {
    "CLAUDE_CODE_DISABLE_AUTO_MEMORY": "1",
    "CLAUDE_CODE_DISABLE_CLAUDE_MDS": "1",
    "ENABLE_CLAUDEAI_MCP_SERVERS": "false",
    "DISABLE_AUTOUPDATER": "1",
}


class ClaudeCode:
    """A ``ModelProvider`` without tools. One question at a time."""

    def __init__(self, model: str, program: str = "", timeout_s: float = TIMEOUT_S):
        """``model``: with the prefix, so that no other service can go on with this judge."""
        self.model = model
        self._model = model.removeprefix(PREFIX)
        self._program = program or os.environ.get("POLARIS_CLAUDE_PROGRAM") or "claude"
        if not self._model:
            raise ValueError(f"{PREFIX} needs the name of a model")
        if not shutil.which(self._program):
            raise ValueError(f"the program {self._program} is not there")
        self._timeout_s = timeout_s
        self._signed_in = False
        self._stopped: ModelProviderError | None = None
        self._one = asyncio.Lock()

    async def stream(self, request: ModelRequest) -> AsyncGenerator[ModelEvent, None]:
        async with self._one:
            if self._stopped:
                raise self._stopped
            try:
                async with asyncio.timeout(self._timeout_s):
                    text, usage = await self._ask(*_parts(request))
            except ModelProviderError as error:
                self._stopped = error
                raise
            except TimeoutError:
                self._stopped = _stop(f"no answer within {self._timeout_s:.0f} s")
                raise self._stopped from None
        yield TextDelta(text)
        yield usage
        yield Finish("stop")

    async def _ask(self, system: str, prompt: str) -> tuple[str, Usage]:
        if not self._signed_in:
            _check_plan("\n".join([line async for line in self._lines(["auth", "status"], "")]))
            self._signed_in = True
        arguments = [
            *("--print", "--verbose", "--output-format", "stream-json"),
            *("--model", self._model, "--system-prompt", system),
            *("--tools", "", "--setting-sources", "", "--strict-mcp-config"),
            *("--disable-slash-commands", "--no-session-persistence", "--no-chrome"),
        ]
        answer = Answer(self._model)
        async with aclosing(self._lines(arguments, prompt)) as lines:
            async for line in lines:
                answer.add(line)  # raises at the first problem, which ends the program
        return answer.found()

    async def _lines(self, arguments: list[str], given: str) -> AsyncGenerator[str, None]:
        """What the program prints. It does not live longer than this."""
        env = {name: os.environ[name] for name in _KEPT if name in os.environ} | _SET
        with tempfile.TemporaryDirectory(prefix="polaris-judge-") as folder:
            process = await asyncio.create_subprocess_exec(
                self._program,
                *arguments,
                cwd=folder,
                env=env,
                stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.DEVNULL,
                limit=_LINE_BYTES,
            )
            assert process.stdin and process.stdout
            try:
                process.stdin.write(given.encode())
                process.stdin.close()
                async for line in process.stdout:
                    yield line.decode(errors="replace").rstrip("\n")
                await process.wait()
            finally:
                if process.returncode is None:
                    process.kill()
                    await process.wait()


def _check_plan(status: str) -> None:
    try:
        found = json.loads(status)
    except ValueError:
        found = {}
    if not isinstance(found, dict) or not found.get("loggedIn"):
        raise _stop("not signed in. Run in a terminal: claude auth login")
    if (
        found.get("authMethod") != "claude.ai"
        or found.get("apiProvider") != "firstParty"
        or found.get("apiKeySource")
    ):
        # An account of the API is billed for each call.
        raise _stop("not signed in with a Claude plan")


def _parts(request: ModelRequest) -> tuple[str, str]:
    match request.messages:
        case [SystemMessage(content=system), UserMessage(content=prompt)] if not request.tools:
            return system, prompt
    raise _stop("only a system message and a question, without tools, can be asked")


class Answer:
    """Put together from the events that the program prints, one in each line."""

    def __init__(self, model: str):
        self._model = model
        self._begun = self._answered = False
        self._result: dict[str, Any] | None = None

    def add(self, line: str) -> None:
        if not line.strip():
            return
        try:
            event = json.loads(line)
            kind = event["type"]
        except (ValueError, TypeError, KeyError):
            raise _stop("it printed something else than events") from None
        match kind:
            case "system" if event.get("subtype") == "init":
                if event.get("tools") or event.get("mcp_servers"):
                    raise _stop("it has tools")
                if event.get("apiKeySource") not in ("none", "oauth"):
                    raise _stop("it would use an API key")
                self._begun = True
            case "rate_limit_event":
                info = event.get("rate_limit_info") or {}
                if info.get("status") == "rejected" or info.get("isUsingOverage"):
                    raise _stop("the limit of the Claude plan is reached")
            case "assistant":
                used = (event.get("message") or {}).get("model")
                if used == self._model:
                    self._answered = True
                elif used != "<synthetic>":  # an error, which the result names
                    raise _stop(f"{used} has answered in place of {self._model}")
            case "result":
                text = event.get("result")
                if (
                    event.get("is_error")
                    or event.get("subtype") != "success"
                    or not isinstance(text, str)
                ):
                    raise _stop(str(text or event.get("subtype"))[:300])
                self._result = event

    def found(self) -> tuple[str, Usage]:
        if not (self._begun and self._answered and self._result):
            raise _stop("it ended without an answer of the model")
        used = self._result.get("usage") or {}
        read = ("input_tokens", "cache_creation_input_tokens", "cache_read_input_tokens")
        tokens = Usage(sum(used.get(n) or 0 for n in read), used.get("output_tokens") or 0)
        return self._result["result"], tokens


def _stop(why: str) -> ModelProviderError:
    return ModelProviderError(ModelErrorKind.FATAL, f"claude: {why}")
