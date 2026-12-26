"""Runs a Python snippet in a container of its own (Plan.md §3, §6.2, T2.6).

``Sandbox`` can be used without a model; ``sandbox_tool`` puts ``run_python`` on top of it.
It starts the ``docker`` command as a child process. Nothing is mounted into the container, and
nothing but the snippet goes in, through stdin.

A container shares the kernel with its host. This is meant for the snippets of our own model,
not as a wall against somebody who has an exploit for the kernel.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import os
from asyncio.subprocess import DEVNULL, PIPE, Process
from dataclasses import dataclass
from enum import StrEnum
from uuid import uuid4

from pydantic import Field, JsonValue

from polaris.tools.executor import ToolUnavailable
from polaris.tools.registry import SideEffect, Tool, ToolArgs, ToolContext, ToolOutput

logger = logging.getLogger(__name__)

# python:3.12-slim (3.12.16) of 2026-12-19, for all platforms. `make sandbox-image` fetches it.
IMAGE = "python@sha256:d348349087e79cfc52b4a3eda389c62ff9cee8f71f01cafb9e0f4e3e7eb70c14"
LABEL = "polaris.sandbox"
MAX_CODE_CHARS = 50_000

_WAIT_S = 15.0  # for one of the other containers to end
_START_S = 10.0  # Docker may need this long, besides the time limit of the snippet
_CLEAN_UP_S = 5.0
_REMOVE_TRIES = 12  # with a quarter of a second between them

# What the CLI needs to find Docker. Not the rest: that has the keys of the models in it.
_DOCKER_ENV = (
    "PATH",
    "HOME",
    "XDG_RUNTIME_DIR",
    "DOCKER_HOST",
    "DOCKER_CONTEXT",
    "DOCKER_CONFIG",
    "DOCKER_TLS_VERIFY",
    "DOCKER_CERT_PATH",
)

# The limit is in the container, so that it ends by itself even if Polaris is killed. The exit
# code then says what happened, which the snippet cannot fake: its own 124 to 127, 200 and 201
# become 1. Only things that are built into the shell, as the snippet may have used up all
# processes. ``timeout`` and the kernel both kill with 9, hence the look at the clock.
#
# The snippet could stop or kill this script and its ``timeout``, which run as the same user. So a
# second ``timeout`` starts the script: as the first process of the container it is out of reach.
_TIMED_OUT, _OUT_OF_MEMORY = 200, 201
_LAST_LIMIT_S = 3  # so much later
_STARTED = "polaris-sandbox-started"  # what comes before it is from Docker
_SCRIPT = f"""
echo {_STARTED}; echo {_STARTED} >&2
exec 3>&2 2>/dev/null  # only the snippet gets stderr, or "Killed" would be in it
read begin rest < /proc/uptime
timeout -s KILL "$1" sh -c 'exec python -I -u -X utf8 - 2>&3 3>&-'
code=$?
read end rest < /proc/uptime
events=/sys/fs/cgroup/memory.events
[ -e $events ] || events=/sys/fs/cgroup/memory/memory.oom_control  # cgroup v1
while read key value; do
    if [ "$key" = oom_kill ] && [ "$value" != 0 ]; then exit {_OUT_OF_MEMORY}; fi
done < $events
if [ $code = 137 ] && [ $((${{end%.*}} - ${{begin%.*}})) -ge "$1" ]; then exit {_TIMED_OUT}; fi
case $code in 124|125|126|127|{_TIMED_OUT}|{_OUT_OF_MEMORY}) exit 1;; esac
exit $code
"""


class Outcome(StrEnum):
    FINISHED = "finished"  # also with an exception: see the exit code
    TIMED_OUT = "timed_out"
    OUT_OF_MEMORY = "out_of_memory"
    TOO_MUCH_OUTPUT = "too_much_output"
    KILLED = "killed"  # by a signal, and nobody knows why


@dataclass(frozen=True)
class SandboxResult:
    outcome: Outcome
    exit_code: int | None  # only if it finished
    stdout: str
    stderr: str


class Sandbox:
    def __init__(
        self,
        *,
        time_limit_s: int = 10,
        memory_mb: int = 256,
        max_output_bytes: int = 500_000,  # of stdout and of stderr
        max_containers: int = 2,
        image: str = IMAGE,
    ):
        self.time_limit_s = time_limit_s
        self.memory_mb = memory_mb
        self._max_output = max_output_bytes
        self._free = asyncio.Semaphore(max_containers)
        self._image = image

    @property
    def longest_s(self) -> float:
        """How long ``run`` takes at most."""
        return _WAIT_S + _START_S + self.time_limit_s + _CLEAN_UP_S

    async def run(self, code: str) -> SandboxResult:
        """``ToolUnavailable`` if there is no Docker, no image or no free place."""
        try:
            async with asyncio.timeout(_WAIT_S):
                await self._free.acquire()
        except TimeoutError:
            raise ToolUnavailable("Other snippets are still running. Try again later.") from None
        try:
            return await self._run(code)
        finally:
            self._free.release()

    async def _run(self, code: str) -> SandboxResult:
        name = f"polaris-sandbox-{uuid4().hex}"
        env = {key: os.environ[key] for key in _DOCKER_ENV if key in os.environ}
        try:
            process = await _start(self._command(name), name, env)
        except OSError as error:
            raise _unavailable(f"docker cannot be started ({type(error).__name__})") from None
        stdout, stderr = bytearray(), bytearray()
        ended = False
        try:
            async with asyncio.timeout(_START_S + self.time_limit_s):
                fits = await self._talk(process, code, stdout, stderr)
                if fits:
                    await process.wait()
                    ended = True
        except TimeoutError:
            raise _unavailable("Docker did not answer in time") from None
        finally:
            if not ended:
                # The container is not a child of ours: killing the CLI does not stop it.
                await _finish(asyncio.create_task(_remove(process, name, env)))
        return _result(process.returncode if ended else None, stdout, stderr)

    def _command(self, name: str) -> list[str]:
        memory = f"{self.memory_mb}m"
        return [
            *("docker", "run", "--rm", "--interactive", "--pull", "never"),
            *("--name", name, "--label", LABEL),
            *("--network", "none", "--log-driver", "none"),
            # Otherwise /etc/resolv.conf has our name servers, domains and options.
            *("--dns", "127.0.0.1", "--dns-search", ".", "--dns-option", "ndots:1"),
            *("--hostname", "localhost"),
            *("--read-only", "--tmpfs", "/tmp:rw,noexec,nosuid,nodev,size=16m"),
            *("--shm-size", "16m", "--workdir", "/tmp"),
            *("--user", "65534:65534", "--cap-drop", "ALL"),
            *("--security-opt", "no-new-privileges"),
            *("--memory", memory, "--memory-swap", memory),  # the same: no swap
            *("--cpus", "1", "--pids-limit", "64", "--ulimit", "nofile=128:128"),
            self._image,
            # The CLI gives the container the proxies of ~/.docker/config.json as variables, and
            # they can hold a password. `env -i` starts without them.
            *("env", "-i", "PATH=/usr/local/bin:/usr/bin:/bin", "HOME=/tmp"),
            *("timeout", "-s", "KILL", str(self.time_limit_s + _LAST_LIMIT_S)),
            *("sh", "-c", _SCRIPT, "sandbox", str(self.time_limit_s)),
        ]

    async def _talk(
        self, process: Process, code: str, stdout: bytearray, stderr: bytearray
    ) -> bool:
        """False if there is more output than fits."""
        assert process.stdin and process.stdout and process.stderr

        limit = self._max_output + len(_STARTED) + 1

        async def read(stream: asyncio.StreamReader, into: bytearray) -> None:
            while chunk := await stream.read(65_536):
                into += chunk[: limit - len(into)]
                if len(into) >= limit:
                    raise _Full

        async def write(stdin: asyncio.StreamWriter) -> None:
            with contextlib.suppress(ConnectionError):  # it ended already
                stdin.write(code.encode(errors="replace"))
                await stdin.drain()
            stdin.close()

        fits = True
        try:
            async with asyncio.TaskGroup() as tasks:
                tasks.create_task(write(process.stdin))
                tasks.create_task(read(process.stdout, stdout))
                tasks.create_task(read(process.stderr, stderr))
        except* _Full:
            fits = False
        return fits


class _Full(Exception):
    pass


async def _start(command: list[str], name: str, env: dict[str, str]) -> Process:
    starting = asyncio.create_task(
        asyncio.create_subprocess_exec(
            *command,
            stdin=PIPE,
            stdout=PIPE,
            stderr=PIPE,
            env=env,
            start_new_session=True,  # Ctrl+C is for Polaris, which then cleans up
        )
    )

    async def undo() -> None:
        with contextlib.suppress(OSError):
            await _remove(await starting, name, env)

    try:
        return await asyncio.shield(starting)
    except asyncio.CancelledError:
        # The process may be there already, although we do not have it yet.
        await _finish(asyncio.create_task(undo()))
        raise


async def _finish(task: asyncio.Task[None]) -> None:
    """Wait for the task even if we are cancelled meanwhile."""
    cancelled = False
    while not task.done():
        try:
            await asyncio.shield(task)
        except asyncio.CancelledError:
            cancelled = True
    if cancelled:
        raise asyncio.CancelledError


async def _remove(process: Process, name: str, env: dict[str, str]) -> None:
    with contextlib.suppress(ProcessLookupError):
        process.kill()  # first, or it could still start the container
    failed = False
    try:
        async with asyncio.timeout(_CLEAN_UP_S):
            # Docker may be about to create it, so "there is none" is only true after a while.
            for _ in range(_REMOVE_TRIES):
                remove = await asyncio.create_subprocess_exec(
                    *("docker", "rm", "--force", name), stdout=PIPE, stderr=DEVNULL, env=env
                )
                try:
                    output, _ = await remove.communicate()
                finally:
                    if remove.returncode is None:
                        remove.kill()
                if output.strip():
                    break
                failed = remove.returncode != 0
                await asyncio.sleep(0.25)
            else:
                if failed:
                    logger.warning("sandbox: container %s not removed: docker rm failed", name)
            await process.communicate()  # reads to the end, so that the pipes are closed
    except (OSError, TimeoutError) as error:
        # If it runs, it ends by itself at its time limit.
        logger.warning("sandbox: container %s not removed (%s)", name, type(error).__name__)


def _result(code: int | None, stdout: bytearray, stderr: bytearray) -> SandboxResult:
    marker = f"{_STARTED}\n".encode()
    before, started, errors = bytes(stderr).partition(marker)
    # Without a code we stopped it because of its output, perhaps before stderr was read.
    if code is not None and (not started or code < 0 or code in (125, 126, 127)):
        # Docker's own codes: our script never ends with them. The text can name paths or hosts.
        logger.debug("sandbox: docker says: %s", before.decode(errors="replace")[:1000])
        raise _unavailable(f"docker run failed with {code}")
    printed = bytes(stdout).removeprefix(marker)
    outcome = Outcome.FINISHED
    if code is None:
        outcome = Outcome.TOO_MUCH_OUTPUT
    elif code == _TIMED_OUT:
        outcome = Outcome.TIMED_OUT
    elif code == _OUT_OF_MEMORY:
        outcome = Outcome.OUT_OF_MEMORY
    elif code == 137:
        outcome = Outcome.KILLED
    return SandboxResult(
        outcome,
        code if outcome is Outcome.FINISHED else None,
        printed.decode(errors="replace"),
        errors.decode(errors="replace"),
    )


def _unavailable(reason: str) -> ToolUnavailable:
    logger.warning(
        "sandbox: %s. Is Docker running, and was `make sandbox-image` called once?", reason
    )
    return ToolUnavailable(
        "Code cannot be run at the moment. Go on without it, and do not say that you ran it."
    )


class RunPythonArgs(ToolArgs):
    code: str = Field(min_length=1, max_length=MAX_CODE_CHARS, description="A whole program.")


def sandbox_tool(sandbox: Sandbox) -> Tool[RunPythonArgs]:
    said = {
        Outcome.TIMED_OUT: f"Stopped: it ran longer than {sandbox.time_limit_s} seconds.",
        Outcome.OUT_OF_MEMORY: f"Stopped: it used more than {sandbox.memory_mb} MB of memory.",
        Outcome.TOO_MUCH_OUTPUT: "Stopped: it printed too much. Print less.",
        Outcome.KILLED: "Killed. The reason is not known; perhaps it used too much memory or time.",
    }

    async def run(args: RunPythonArgs, ctx: ToolContext) -> ToolOutput:
        result = await sandbox.run(args.code)
        parts = [said.get(result.outcome, f"Exit code: {result.exit_code}")]
        for name, text in (("stdout", result.stdout), ("stderr", result.stderr)):
            if text:
                parts.append(f"--- {name}\n{text.rstrip()}")
        if len(parts) == 1:
            parts.append("It printed nothing.")
        data: JsonValue = {"outcome": result.outcome.value, "exit_code": result.exit_code}
        return ToolOutput("\n".join(parts), data)

    return Tool(
        "run_python",
        "Run a Python 3.12 program and get its exit code and what it printed. Only the standard "
        "library, no network, no input. Print the results. Each call starts afresh: no files or "
        f"variables are kept. Limits: {sandbox.time_limit_s} seconds, {sandbox.memory_mb} MB of "
        "memory, 16 MB of files in /tmp.",
        RunPythonArgs,
        run,
        side_effect=SideEffect.NONE,
        data_egress=False,
        # Only the model's own code goes in, and there is no network. If that code repeats
        # untrusted text, then the run has read that text before and is tainted already.
        untrusted_output=False,
        retry_safe=True,
        max_reruns=2,
        timeout_s=sandbox.longest_s + 5,
    )
