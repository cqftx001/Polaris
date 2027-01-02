"""What happens when Docker does not do its part: with a ``docker`` program of our own."""

from __future__ import annotations

import asyncio
import logging
import os
import time
from collections.abc import Callable
from pathlib import Path
from uuid import uuid4

import pytest

from polaris.core.messages import ToolCall
from polaris.tools import sandbox as module
from polaris.tools.executor import ToolExecutor, ToolUnavailable
from polaris.tools.registry import SideEffect, ToolContext, ToolRegistry
from polaris.tools.sandbox import Outcome, Sandbox, SandboxResult, sandbox_tool

Fake = Callable[..., None]
# What our script in the container does first.
STARTED = f"echo {module._STARTED}; echo {module._STARTED} >&2"


@pytest.fixture
def docker(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Fake:
    """``docker run`` does this; every call is noted in ``calls``."""

    def install(script: str, remove: str = "echo gone; exit 0") -> None:
        program = tmp_path / "docker"
        program.write_text(
            f'#!/bin/sh\necho "$*" | head -1 >> {tmp_path}/calls\n'
            f'if [ "$1" = rm ]; then {remove}; fi\n{script}\n'
        )
        program.chmod(0o755)

    monkeypatch.setenv("PATH", f"{tmp_path}:/usr/bin:/bin")
    return install


async def test_every_way_of_having_no_docker(
    docker: Fake, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    tool = sandbox_tool(Sandbox())
    call = ToolCall(id="c", name="run_python", arguments={"code": "print(1)"})
    ctx = ToolContext("ann", uuid4(), uuid4())
    for script in ("exit 125", "exit 127", "exit 1", "kill -9 $$", None):
        if script:
            docker(f"echo 'SECRET host' >&2; {script}")
        else:
            monkeypatch.setenv("PATH", "/nowhere")
        caplog.clear()
        result = await ToolExecutor(ToolRegistry([tool])).execute(call, ctx)
        assert (result.status, result.error_code) == ("error", "unavailable")
        assert "SECRET" not in result.content and "ocker" not in result.content
        [record] = [r for r in caplog.records if r.levelno == logging.WARNING]
        assert "make sandbox-image" in record.message and "SECRET" not in record.message


async def test_docker_gets_no_keys_and_the_code_is_not_in_its_arguments(
    docker: Fake, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("DEEPSEEK_API_KEY", "SECRET")
    monkeypatch.setenv("POLARIS_DATABASE_URL", "SECRET")
    docker(f"{STARTED}; env; cat")
    result = await Sandbox().run("print('CODE')")
    assert "SECRET" not in result.stdout
    assert result.stdout.endswith("print('CODE')")
    assert "CODE" not in (tmp_path / "calls").read_text()


async def test_what_docker_itself_says_is_not_part_of_the_result(docker: Fake) -> None:
    docker(f"echo 'WARNING: SECRET host' >&2; {STARTED}; echo out; echo err >&2")
    assert await Sandbox().run("x") == SandboxResult(Outcome.FINISHED, 0, "out\n", "err\n")


async def test_too_much_output_before_stderr_was_read(docker: Fake) -> None:
    docker(f"echo {module._STARTED}; exec yes")
    files = len(os.listdir("/dev/fd"))
    result = await Sandbox(max_output_bytes=10).run("x")
    await asyncio.sleep(0)
    assert len(os.listdir("/dev/fd")) <= files  # its pipes are closed
    assert result == SandboxResult(Outcome.TOO_MUCH_OUTPUT, None, "y\n" * 5, "")


async def test_a_container_that_cannot_be_removed_is_in_the_log(
    docker: Fake, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.setattr(module, "_REMOVE_TRIES", 2)
    docker("exec sleep 60", remove="echo 'SECRET host' >&2; exit 1")
    task = asyncio.create_task(Sandbox().run("x"))
    await asyncio.sleep(0.1)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert "docker rm failed" in caplog.text and "SECRET" not in caplog.text


async def test_docker_that_hangs(
    docker: Fake, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(module, "_START_S", 1.0)
    docker("exec sleep 60")
    with pytest.raises(ToolUnavailable):
        await Sandbox(time_limit_s=0).run("x")
    run, remove = (tmp_path / "calls").read_text().splitlines()
    assert remove.startswith("rm --force polaris-sandbox-")
    assert remove.split()[-1] in run.split()


async def test_cancelled_at_any_step_it_still_cleans_up(docker: Fake, tmp_path: Path) -> None:
    """Also between the start of the process and the moment when we have it."""
    docker("exec sleep 60")
    for steps in range(8):
        task = asyncio.create_task(Sandbox().run("x"))
        for _ in range(steps):
            await asyncio.sleep(0)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        calls = tmp_path / "calls"
        noted = calls.read_text() if calls.exists() else ""
        assert noted.count("run --rm") <= noted.count("rm --force"), steps
    assert noted.count("rm --force") >= 4


async def test_only_some_run_at_once(docker: Fake, monkeypatch: pytest.MonkeyPatch) -> None:
    docker(f"{STARTED}; sleep 0.3")
    sandbox = Sandbox(max_containers=1)
    began = time.monotonic()
    await asyncio.gather(sandbox.run("x"), sandbox.run("x"))
    assert time.monotonic() - began >= 0.6
    monkeypatch.setattr(module, "_WAIT_S", 0.05)
    first = asyncio.create_task(sandbox.run("x"))
    await asyncio.sleep(0.01)
    with pytest.raises(ToolUnavailable, match="still running"):
        await sandbox.run("x")
    assert (await first).outcome is Outcome.FINISHED
    await sandbox.run("x")  # its place is free again


def test_what_the_tool_declares() -> None:
    tool = sandbox_tool(Sandbox())
    assert tool.side_effect is SideEffect.NONE
    assert (tool.data_egress, tool.untrusted_output, tool.retry_safe) == (False, False, True)
    assert tool.max_reruns == 2
    assert tool.timeout_s > module._WAIT_S + module._START_S + 10 + module._CLEAN_UP_S
    assert os.linesep not in tool.description


@pytest.mark.parametrize(
    ("script", "text"),
    [
        ("exit 200", "Stopped: it ran longer than 10 seconds."),
        ("exit 201", "Stopped: it used more than 256 MB of memory."),
        ("exit 137", "Killed. The reason is not known; perhaps it used too much memory or time."),
        ("exit 0", "Exit code: 0"),
        ("exit 139", "Exit code: 139"),
    ],
)
async def test_what_the_model_reads(docker: Fake, script: str, text: str) -> None:
    docker(f"{STARTED}; {script}")
    call = ToolCall(id="c", name="run_python", arguments={"code": "x"})
    executor = ToolExecutor(ToolRegistry([sandbox_tool(Sandbox())]))
    result = await executor.execute(call, ToolContext("ann", uuid4(), uuid4()))
    assert (result.status, result.content) == ("ok", f"{text}\nIt printed nothing.")
