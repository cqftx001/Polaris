"""The sandbox with the real Docker (acceptance for T2.6). Needs `make sandbox-image`."""

from __future__ import annotations

import ast
import asyncio
import json
import os
import signal
import subprocess
import sys
import time
from collections.abc import Callable, Iterator
from pathlib import Path

import pytest

from polaris.tools import sandbox as module
from polaris.tools.executor import ToolUnavailable
from polaris.tools.sandbox import LABEL, Outcome, Sandbox, SandboxResult
from tests.integration.api_server import running_server
from tests.integration.test_mcp import reasons, result, rule

pytestmark = pytest.mark.integration


def containers(label: str, *options: str) -> list[str]:
    command = ["docker", "ps", *options, "--quiet", "--filter", f"label={label}"]
    return subprocess.run(command, capture_output=True, text=True, check=True).stdout.split()


@pytest.fixture(autouse=True)
def label(monkeypatch: pytest.MonkeyPatch) -> Iterator[str]:
    """A label for each test, and no container with it may be left."""
    own = f"{LABEL}.test{os.getpid()}.{time.monotonic_ns()}"
    monkeypatch.setattr(module, "LABEL", own)
    yield own
    left = containers(own, "--all")
    if left:
        subprocess.run(["docker", "rm", "--force", *left], capture_output=True)
    assert left == []


async def run(code: str, **limits: int) -> SandboxResult:
    return await Sandbox(**limits).run(code)  # type: ignore[arg-type]


async def test_a_snippet_runs() -> None:
    code = "import sys\nprint('树', 6 * 7)\nprint('oh', file=sys.stderr)\nsys.exit(3)"
    assert await run(code) == SandboxResult(Outcome.FINISHED, 3, "树 42\n", "oh\n")
    failed = await run("print('before')\n1 / 0")
    assert (failed.exit_code, failed.stdout) == (1, "before\n")
    assert "line 2" in failed.stderr and "ZeroDivisionError" in failed.stderr


async def test_its_own_exit_code_cannot_pass_as_ours() -> None:
    for code in (125, 200, 201):
        assert await run(f"raise SystemExit({code})") == SandboxResult(Outcome.FINISHED, 1, "", "")
    killed = await run("import os; os.kill(os.getpid(), 9)")
    assert killed.outcome is Outcome.KILLED


async def test_there_is_no_network() -> None:
    code = """
import socket
print(sorted(name for _, name in socket.if_nameindex() if name == "lo" or "eth" in name))
for address in (("1.1.1.1", 53), ("host.docker.internal", 80), ("172.17.0.1", 80)):
    try:
        socket.create_connection(address, 2)
        print("connected")
    except OSError:
        print("refused")
"""
    assert (await run(code)).stdout == "['lo']\nrefused\nrefused\nrefused\n"


async def test_it_does_not_learn_about_our_network() -> None:
    code = """
print([line for line in open("/etc/resolv.conf") if line.strip() and line[0] not in "#;"])
print([line for line in open("/etc/hosts") if "localhost" not in line and "ip6" not in line])
"""
    assert (await run(code)).stdout == "['nameserver 127.0.0.1\\n', 'options ndots:1\\n']\n[]\n"


async def test_it_can_change_nothing_and_has_no_rights() -> None:
    code = """
import os
for path in ("/x", "/etc/x", "/usr/local/lib/x", "/var/tmp/x", "/proc/sys/kernel/hostname"):
    try:
        open(path, "w")
        print("wrote", path)
    except OSError:
        pass
print(os.getuid(), os.getgid(), os.path.exists("/var/run/docker.sock"))
status = dict(line.split(":", 1) for line in open("/proc/self/status"))
print([status[key].strip() for key in ("CapEff", "CapBnd", "NoNewPrivs", "Seccomp")])
open("/tmp/x", "w").write("fine")
try:
    open("/tmp/y", "wb").write(bytes(20 << 20))
except OSError as error:
    print(error.strerror)
"""
    assert (await run(code)).stdout.splitlines() == [
        "65534 65534 False",
        "['0000000000000000', '0000000000000000', '1', '2']",
        "No space left on device",
    ]


@pytest.fixture
def docker_host() -> str:
    command = ["docker", "context", "inspect", "--format", "{{.Endpoints.docker.Host}}"]
    found = subprocess.run(command, capture_output=True, text=True, check=True).stdout.strip()
    return os.environ.get("DOCKER_HOST") or found


async def test_nothing_of_ours_is_in_its_environment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, docker_host: str
) -> None:
    # Docker copies these proxies into every container. The connection stays the same.
    monkeypatch.setenv("DOCKER_HOST", docker_host)
    proxies = {"default": {"httpProxy": "http://me:SECRET@proxy", "allProxy": "http://SECRET"}}
    (tmp_path / "config.json").write_text(json.dumps({"proxies": proxies}))
    monkeypatch.setenv("DOCKER_CONFIG", str(tmp_path))
    monkeypatch.setenv("DEEPSEEK_API_KEY", "SECRET")
    code = """
import os
print(sorted(os.environ))
for pid in filter(str.isdigit, os.listdir("/proc")):
    print(open(f"/proc/{pid}/environ").read(), open(f"/proc/{pid}/cmdline").read())
"""
    seen = await run(code)
    assert seen.exit_code == 0, seen.stderr
    names = set(ast.literal_eval(seen.stdout.splitlines()[0]))
    assert names <= {"HOME", "PATH", "PWD", "LC_CTYPE"}
    assert "SECRET" not in seen.stdout and "proxy" not in seen.stdout.lower()


async def test_a_snippet_that_takes_too_long() -> None:
    began = time.monotonic()
    slow = await run("print('started')\nwhile True: pass", time_limit_s=1)
    assert slow == SandboxResult(Outcome.TIMED_OUT, None, "started\n", "")
    assert time.monotonic() - began < 8


async def test_a_snippet_cannot_switch_off_its_time_limit(label: str) -> None:
    """It may stop or kill all other processes of its user, only not the first one."""
    code = """
import os, signal
for pid in sorted(int(name) for name in os.listdir("/proc") if name.isdigit()):
    if pid != os.getpid():
        os.kill(pid, signal.{signal})
print("still here")
while True: pass
"""
    began = time.monotonic()
    stopped, killed = await asyncio.gather(
        run(code.format(signal="SIGSTOP"), time_limit_s=1),
        run(code.format(signal="SIGKILL"), time_limit_s=1),
    )
    assert stopped == SandboxResult(Outcome.KILLED, None, "still here\n", "")
    assert killed.outcome is Outcome.KILLED
    assert time.monotonic() - began < 8


async def test_a_snippet_that_uses_too_much_memory() -> None:
    big = await run("print('started')\nx = bytearray(200 << 20)", memory_mb=64)
    assert big == SandboxResult(Outcome.OUT_OF_MEMORY, None, "started\n", "")
    # Also if only a child is killed, and the snippet goes on.
    code = (
        "import subprocess, sys\nsubprocess.run([sys.executable, '-c', 'x = bytearray(200 << 20)'])"
    )
    assert (await run(code, memory_mb=64)).outcome is Outcome.OUT_OF_MEMORY


async def test_a_fork_bomb() -> None:
    code = """
import os
while True:
    try:
        os.fork()
    except OSError:
        pass
"""
    assert (await run(code, time_limit_s=1)).outcome in (Outcome.TIMED_OUT, Outcome.OUT_OF_MEMORY)


async def test_a_process_in_the_background_does_not_live_on() -> None:
    code = (
        "import subprocess\nsubprocess.Popen(['sleep', '60'], start_new_session=True)\nprint('ok')"
    )
    began = time.monotonic()
    assert (await run(code)).stdout == "ok\n"
    assert time.monotonic() - began < 8


async def test_endless_output_is_stopped_early() -> None:
    began = time.monotonic()
    loud = await run("while True: print('x' * 1000)", max_output_bytes=10_000, time_limit_s=30)
    assert (loud.outcome, len(loud.stdout)) == (Outcome.TOO_MUCH_OUTPUT, 10_000)
    assert time.monotonic() - began < 10
    odd = await run(r"import sys; sys.stdout.buffer.write(b'a\xff\x00b')")
    assert odd.stdout == "a\ufffd\x00b"


async def test_two_calls_share_nothing() -> None:
    code = "import os; print(os.listdir('/tmp')); open('/tmp/x', 'w').write('1')"
    both = Sandbox()
    for one in await asyncio.gather(both.run(code), both.run(code)):
        assert one.stdout == "[]\n"


async def test_a_cancelled_call_leaves_no_container(label: str) -> None:
    """Also while Docker is still creating it."""
    sandbox = Sandbox(time_limit_s=30, max_containers=9)

    async def cancel_after(seconds: float) -> None:
        task = asyncio.create_task(sandbox.run("import time; time.sleep(30)"))
        await asyncio.sleep(seconds)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    await asyncio.gather(*(cancel_after(s) for s in (0, 0.02, 0.05, 0.1, 0.2, 0.4, 1)))
    assert containers(label, "--all") == []


async def test_docker_that_is_too_slow_leaves_no_container(
    label: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(module, "_START_S", -0.95)
    with pytest.raises(ToolUnavailable):
        await run("while True: pass", time_limit_s=1)
    assert containers(label, "--all") == []


async def test_a_container_ends_by_itself_when_polaris_is_killed(label: str) -> None:
    script = f"""
import asyncio
from polaris.tools import sandbox
sandbox.LABEL = {label!r}
asyncio.run(sandbox.Sandbox(time_limit_s=2).run("while True: pass"))
"""
    child = await asyncio.create_subprocess_exec(sys.executable, "-c", script)
    async with asyncio.timeout(15):
        while not containers(label):  # running, not only created
            await asyncio.sleep(0.1)
        child.send_signal(signal.SIGKILL)
        await child.wait()
        assert containers(label)
        while containers(label, "--all"):
            await asyncio.sleep(0.2)


async def test_in_a_conversation(new_database: Callable[..., str]) -> None:
    async with running_server(new_database(), sandbox=Sandbox()) as running:
        await rule(running.api, "mail", "allow")
        # Nobody is asked before it runs, and it does not taint the run.
        assert await reasons(running.api, "run code") == []
        [ran] = [m for m in running.provider.requests[1].messages if m.role == "tool"]
        assert ran.content == "Exit code: 0\n--- stdout\n42"
        assert "run_python" in str(running.provider.requests[0].tools)
        assert await result(running)
