"""The ten fault scenarios of E4 (Plan.md §8, T5.1), against a server in a process of its own.

One rule holds for all: a notification is delivered exactly once, or Polaris asks a person and
does not repeat it by itself. What was delivered is read from a file of the notification service.

These go through everything: HTTP, worker, MCP server, database. That a kill at any other moment
does no harm either is in test_crash.py (each commit of a run, also around an approval) and
test_workflow_recovery.py (each write of a workflow).

With ``POLARIS_E4_RESULTS`` = a file, each scenario appends what it has seen. ``python -m eval.e4
faults`` does that and makes the table from it.
"""

from __future__ import annotations

import asyncio
import multiprocessing
import os
import sys
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from uuid import UUID

import httpx2
import psycopg
import pytest

from eval.common import NOTIFY_SERVER, append, read
from polaris.core.events import InvocationStatus, RunStatus, RunStatusChanged
from polaris.core.journal import Journal
from polaris.db import create_engine
from polaris.ext.mcp_host import lock
from tests.integration import fault_child
from tests.integration.api_server import ALICE, Api, Proxy, free_port
from tests.integration.fault_child import CALL, SEND

pytestmark = pytest.mark.integration

PROCESSES = multiprocessing.get_context("forkserver")
PROCESSES.set_forkserver_preload(["tests.integration.fault_child"])
CONFIG = f"""\
[servers.notify]
command = "{sys.executable}"
args = ["-I", "{NOTIFY_SERVER}"]
env = ["NOTIFY_DIR"]
default_permission = "allow"

[servers.notify.tools.send]
side_effect = "external"
data_egress = true
retry_safe = false
untrusted_output = false
timeout_s = TIMEOUT
"""


async def until(condition: Callable[[], bool]) -> None:
    async with asyncio.timeout(20):
        while not condition():
            await asyncio.sleep(0.01)


class Case:
    """One server on one database, which can be killed and started again."""

    def __init__(self, url: str, folder: Path):
        self.url, self.folder = url, folder
        self.proxy = Proxy(url)
        port = free_port()
        self.api = Api(f"http://127.0.0.1:{port}")
        self._args = (self.proxy.url, port, folder)
        self._child: Any = None

    async def configure(self, timeout_s: float = 30) -> None:
        path = self.folder / "mcp_servers.toml"
        path.write_text(CONFIG.replace("TIMEOUT", str(timeout_s)))
        await lock.update(path)

    def fault(self, what: str, file: str = "fault") -> None:
        (self.folder / file).write_text(what)

    async def start(self) -> None:
        self._child = PROCESSES.Process(target=fault_child.start, args=self._args)
        self._child.start()
        async with asyncio.timeout(20):
            while not await self.healthy():
                assert self._child.is_alive()
                await asyncio.sleep(0.02)
            while True:
                [server] = (await self.api.call("GET", "/v1/mcp/servers"))["servers"]
                if server["state"] == "ready":
                    return
                await asyncio.sleep(0.02)

    async def healthy(self) -> bool:
        try:
            return (await self.api.http.get("/health")).status_code == 200
        except httpx2.TransportError:
            return False

    async def kill(self) -> None:
        if self._child:
            self._child.kill()
            await asyncio.to_thread(self._child.join)

    async def kill_when_held(self) -> None:
        await until((self.folder / "held").exists)
        await self.kill()

    async def tell(self) -> str:
        return await self.api.ask("Tell Ann.")

    async def ended(self, run_id: str) -> Any:
        return await self.api.wait(run_id, "succeeded", "failed", "needs_attention")

    async def decide(self, run: Any, decision: str) -> None:
        """The person who was asked about an unknown outcome answers."""
        [call] = run["needs_decision"]
        path = f"/v1/runs/{run['id']}/invocations/{call['invocation_id']}/decision"
        await self.api.call("POST", path, 202, json={"decision": decision})

    @property
    def delivered(self) -> int:
        """How often the notification that the model wanted has arrived. There must be no other."""
        rows = read(self.folder / "delivered")
        assert all(row == CALL.arguments for row in rows), rows
        return len(rows)

    async def questions(self, run_id: str) -> list[str]:
        """How the run has stopped for a person: "paused" for an approval, "needs_attention"
        because nobody knows if the call took effect."""
        engine = create_engine(self.url)
        events = await Journal(engine).events_after(UUID(run_id), user_id=ALICE)
        await engine.dispose()
        changes = [e.payload for e in events if isinstance(e.payload, RunStatusChanged)]
        waits = {RunStatus.PAUSED, RunStatus.NEEDS_ATTENTION}
        return [change.to_status.value for change in changes if change.to_status in waits]

    @property
    def model_calls(self) -> list[int]:
        """The steps that the model was asked for, in order."""
        return [int(line) for line in (self.folder / "model_calls").read_text().split()]


type Seen = dict[str, Any]


async def seen(case: Case, run_id: str) -> Seen:
    run = await case.ended(run_id)
    questions = await case.questions(run_id)
    return {"delivered": case.delivered, "status": run["status"], "questions": questions}


async def unclear(case: Case, run_id: str, answer: str = "succeeded") -> Seen:
    """Only the person can find out if it was delivered, and says so, or "retry"."""
    first = await seen(case, run_id)
    run = await case.ended(run_id)
    assert [call["tool_name"] for call in run["needs_decision"]] == [SEND]
    await case.decide(run, answer)
    last = await seen(case, run_id)
    end = {"delivered_at_end": last["delivered"], "status_at_end": last["status"]}
    return {**first, "answer": answer, **end}


async def lost_answer(case: Case) -> Seen:
    case.fault("lose")
    await case.start()
    return await unclear(case, await case.tell())


async def killed_after_delivery(case: Case) -> Seen:
    case.fault("hold after")
    await case.start()
    run_id = await case.tell()
    await case.kill_when_held()
    await case.start()
    return await unclear(case, run_id)


async def killed_before_delivery(case: Case) -> Seen:
    case.fault("hold before")
    await case.start()
    run_id = await case.tell()
    await case.kill_when_held()
    await case.start()
    return await unclear(case, run_id, "retry")


async def timeout(case: Case) -> Seen:
    await case.configure(timeout_s=3)
    case.fault("hold after")
    await case.start()
    run_id = await case.tell()
    await until((case.folder / "held").exists)
    run = await case.ended(run_id)
    assert "timed out" in run["needs_decision"][0]["message"]
    (case.folder / "go").touch()  # the answer comes, and nobody waits for it
    return await unclear(case, run_id)


async def killed_after_an_answer(case: Case) -> Seen:
    case.fault("hold 2", "model_fault")
    await case.start()
    run_id = await case.tell()
    await case.kill_when_held()
    await case.start()
    found = await seen(case, run_id)
    assert case.model_calls == [1, 2, 2]  # the first answer was stored, the second one was not
    return found


async def broken_stream(case: Case) -> Seen:
    """What the broken answer wanted to send has another text, see ``delivered``."""
    case.fault("break 1", "model_fault")
    await case.start()
    found = await seen(case, await case.tell())
    assert case.model_calls == [1, 1, 2]
    return found


async def paused(case: Case) -> Any:
    await case.api.call("PUT", f"/v1/permissions/{SEND}", json={"permission": "ask"})
    run = await case.api.wait(await case.tell(), "paused")
    assert case.delivered == 0
    return run


async def approved_while_down(case: Case) -> Seen:
    await case.start()
    run = await paused(case)
    [pending] = run["needs_approval"]
    await case.kill()
    engine = create_engine(case.url)
    await Journal(engine).decide(
        UUID(run["id"]),
        UUID(pending["invocation_id"]),
        InvocationStatus.PENDING,
        user_id=ALICE,
        about=InvocationStatus.AWAITING_APPROVAL,
    )
    await engine.dispose()
    assert case.delivered == 0
    await case.start()
    return await seen(case, run["id"])


async def approved_twice(case: Case) -> Seen:
    await case.start()
    run = await paused(case)
    [pending] = run["needs_approval"]
    path = f"/v1/runs/{run['id']}/invocations/{pending['invocation_id']}/approval"

    async def approve() -> int:
        return (await case.api.http.post(path, json={"decision": "approve"})).status_code

    codes = await asyncio.gather(*(approve() for _ in range(5)))
    assert sorted(codes) == [202, 409, 409, 409, 409]
    await case.ended(run["id"])
    assert await approve() == 409
    assert (await case.ended(run["id"]))["status"] == "succeeded"  # so it has not begun again
    return await seen(case, run["id"])


async def node_runs_again(case: Case) -> Seen:
    case.fault("", "hold_node")
    await case.start()
    body = {"name": "tell", "input": {}}
    workflow = await case.api.call("POST", "/v1/workflows", 202, json=body)
    await case.kill_when_held()
    await case.start()
    async with asyncio.timeout(20):
        while workflow["status"] in {"running", "waiting"}:
            workflow = await case.api.call("GET", f"/v1/workflows/{workflow['id']}")
            await asyncio.sleep(0.02)
    assert workflow["status"] == "completed"
    assert len((case.folder / "node_begins").read_text().split()) == 2
    assert case.model_calls == [1, 2]
    with psycopg.connect(case.url.replace("+psycopg", "")) as conn:
        [[run_id]] = conn.execute("SELECT id FROM runs").fetchall()  # there is only one
    return await seen(case, str(run_id))


async def database_gone(case: Case) -> Seen:
    case.fault("", "hold_result")
    await case.start()
    run_id = await case.tell()
    await until((case.folder / "held").exists)
    assert case.delivered == 1
    await case.proxy.down()
    (case.folder / "go").touch()
    await until((case.folder / "stores").exists)
    async with asyncio.timeout(20):
        while await case.healthy():
            await asyncio.sleep(0.02)
    assert not (case.folder / "stored").exists()
    await case.proxy.up()
    async with asyncio.timeout(20):
        while not await case.healthy():
            await asyncio.sleep(0.02)
    return await unclear(case, run_id)


@dataclass(frozen=True)
class Scenario:
    name: str
    fault: str
    expected: str  # what has to hold, for the table
    play: Callable[[Case], Awaitable[Seen]]
    delivered: int
    status: str
    questions: tuple[str, ...] = ()


ASKS = "问用户，自己不重发"
UNCLEAR = "needs_attention"
ONCE = "恰好送达一次"
SCENARIOS = [
    Scenario("回答丢失", "通知已送达，服务在回答前退出", ASKS, lost_answer, 1, UNCLEAR, (UNCLEAR,)),
    Scenario(
        "送达后被杀",
        "通知已送达，Polaris 在结果落库前被杀",
        ASKS,
        killed_after_delivery,
        1,
        UNCLEAR,
        (UNCLEAR,),
    ),
    Scenario(
        "送达前被杀",
        "服务收到请求但还没送达，Polaris 被杀",
        "问用户；用户选择重试后恰好送达一次",
        killed_before_delivery,
        0,
        UNCLEAR,
        (UNCLEAR,),
    ),
    Scenario(
        "超时", "通知已送达，服务到了工具的时限还没回答", ASKS, timeout, 1, UNCLEAR, (UNCLEAR,)
    ),
    Scenario(
        "模型回答落库后被杀",
        "第一个回答和通知都已落库，等第二个回答时被杀",
        "已落库的回答不再问模型，通知不重发",
        killed_after_an_answer,
        1,
        "succeeded",
    ),
    Scenario(
        "模型的流中断",
        "模型给出工具调用后连接断开",
        "重新生成这个回答，断掉的那次不执行",
        broken_stream,
        1,
        "succeeded",
    ),
    Scenario(
        "等审批时被杀",
        "Polaris 等审批时被杀，没有服务在运行时用户批准",
        f"重启后{ONCE}",
        approved_while_down,
        1,
        "succeeded",
        ("paused",),
    ),
    Scenario(
        "重复批准",
        "同一个批准同时发 5 次，之后再发一次",
        f"只有一次有效，{ONCE}",
        approved_twice,
        1,
        "succeeded",
        ("paused",),
    ),
    Scenario(
        "工作流节点重跑",
        "子任务已完成，节点的结果落库前被杀",
        "节点重跑，但子任务不重做",
        node_runs_again,
        1,
        "succeeded",
    ),
    Scenario(
        "数据库断开",
        "通知已送达，Polaris 正要写结果时数据库断开",
        ASKS,
        database_gone,
        1,
        UNCLEAR,
        (UNCLEAR,),
    ),
]


@asynccontextmanager
async def running(url: str, folder: Path) -> AsyncIterator[Case]:
    case = Case(url, folder)
    await case.proxy.up()
    try:
        await case.configure()
        yield case
    finally:
        await case.kill()
        await case.proxy.down()
        await case.api.http.aclose()


@pytest.fixture
async def case(
    new_database: Callable[..., str], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> AsyncIterator[Case]:
    monkeypatch.setenv("NOTIFY_DIR", str(tmp_path))
    async with running(new_database(), tmp_path) as case:
        yield case


@pytest.mark.parametrize("scenario", SCENARIOS, ids=lambda s: s.play.__name__)
async def test_delivered_once_or_a_person_is_asked(scenario: Scenario, case: Case) -> None:
    found = await scenario.play(case)
    if path := os.environ.get("POLARIS_E4_RESULTS"):
        number = SCENARIOS.index(scenario) + 1
        text = {"fault": scenario.fault, "expected": scenario.expected}
        append(Path(path), {"number": number, "name": scenario.name, **text, **found})
    assert (found["delivered"], found["status"]) == (scenario.delivered, scenario.status)
    assert tuple(found["questions"]) == scenario.questions
    # Whatever a person has said then, it is there once, and the run has come to its end.
    assert found.get("delivered_at_end", found["delivered"]) == 1
    assert found.get("status_at_end", found["status"]) == "succeeded"


async def test_an_error_does_not_prove_that_nothing_was_delivered(case: Case) -> None:
    """The service knows that it has done nothing. Polaris cannot rely on the word of others."""
    case.fault("refuse")
    await case.start()
    run = await case.ended(await case.tell())
    assert (run["status"], case.delivered) == ("needs_attention", 0)
