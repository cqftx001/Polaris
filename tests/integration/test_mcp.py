"""MCP tools in real runs: permissions, taint, crashes of a server (acceptance for T2.5)."""

from __future__ import annotations

import asyncio
import os
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import pytest

from polaris.ext.mcp_host import connection, lock
from polaris.ext.mcp_host.host import load_host
from tests.integration.api_server import Api, Running, running_server
from tests.unit.ext.test_mcp_host import LOCAL, READ, server

pytestmark = pytest.mark.integration

ALLOW = 'default_permission = "allow"\n'
EXTERNAL = 'side_effect = "external"\nuntrusted_output = false\n'


@pytest.fixture
def start(new_database: Callable[..., str], tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Any:
    monkeypatch.setenv("MCP_TEST_DIR", str(tmp_path))
    monkeypatch.setattr(connection, "_BACKOFF_S", (0.05,))

    @asynccontextmanager
    async def started(config: str) -> AsyncIterator[Running]:
        path = tmp_path / "mcp_servers.toml"
        path.write_text(config)
        await lock.update(path)
        async with running_server(new_database(), mcp=load_host(path)) as running:
            yield running

    return started


async def rule(api: Api, name: str, permission: str, status: int = 200) -> Any:
    return await api.call("PUT", f"/v1/permissions/{name}", status, json={"permission": permission})


async def reasons(api: Api, question: str) -> list[str]:
    """Why a run asks for approval. Empty: it does not."""
    run_id = await api.ask(question)
    run = await api.wait(run_id, "succeeded", "paused")
    found = [approval["reason"] for approval in run["needs_approval"]]
    if found:
        await api.call("POST", f"/v1/runs/{run_id}/cancel", 202)
    return found


async def result(running: Running) -> str:
    """The last tool result that the model was sent."""
    return [m for m in running.provider.requests[-1].messages if m.role == "tool"][-1].content


async def test_rules_for_a_server_and_its_tools(start: Any) -> None:
    async with start(server(options=ALLOW, write=EXTERNAL)) as running:
        api = running.api
        # The default of the server only holds for the tool that is declared.
        assert await reasons(api, "mcp write") == []
        assert await reasons(api, "mcp echo") == ["default"]

        saved = await rule(api, "mcp__test__*", "allow")
        assert (saved["tool_name"], saved["registered"]) == ("mcp__test__*", True)
        assert (await rule(api, "mcp__other__*", "allow"))["registered"] is False
        assert await reasons(api, "mcp echo") == []
        # What the first call returned could have caused the second.
        assert await reasons(api, "mcp echo twice") == ["taint"]

        await rule(api, "mcp__test__echo", "ask")
        assert await reasons(api, "mcp echo") == ["user_rule"]
        await rule(api, "mcp__test__echo", "allow")
        await rule(api, "mcp__test__*", "deny")
        await api.wait(await api.ask("mcp echo"), "succeeded")
        assert "do not allow this tool" in await result(running)

        await api.call("DELETE", "/v1/permissions/mcp__test__*", 204)
        assert await reasons(api, "mcp echo") == []
        # Bob has no rules of his own.
        assert await reasons(running.bob, "mcp echo") == ["default"]


async def test_no_other_patterns(new_database: Callable[..., str]) -> None:
    async with running_server(new_database()) as running:
        for name in ("*", "mcp__*", "look*", "mcp__a__b*", "mcp__a__b__*", "mcp__a_*"):
            await rule(running.api, name, "deny", 422)


async def test_nobody_can_free_a_server_that_the_configuration_denies(start: Any) -> None:
    config = server(options='default_permission = "deny"\n', echo=READ)
    async with start(config) as running:
        await rule(running.api, "mcp__test__echo", "allow")
        await rule(running.api, "mcp__test__*", "allow")
        await running.api.wait(await running.api.ask("mcp echo"), "succeeded")
        assert "do not allow this tool" in await result(running)


async def test_the_model_cannot_call_a_tool_for_programs(start: Any, tmp_path: Path) -> None:
    async with start(server(grade=LOCAL + 'audience = "program"\n')) as running:
        await running.api.wait(await running.api.ask("mcp grade"), "succeeded")
        assert "Unknown tool 'mcp__test__grade'" in await result(running)
        assert "grade" not in str(running.provider.requests[0].tools)
        [listed] = (await running.api.call("GET", "/v1/mcp/servers"))["servers"]
        assert (listed["name"], listed["state"]) == ("test", "ready")
        [grade] = [tool for tool in listed["tools"] if tool["name"] == "mcp__test__grade"]
        assert grade == {"name": "mcp__test__grade", "audience": "program", "available": True}
        assert "MCP_TEST_DIR" not in str(listed)
    assert not (tmp_path / "graded").exists()


async def test_a_write_that_the_server_did_not_survive_needs_attention(
    start: Any, tmp_path: Path
) -> None:
    async with start(server(options=ALLOW, write=EXTERNAL)) as running:
        api = running.api
        run = await api.wait(await api.ask("mcp crash"), "needs_attention", "succeeded")
        assert run["status"] == "needs_attention"
        [open_call] = run["needs_decision"]
        assert open_call["tool_name"] == "mcp__test__write"
        # The server is started again, and other runs can use it.
        while (await api.call("GET", "/v1/mcp/servers"))["servers"][0]["state"] != "ready":
            await asyncio.sleep(0.02)
        await api.wait(await api.ask("mcp write"), "succeeded")
    assert (tmp_path / "written").read_text() == "x\nx\n"


async def test_a_run_goes_on_without_the_server(start: Any, tmp_path: Path) -> None:
    async with start(server(options=ALLOW, write=LOCAL)) as running:
        api = running.api
        await api.wait(await api.ask("mcp crash"), "succeeded")  # it may be run again
        assert "may already have taken effect" in await result(running)
        while (await api.call("GET", "/v1/mcp/servers"))["servers"][0]["state"] != "ready":
            await asyncio.sleep(0.02)
        (tmp_path / "die").touch()
        os.kill(int((tmp_path / "pids").read_text().split()[-1]), 9)
        while (await api.call("GET", "/v1/mcp/servers"))["servers"][0]["state"] == "ready":
            await asyncio.sleep(0.02)
        await api.wait(await api.ask("mcp write"), "succeeded")
        assert "not available at the moment" in await result(running)


async def test_an_approved_call_runs_once(start: Any, tmp_path: Path) -> None:
    async with start(server(write=EXTERNAL)) as running:
        api = running.api
        run_id = await api.ask("mcp write")
        run = await api.wait(run_id, "paused")
        assert not (tmp_path / "written").exists()
        [asked] = run["needs_approval"]
        path = f"/v1/runs/{run_id}/invocations/{asked['invocation_id']}/approval"
        await api.call("POST", path, 202, json={"decision": "approve"})
        await api.wait(run_id, "succeeded")
    assert (tmp_path / "written").read_text() == "x\n"


async def test_a_tool_can_ask_although_its_server_does_not(start: Any) -> None:
    async with start(server(options=ALLOW, echo=READ + 'permission = "ask"\n')) as running:
        assert await reasons(running.api, "mcp echo") == ["default"]
        await rule(running.api, "mcp__test__echo", "allow")  # the user's own word counts more
        assert await reasons(running.api, "mcp echo") == []


async def test_a_tool_cannot_undo_the_denial_of_its_server(start: Any) -> None:
    tool = READ + 'permission = "allow"\n'
    async with start(server(options='default_permission = "deny"\n', echo=tool)) as running:
        await running.api.wait(await running.api.ask("mcp echo"), "succeeded")
        assert "do not allow this tool" in await result(running)
