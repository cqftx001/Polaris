"""The agenda and mail servers behind the real MCP host.

What the servers themselves do is tested in servers/agenda_mcp/tests.
"""

from __future__ import annotations

import json
import os
import subprocess
from collections.abc import Callable, Iterator
from pathlib import Path
from uuid import uuid4

import psycopg
import pytest
from sqlalchemy.engine import make_url

from polaris.ext.mcp_host.host import load_host
from tests.integration.api_server import ALICE, running_server
from tests.integration.test_mcp import reasons, result, rule

pytestmark = pytest.mark.integration

ROOT = Path(__file__).parents[2]


@pytest.fixture
def config(tmp_path: Path) -> Path:
    """The shipped files, with these two servers only."""
    text = (ROOT / "config/mcp_servers.toml").read_text()
    path = tmp_path / "mcp_servers.toml"
    path.write_text(text[text.index("[servers.agenda]") : text.index("[servers.study]")])
    lock = json.loads((ROOT / "config/mcp_tools.lock").read_text())
    lock["servers"] = {name: lock["servers"][name] for name in ("agenda", "mail")}
    (tmp_path / "mcp_tools.lock").write_text(json.dumps(lock))
    return path


@pytest.fixture
def database(
    new_database: Callable[..., str], monkeypatch: pytest.MonkeyPatch
) -> Iterator[tuple[str, str]]:
    url = new_database()
    server = make_url(url)
    role = f"agenda_test_{uuid4().hex}"  # accounts belong to the whole PostgreSQL server
    own = server.set(drivername="postgresql", username=role, password="p" * 20)
    admin = server.set(drivername="postgresql").render_as_string(hide_password=False)
    monkeypatch.setenv("AGENDA_DATABASE_URL", own.render_as_string(hide_password=False))
    try:
        subprocess.run(
            ["make", "-s", "agenda-setup"],
            check=True,
            cwd=ROOT,
            env={**os.environ, "AGENDA_ADMIN_DATABASE_URL": admin},
        )
        yield url, admin
    finally:
        with psycopg.connect(admin, autocommit=True) as conn:
            if conn.execute("SELECT 1 FROM pg_roles WHERE rolname = %s", (role,)).fetchone():
                conn.execute(f'DROP OWNED BY "{role}" CASCADE'.encode())
                conn.execute(f'DROP ROLE "{role}"'.encode())


async def test_nothing_is_written_before_the_user_approves(
    database: tuple[str, str], config: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(ROOT)  # the shipped configuration has a relative path
    url, admin = database

    def saved() -> list[tuple[str, str]]:
        with psycopg.connect(admin) as conn:
            return conn.execute("SELECT user_id, title FROM agenda.items").fetchall()

    async with running_server(url, mcp=load_host(config)) as running:
        api = running.api
        run_id = await api.ask("agenda add")
        run = await api.wait(run_id, "paused")
        [approval] = run["needs_approval"]
        assert approval["reason"] == "default" and "复习 Redis" in str(approval)
        assert saved() == []
        path = f"/v1/runs/{run_id}/invocations/{approval['invocation_id']}/approval"
        await api.call("POST", path, 202, json={"decision": "approve"})
        await api.wait(run_id, "succeeded")
        assert saved() == [(ALICE, "复习 Redis")]
        assert "复习 Redis" in await result(running)

        # The agenda has text from mail in it, so what follows needs an approval.
        await rule(api, "mail", "allow")
        assert await reasons(api, "agenda list") == ["taint"]
        await api.wait(await api.ask("mails"), "succeeded")
        assert '"mails": []' in await result(running)
