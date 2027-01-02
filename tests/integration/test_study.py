"""The study server behind the real MCP host, connected by configuration only (T2.9).

What the server itself does is tested in servers/study_mcp/tests.
"""

from __future__ import annotations

import ast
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
from polaris.tools.registry import ToolContext, ToolOutput
from tests.integration.api_server import ALICE, running_server
from tests.integration.test_mcp import reasons, result, rule

pytestmark = pytest.mark.integration

ROOT = Path(__file__).parents[2]


@pytest.fixture
def config(tmp_path: Path) -> Path:
    """The shipped files, without the servers that need the network."""
    text = (ROOT / "config/mcp_servers.toml").read_text()
    path = tmp_path / "mcp_servers.toml"
    path.write_text(text[text.index("[servers.study]") :])
    lock = json.loads((ROOT / "config/mcp_tools.lock").read_text())
    lock["servers"] = {"study": lock["servers"]["study"]}
    (tmp_path / "mcp_tools.lock").write_text(json.dumps(lock))
    return path


@pytest.fixture
def database(
    new_database: Callable[..., str], monkeypatch: pytest.MonkeyPatch
) -> Iterator[tuple[str, str]]:
    """The tables of both, in one database as in real use. The account is dropped afterwards."""
    url = new_database()
    server = make_url(url)
    role = f"study_test_{uuid4().hex}"  # accounts belong to the whole PostgreSQL server
    own = server.set(drivername="postgresql", username=role, password="p" * 20)
    admin = server.set(drivername="postgresql").render_as_string(hide_password=False)
    monkeypatch.setenv("STUDY_DATABASE_URL", own.render_as_string(hide_password=False))
    try:
        subprocess.run(
            ["make", "-s", "study-setup"],
            check=True,
            cwd=ROOT,
            env={**os.environ, "STUDY_ADMIN_DATABASE_URL": admin},
        )
        yield url, admin
    finally:
        with psycopg.connect(admin, autocommit=True) as conn:
            found = conn.execute("SELECT 1 FROM pg_roles WHERE rolname = %s", (role,)).fetchone()
            if found:
                conn.execute(f'DROP OWNED BY "{role}" CASCADE'.encode())
                conn.execute(f'DROP ROLE "{role}"'.encode())


def unmarked(text: str) -> str:
    begin, *lines, end = text.splitlines()
    assert begin.startswith("<untrusted") and end.startswith("</untrusted")
    return "\n".join(lines)


async def test_reviews_in_a_conversation(
    database: tuple[str, str], config: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(ROOT)  # the shipped configuration has a relative path
    url, admin = database
    async with running_server(url, mcp=load_host(config)) as running:
        api = running.api
        await api.wait(await api.ask("study rate"), "succeeded")  # twice in one run
        first = json.loads(unmarked(await result(running)))
        assert (first["title"], first["mastery"], first["streak"]) == ("MVCC", 0, 0)
        await api.wait(await api.ask("study rate again"), "succeeded")  # the next message counts
        assert json.loads(unmarked(await result(running)))["mastery"] == 0.4
        with psycopg.connect(admin) as conn:
            found = conn.execute(
                "SELECT user_id, source, score FROM study.mastery_events"
            ).fetchall()
        assert sorted(found) == [(ALICE, "self", 0.0), (ALICE, "self", 1.0)]

        # A title could have been written by anyone, so what follows it needs an approval.
        await rule(api, "mail", "allow")
        assert await reasons(api, "study due") == ["taint"]
        assert "next_review_at" in await result(running)

        offered = str(running.provider.requests[0].tools)
        assert "mcp__study__get_mastery" in offered and "record_attempt" not in offered


async def test_a_program_records_an_attempt_once(
    database: tuple[str, str], config: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(ROOT)
    host = load_host(config)
    await host.start()
    try:
        [record] = host.program_tools
        assert not record.untrusted_output
        arguments = record.args_model.model_validate(
            {
                "event_id": str(uuid4()),
                "knowledge_id": str(uuid4()),
                "title": "SECRET",
                "source_ref": "a.md",
                "score": 0.6,
            }
        )
        # Another run and call, as after a crash of the workflow.
        answers = [
            await record.handler(arguments, ToolContext(ALICE, uuid4(), uuid4())) for _ in range(2)
        ]
        assert answers[0] == answers[1]
        assert isinstance(answers[0], ToolOutput) and "SECRET" not in answers[0].content
        with psycopg.connect(database[1]) as conn:
            assert conn.execute("SELECT streak FROM study.review_schedule").fetchall() == [(1,)]
    finally:
        await host.stop()


def test_polaris_does_not_import_the_server() -> None:
    for path in (ROOT / "src").rglob("*.py"):
        for node in ast.walk(ast.parse(path.read_text())):
            names = [alias.name for alias in node.names] if isinstance(node, ast.Import) else []
            if isinstance(node, ast.ImportFrom):
                names = [node.module or ""]
            assert not any(name.split(".")[0] == "study_mcp" for name in names), path
