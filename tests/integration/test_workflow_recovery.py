"""A server that is killed in the middle of a workflow (acceptance for T4.4).

The next one goes on with it by itself. The result is the same as without a crash, a model is
asked only for what was not stored yet, and a score is recorded once.
"""

from __future__ import annotations

import asyncio
import multiprocessing
import signal
import time
from collections import Counter
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import psycopg
import pytest

from polaris.db import create_engine
from tests.integration import processes, workflow_child
from tests.integration.api_server import ALICE
from tests.integration.workflow_child import Study, add_document

pytestmark = pytest.mark.integration

PROCESSES = multiprocessing.get_context("forkserver")
PROCESSES.set_forkserver_preload(["tests.integration.workflow_child"])


def process(
    url: str, folder: Path, name: str, kill_at: int | str = 0, when: str = "after"
) -> int | None:
    """The number of writes, or None if it was killed."""
    args = (url, folder, name, str(kill_at), when)
    child = PROCESSES.Process(target=workflow_child.start, args=args)
    exitcode = processes.run(child)
    assert not (folder / "error").exists(), (folder / "error").read_text()
    writes = folder / "writes"
    assert exitcode == (0 if writes.exists() else -signal.SIGKILL)
    return int(writes.read_text()) if writes.exists() else None


def wait_for_commits(url: str) -> None:
    """PostgreSQL still finishes the commit that a killed process had sent. Until then its
    connection is there."""
    others = (
        "SELECT count(*) FROM pg_stat_activity"
        " WHERE datname = current_database() AND pid <> pg_backend_pid()"
    )
    with psycopg.connect(url.replace("+psycopg", ""), autocommit=True) as conn:
        for _ in range(1000):
            if conn.execute(others).fetchall() == [(0,)]:
                return
            time.sleep(0.01)
    raise AssertionError("the connections of the killed process are still there")


def requests(folder: Path) -> int:
    """How often a model was asked since the last call."""
    path = folder / "requests"
    found = len(path.read_text()) if path.exists() else 0
    path.unlink(missing_ok=True)
    return found


def stored(url: str) -> dict[str, Any]:
    """What must not depend on a crash."""
    with psycopg.connect(url.replace("+psycopg", "")) as conn:
        found = conn.execute("SELECT status, reason, result, answers FROM workflows").fetchall()
        runs = conn.execute("SELECT id, profile, status FROM runs ORDER BY id").fetchall()
        calls = conn.execute("SELECT id, status FROM tool_invocations ORDER BY id").fetchall()
        left = conn.execute("SELECT count(*) FROM checkpoints").fetchall()
        steps = conn.execute("SELECT run_id, step_no FROM steps ORDER BY 1, 2").fetchall()
    return {"steps": steps, "workflow": found, "runs": runs, "calls": calls, "left": left}


def answered(url: str) -> int:
    """How many answers of models are stored."""
    query = "SELECT count(*) FROM steps JOIN runs ON runs.id = run_id WHERE profile <> 'program'"
    with psycopg.connect(url.replace("+psycopg", "")) as conn:
        [[count]] = conn.execute(query).fetchall()
    return int(count)


# Its runs by profile.
RUNS = {
    "lecture": {
        "lecture.plan": 1,
        "lecture.explain": 2,
        "lecture.quiz": 1,
        "lecture.grade": 2,
        "program": 1,
    },
    "research": {"supervisor": 2, "researcher": 3, "research_writer": 1},
}


@pytest.mark.parametrize("name", ["lecture", "research"])
def test_a_kill_anywhere(name: str, new_database: Callable[..., str], tmp_path: Path) -> None:
    """At every write, between two that come at the same time, in every answer of a model, and in
    the tool that records the score. So also between the nodes, and just before and after the
    workflow asks the user."""
    template = new_database()

    async def prepare() -> None:
        engine = create_engine(template)
        await add_document(engine)
        await engine.dispose()

    asyncio.run(prepare())
    whole = tmp_path / "whole"
    whole.mkdir()
    url = new_database(template)
    writes = process(url, whole, name)
    assert writes
    expected, asked = stored(url), requests(whole)
    assert [row[0] for row in expected["workflow"]] == ["completed"]
    assert Counter(row[1] for row in expected["runs"]) == RUNS[name]
    assert asked == answered(url)
    events = {"Locks": 0.5} if name == "lecture" else {}
    assert Study(whole).events == events

    def check(kill_at: int | str, when: str) -> bool:
        folder = tmp_path / f"{when}_{kill_at}"
        folder.mkdir()
        url = new_database(template)
        killed = process(url, folder, name, kill_at, when) is None
        if killed:
            wait_for_commits(url)
            known = answered(url)
            requests(folder)
            when = "go on" if stored(url)["workflow"] else "start"  # it died before it began
            assert process(url, folder, name, when=when) is not None
            assert requests(folder) == asked - known  # nothing that is stored is asked again
        assert stored(url) == expected
        study = Study(folder)
        assert study.events == events
        assert len({event for event, _ in study.calls}) == len(events)
        assert {user for _, user in study.calls} <= {ALICE}
        return killed

    points: list[tuple[int | str, str]] = [(f"model:{n}", "in") for n in range(1, asked + 1)]
    points += [(f"alone:{n}", "in") for n in range(1, int((whole / "saves").read_text()) + 1)]
    points.append(("record", "after") if name == "lecture" else ("branch", "in"))
    points += [(n, when) for n in range(1, writes + 1) for when in ("before", "after")]
    with ThreadPoolExecutor(4) as pool:
        checks = {point: pool.submit(check, *point) for point in points}
    failures = [f"{point}: {error!r}" for point, c in checks.items() if (error := c.exception())]
    assert not failures, "\n".join(failures[:10])
    # Topics that go on at the same time do not always need the same number of writes.
    alive = [point for point, c in checks.items() if not c.result()]
    assert all(isinstance(at, int) for at, _ in alive), alive
    assert len(alive) <= (0 if name == "lecture" else writes // 10), alive
    alone = [folder for folder in tmp_path.glob("in_alone:*") if (folder / "results").exists()]
    assert len(alone) >= 5, "it died before the results were stored"
