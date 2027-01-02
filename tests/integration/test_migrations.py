from __future__ import annotations

import asyncio
from typing import Any
from uuid import UUID, uuid4

import pytest
from alembic import command
from alembic.autogenerate import compare_metadata
from alembic.migration import MigrationContext
from alembic.script import ScriptDirectory
from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
from sqlalchemy import CheckConstraint, Connection, create_engine, inspect, text
from sqlalchemy.engine import make_url
from sqlalchemy.exc import DBAPIError

from polaris.config import Settings
from polaris.core.journal import Journal
from polaris.db import SCHEMA_REVISION, include_object, metadata
from polaris.db import create_engine as create_async
from tests.integration.conftest import alembic_config

pytestmark = pytest.mark.integration


def checks(conn: Connection) -> dict[str, str]:
    """Check constraints by name. Alembic does not compare these."""
    rows = conn.execute(
        text(
            "SELECT conname, pg_get_constraintdef(oid) FROM pg_constraint "
            "WHERE contype = 'c' AND connamespace = 'public'::regnamespace"
        )
    )
    return {name: definition for name, definition in rows}


def test_upgrade_matches_the_models_and_downgrade_removes_everything(settings: Settings) -> None:
    # A second database: other tests need the tables of the first one.
    server = create_engine(settings.database_url, isolation_level="AUTOCOMMIT")
    name = make_url(settings.database_url).database + "_migrations"  # type: ignore[operator]
    url = make_url(settings.database_url).set(database=name)
    config = alembic_config(url.render_as_string(hide_password=False))
    with server.connect() as admin:
        admin.execute(text(f'CREATE DATABASE "{name}"'))
        try:
            command.upgrade(config, "head")
            engine = create_engine(url)
            with engine.connect() as conn:
                ours = MigrationContext.configure(conn, opts={"include_object": include_object})
                assert compare_metadata(ours, metadata) == []
                migrated = checks(conn)
                conn.rollback()
                # Let PostgreSQL normalise the models' checks the same way.
                metadata.drop_all(conn)
                metadata.create_all(conn)
                assert checks(conn) == migrated
                conn.rollback()
            command.downgrade(config, "base")
            with engine.connect() as conn:
                assert inspect(conn).get_table_names() == ["alembic_version"]
            engine.dispose()
        finally:
            admin.execute(text(f'DROP DATABASE "{name}" WITH (FORCE)'))
    server.dispose()
    named = [c for t in metadata.tables.values() for c in t.constraints]
    assert len(migrated) == sum(isinstance(c, CheckConstraint) for c in named) == 21


async def test_langgraph_finds_the_tables_it_would_make(
    settings: Settings, empty_schema: str
) -> None:
    """If this fails after an update of the package, a migration has to do what is new."""

    async def tables(url: str, *, setup: bool) -> list[Any]:
        plain = make_url(url).set(drivername="postgresql").render_as_string(hide_password=False)
        async with AsyncPostgresSaver.from_conn_string(plain) as saver:
            if setup:
                await saver.setup()
            found: list[Any] = []
            for query in (
                "SELECT table_name, column_name, data_type, is_nullable, column_default "
                "FROM information_schema.columns WHERE table_name LIKE 'checkpoint%' "
                "ORDER BY table_name, column_name",
                "SELECT indexdef FROM pg_indexes WHERE tablename LIKE 'checkpoint%' ORDER BY 1",
                "SELECT v FROM checkpoint_migrations ORDER BY v",
            ):
                async with saver._cursor() as cursor:
                    await cursor.execute(query)
                    found.append(await cursor.fetchall())
            return found

    ours = await tables(settings.database_url, setup=False)
    assert ours == await tables(empty_schema, setup=True)
    assert all(ours)


def test_open_runs_of_workflows_prevent_the_way_back(empty_schema: str) -> None:
    """The code before has no profiles and would give them all tools."""
    config = alembic_config(empty_schema)
    command.upgrade(config, "head")
    engine = create_engine(empty_schema, isolation_level="AUTOCOMMIT")
    with engine.connect() as conn:
        conn.execute(
            text(
                "INSERT INTO runs (id, user_id, input_hash, status, budget_json, usage_json, "
                "profile) VALUES (gen_random_uuid(), 'u', '', 'queued', '{}', '{}', 'program')"
            )
        )
        with pytest.raises(DBAPIError, match="runs of workflows have not ended"):
            command.downgrade(config, "0011")
        conn.execute(text("UPDATE runs SET status = 'cancelled'"))
        command.downgrade(config, "0011")
    engine.dispose()


def test_what_works_with_an_agent_prevents_the_way_back(empty_schema: str) -> None:
    config = alembic_config(empty_schema)
    command.upgrade(config, "0024")
    engine = create_engine(empty_schema, isolation_level="AUTOCOMMIT")
    ids = {"main": uuid4(), "child": uuid4(), "call": uuid4()}
    with engine.connect() as conn:
        for statement in (
            "INSERT INTO runs (id, user_id, input_hash, status, budget_json, usage_json) VALUES "
            "(:main, 'u', '', 'waiting', '{}', '{}'), (:child, 'u', '', 'running', '{}', '{}')",
            "INSERT INTO steps (run_id, step_no, model_response_json, usage_json) "
            "VALUES (:main, 1, '{}', '{}')",
            "INSERT INTO tool_invocations (id, run_id, step_no, call_index, tool_name, args_json, "
            "args_hash, status) VALUES (:call, :main, 1, 0, 'x', '{}', '', 'waiting')",
            "INSERT INTO agent_calls (invocation_id, run_id, agent, child_run_id, tokens, cost_usd,"
            " deadline_at) VALUES (:call, :main, 'x', :child, 1, 0, now())",
            "INSERT INTO run_events (run_id, seq, type, payload_json) VALUES "
            "(:main, 1, 'run_status_changed', jsonb_build_object('to_status', 'waiting')), "
            "(:main, 2, 'tool_invocation', jsonb_build_object('status', 'waiting')), "
            "(:main, 3, 'run_status_changed', "
            "jsonb_build_object('from_status', 'waiting', 'to_status', 'queued'))",
        ):
            conn.execute(text(statement), {k: v for k, v in ids.items() if f":{k}" in statement})
        statements = (
            "UPDATE runs SET status = 'queued' WHERE status = 'waiting'",
            "UPDATE agent_calls SET settled_at = now()",  # but the run has not ended
            "UPDATE runs SET status = 'succeeded' WHERE status = 'queued'",
        )
        for statement in statements:
            with pytest.raises(RuntimeError, match="works with another agent"):
                command.downgrade(config, "0023")
            conn.execute(text(statement))
        for change, back in (
            (
                "UPDATE agent_calls SET settled_at = NULL",
                "UPDATE agent_calls SET settled_at = now()",
            ),
            # Only asked for, and waiting for an approval.
            (
                "WITH asked AS (UPDATE tool_invocations SET tool_name = 'research_agent', "
                "status = 'awaiting_approval' RETURNING run_id) "
                "UPDATE runs SET status = 'paused' FROM asked WHERE id = run_id",
                "WITH asked AS (UPDATE tool_invocations SET status = 'denied' RETURNING run_id) "
                "UPDATE runs SET status = 'succeeded' FROM asked WHERE id = run_id",
            ),
        ):
            conn.execute(text(change))
            with pytest.raises(RuntimeError, match="works with another agent"):
                command.downgrade(config, "0023")
            conn.execute(text(back))
        command.downgrade(config, "0023")
        events = conn.execute(text("SELECT payload_json FROM run_events ORDER BY seq")).scalars()
        assert list(events) == [
            {"to_status": "paused"},
            {"status": "running"},
            {"from_status": "paused", "to_status": "queued"},
        ]
    engine.dispose()


def test_the_code_knows_the_newest_migration() -> None:
    scripts = ScriptDirectory.from_config(alembic_config("unused"))
    assert scripts.get_current_head() == SCHEMA_REVISION


def test_old_runs_keep_their_input(settings: Settings) -> None:
    """0006 replaces the copies of the history, and the way back makes them again."""
    server = create_engine(settings.database_url, isolation_level="AUTOCOMMIT")
    name = make_url(settings.database_url).database + "_old_data"  # type: ignore[operator]
    url = make_url(settings.database_url).set(database=name)
    config = alembic_config(url.render_as_string(hide_password=False))
    inputs = "SELECT id::text, input_json FROM runs ORDER BY id"
    with server.connect() as admin:
        admin.execute(text(f'CREATE DATABASE "{name}"'))
        try:
            command.upgrade(config, "0005")
            engine = create_engine(url)
            with engine.begin() as conn:
                conn.execute(text(OLD_DATA.replace(":", "\\:")))
                before = conn.execute(text(inputs)).all()
            command.upgrade(config, "head")
            with engine.connect() as conn:
                rows = conn.execute(
                    text("SELECT input_msg_id, input_json IS NULL FROM runs ORDER BY id")
                ).all()
            #   ended, unfinished, without a session, a subtask, one with another history
            assert rows == [(1, True), (3, True), (None, False), (None, False), (None, False)]

            async def load() -> list[list[str]]:
                database = create_async(url.render_as_string(hide_password=False))
                journal = Journal(database)
                found = [await journal.run_input(UUID(int=n)) for n in range(1, 6)]
                await database.dispose()
                return [[e.message.content for e in given.entries] for given in found]

            assert asyncio.run(load()) == [
                ["one"],
                ["one", "first", "two"],
                ["alone"],
                ["sub"],
                ["changed", "three"],
            ]
            compacted = "INSERT INTO run_events (run_id, seq, type, payload_json) VALUES "
            compacted += f"('{_ID}1', 1, 'context_compacted', '{{}}')"
            with engine.begin() as conn:
                conn.execute(text(compacted))
            command.downgrade(config, "0005")
            with engine.connect() as conn:
                assert conn.execute(text(inputs)).all() == before
                assert conn.execute(text("SELECT count(*) FROM run_events")).scalar_one() == 0
            engine.dispose()
        finally:
            admin.execute(text(f'DROP DATABASE "{name}" WITH (FORCE)'))
    server.dispose()


_ID = "00000000-0000-0000-0000-00000000000"
_USER = '{{"role": "user", "content": "{}"}}'
_FIRST = '{"role": "assistant", "content": "first", "tool_calls": []}'
OLD_DATA = f"""
INSERT INTO sessions (id, user_id) VALUES ('{_ID}8', 'u'), ('{_ID}9', 'u');
INSERT INTO runs (id, session_id, parent_ref, user_id, status, input_hash, input_json,
                  budget_json, usage_json) VALUES
    ('{_ID}1', '{_ID}8', NULL, 'u', 'succeeded', 'h',
     '[{_USER.format("one")}]', '{{}}', '{{}}'),
    ('{_ID}2', '{_ID}8', NULL, 'u', 'running', 'h',
     '[{_USER.format("one")}, {_FIRST}, {_USER.format("two")}]', '{{}}', '{{}}'),
    ('{_ID}3', NULL, NULL, 'u', 'queued', 'h', '[{_USER.format("alone")}]', '{{}}', '{{}}'),
    ('{_ID}4', '{_ID}8', 't:n:s', 'u', 'queued', 'h', '[{_USER.format("sub")}]', '{{}}', '{{}}'),
    ('{_ID}5', '{_ID}9', NULL, 'u', 'succeeded', 'h',
     '[{_USER.format("changed")}, {_USER.format("three")}]', '{{}}', '{{}}');
INSERT INTO messages (session_id, run_id, role, content_json) VALUES
    ('{_ID}8', '{_ID}1', 'user', '{_USER.format("one")}'),
    ('{_ID}8', '{_ID}1', 'assistant', '{_FIRST}'),
    ('{_ID}8', '{_ID}2', 'user', '{_USER.format("two")}'),
    ('{_ID}9', '{_ID}5', 'user', '{_USER.format("three")}');
"""


def test_retired_facts_do_not_come_back_with_a_downgrade(empty_schema: str) -> None:
    config = alembic_config(empty_schema)
    command.upgrade(config, "head")
    engine = create_engine(empty_schema)
    first, second, again, other = (uuid4() for _ in range(4))
    with engine.begin() as conn:
        for id_, content, successor, retired in (
            (second, "b", None, True),
            (first, "a", second, False),
            (again, "b", None, False),  # learned once more
            (other, "c", None, False),
        ):
            conn.execute(
                text(
                    "INSERT INTO memory_facts (id, user_id, kind, content, content_hash, version,"
                    " source_episode_ids, tsv, superseded_by, retired_at) VALUES (:i, 'u', 'weak',"
                    " :c, :c, 1, '{}', '', :s, CASE WHEN :r THEN now() END)"
                ),
                {"i": id_, "c": content, "s": successor, "r": retired},
            )
    query = text("SELECT id FROM memory_facts WHERE deleted_at IS NOT NULL")
    command.downgrade(config, "0009")
    with engine.connect() as conn:
        assert set(conn.execute(query).scalars()) == {first, second}
    command.upgrade(config, "head")
    engine.dispose()


def test_a_trial_in_progress_survives_the_upgrade(empty_schema: str) -> None:
    """0016 adds the conditions of a trial. An old one has none, and nothing else changes."""
    config = alembic_config(empty_schema)
    command.upgrade(config, "0015")
    engine = create_engine(empty_schema)
    id_ = uuid4()
    with engine.begin() as conn:
        conn.execute(
            text(
                "INSERT INTO skill_versions (id, user_id, name, description, text, status, tools,"
                " source_run_ids, tasks_json, results_json) VALUES (:i, 'u', 'n', 'd', 't',"
                " 'testing', '{}', '{}', '[{\"question\": \"q\"}]', '{\"0-with\": {}}')"
            ),
            {"i": id_},
        )
    columns = "id, user_id, name, text, status, tasks_json, results_json"
    query = text(f"SELECT {columns} FROM skill_versions")
    with engine.connect() as conn:
        before = conn.execute(query).one()
    command.upgrade(config, "0016")
    with engine.connect() as conn:
        assert conn.execute(query).one() == before
        assert conn.execute(text("SELECT conditions_json FROM skill_versions")).scalar() is None
    command.downgrade(config, "0015")
    with engine.connect() as conn:
        assert conn.execute(query).one() == before
    engine.dispose()


def test_where_old_memories_are_from(empty_schema: str) -> None:
    config = alembic_config(empty_schema)
    command.upgrade(config, "0010")
    engine = create_engine(empty_schema)
    session, clean, dirty, unknown, forgotten = (uuid4() for _ in range(5))

    def run(conn: Connection, statement: str, **values: Any) -> Any:
        return conn.execute(text(statement), values)

    with engine.begin() as conn:
        run(conn, "INSERT INTO sessions (id, user_id) VALUES (:i, 'u')", i=session)
        for tainted in (False, True):
            id_ = uuid4()
            run(
                conn,
                "INSERT INTO runs (id, session_id, user_id, input_hash, status, budget_json,"
                " usage_json, tainted) VALUES (:i, :s, 'u', '', 'succeeded', '{}', '{}', :t)",
                i=id_,
                s=session,
                t=tainted,
            )
            run(
                conn,
                "INSERT INTO messages (session_id, run_id, role, content_json)"
                " VALUES (:s, :r, 'user', '{}')",
                s=session,
                r=id_,
            )
        for id_, first, last in ((clean, 1, 1), (dirty, 1, 2), (unknown, 8, 9), (forgotten, 1, 1)):
            run(
                conn,
                "INSERT INTO episodes (id, user_id, session_id, day, summary, first_msg_id,"
                " last_msg_id, tsv) VALUES (:i, 'u', :s, :d, 's', :f, :l, '')",
                i=id_,
                s=session,
                d=f"2026-12-0{1 if id_ == forgotten else 2}",
                f=first,
                l=last,
            )
        sources = {"a": [clean], "b": [clean, dirty], "c": [], "d": [uuid4()], "e": [forgotten]}
        for content, ids in sources.items():
            id_ = uuid4()
            run(
                conn,
                "INSERT INTO memory_facts (id, user_id, kind, content, content_hash, version,"
                " source_episode_ids, tsv) VALUES (:i, 'u', 'weak', :c, :c, 1, :s, '')",
                i=id_,
                c=content,
                s=ids,
            )
            if content == "e":
                run(
                    conn,
                    "INSERT INTO memory_tombstones (id, user_id, fact_id, content_norm_hash)"
                    " VALUES (:i, 'u', :i, 'e')",
                    i=id_,
                )
        run(
            conn,
            "INSERT INTO daily_notes (user_id, day, body, episodes)"
            " VALUES ('u', '2026-12-01', '', 1), ('u', '2026-12-02', '', 3)",
        )
    command.upgrade(config, "head")
    with engine.connect() as conn:
        rows = run(conn, "SELECT id FROM episodes WHERE tainted")
        assert set(rows.scalars()) == {dirty, unknown}
        rows = run(conn, "SELECT content FROM memory_facts WHERE tainted ORDER BY content")
        assert list(rows.scalars()) == ["b", "c", "d"]
        rows = run(conn, "SELECT id FROM episodes WHERE hidden_at IS NOT NULL AND rewrite_due")
        assert list(rows.scalars()) == [forgotten]
        rows = run(conn, "SELECT episodes FROM daily_notes")
        assert list(rows.scalars()) == [3]  # the other one is written again
    command.downgrade(config, "0010")
    engine.dispose()


def test_what_was_learned_before_stays_as_it_was(empty_schema: str) -> None:
    """0017: old scans count as done, and what waits for another try is no scan before it."""
    config = alembic_config(empty_schema)
    command.upgrade(config, "0016")
    engine = create_engine(empty_schema)
    session, done, waiting, skill = (uuid4() for _ in range(4))
    with engine.begin() as conn:
        conn.execute(text("INSERT INTO sessions (id, user_id) VALUES (:i, 'u')"), {"i": session})
        for id_ in (done, waiting):
            conn.execute(
                text(
                    "INSERT INTO runs (id, session_id, user_id, input_hash, status, budget_json,"
                    " usage_json) VALUES (:i, :s, 'u', '', 'succeeded', '{}', '{}')"
                ),
                {"i": id_, "s": session},
            )
        conn.execute(text("INSERT INTO skill_scans (run_id) VALUES (:i)"), {"i": done})
        conn.execute(
            text(
                "INSERT INTO skill_versions (id, user_id, name, description, text, status, tools,"
                " source_run_ids) VALUES (:i, 'u', 'n', 'd', 't', 'testing', '{}', '{}')"
            ),
            {"i": skill},
        )
    command.upgrade(config, "0017")
    with engine.begin() as conn:
        scans = conn.execute(text("SELECT run_id, failures, retry_at FROM skill_scans"))
        assert [tuple(row) for row in scans] == [(done, 0, None)]
        assert conn.execute(text("SELECT stalled_on FROM skill_versions")).scalar_one() == []
        conn.execute(
            text("INSERT INTO skill_scans (run_id, failures, retry_at) VALUES (:i, 1, now())"),
            {"i": waiting},
        )
    # 0018: the days that were stored stay, and it is not known yet how far the trial has got.
    with engine.begin() as conn:
        conn.execute(text("UPDATE skill_versions SET stalled_on = '{2026-12-28,2026-12-29}'"))
    trial = "SELECT status, cardinality(stalled_on), progressed_on, steps_seen FROM skill_versions"
    command.upgrade(config, "0018")
    with engine.connect() as conn:
        assert tuple(conn.execute(text(trial)).one()) == ("testing", 2, None, 0)
    command.downgrade(config, "0017")
    with engine.connect() as conn:
        assert (
            conn.execute(text("SELECT cardinality(stalled_on) FROM skill_versions")).scalar() == 2
        )
    command.downgrade(config, "0016")
    with engine.connect() as conn:
        assert conn.execute(text("SELECT run_id FROM skill_scans")).scalars().all() == [done]
        assert conn.execute(text("SELECT id FROM skill_versions")).scalar_one() == skill
    engine.dispose()
