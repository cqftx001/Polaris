"""The account may use its own schema only."""

from __future__ import annotations

import asyncio

import psycopg
import pytest

from agenda_mcp.setup import SetupError, create_account, migrate
from agenda_mcp.store import Store
from tests.conftest import Database


def test_it_can_be_repeated(empty: Database) -> None:
    with psycopg.connect(empty.admin_url, autocommit=True) as admin:
        admin.execute("CREATE TABLE public.runs (id int)")
    for _ in range(2):
        create_account(empty.admin_url, empty.url)
        migrate(empty.url)
    with psycopg.connect(empty.url) as conn:
        assert conn.execute("SELECT count(*) FROM agenda.items").fetchone() == (0,)
        with pytest.raises(psycopg.errors.InsufficientPrivilege):
            conn.execute("SELECT * FROM public.runs")


def test_an_older_database_keeps_its_mails(empty: Database) -> None:
    create_account(empty.admin_url, empty.url)
    migrate(empty.url, "0001")
    assert not asyncio.run(Store(empty.url).is_current())
    add = (
        "INSERT INTO agenda.mails (user_id, mail_key, sender, sender_id, subject, received_at,"
        " category, status, attempts, updated_at)"
        " VALUES ('ann', %s, 's', 's', 's', now(), %s, 'done', 1, now())"
    )
    with psycopg.connect(empty.url, autocommit=True) as conn:
        conn.execute(add, ("a", "notice"))
        with pytest.raises(psycopg.errors.CheckViolation):
            conn.execute(add, ("b", "security"))
        migrate(empty.url)
        assert asyncio.run(Store(empty.url).is_current())
        conn.execute(add, ("b", "security"))
        assert conn.execute("SELECT count(*) FROM agenda.mails").fetchone() == (2,)


def test_it_takes_no_other_account(empty: Database) -> None:
    with pytest.raises(SetupError, match="choose another"):
        create_account(empty.admin_url, empty.admin_url)
