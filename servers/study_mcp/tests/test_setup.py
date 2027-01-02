from __future__ import annotations

import psycopg
import pytest

from study_mcp import setup
from study_mcp.setup import SetupError, create_account, migrate
from study_mcp.store import Store
from tests.conftest import Database


def test_the_account_reaches_nothing_but_its_own_schema(empty: Database) -> None:
    with psycopg.connect(empty.admin_url, autocommit=True) as admin:
        admin.execute("CREATE TABLE messages (content text)")
        create_account(empty.admin_url, empty.url)
        migrate(empty.url)
        with psycopg.connect(empty.url, autocommit=True) as own:
            for forbidden in (
                "SELECT * FROM public.messages",
                "INSERT INTO public.messages VALUES ('x')",
                "CREATE TABLE public.mine (a int)",
                "CREATE SCHEMA other",
                "CREATE ROLE other",
            ):
                with pytest.raises(psycopg.errors.InsufficientPrivilege):
                    own.execute(forbidden.encode())
            assert own.execute("SELECT count(*) FROM study.mastery_events").fetchone() == (0,)
        found = admin.execute(
            "SELECT schemaname FROM pg_tables WHERE tablename = 'alembic_version'"
        ).fetchall()
        assert found == [("study",)]


def test_setting_up_again_keeps_the_data_and_takes_a_new_password(
    empty: Database, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    changed = empty.url.replace("PASSWORD-1", "PASSWORD-2")
    monkeypatch.setenv("STUDY_ADMIN_DATABASE_URL", empty.admin_url)
    for url in (empty.url, empty.url, changed):
        monkeypatch.setenv("STUDY_DATABASE_URL", url)
        assert setup.main() == 0
        with psycopg.connect(url) as conn:
            conn.execute(
                "INSERT INTO study.knowledge_items VALUES"
                " ('u', gen_random_uuid(), 't', 't', NULL, now())"
            )
    with psycopg.connect(changed) as conn:
        assert conn.execute("SELECT count(*) FROM study.knowledge_items").fetchone() == (3,)
    monkeypatch.setenv("STUDY_DATABASE_URL", empty.url)  # the old password
    monkeypatch.delenv("STUDY_ADMIN_DATABASE_URL")
    assert setup.main() == 1
    captured = capsys.readouterr()
    assert "PASSWORD" not in captured.out + captured.err


def test_an_administrator_is_never_changed(empty: Database) -> None:
    """If the account of Polaris is given by mistake, it must keep its password.

    Not tried with the real one: if this ever fails, that account would be locked out.
    """
    create_account(empty.admin_url, empty.url)
    changed = empty.url.replace("PASSWORD-1", "PASSWORD-2")
    with psycopg.connect(empty.admin_url, autocommit=True) as admin:
        for power in ("SUPERUSER", "NOSUPERUSER CREATEROLE"):
            admin.execute(f'ALTER ROLE "{empty.role}" {power}'.encode())
            with pytest.raises(SetupError, match="administrator"):
                create_account(empty.admin_url, changed)
    with psycopg.connect(empty.url):
        pass


def test_the_account_of_another_program_is_never_changed(empty: Database) -> None:
    with psycopg.connect(empty.admin_url, autocommit=True) as admin:
        admin.execute(f"CREATE ROLE \"{empty.role}\" LOGIN PASSWORD 'PASSWORD-0'".encode())
        with pytest.raises(SetupError, match="exists already"):
            create_account(empty.admin_url, empty.url)
        assert admin.execute("SELECT 1 FROM pg_namespace WHERE nspname = 'study'").fetchall() == []
    with psycopg.connect(empty.url.replace("PASSWORD-1", "PASSWORD-0")):
        pass


def test_without_the_admin_url_the_message_names_it(
    empty: Database, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.delenv("STUDY_ADMIN_DATABASE_URL", raising=False)
    monkeypatch.setenv("STUDY_DATABASE_URL", empty.url)
    assert setup.main() == 1
    assert "STUDY_ADMIN_DATABASE_URL" in capsys.readouterr().err


@pytest.mark.parametrize("scheme", ["postgres://", "postgresql+psycopg://"])
async def test_every_usual_form_of_the_url_works(empty: Database, scheme: str) -> None:
    url = empty.url.replace("postgresql://", scheme)
    create_account(empty.admin_url, url)
    migrate(url)
    assert (await Store(url).due("u", 5))["items_in_total"] == 0


def test_mistakes_have_a_clear_message(empty: Database) -> None:
    for url, reason in (
        ("postgresql://u@localhost/x", "password"),
        (empty.url.replace(empty.role, "postgres"), "same database"),
        ("not a url", "STUDY_DATABASE_URL"),
    ):
        with pytest.raises(SetupError, match=reason):
            create_account(empty.admin_url, url)
    with psycopg.connect(empty.admin_url, autocommit=True) as admin:
        admin.execute("CREATE SCHEMA study")
    with pytest.raises(SetupError, match="belongs to"):
        create_account(empty.admin_url, empty.url)


async def test_a_database_without_the_tables(empty: Database) -> None:
    create_account(empty.admin_url, empty.url)
    with pytest.raises(Exception, match="make study-setup") as error:
        await Store(empty.url).due("u", 5)
    assert error.value.__class__.__name__ == "NotApplied"
