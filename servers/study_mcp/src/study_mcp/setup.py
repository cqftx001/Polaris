"""``study-mcp-setup``: the database account, its schema and the tables. Safe to repeat.

- ``STUDY_DATABASE_URL``: the account that the server uses, with a password.
- ``STUDY_ADMIN_DATABASE_URL``: an account that may create roles, on the same database. Without
  it only the tables are brought up to date.

It works on any database, also on one that has been in use for long.
"""

from __future__ import annotations

import os
import sys
from importlib.resources import files

import psycopg
from alembic import command
from alembic.config import Config
from psycopg import sql
from psycopg.conninfo import conninfo_to_dict

from study_mcp.store import driver_url


class SetupError(Exception):
    """The message never has a password."""


def create_account(admin_url: str, url: str) -> None:
    try:
        wanted = conninfo_to_dict(driver_url(url))
    except psycopg.Error:
        raise SetupError("STUDY_DATABASE_URL is not a valid URL") from None
    role, password = str(wanted.get("user") or ""), str(wanted.get("password") or "")
    if not role or not password:
        raise SetupError("STUDY_DATABASE_URL needs a user and a password")
    try:
        with psycopg.connect(driver_url(admin_url), connect_timeout=5) as conn:
            if conn.info.dbname != wanted.get("dbname"):
                raise SetupError("both URLs must name the same database")
            _create_role(conn, role, password)
            _create_schema(conn, role)
    except psycopg.Error as error:
        raise SetupError(f"the admin account failed ({type(error).__name__})") from None


def _create_role(conn: psycopg.Connection, role: str, password: str) -> None:
    found = conn.execute(
        "SELECT rolsuper OR rolcreaterole OR rolname = current_user FROM pg_roles"
        " WHERE rolname = %s",
        (role,),
    ).fetchone()
    if found and found[0]:
        # Somebody put the account of Polaris here. Changing it would lock Polaris out.
        raise SetupError(f"{role} is an administrator: the study server needs its own account")
    # Hashed here, so that the password itself is in no log of the database.
    hashed = conn.pgconn.encrypt_password(
        password.encode(), role.encode(), b"scram-sha-256"
    ).decode()
    verb = sql.SQL("ALTER" if found else "CREATE")
    conn.execute(
        sql.SQL("{} ROLE {} LOGIN PASSWORD {}").format(
            verb, sql.Identifier(role), sql.Literal(hashed)
        )
    )


def _create_schema(conn: psycopg.Connection, role: str) -> None:
    owner = conn.execute(
        "SELECT pg_get_userbyid(nspowner) FROM pg_namespace WHERE nspname = 'study'"
    ).fetchone()
    if owner is None:
        conn.execute(sql.SQL("CREATE SCHEMA study AUTHORIZATION {}").format(sql.Identifier(role)))
    elif owner[0] != role:
        raise SetupError(f"the schema study belongs to {owner[0]}, not to {role}")


def migrate(url: str) -> None:
    config = Config()
    config.set_main_option("script_location", str(files("study_mcp") / "migrations"))
    config.attributes["url"] = driver_url(url).replace("postgresql://", "postgresql+psycopg://", 1)
    try:
        command.upgrade(config, "head")
    except Exception as error:  # SQLAlchemy quotes the statement and its values
        cause = error.__cause__ or error
        raise SetupError(f"the tables could not be created ({type(cause).__name__})") from None


def main() -> int:
    url = os.environ.get("STUDY_DATABASE_URL")
    if not url:
        print("study-mcp-setup: STUDY_DATABASE_URL is not set, see .env.example", file=sys.stderr)
        return 1
    try:
        if admin_url := os.environ.get("STUDY_ADMIN_DATABASE_URL"):
            create_account(admin_url, url)
        migrate(url)
    except SetupError as error:
        print(f"study-mcp-setup: {error}", file=sys.stderr)
        return 1
    print("The study database is ready.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
