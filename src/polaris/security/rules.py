"""The users' own rules: one per user and tool (Plan.md §6.3, T1.8)."""

from __future__ import annotations

from pydantic import AwareDatetime
from sqlalchemy import delete, func, select
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.ext.asyncio import AsyncConnection, AsyncEngine

from polaris.core._base import DomainModel
from polaris.db import permission_rules
from polaris.security.permissions import Permission


class Rule(DomainModel):
    tool_name: str
    permission: Permission
    updated_at: AwareDatetime


class Rules:
    def __init__(self, engine: AsyncEngine):
        self._engine = engine

    async def list_all(self, *, user_id: str) -> list[Rule]:
        rule = permission_rules.c
        query = select(rule.tool_name, rule.permission, rule.updated_at)
        async with self._engine.connect() as conn:
            rows = await conn.execute(query.where(rule.user_id == user_id).order_by(rule.tool_name))
            return [Rule.model_validate(dict(row)) for row in rows.mappings()]

    async def set(self, tool_name: str, permission: Permission, *, user_id: str) -> Rule:
        """Counts for every call that has not started yet, also in runs in progress."""
        new = insert(permission_rules).values(
            user_id=user_id, tool_name=tool_name, permission=permission
        )
        rule = permission_rules.c
        saved = new.on_conflict_do_update(
            index_elements=[rule.user_id, rule.tool_name],
            set_={"permission": permission, "updated_at": func.now()},
        ).returning(rule.tool_name, rule.permission, rule.updated_at)
        async with self._engine.begin() as conn:
            return Rule.model_validate(dict((await conn.execute(saved)).mappings().one()))

    async def remove(self, tool_name: str, *, user_id: str) -> None:
        rule = permission_rules.c
        query = delete(permission_rules).where(rule.user_id == user_id, rule.tool_name == tool_name)
        async with self._engine.begin() as conn:
            await conn.execute(query)


async def rule_for(conn: AsyncConnection, user_id: str, tool_name: str) -> Permission | None:
    rule = permission_rules.c
    query = select(rule.permission).where(rule.user_id == user_id, rule.tool_name == tool_name)
    found = (await conn.execute(query)).scalar_one_or_none()
    return Permission(found) if found else None
