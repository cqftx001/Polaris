"""What the tools of both servers answer, and what they have in common."""

from __future__ import annotations

import inspect
import json
import logging
import re
from collections.abc import Awaitable, Callable
from datetime import datetime
from typing import Any
from uuid import UUID
from zoneinfo import ZoneInfo

from mcp.server.mcpserver import Context, MCPServer
from mcp.types import CallToolResult, TextContent, ToolAnnotations

from agenda_mcp.errors import MaybeApplied, NotApplied
from agenda_mcp.store import MAX_ITEMS, Item
from agenda_mcp.times import WEEKDAYS

logger = logging.getLogger(__name__)

Handler = Callable[..., Awaitable[CallToolResult]]
UUID_PATTERN = r"^[0-9a-fA-F]{8}(-[0-9a-fA-F]{4}){3}-[0-9a-fA-F]{12}$"
_MAX_ID_CHARS = 200


def moment(value: datetime, zone: ZoneInfo) -> dict[str, str]:
    local = value.astimezone(zone)
    return {
        "date": local.date().isoformat(),
        "weekday": WEEKDAYS[local.weekday()],
        "time": f"{local:%H:%M}",
    }


def item_view(item: Item, zone: ZoneInfo) -> dict[str, Any]:
    view: dict[str, Any] = {"item_id": str(item.item_id), "kind": item.kind, "title": item.title}
    if item.slot.starts_at:
        view |= moment(item.slot.starts_at, zone)
        if item.slot.all_day:
            del view["time"]
    if item.slot.ends_at:
        view["end_time"] = moment(item.slot.ends_at, zone)["time"]
    if item.location:
        view["location"] = item.location
    view["status"] = item.status
    if item.mail_key:
        view["from_mail"] = {
            "sender": item.sender,
            "subject": item.subject,
            "quote": item.quote,
        }
    return view


def item_list(items: list[Item], zone: ZoneInfo) -> dict[str, Any]:
    listed: dict[str, Any] = {"items": [item_view(item, zone) for item in items[:MAX_ITEMS]]}
    return listed | ({"more": True} if len(items) > MAX_ITEMS else {})


def adder(server: MCPServer) -> Callable[[ToolAnnotations], Callable[[Handler], Handler]]:
    def tool(annotations: ToolAnnotations) -> Callable[[Handler], Handler]:
        def add(handler: Handler) -> Handler:
            # Python 3.12 keeps the indentation of a docstring and 3.13 does not. Clients compare
            # the description with their lock file, so it must be the same text everywhere.
            server.add_tool(handler, description=inspect.getdoc(handler), annotations=annotations)
            return handler

        return add

    return tool


def from_client(ctx: Context, key: str) -> str | None:
    """From ``_meta`` of the request, which the client fills in and the model never sees."""
    value: Any = dict(ctx.request_context.meta or {}).get(key)
    if value is None:
        return None
    if not isinstance(value, str) or len(value) > _MAX_ID_CHARS or "\x00" in value:
        raise NotApplied("INVALID_META", f"{key} in _meta is not a usable text.")
    return value


def user_of(ctx: Context, default_user: str | None) -> str:
    value = from_client(ctx, "user_id")
    if value is None:
        value = default_user
    if not value:
        raise NotApplied(
            "NO_USER",
            "The client did not say whose data this is, and AGENDA_DEFAULT_USER is not set.",
        )
    return value


def parse_id(value: str) -> UUID:
    if not re.fullmatch(UUID_PATTERN, value):
        raise NotApplied("INVALID_ARGUMENTS", "An id is not a UUID.")
    return UUID(value)


async def answer(work: Awaitable[dict[str, Any]], zone: ZoneInfo) -> CallToolResult:
    """``applied: false`` is a promise: nothing was written, so do not claim it lightly."""
    try:
        return _result(await work)
    except NotApplied as error:
        details = dict(error.details)
        if "conflicts" in details:
            details["conflicts"] = [item_view(item, zone) for item in details["conflicts"]]
        failed = {"applied": False, "code": error.code, "message": str(error), **details}
        if error.code in {"DATABASE_UNAVAILABLE", "DATABASE_ERROR"}:
            failed["retryable"] = True  # it may work later
        return _result(failed, is_error=True)
    except MaybeApplied as error:
        logger.warning("the connection broke during a commit (%s)", error)
        message = "The connection to the database broke at the end, so it may have been saved."
        return _result({"code": "OUTCOME_UNKNOWN", "message": message}, is_error=True)


def _result(data: dict[str, Any], *, is_error: bool = False) -> CallToolResult:
    text = json.dumps(data, ensure_ascii=False, sort_keys=True)
    return CallToolResult(
        content=[TextContent(type="text", text=text)], structured_content=data, is_error=is_error
    )
