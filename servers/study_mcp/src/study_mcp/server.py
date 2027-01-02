"""The four tools (Plan.md §15.5). Whose data it is comes from the client, not from the model."""

from __future__ import annotations

import inspect
import json
import logging
import math
import os
import re
from collections.abc import Awaitable, Callable
from typing import Annotated, Any, Literal
from uuid import UUID, uuid4, uuid5

from mcp.server.mcpserver import Context, MCPServer
from mcp.types import CallToolResult, TextContent, ToolAnnotations
from pydantic import Field

from study_mcp import rules
from study_mcp.errors import MaybeApplied, NotApplied
from study_mcp.store import MAX_CANDIDATES, STUDY_NS, Event, Item, Store, new_item
from study_mcp.titles import MAX_SOURCE_CHARS, MAX_TITLE_CHARS, clean, clean_title

logger = logging.getLogger(__name__)

Handler = Callable[..., Awaitable[CallToolResult]]

_UUID = r"^[0-9a-fA-F]{8}(-[0-9a-fA-F]{4}){3}-[0-9a-fA-F]{12}$"
_MAX_ID_CHARS = 200

# The limits are only described here and checked below. If the SDK checked them, its message
# would quote the value, and it would not say that nothing was recorded.
Id = Annotated[str, Field(json_schema_extra={"pattern": _UUID})]
Title = Annotated[str, Field(json_schema_extra={"minLength": 1, "maxLength": MAX_TITLE_CHARS})]
ItemId = Annotated[Id | None, Field(description="The id of the item, if you know it.")]
ItemTitle = Annotated[
    Title | None, Field(description="Its short name, in the user's words. Not needed with an id.")
]


def create_server(store: Store, default_user: str | None = None) -> MCPServer:
    server = MCPServer("study-mcp", version="0.1.0", log_level="WARNING")

    def user(ctx: Context) -> str:
        user_id = _from_client(ctx, "user_id") or default_user
        if not user_id:
            raise NotApplied(
                "NO_USER",
                "The client did not say whose data this is, and STUDY_DEFAULT_USER is not set.",
            )
        return user_id

    def tool(annotations: ToolAnnotations) -> Callable[[Handler], Handler]:
        def add(handler: Handler) -> Handler:
            # Python 3.12 keeps the indentation of a docstring and 3.13 does not. Clients compare
            # the description with their lock file, so it must be the same text everywhere.
            server.add_tool(handler, description=inspect.getdoc(handler), annotations=annotations)
            return handler

        return add

    @tool(ToolAnnotations(idempotent_hint=True, destructive_hint=False))
    async def record_attempt(
        ctx: Context,
        event_id: Annotated[Id, Field(description="The same id counts once.")],
        knowledge_id: Id,
        title: Title,
        source_ref: Annotated[str, Field(json_schema_extra={"maxLength": MAX_SOURCE_CHARS})],
        score: Annotated[float, Field(json_schema_extra={"minimum": 0, "maximum": 1})],
    ) -> CallToolResult:
        """Record the final score (0 to 1) of one quiz question. For programs."""

        async def record() -> dict[str, Any]:
            if not (math.isfinite(score) and 0 <= score <= 1):
                raise NotApplied("INVALID_ARGUMENTS", "The score must be from 0 to 1.")
            source = clean(source_ref, MAX_SOURCE_CHARS, "source_ref")
            item = Item(_uuid(knowledge_id), clean_title(title), source or None)
            content = {
                "knowledge_id": str(item.knowledge_id),
                "title": item.title,
                "source_ref": source,
            }
            event = Event(_uuid(event_id), "quiz", float(score), content, {})
            return await store.record(user(ctx), item, event)

        return await _answer(record())

    @tool(ToolAnnotations(idempotent_hint=True, destructive_hint=False))
    async def record_review(
        ctx: Context,
        rating: Literal["forgot", "fuzzy", "remembered"],
        knowledge_id: ItemId = None,
        title: ItemTitle = None,
    ) -> CallToolResult:
        """Record how well the user remembered an item, after they reviewed it.

        Only use a rating that the user gave or clearly expressed. Name the item by its id or by
        its title; a new title adds a new item. If several items have the title, the answer
        lists them: ask the user which one is meant. Within one run an item counts once, so a
        repeated call is harmless. If the client sends no run id, each call counts.
        """

        async def record() -> dict[str, Any]:
            user_id = user(ctx)
            found = await _find(store, user_id, knowledge_id, title)
            if len(found) > 1:
                raise NotApplied(
                    "SEVERAL_ITEMS",
                    "Several items have this title. Ask the user which one, then use its id.",
                    candidates=[item.view() for item, _ in found[:MAX_CANDIDATES]],
                    more=len(found) > MAX_CANDIDATES,
                )
            if not found and knowledge_id:
                raise NotApplied("NOT_FOUND", "There is no item with this id.")
            item = found[0][0] if found else new_item(user_id, clean_title(title or ""))
            run_id = _from_client(ctx, "run_id")
            event_id = uuid5(STUDY_NS, f"{run_id}:{item.knowledge_id}") if run_id else uuid4()
            content = {"knowledge_id": str(item.knowledge_id), "rating": rating}
            extra = {"title": item.title, "rating": rating}
            event = Event(event_id, "self", rules.RATINGS[rating], content, extra)
            try:
                return await store.record(user_id, item, event)
            except NotApplied as error:
                if error.code == "IDEMPOTENCY_CONFLICT":
                    before = error.details["recorded"]["rating"]
                    raise NotApplied(
                        error.code,
                        f'This item was already recorded as "{before}" in this run, and that '
                        "stays. The user can rate it again in their next message.",
                        **error.details,
                    ) from None
                raise

        return await _answer(record())

    @tool(ToolAnnotations(read_only_hint=True))
    async def list_due_reviews(
        ctx: Context, limit: Annotated[int, Field(ge=1, le=50)] = 10
    ) -> CallToolResult:
        """List what the user should review now, the most overdue first.

        If nothing is due, next_review_at says when the next review is. Mastery is from 0 to 1.
        """

        async def due() -> dict[str, Any]:
            return await store.due(user(ctx), limit)

        return await _answer(due())

    @tool(ToolAnnotations(read_only_hint=True))
    async def get_mastery(
        ctx: Context, knowledge_id: ItemId = None, title: ItemTitle = None
    ) -> CallToolResult:
        """Look up how well the user knows one item (0 to 1), and when its next review is.

        Name the item by its id or by its title. If several items have the title, up to
        ten are listed, and more is true if there are others.
        """

        async def look_up() -> dict[str, Any]:
            user_id = user(ctx)
            found = await _find(store, user_id, knowledge_id, title)
            items = [{**item.view(), **mastery} for item, mastery in found[:MAX_CANDIDATES]]
            return {"found": bool(items), "items": items, "more": len(found) > MAX_CANDIDATES}

        return await _answer(look_up())

    return server


async def _find(
    store: Store, user_id: str, knowledge_id: str | None, title: str | None
) -> list[tuple[Item, dict[str, Any]]]:
    if knowledge_id:
        return await store.find(user_id, knowledge_id=_uuid(knowledge_id))
    if title is None:
        raise NotApplied("INVALID_ARGUMENTS", "Give a knowledge_id or a title.")
    return await store.find(user_id, title=clean_title(title))


def _uuid(value: str) -> UUID:
    if not re.fullmatch(_UUID, value):
        raise NotApplied("INVALID_ARGUMENTS", "An id is not a UUID.")
    return UUID(value)


def _from_client(ctx: Context, key: str) -> str | None:
    """From ``_meta`` of the request, which the client fills in and the model never sees."""
    value: Any = dict(ctx.request_context.meta or {}).get(key)
    if value is None:
        return None
    if not isinstance(value, str) or not 0 < len(value) <= _MAX_ID_CHARS or "\x00" in value:
        raise NotApplied("INVALID_META", f"{key} in _meta is not a usable text.")
    return value


async def _answer(work: Awaitable[dict[str, Any]]) -> CallToolResult:
    """``applied: false`` is a promise: nothing was written, so do not claim it lightly."""
    try:
        return _result(await work)
    except NotApplied as error:
        failed = {"applied": False, "code": error.code, "message": str(error), **error.details}
        if error.code in {"DATABASE_UNAVAILABLE", "DATABASE_ERROR"}:
            failed["retryable"] = True  # it may work later
        return _result(failed, is_error=True)
    except MaybeApplied as error:
        logger.warning("the connection broke during a commit (%s)", error)
        message = "The connection to the database broke at the end, so it may have been recorded."
        return _result({"code": "OUTCOME_UNKNOWN", "message": message}, is_error=True)


def _result(data: dict[str, Any], *, is_error: bool = False) -> CallToolResult:
    text = json.dumps(data, ensure_ascii=False, sort_keys=True)
    return CallToolResult(
        content=[TextContent(type="text", text=text)], structured_content=data, is_error=is_error
    )


def main() -> None:
    # Without a database the tools can still be listed; a call then says what is missing.
    store = Store(os.environ.get("STUDY_DATABASE_URL"))
    create_server(store, os.environ.get("STUDY_DEFAULT_USER") or None).run(transport="stdio")


if __name__ == "__main__":
    main()
