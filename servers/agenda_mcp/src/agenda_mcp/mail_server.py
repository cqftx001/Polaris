"""The mail tool. It only reads what the worker has archived: this process has no access to the
mailbox, so nothing that a mail says can make it read or send one."""

from __future__ import annotations

import os
from datetime import timedelta
from typing import Annotated, Any, Literal
from zoneinfo import ZoneInfo

from mcp.server.mcpserver import Context, MCPServer
from mcp.types import CallToolResult, ToolAnnotations
from pydantic import Field

from agenda_mcp.store import MAX_ITEMS, Store
from agenda_mcp.times import day_start, days, load_timezone
from agenda_mcp.views import adder, answer, item_view, moment, user_of

Date = Annotated[str, Field(json_schema_extra={"pattern": r"^\d{4}-\d{2}-\d{2}$"})]


def create_server(store: Store, zone: ZoneInfo, default_user: str | None = None) -> MCPServer:
    server = MCPServer("agenda-mail-mcp", version="0.1.0", log_level="WARNING")
    tool = adder(server)

    @tool(ToolAnnotations(read_only_hint=True))
    async def list_mails(
        ctx: Context,
        from_date: Annotated[Date | None, Field(description="Default: yesterday.")] = None,
        to_date: Annotated[
            Date | None, Field(description="The last day. Default: only from_date.")
        ] = None,
        category: (
            Literal["job", "bill", "security", "notice", "ad", "code", "other"] | None
        ) = None,
    ) -> CallToolResult:
        """List the mails that the user got, each with a summary and what is to do because of it.

        Category "security" is about the access to an account, such as a new sign-in. Ads and login
        codes (category "code") have no summary. `items` have a status: "suggested" means that the
        user has not decided yet, see review_suggestion of the agenda. New mail is read from time
        to time: `checked_until` is when that was last done, and `problem` why it does not work
        now. The full text of a mail is not kept.
        """

        async def look_up() -> dict[str, Any]:
            user = user_of(ctx, default_user)
            yesterday = store.clock().astimezone(zone).date() - timedelta(days=1)
            first, last = days(from_date, to_date, yesterday, 1)
            start, end = day_start(first, zone), day_start(last + timedelta(days=1), zone)
            mails = await store.mails_between(user, start, end, category)
            checked_at, problem = await store.mail_state(user)
            found: dict[str, Any] = {
                "from_date": first.isoformat(),
                "to_date": last.isoformat(),
                "checked_until": moment(checked_at, zone) if checked_at else None,
                "mails": [
                    {
                        **moment(mail.received_at, zone),
                        "sender": mail.sender,
                        "subject": mail.subject,
                        "category": mail.category or "not read",
                        "summary": mail.summary,
                        "items": [_short(item_view(item, zone)) for item in items],
                    }
                    for mail, items in mails[:MAX_ITEMS]
                ],
            }
            if len(mails) > MAX_ITEMS:
                found["more"] = True
            return found | ({"problem": problem} if problem else {})

        return await answer(look_up(), zone)

    return server


def _short(view: dict[str, Any]) -> dict[str, Any]:
    return {name: value for name, value in view.items() if name != "from_mail"}


def main() -> None:
    store = Store(os.environ.get("AGENDA_DATABASE_URL"))
    zone = load_timezone(os.environ.get("AGENDA_TIMEZONE"))
    create_server(store, zone, os.environ.get("AGENDA_DEFAULT_USER") or None).run(transport="stdio")


if __name__ == "__main__":
    main()
