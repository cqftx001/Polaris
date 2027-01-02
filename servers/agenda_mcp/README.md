# agenda-mcp

Your events and todos, and what is to do because of your mail. It is a plugin of Polaris, but it does
not need Polaris: any MCP client can use the two servers (stdio).

| Program | For |
| --- | --- |
| `agenda-mcp` | MCP server: `list_agenda`, `add_items`, `update_item`, `review_suggestion`, `get_briefing` |
| `agenda-mail-mcp` | MCP server: `list_mails`, the archive of what was read |
| `agenda-mcp-worker` | reads mail and writes the daily briefing; the only one with access to the mailbox |
| `agenda-mcp-setup` | creates the database account and the tables |

It needs PostgreSQL. How to set it up, and what happens to your mail, is in the [guide of Polaris](../../docs/guide.md)
under "The agenda and mail"; the variables are in its `.env.example`.

Polaris asks you before every tool that writes. Another client has to do that by itself.
