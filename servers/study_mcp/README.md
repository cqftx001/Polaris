# study-mcp

An MCP server (stdio) that remembers how well you know something and when to review it. It is
the first plugin of Polaris, but it does not need Polaris: any MCP client can use it.

| Tool | For |
| --- | --- |
| `record_attempt` | programs: the final score of one quiz question, counted once per `event_id` |
| `record_review` | your own rating after a review: `forgot`, `fuzzy` or `remembered` |
| `list_due_reviews` | what to review now, or when the next review is due |
| `get_mastery` | how well you know one item |

It needs PostgreSQL. How to set it up is in the [guide of Polaris](../../docs/guide.md), under "The study server".

| Variable | |
| --- | --- |
| `STUDY_DATABASE_URL` | the database, with the server's own account |
| `STUDY_DEFAULT_USER` | whose data it is, if the client does not send `user_id` in `_meta` |
