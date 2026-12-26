# Polaris

A personal learning agent: a self-built single-agent runtime (loop, tool calling,
context engineering, permissions), three-layer memory, and LangGraph workflows for
lecture study and topic research. See [Plan.md](Plan.md) for the full plan.

Status: V1 in progress. There is an HTTP API for conversations, without tools yet. See
[task.md](task.md) for per-task progress.

## Development

Requirements: [uv](https://docs.astral.sh/uv/) and Docker.

```bash
make install          # create .venv from uv.lock
make check            # ruff + mypy + unit/contract tests
make up               # start PostgreSQL (pgvector) and Redis
make migrate          # create or update the tables
make test-integration # tests that need PostgreSQL and Redis
make down
```

If ports 5432 or 6379 are already in use, copy `.env.example` to `.env`, change the
ports there, and run `set -a; source .env; set +a` before the commands above. The
integration tests create their own temporary database and drop it afterwards.

## Running the API

Copy `.env.example` to `.env` and fill in `POLARIS_API_TOKENS`, `POLARIS_PROVIDER` and the
settings of that provider. Then:

```bash
set -a; source .env; set +a
make up migrate
make run              # http://127.0.0.1:8000, API reference under /docs
```

A conversation, with the token in `$TOKEN` and [jq](https://jqlang.org):

```bash
API=http://127.0.0.1:8000/v1
AUTH="Authorization: Bearer $TOKEN"

SESSION=$(curl -s -X POST $API/sessions -H "$AUTH" --json '{}' | jq -r .id)
RUN=$(curl -s -X POST $API/sessions/$SESSION/runs -H "$AUTH" \
  -H "Idempotency-Key: $(uuidgen)" --json '{"content": "What is a B+ tree?"}' | jq -r .id)

curl -N $API/runs/$RUN/events -H "$AUTH"                         # follow the answer
curl -N $API/runs/$RUN/events -H "$AUTH" -H "Last-Event-ID: 5"   # continue after event 5
curl -s -X POST $API/runs/$RUN/cancel -H "$AUTH"
curl -s $API/sessions/$SESSION/messages -H "$AUTH"
```

What a client of the event stream has to do:

- Remember the last `id` and send it as `Last-Event-ID` when it reconnects. It then gets
  every later event exactly once.
- On `text_reset`, drop the text shown for that step: it is generated again.
- On `waiting`, ask the user. For `"action": "decide"`, `GET /v1/runs/{id}` lists the tool
  calls in `needs_decision`, and
  `POST /v1/runs/{id}/invocations/{invocation_id}/decision` takes
  `{"decision": "succeeded" | "failed" | "retry"}`. For `"action": "approve"`, the event
  itself lists the calls in `approvals`, with their arguments, the reason and the expiry, and
  `POST /v1/runs/{id}/invocations/{invocation_id}/approval` takes
  `{"decision": "approve" | "deny", "note": "..."}`.
- On `end`, stop. Reconnecting after that gives a 204.

A browser's `EventSource` cannot send the `Authorization` header; use `fetch` and read the
stream. Run one server per database: a second one refuses to start.

## Documents

Upload lecture notes as Markdown (`.md`, `.txt`), PDF or PPTX, up to 20 MB and 1,000 pages.
Polaris searches them when it answers (the `search_documents` tool), and so can you:

```bash
curl -s $API/documents -H "$AUTH" -F file=@notes.pdf   # 202, processed in the background
curl -s $API/documents -H "$AUTH"                      # "status": pending, ready or failed
curl -s -X DELETE $API/documents/$ID -H "$AUTH"
curl -s $API/search -H "$AUTH" --json '{"query": "isolation levels", "limit": 5}'
```

The same file is stored once per user, whatever its name: uploading it again gives a 200 and the
existing document. If it `failed`, `problem` says why, and uploading it again starts over.
Scanned PDFs without text do not work.

This needs a DashScope key (`DASHSCOPE_API_KEY`, `DASHSCOPE_BASE_URL`), whichever provider
answers your questions: the text of the documents and every search query, also those that the model
writes, are sent there to be embedded. Vectors are kept
in Redis for 30 days, so a repeated attempt does not cost again. Without Redis it only costs more.

The search combines the exact words with the meaning; `"mode": "keyword"` or `"vector"` uses only
one. If the embedding service does not answer, only the words are searched and `complete` is
`false`. So it is after a change of the embedding model, until you have deleted the older documents
and uploaded them again. Deleting a document does not remove passages that a conversation has
already quoted. A run that has read passages from documents counts as having seen untrusted content: tools
that change something outside or send data out then ask first, even if a rule allows them.

## Skills

A skill is a folder in `skills/` (or `POLARIS_SKILLS_DIR`) with a `SKILL.md`: instructions for one
kind of task.

```markdown
---
name: interview-concept
description: What it is for, and when to use it.
---
The instructions. They can name further text files in the folder.
```

The model only sees the names and descriptions. It loads the text with the `load_skill` tool when
a request fits, and further files one by one. Skills are read when the server starts, so restart
it after a change. The log names a skill that cannot be used, and why. Scripts are not run, and a
skill cannot give a permission. Its text counts as yours, not as untrusted content: only add
skills that you have read.

Two come with Polaris: `interview-concept` and `coding-problem`, for interview questions with
answers in Chinese and English. `GET /v1/skills` lists what is loaded.

## Permissions

Tools that only read, or write locally, run without asking. Tools that change something
outside ask for your approval each time. Your own rules, per tool, change that:

```bash
curl -s -X PUT $API/permissions/some_tool -H "$AUTH" --json '{"permission": "allow"}'  # or ask, deny
curl -s $API/permissions -H "$AUTH"
curl -s -X DELETE $API/permissions/some_tool -H "$AUTH"
```

`deny` always holds. `allow` stops holding for tools that change something outside or send
data out once the conversation has read untrusted content, such as a web page: that content
may be what caused the call. An approval counts for one call with exactly the arguments shown.
Without an answer within `POLARIS_APPROVAL_HOURS` (24 by default) the call is denied and the
run goes on.

## Long conversations

A request to the model has at most `POLARIS_CONTEXT_TOKENS` tokens (64,000 by default, an
estimate). From 70 % of that on, Polaris first replaces large results of older tool calls by a
note. If that is not enough, the model writes a summary of the oldest part, which counts towards
the budget of the run. Nothing is deleted: the history of the session stays complete, and the
model can read a result again with the `read_tool_result` tool. A run whose latest messages alone
are too large fails with `context_overflow`.

If the provider rejects a request because of its content, the run fails with
`model_error:rejected`, and later questions of the session go out without its messages.

## Logs and traces

The server logs to stderr, one JSON object per line. Lines about a run have its `run_id`, and
where known `step`, `invocation_id`, `trace_id` and `span_id`:

```bash
make run 2>&1 | jq -R 'fromjson? | select(.run_id == "...")'
```

`POLARIS_LOG_FORMAT=plain` is easier to read in a terminal.

With `OTEL_EXPORTER_OTLP_ENDPOINT` set, each run also leaves an OpenTelemetry trace. To look
at one:

```bash
make jaeger                                              # a local trace viewer
OTEL_EXPORTER_OTLP_ENDPOINT=http://127.0.0.1:4318 make run
```

Open http://127.0.0.1:16686 and paste the run id, without its dashes, into the search field at
the top. The trace has one `invoke_agent` span for each time a worker took up the run: at the
start, after an approval, after a restart. In it are the steps, with the model calls (attempts,
tokens, finish reason) and tool calls (permission, status, whether the tool really ran).
`decision`, `expiry` and `cancel_request` show what happened from outside. A document has a
trace too, with its own id. What a later
execution only read back from the database appears as `polaris.replayed.*` events, not as spans.

Neither logs nor traces contain messages, prompts, documents, file names, tool arguments, results, notes or keys. Of
an exception they have the type, and the logs also the lines of code it passed through, but
never its text. Texts that other libraries put into their messages are replaced by `...`. Names
of tools, hooks and models do appear.

Verified dependency versions and APIs are recorded in [docs/dependencies.md](docs/dependencies.md).
