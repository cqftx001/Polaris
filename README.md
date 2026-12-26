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
make sandbox-image    # once: the image for running Python snippets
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
  `{"decision": "succeeded" | "failed" | "retry", "retries": N}` with the `retries` listed there
  (0 if you leave it out, so a client has to send it to decide about a call that it has retried).
  A request that arrives twice then counts once: the second gets a 409. For `"action": "approve"`, the event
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

This needs embeddings, whichever provider answers your questions. By default they come from
DashScope (`DASHSCOPE_API_KEY`, `DASHSCOPE_BASE_URL`): the text of the documents and every search
query, also those that the model writes, are sent there. They can also be made
[on this computer](#models-on-this-computer). Vectors are kept
in Redis for 30 days, so a repeated attempt does not cost again. Without Redis it only costs more.

The search combines the exact words with the meaning; `"mode": "keyword"` or `"vector"` uses only
one. If the embedding service does not answer, only the words are searched and `complete` is
`false`. So it is after a change of the embedding model: older documents are then `outdated` in the
list, and only found by their words until you delete them and upload them again. Deleting a document does not remove passages that a conversation has
already quoted. A run that has read passages from documents counts as having seen untrusted content: tools
that change something outside or send data out then ask first, even if a rule allows them.

### Models on this computer

With [Ollama](https://ollama.com), embeddings are free and the documents are not sent anywhere to
be embedded. The passages that a question finds still go to the provider that answers.

```bash
ollama pull qwen3-embedding:8b   # 4.7 GB, takes about 6 GB of memory while it is in use
```

In `.env`, answers from DashScope and embeddings from Ollama:

```bash
POLARIS_PROVIDER=qwen
POLARIS_QWEN_MODEL=kimi-k3.1-pro
DASHSCOPE_BASE_URL=https://dashscope.aliyuncs.com/compatible-mode/v1
POLARIS_EMBEDDING_PROVIDER=ollama
POLARIS_EMBEDDING_MODEL=
```

An M3 Max needs about a second for a passage of 800 Chinese characters, so a long book takes many
minutes. Ollama unloads the model after five minutes, and the next search waits some seconds for it.

Answers can come from Ollama too: `POLARIS_PROVIDER=ollama` and `POLARIS_OLLAMA_MODEL=qwen3:8b`. This is
meant for development: small models use tools less reliably. Ollama decides how much context a
model gets, by the memory of the computer, and Polaris cannot see it. Polaris plans with 32,000
tokens then, unless `POLARIS_CONTEXT_TOKENS` says otherwise; `ollama ps` shows what the model has. If that is less, start
Ollama with a larger `OLLAMA_CONTEXT_LENGTH`.

If Ollama is not running or a model is missing, the server starts all the same and logs what to do.

### Citations

When an answer uses a passage, the model writes its mark behind the statement, e.g. `[c41]`. It can
make marks up, so the server checks each one against the passages that `search_documents` has really
returned in this conversation. `citations` in `GET /v1/runs/{id}`, and in each message of
`GET /v1/sessions/{id}/messages`, lists them once each:

- `valid`: with the document, headings, page and the beginning of the passage. Also after the
  document was deleted.
- `unknown`: no search in this conversation had returned such a passage. Do not trust the statement.
- `gone`: it was shown before Polaris kept what is needed to say more.

This says where a statement is from, not that the passage supports it. The answer itself is not
changed. Marks in code do not count, and only the first 200 different ones are checked.

## Notes

Ask Polaris to save something, and it writes a note (the `save_note` tool). It does not ask first,
because the note stays with you; a rule can change that.

```bash
curl -s $API/notes -H "$AUTH"              # newest first, without their text
curl -s $API/notes/$ID -H "$AUTH"
curl -s -X DELETE $API/notes/$ID -H "$AUTH"
```

## Memory

Polaris keeps what your conversations were about: topics, conclusions, what you prefer and what you
had trouble with. It does so when

- you end a session: `curl -s -X POST $API/sessions/$SESSION/close -H "$AUTH"` (409 while a run is
  active; a new message opens it again);
- a session was quiet for 30 minutes;
- a long conversation is about to be shortened, see [below](#long-conversations). If that fails, no
  messages are replaced by a summary (old tool results can still be cleared).

When a day is over, it writes a study note about it: what you learned, what was difficult, what to
review. If more of that day is archived later, the note is written again.

```bash
curl -s $API/daily-notes -H "$AUTH"                         # the days, the latest first
curl -s $API/daily-notes/2026-12-25 -H "$AUTH" | jq -r .body  # Markdown
```

From what was archived it also learns facts about you: preferences, circumstances, topics that you
know well or have trouble with. A fact that changes gets a new version, and one that no longer holds
is retired. The old ones are never found, but you can look at them:

```bash
curl -s "$API/facts?kind=preference" -H "$AUTH"   # or profile, weak, mastered
curl -s $API/facts/$ID/history -H "$AUTH"         # all versions
```

`POLARIS_TIMEZONE` says when a day ends. Without it, it is the time zone of the computer, which in a
container is often UTC.

At the start of each run, the model is told what fits your question: up to 8 preferences and
circumstances, those confirmed last first, and up to 5 other facts or earlier conversations that are
about the question. This takes at most about 1,500 tokens. Without an answer from the embedding
service within 2 seconds, only words count. To see what a run was told:

```bash
curl -s $API/runs/$RUN/memories -H "$AUTH"
```

You can also say "remember that ..." or "forget that ...". Or forget a fact yourself:

```bash
curl -s -X DELETE $API/facts/$ID -H "$AUTH"
```

The fact is gone from then on, and so are summaries and daily notes that may mention it, until the
model has written them again without it. If it cannot, they stay out of use. The messages themselves
are not changed: they are still in their session, and continuing that session shows them to the
model again. The database also keeps the words of the fact, to recognize it if it comes up again.

A fact or a conversation that may contain what a document or a web page said counts as untrusted. A
run that is told one asks before it sends anything out, also for tools you have allowed, and before
it forgets something. If you have read such a fact (`"tainted": true` in `/v1/facts`) and it is
right, say so, and it no longer has this effect:

```bash
curl -s -X POST $API/facts/$ID/confirm -H "$AUTH"
```

What it costs: one call to the model for each archived part of up to about 20,000 tokens, up to two
to learn facts from it (more if an answer cannot be used or a fact has just changed), one for each
daily note, and one for each summary that may mention something you have forgotten. A short conversation took about 700 tokens in and 500 out, its note 500 and 1,100,
the two calls for facts 1,300 and 1,200. They are sent to the provider that answers, are not in the
budget of a run, and the log has their tokens. At the first start, all earlier conversations are
archived too. If the model refuses a conversation, only your questions are kept. Runs it had already
refused are left out. If there are embeddings, the summaries and facts are sent there as well.
`POLARIS_MEMORY=off` turns all of this off.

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

## MCP servers

Tools can come from other programs that speak the [Model Context Protocol](https://modelcontextprotocol.io)
over stdin and stdout. Adding one takes no code:

1. Describe it in `config/mcp_servers.toml`:

   ```toml
   [servers.notes]
   command = "uvx"
   args = ["notes-mcp==1.2.3"]     # an exact version
   env = ["NOTES_TOKEN"]           # only names; the values are in the environment
   default_permission = "allow"    # allow, ask or deny; for the tools declared below
   send_identity = false           # true: tell it the ids of the user, run and call

   [servers.notes.tools.search]
   side_effect = "none"            # none, local (your own server, data on this computer) or external
   data_egress = false             # does it send data out?
   retry_safe = true               # may the same call run twice?
   untrusted_output = true         # can its answer hold text by others?
   audience = "model"              # "program": the model cannot call it
   timeout_s = 10
   ```

   What you leave out counts as dangerous: external, sends data out, not to be repeated,
   untrusted. What the server says about itself has no effect.
2. Run `make mcp-lock` (or `make mcp-lock SERVERS="notes"`). It starts the servers and writes
   their tools to `config/mcp_tools.lock`.
3. Read the diff of that file, commit both files and restart Polaris.

The model sees the tool as `mcp__notes__search`. It only ever gets the descriptions in the lock
file. If a server describes a tool differently later, that tool is switched off and the log says so.
A server that stops is started again; meanwhile its tools answer that they are not available.
`GET /v1/mcp/servers` shows the state of each.

A rule for `mcp__notes__*` covers all tools of a server, also undeclared and later ones:

```bash
curl -s -X PUT "$API/permissions/mcp__notes__*" -H "$AUTH" --json '{"permission": "ask"}'
```

`deny` wins wherever it is set. Otherwise a rule for one tool goes before a rule for its server,
and that before `default_permission`.

Before you add a server, keep in mind:

- It runs as you, so it can read your files. It does not get Polaris's keys or its database
  address, only `PATH`, `HOME` and the like, and what `env` names. Only add servers you trust.
- `mcp-server-fetch` is configured already; `uvx` downloads it at the first start. It refuses
  addresses inside your own network, and pages that `robots.txt` closes to programs. An address can
  still carry data out, so it asks before each call, unless you set a rule. Behind a proxy, add
  `env = ["HTTPS_PROXY"]`: a server does not see that variable otherwise.
- What a server prints to stderr is only shown by `make mcp-lock`.

## Running Python

With the tool `run_python` the model can check a calculation or its own code. Each call runs in a
new Docker container: Python 3.12 with the standard library, no network, no files of yours, no
rights, nothing kept afterwards. The limits are 10 seconds, 256 MB of memory, 64 processes, one
CPU, 500 KB of output and two containers at the same time. It runs without asking you; a rule for
`run_python` changes that.

It needs Docker and, once, `make sandbox-image`. Without them everything else works, and the tool
answers that it is not available; the log says why.

A container shares the kernel with your computer (on a Mac: with Docker's virtual machine). That is
fine for the small programs of the model, but it is no wall against a determined attacker.

## The study server

`servers/study_mcp` is Polaris's first own plugin: an MCP server that remembers how well you know
something and when to review it. In a conversation you can say "I reviewed MVCC and it was fuzzy"
or ask "what should I review today?". It is a project of its own and shares no code with Polaris.

To set it up, add these to `.env` (see `.env.example`), both with the port of your PostgreSQL:

```bash
STUDY_DATABASE_URL='postgresql://study:<a new password>@localhost:5432/polaris'
STUDY_ADMIN_DATABASE_URL='postgresql://polaris:polaris@localhost:5432/polaris'
```

Then:

```bash
set -a; source .env; set +a
make up study-setup   # creates the account and its tables; run it again after an update
```

- The account can only use the schema `study`, not the tables of Polaris. The other way round it is
  only a convention: Polaris's account in `docker-compose.yml` is an administrator.
- After a pass (0.6 or more) the next review is in 1, 3, 7, 15, 30 and then always 60 days;
  otherwise it is in one day. A day is 24 hours.
- Without the setup everything else works, and these tools say what is missing.

Other MCP clients can use it too. For Claude Code, put this into the `.mcp.json` of a project:

```json
{
  "mcpServers": {
    "study": {
      "command": "uv",
      "args": ["run", "--project", "/path/to/Polaris/servers/study_mcp", "--locked", "--no-dev", "study-mcp"],
      "env": {
        "STUDY_DATABASE_URL": "${STUDY_DATABASE_URL}",
        "STUDY_DEFAULT_USER": "${STUDY_DEFAULT_USER}"
      }
    }
  }
}
```

Both variables must be set where you start Claude Code. Such a client does not say whose data it
is, so `STUDY_DEFAULT_USER` does. It does not say either which calls belong together, so there each
call of `record_review` counts.

Its tests: `make study-check study-test`.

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

## Workflows

A workflow is a task with several stages, some of which wait for you. LangGraph decides what comes
next and keeps the state in PostgreSQL. The work itself is done by runs, with the same
permissions, budgets and recovery as a conversation.

### Studying a lecture

The `lecture` workflow turns one of your documents into topics. You confirm the path, or say what
should be different. Then it explains each topic and gives you an exercise. If your answer is not
right yet, it explains the topic again and you have a second try. The score goes to the study
server (see above), which says when to review the topic.

```bash
api=http://localhost:8000/v1; auth="Authorization: Bearer $TOKEN"
curl -X POST $api/workflows -H "$auth" -H 'Content-Type: application/json' \
  -d '{"name": "lecture", "input": {"document_id": "...", "wish": "short, I know Python"}}'
curl $api/workflows/$ID -H "$auth"          # status, questions and progress
curl -X POST $api/workflows/$ID/answers -H "$auth" -H 'Content-Type: application/json' \
  -d '{"about": "path:1", "answer": {"action": "accept"}}'
```

| Question (`kind`) | Answer |
|---|---|
| `path` | `{"action": "accept"}` or `{"action": "change", "request": "..."}` |
| `exercise` | a text: your answer, or the code |
| `trouble`: something did not work | one of its `options` |
| with a `run_id` | not here: approve or decide the call of that run, as in a conversation |

- The first answer to a question counts. The same request again is harmless, another answer gets a
  409.
- `GET /v1/workflows/{id}/events` streams the whole state after each change, and
  `POST .../cancel` ends the workflow. `GET /v1/workflows` lists yours.
- An exercise is either code, which is tested in the sandbox, or a question with points that a
  model looks for. The solution of a code exercise has to pass its own tests before you see it.
  If it still does not after two repeats, the topic is skipped.
- It ends as `completed`, `completed_with_skips`, `aborted` or `failed`. The `reason` says why.
- After a restart or a crash of the server every workflow goes on where it was. What a model has
  answered already is not asked again, and a score is recorded once.

### Research in your documents

The `research` workflow answers a question from all your documents. It splits the question into up
to four topics, looks for them at the same time, and writes a report with its sources. It needs no
answers from you.

```bash
curl -X POST $api/workflows -H "$auth" -H 'Content-Type: application/json' \
  -d '{"name": "research", "input": {"question": "How do MVCC and gap locks work together?"}}'
```

A program compares every quote with the passage it is said to come from. What does not match is
thrown away, and a topic without evidence is looked for once more, with other words.
`progress.report` is Markdown. It also lists what the documents do not cover, and separately what
could not be searched to the end. This only shows that the quotes are real, not that they support
what the report says.

### Your own workflows

A workflow is a class in a pack, for example `packs/study/lecture.py`, and a line in
`config/workflows.toml`. `workflow/definition.py` says what the class needs. In its nodes:

- `Runs.run(...)` has a model work on a subtask, with a profile that says which tools it has.
  `structured.Client` does the same if the answer has to be JSON.
- `Runs.call_tool(...)` calls one tool without a model, for example to store a result.
- `runs.ask(...)` asks the user.

A node names a run by its place in the workflow. If it runs again after a crash, it gets the same
run, so results that are stored are not worked out again. If a run waits for an approval, so does
the workflow.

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

## Evaluation

E1 measures how well questions about real notes are answered, with keyword search, vector search and
both together. The 66 questions are in `eval/datasets/e1-v1`, and the notes are
[a public repository](https://github.com/cqftx001/interview.md) at the commit that `dataset.json`
names. Only their checksums are kept here, and the passages that the answers of a run cite.
The results are in [eval/reports](eval/reports).

```bash
git clone https://github.com/cqftx001/interview.md ../interview.md
git -C ../interview.md checkout 9596febc2a55b3ba1e6c28ade25fadb0f8e718f5
uv run python -m eval.e1 index --notes ../interview.md/notes  # a database of its own
uv run python -m eval.e1 search --run NAME
uv run python -m eval.e1 answer --run NAME --split test       # calls the model 3 times per question
uv run python -m eval.e1 judge --run NAME                     # needs POLARIS_JUDGE_MODEL
uv run python -m eval.e1 report --run NAME                    # eval/reports/e1-NAME.md
```

E2 measures what the long-term memory is good for. Ten invented users talk to Polaris in several
sessions over weeks, and change their minds. Then 48 questions are asked in new sessions: without a
memory, with earlier conversations only (L2), and with the facts as well (L2 + L3). The users are in
`eval/datasets/e2-v1`.

```bash
uv run python -m eval.e2 build --run NAME                     # archives and learns, about 110 calls
uv run python -m eval.e2 answer --run NAME --split test       # calls the model 3 times per question
uv run python -m eval.e2 judge --run NAME                     # needs POLARIS_JUDGE_MODEL
uv run python -m eval.e2 report --run NAME                    # eval/reports/e2-NAME.md
```

E3 compares one agent that does a whole task in a single run with the workflows. There are 15
research questions about the notes of E1, and 20 lectures to divide into topics with an exercise
each. Both ways have the same model, documents, tools and budget. The tasks are in
`eval/datasets/e3-v1`. It needs Docker for the code exercises.

```bash
uv run python -m eval.e3 index --run NAME --notes ../interview.md/notes
uv run python -m eval.e3 answer --run NAME --notes ../interview.md/notes --split test --dry-run
uv run python -m eval.e3 answer --run NAME --notes ../interview.md/notes --split test
uv run python -m eval.e3 check --run NAME                     # runs the code exercises, no model
uv run python -m eval.e3 judge --run NAME --notes ../interview.md/notes  # POLARIS_JUDGE_MODEL
uv run python -m eval.e3 report --run NAME                    # eval/reports/e3-NAME.md
```

`--dry-run` only says about how many calls and tokens a step will need. `--repeats 3` shows how
much the results vary, for three times the tokens.

All use the models that Polaris is set up with. If a quota runs out, run the same step again later:
it goes on where it stopped. Only `index` starts from the beginning. Use the questions of `--split
dev` to try out changes, and those of `test` only for a report.
