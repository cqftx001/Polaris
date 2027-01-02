# Architecture

Polaris is a general agent base: one process that runs conversations and workflows, remembers what
they were about, and gets new abilities from plugins. This page shows the parts and how they
fit together. Why they are as they are is in the [decision records](adr/README.md).

## The parts

```mermaid
flowchart TB
    client["Client (curl, any HTTP client)"] -->|"REST, SSE"| api

    subgraph process["Polaris: one process per database by default"]
        api["API<br/>FastAPI, tokens, SSE"]
        workflows["Workflows<br/>LangGraph: research, lecture"]
        worker["Worker<br/>queue, recovery, lock"]
        loop["Agent loop<br/>budgets, cancelling, repeat detection"]
        context["Context<br/>rules, skills, recall, compaction"]
        gateway["Model gateway<br/>retries, streaming"]
        tools["Tools<br/>registry, permissions, executor"]
        journal["Execution journal"]
        memory["Memory in the background<br/>archive, learn, forget"]
        learn["Skills in the background<br/>draft, check, try"]
        ingest["Documents in the background<br/>parse, chunk, embed"]
    end

    api --> worker
    api --> workflows
    workflows -->|"starts runs with fixed ids"| worker
    worker --> loop
    loop --> context
    loop --> gateway
    loop --> tools
    loop -->|"before anything takes effect"| journal
    api -->|"events"| journal

    gateway --> models["Model services<br/>DashScope, DeepSeek, Ollama"]
    tools --> sandbox["Docker sandbox<br/>no network"]
    tools --> mcp["MCP servers, child processes<br/>study, agenda, mail (own), fetch"]
    journal --> pg[("PostgreSQL 16<br/>pgvector")]
    memory --> pg
    learn -->|"trial runs with fixed ids"| worker
    learn --> pg
    ingest --> pg
    workflows -->|"checkpoints"| pg
    ingest & tools & memory -.->|"cached vectors"| redis[("Redis<br/>only a cache")]
```

| Part | Where | What it does |
|---|---|---|
| API | `polaris/api` | Sessions, runs, documents, memory, permissions and workflows of one user per token. Events of a run as Server-Sent Events that can be resumed |
| Worker | `core/worker.py` | Runs what is queued, and continues what a dead process left behind. One per database, or a pool (`core/scheduler.py`) with `POLARIS_POOL` |
| Agent loop | `core/loop.py` | One step is a model call and the tool calls it asked for. It has no database code: it reports to a sink and waits until that has stored the report |
| Agents as tools | `core/agents.py`, `agents/` | A conversation hands a question to another agent, waits without a worker, and gets a conclusion with passages. Off by default, see [ADR 10](adr/0010-agents-as-tools.md) |
| Journal | `core/journal.py` | Runs, steps, tool calls and events. One append is one transaction |
| Context | `context/` | What the model gets to see, and what happens when it gets too long |
| Models | `model/` | One interface for all providers. Retries with backoff, cached embeddings |
| Tools | `tools/`, `security/` | Declarations, permissions, time limits, the sandbox |
| Plugins | `ext/` | MCP host, skills, hooks |
| Memory | `memory/` | Episodes, facts, recall, looking up, forgetting |
| Learned skills | `skills/` | Finds repeated work in the journal, drafts a skill, checks and tries it. You decide, see [ADR 9](adr/0009-learned-skills.md) |
| Documents | `rag/` | Parsing in a process of its own, search, citations |
| Workflows | `workflow/`, `packs/` | Graphs, their questions to the user, and their recovery |

## A run, from the question to the answer

```mermaid
sequenceDiagram
    actor User
    participant API
    participant Worker
    participant Loop as Agent loop
    participant DB as Journal
    participant Model
    participant Tool

    User->>API: POST /v1/sessions/{id}/runs
    API->>DB: question and run (QUEUED), one transaction
    API-->>User: 202, run id
    Worker->>DB: claim it (RUNNING), then store what was recalled
    loop until it has an answer or a budget is used up
        Loop->>Model: rules, skills, history, tools
        Model-->>Loop: text and tool calls (stream)
        Loop->>DB: the whole response and its tool calls, one transaction
        Loop->>DB: may this call run? The answer is stored in the same transaction
        alt allowed: the call is RUNNING
            Loop->>Tool: call
            Tool-->>Loop: result
            Loop->>DB: result
        else the user has to approve: the run is PAUSED
            User->>API: approve or deny
        end
    end
    Loop->>DB: the end, and the new messages of the session
    API-->>User: every event, in order, by SSE
```

What this order gives:

- A response is stored before its tools run. After a crash the model is not asked again for a
  response that is stored. One that was not stored yet is asked for again, and may be paid for
  twice.
- The permission is decided in the same transaction that marks the call as running, with the rules
  and the taint of that moment. A rule that is changed after it was read counts for the next call.
- Events have numbers without gaps, so a client that says which one it had last gets all later ones,
  in order.

## What happens after a crash

| What the journal says | What the new process does |
|---|---|
| The run is queued | Starts it |
| The model had not finished its answer | Asks the model again. No tool of this answer had run |
| The answer is stored, a tool call has not begun | Runs the call |
| The call had begun, and the tool is safe to repeat | Repeats it with the same id, twice at most |
| The call had begun, and the tool is not safe to repeat | Stops: only the user can know what happened. They say it has worked, has failed, or should be tried again |
| The call has a result | Goes on after it |
| The run waits for an approval | Keeps waiting, until the approval expires (24 hours): then the call counts as denied |
| The user has to say what became of a call | Keeps waiting |
| The run waits for another agent | Keeps waiting. That agent is a run of its own and goes on like any other. Whoever notices first that it has ended stores its answer, once, and queues the run again |
| A draft of a skill is on trial | Goes on with the next answer, under the conditions it began with. Those that are done have their results, and one that waits for daily tokens goes on after its last step. If the server gives something else now, it begins again |
| Tokens were set aside for a call that nobody counts any more | Counts them as used in full |
| A workflow has not ended | Goes on from its last checkpoint. The runs of its nodes are found by their ids, not repeated |

A run that has died more than five times without getting further is given up. Tests kill the process before
and after every commit of a run, before every commit of the recovery, and in the middle of answers
and of tools (`test_crash.py`, `test_workflow_recovery.py`, `test_faults.py`).

## A workflow

```mermaid
flowchart LR
    subgraph lecture["Studying a lecture (packs/study)"]
        direction LR
        parse --> plan --> confirm{{"you confirm the path"}}
        confirm -->|"change it"| plan
        confirm --> explain
        explain --> quiz --> verify{"code: solution passes<br/>its own tests?"}
        verify -->|"no, twice at most"| quiz
        verify -->|yes| ask{{"you answer"}} --> grade
        grade -->|"not yet"| review --> ask
        grade -->|"good, or second try"| record["record the score<br/>(study MCP server)"]
        record --> finish
    end
```

```mermaid
flowchart LR
    subgraph research["Research in your documents (base)"]
        direction LR
        rplan["plan: up to 4 topics,<br/>3 at a time"] --> r1[researcher] & r2[researcher] & r3[researcher]
        r1 & r2 & r3 --> check{"quotes are real?<br/>(a program)"}
        check -->|"gaps, first round"| rplan
        check --> write[report with sources]
    end
```

LangGraph decides what comes next and keeps the state between two steps. Every node that needs a
model starts a run of the agent loop, with its own instructions, tools and part of the budget. The
topics of a lecture go through `explain … record` at the same time.

## Another agent

```mermaid
sequenceDiagram
    participant Main as Main run
    participant DB as Journal
    participant Worker
    participant Sub as Run of the other agent

    Main->>DB: call research_agent
    DB->>DB: call and run WAITING, new run QUEUED, one transaction
    Main-->>Worker: gives its place back
    Worker->>Sub: starts it, with its own rules, tools and part of the budget
    Sub->>DB: conclusion, gaps and marks, then the end
    Worker->>DB: settle: check the marks, store the result, main run QUEUED, one transaction
    Worker->>Main: goes on after the call
```

`settle` is the only place that decides what became of the task. It is called when the other run has
ended, and again by a scan for everything that is still open, so it does not matter which notice was
lost or came twice.

## Memory

```mermaid
flowchart LR
    session["L1: the conversation"] -->|"compaction, end of a session,<br/>30 quiet minutes"| episodes["L2: episodes,<br/>daily notes"]
    episodes -->|"in the background"| facts["L3: facts about you,<br/>with versions"]
    episodes --> recall["recall: words + meaning,<br/>RRF, age, MMR"]
    facts --> recall
    recall -->|"about 1,500 tokens,<br/>pinned facts first"| new["a new run"]
    new -->|"search_memory, read_memory"| episodes
    new --> facts
    you["you: add, edit, pin"] --> facts
    forget["forget"] -->|"tombstone"| facts
```

## Data

Everything that counts is in PostgreSQL. Redis only saves money: it keeps vectors for 30 days, and
Polaris works without it.

| Tables | For |
|---|---|
| `sessions`, `messages`, `compactions` | Conversations, and what was summarised |
| `runs`, `steps`, `tool_invocations`, `tool_outputs`, `run_events`, `run_memories`, `worker_state` | The execution journal |
| `agent_calls` | What was handed over to another agent: its run, its part of the budget, and until when |
| `permission_rules`, `approvals` | What you allow, and what you were asked |
| `workflows`, `checkpoints` and its companions | Workflows: the first is ours and counts, the others belong to LangGraph |
| `documents`, `document_files`, `chunks`, `notes` | Uploaded files as passages, with terms and vectors, and notes you asked to keep |
| `token_days`, `model_calls` | The tokens of each user and day, and the calls that took them |
| `episodes`, `daily_notes`, `memory_facts`, `memory_tombstones` | Long-term memory |
| `skill_versions`, `skill_scans`, `skill_uses` | Learned skills with their trials, the runs that were looked at, and where a skill was loaded |
| `study.*` | Belongs to the study server, which has an account of its own |
| `agenda.*` | The same for the agenda and mail servers and their worker |

## Limits

- One process per database by default. A second one waits ten seconds and gives up. With `POLARIS_POOL`
  more processes can run runs, but the API and the background work stay in one, see
  [ADR 6](adr/0006-one-worker.md).
- Tokens in the configuration instead of a login. The server listens on this computer only, unless
  `POLARIS_HOST` says otherwise.
- The daily tokens count what Polaris itself asks a chat model. Embeddings and the mail worker, which
  has its own limit of requests, are not in them. See [ADR 8](adr/0008-daily-tokens.md).
- MCP servers are child processes (stdio). Remote ones are not supported yet.
- A note that you delete can come back in one case: the process died right after it was saved and
  before the journal had the result, and you delete it before the run goes on. The key that recognises
  the repeated call is in the note's row, and is gone with it.
- A run or workflow that was interrupted goes on with the model that is configured now, not with the
  one it began with, and only the traces say which one gave an answer. Finish what is open
  before you change the model, above all for an evaluation.
- Forgetting a fact does not delete every copy of its words. The messages, the journal, the row of the
  fact and what earlier runs were told from the memory stay stored, see "Memory" in the
  [guide](guide.md). They are not recalled in new conversations.
- Learned skills are no part of forgetting either: a draft may contain words of the requests it was made from.
  It stays stored when you reject or disable it.
- The research checks that its report cites something for each topic that it has looked for. It cannot
  tell whether these topics are all that you asked for.
- The base runs on plain `docker compose` for PostgreSQL and Redis. There is no image of Polaris
  itself yet.
