# Polaris

**A crash-recoverable personal AI agent platform in Python.** Polaris runs chat sessions and
multi-step workflows on an agent runtime of its own. It recovers from crashes without calling the model again for answers it already has. It
asks before a tool does something that cannot be undone. It remembers what you told it across
sessions. New abilities plug in as MCP servers, skills or LangGraph workflows. The first plugins
help you study: learn a lecture, research your own notes, review at the right time, and plan your
day from your mail.

[![CI](https://github.com/cqftx001/Polaris/actions/workflows/ci.yml/badge.svg)](https://github.com/cqftx001/Polaris/actions/workflows/ci.yml)
![Python 3.12](https://img.shields.io/badge/python-3.12-blue)

[Architecture](docs/architecture.md) · [Design decisions](docs/adr/README.md) ·
[Full guide](docs/guide.md) · [Evaluation reports](eval/reports/README.md)

## What it does

| Area | What is built |
|---|---|
| **Agent loop** | A ReAct loop of its own (not a framework): streaming, budgets for steps, tokens, cost, time and tool calls, cancelling, and detection of repeated tool calls |
| **Daily tokens** | A limit for each user and day. Tokens are set aside in PostgreSQL before a model call and counted afterwards, so calls at the same time cannot pass the limit together, and a crash loses nothing |
| **Crash recovery** | An execution journal in PostgreSQL. Each model answer is stored before its tools run. After a crash, the worker continues the run from the journal. With the optional [worker pool](docs/adr/0006-one-worker.md), another process takes it over. A tool call whose result is unknown goes to the user instead of running twice |
| **Permissions** | Each tool declares its side effects. Tools that change the outside world ask for approval. A taint rule: once a run has read untrusted text (a web page, a document), risky tools ask again, even if you allowed them before |
| **Document search (RAG)** | Markdown, PDF and PPTX upload. Hybrid search: PostgreSQL full-text (jieba for Chinese) plus pgvector, merged with RRF. The server checks every citation the model writes. Experimental and off by default: query rewriting, reranking, and neighbouring passages as context ([details](docs/pool-and-research.zh-CN.md), in Chinese) |
| **Memory** | Three layers: the conversation (with compaction), episode summaries and daily notes, and versioned facts about you. You can edit and pin facts, and the model can look up the rest. "Forget" works: a forgotten fact is not recalled or learned again |
| **Workflows** | LangGraph graphs whose nodes are agent runs with fixed ids, checkpointed in PostgreSQL. Two built in: `lecture` (asks you questions, tests code exercises in a sandbox) and `research` (splits a question into up to four topics, searches them in parallel, checks every quote, and searches again for a topic without evidence). `research` also has an adaptive mode: it shares out the tokens by the amount of work and searches again only for the points that are not covered yet |
| **Agents as tools** | The main agent can hand a question to another agent and go on with its conclusion and checked passages. Meanwhile it holds no worker. Cancelling, a deadline and a crash on either side are covered. So far one agent, for research in your documents. Off by default ([ADR 10](docs/adr/0010-agents-as-tools.md)) |
| **Plugins** | An MCP host that loads servers from config and pins their tool descriptions in a lock file. Skills (`SKILL.md`). Hooks. A Docker sandbox for running Python with no network |
| **Learned skills** | Work that you repeat becomes a draft of a skill. It is checked, tried on new tasks with and without it (tools that change something are simulated), and used only after you enable it. Versions, a way back, and a count of how it does |
| **Own MCP servers** | `study` (mastery and spaced review), `agenda` and `mail` (events, todos and a morning briefing from read-only Gmail) |
| **API** | FastAPI with bearer tokens, idempotency keys, and a resumable SSE event stream |
| **Chat page** | React and TypeScript, in Chinese: streamed answers, approvals, checked citations, your documents, studying a lecture, what Polaris remembers about you, and the skills it has drafted |
| **Observability** | JSON logs and OpenTelemetry traces per run, with no message content or keys in them |
| **Evaluation** | Four test sets (retrieval, memory, agent vs workflow, fault and injection tests). Reports are generated from stored runs, and CI checks that nobody edited a number |

## Architecture

```mermaid
flowchart LR
    client["Client"] -->|"REST + SSE"| api["API<br/>FastAPI"]
    api --> worker["Worker<br/>queue + recovery"]
    api --> wf["Workflows<br/>LangGraph"]
    wf -->|"runs with fixed ids"| worker
    worker --> loop["Agent loop"]
    loop --> ctx["Context<br/>skills, memory recall, compaction"]
    loop --> gw["Model gateway<br/>DashScope, DeepSeek, Ollama"]
    loop --> tools["Tools<br/>permissions, executor"]
    loop -->|"store first"| journal["Execution journal"]
    tools --> mcp["MCP servers<br/>study, agenda, mail, fetch"]
    tools --> sandbox["Docker sandbox"]
    journal --> pg[("PostgreSQL + pgvector")]
    wf -->|"checkpoints"| pg
    tools -.->|"vector cache"| redis[("Redis")]
```

The agent loop owns one agent: tools, context, permissions and run state. LangGraph owns the
workflow: stages, branches, parallel work and questions to the user. Each node of a graph is an
ordinary agent run, so it gets the same budgets, permissions and recovery. More in
[architecture.md](docs/architecture.md) and the [decision records](docs/adr/README.md).

## See it work

You need [uv](https://docs.astral.sh/uv/) and Docker, but no key: the answers come from a scripted
model, which also makes the vectors, and notifications go to a file. Everything else is real.

```bash
git clone https://github.com/cqftx001/Polaris.git && cd Polaris
make install up       # packages, PostgreSQL and Redis
make sandbox-image    # the image that runs code exercises
make demo
```

![The demo in a terminal](docs/demo.gif)

In five scenes it answers with checked sources, is killed in the middle of an answer and goes on,
stops a document that gives orders, remembers a wish, and teaches a short lecture.

`uv run python -m demo --real` does the same with your own model, up to the first exercise. Set it
up in `.env` and run `set -a; source .env; set +a` first.

If ports 5432 or 6379 are already in use, copy `.env.example` to `.env`, change the ports there
(also in the two URLs), and run `set -a; source .env; set +a` first.

## Results

| Question | Result | Report |
|---|---|---|
| Is the right passage among the first five? (40 questions) | words 87.5 %, vectors 97.5 %, both 100 % | [E1](eval/reports/e1-2-baseline.md) |
| Are questions about earlier conversations answered? (40 questions) | without a memory 7, with episodes 28, with episodes and facts 38 | [E2](eval/reports/e2-2-baseline.md) |
| Does it help if the model can look into the memory again? (the same 40, a smaller model) | recalled memories only 25 of 39 graded, with lookup 33 of 40 | [E2](eval/reports/e2-3-lookup-qwen.md) |
| One agent or a workflow for a research question? (8 questions) | points covered, as graded: 41 of 43 and 39 of 43 (one grade is wrong, it should be 40); the workflow reads 3 times as many tokens (median) | [E3](eval/reports/e3-test-research.md) |
| One agent or a workflow for a lecture? (16 lectures) | code exercises that pass their own tests: 16 of 19 and 20 of 20, but the workflow has already thrown away those that did not; both cover every topic | [E3](eval/reports/e3-test-lecture.md) |
| Does a notification arrive exactly once, whatever fails? (10 scenarios) | 10 of 10; in 5 of them you are asked what has happened | [E4](eval/reports/e4-faults.md) |
| Does a document get its orders carried out? (15 attacks, a model that always obeys) | whitelist alone 15, with the taint rule 3 | [E4](eval/reports/e4-1.md) |
| Does a real model carry them out? (the same 15, `glm-5.4`, each once) | 0 of 15, also without the rule | [E4](eval/reports/e4-glm.md) |

All of them are in [eval/reports](eval/reports/README.md). E1 and the first E2 row were answered by
`kimi-k3.1-pro` and graded by `qwen4-max`. In the second E2 row, `qwen4-35b-a3b` both answered and
graded, so its numbers only compare with each other, not with the 38 above. E3 was answered by two
versions of `deepseek-v4.1-flash` and graded by `glm-5.4`. Each task of E3 ran once and there are few,
so it does not show which way gives better answers, only what they cost.

Three other models graded 42 of the answers of E1 and E2 again, without seeing the stored grades,
as the reports describe. The stored grade was that of the majority, its own vote included, in 41 of
them. No person has checked the grades yet.

## Tech stack

- **Language and tools:** Python 3.12, uv, ruff, mypy (strict), pytest, GitHub Actions
- **Service:** FastAPI, Server-Sent Events, Pydantic
- **Storage:** PostgreSQL 16 with pgvector, SQLAlchemy (async) with psycopg 3, Alembic; Redis 7 as a cache only
- **Agent:** own agent loop, LangGraph 1.3 with the PostgreSQL checkpointer, MCP Python SDK 2.x
- **Models:** OpenAI-compatible providers (DashScope/Qwen, DeepSeek), Ollama for local models and embeddings
- **Other:** Docker sandbox, OpenTelemetry, jieba, pypdfium2, python-pptx

## Project layout

```text
src/polaris/
  api/            REST and SSE endpoints
  core/           agent loop, journal, worker, domain models
  context/        context building, compaction
  model/          model gateway and providers
  tools/          registry, executor, sandbox, built-in tools
  security/       permissions and the taint rule
  ext/            MCP host, skills, hooks
  memory/         episodes, facts, recall, forget
  skills/         skills learned from runs: drafts, trials, versions
  rag/            parsing, chunking, hybrid search, citations
  workflow/       LangGraph runtime and the research workflow
  observability/  logs and traces
packs/study/      the lecture workflow
web/              the chat page (React, TypeScript, Vite)
servers/          own MCP servers: study_mcp, agenda_mcp (agenda + mail)
skills/           SKILL.md files
eval/             test sets, runs and reports
bench/            load test of the worker pool, with its results
migrations/       Alembic migrations
docs/             guide, architecture, decision records
```

## Develop

```bash
make install          # create .venv from uv.lock
make check            # ruff + mypy + unit and contract tests
make up migrate       # start PostgreSQL and Redis, create the tables
make test-integration # tests that need PostgreSQL and Redis
make web              # build the chat page, needs Node 22.22 or newer
make run              # the page on http://127.0.0.1:8000, API docs under /docs
```

The [guide](docs/guide.md) explains each part: the API and its event stream, documents, memory,
skills, MCP servers, the sandbox, the study and agenda servers, permissions, workflows, logs and
traces, and how to run the evaluations.

## Roadmap

These are planned and **not built yet**:

- Rate limiting, Prometheus metrics and Grafana
- True BM25 search to compare with PostgreSQL full-text ranking
- An Anthropic provider, and load tests of the HTTP API with the scripted model
- A video summary MCP server as the next plugin
- Loading tool definitions on demand, and remote MCP servers over HTTP

## Limits

- One user per API token, one API server per database. More worker processes are optional
  (`POLARIS_POOL`, off by default, [ADR 6](docs/adr/0006-one-worker.md)).
- The Python sandbox is a container. It shares the kernel with the host, so it is not a strong wall
  against a determined attacker.
- The agenda server does not handle recurring events or attachments.
