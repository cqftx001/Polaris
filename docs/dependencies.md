# Dependencies: verified versions and APIs (T0.1)

Checked on 2026-12-24. `uv.lock` pins the exact versions; `pyproject.toml` allows updates up to the next major or minor version.

## Runtime and infrastructure

| Component | Locked version | Where it was checked |
|---|---|---|
| Python | 3.12 (`.python-version`; supports 3.12–3.13) | — |
| langgraph | 1.3.6 | PyPI; API inspected in an installed env; contract tests |
| langgraph-checkpoint | 4.4.2 | pulled in by langgraph |
| langgraph-checkpoint-postgres | 3.3.0 (released 2026-12-10) | PyPI page; contract test against PostgreSQL |
| mcp (Python SDK) | 2.4.1 (released 2026-12-23) | PyPI page; v2 migration guide; contract test |
| pgvector (Python) | 0.5.1 | PyPI; API inspected |
| pgvector (extension) | 0.8.7, image `pgvector/pgvector:0.8.7-pg16` | pgvector README; contract test reads `extversion` |
| PostgreSQL | 16 | — |
| Redis | 7.4 (`redis:7.4-alpine`), client `redis` 8.2.1 | contract test |
| SQLAlchemy | 2.1.10 (async) | — |
| psycopg | 3.3.11 (+ psycopg-pool 3.3.4) | required by the checkpointer |
| pydantic | 2.14.4 | — |
| openai | 3.76.1 | — |
| fastapi / uvicorn | 0.168.4 / 0.58.0 | — |
| httpx2 | 2.18.2 (openai 3.x's HTTP client) | installed package metadata; T1.2 tests |
| alembic | 1.20.1 | — |
| opentelemetry-api / -sdk / -exporter-otlp-proto-http | 1.46.2 (checked 2026-12-25) | PyPI; SDK and exporter source read; tests |
| Jaeger (optional) | 2.23.0, image `jaegertracing/jaeger:2.23.0` | Docker Hub, GitHub releases |

Dev tools: pytest 9.2.0, pytest-asyncio 1.5.0, ruff 0.17.8, mypy 2.5.0, uv 0.11.32.

## APIs the plan depends on

**LangGraph 1.3.6**
- `from langgraph.graph import StateGraph, START, END`; `compile(checkpointer=...)`.
- `from langgraph.types import Send, interrupt, Command, Durability`.
- `Send(node, arg)` fans out; a reducer such as `Annotated[list, operator.add]` merges results.
- `interrupt(value)` pauses; `invoke(Command(resume=...), config)` continues.
- `invoke/ainvoke(..., durability=...)` with `Durability = Literal["sync", "async", "exit"]`. Polaris uses `"sync"` so a checkpoint is written before the next step starts.
- **On resume, the interrupted node runs again from its first line.** Checked by `tests/contract/test_langgraph_contract.py::test_interrupt_resume_reruns_node_from_the_top`. This is why Plan.md §4.4 / §14.1 require deterministic run IDs for Harness calls made from nodes.

**langgraph-checkpoint-postgres 3.3.0**
- `from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver`; `async with AsyncPostgresSaver.from_conn_string(url) as saver: await saver.setup()`.
- `setup()` creates the checkpoint tables. Polaris does not call it: migration 0012 makes the same ones, and `test_langgraph_finds_the_tables_it_would_make` fails if a new version of the package wants something else.
- By default the saver restores any class that a checkpoint names, with a warning. `workflow/graph.py` passes `JsonPlusSerializer(allowed_msgpack_modules=...)` with the few that a state may hold.
- A node that runs again gets its earlier `interrupt` answers by position, whatever it asks now. `workflow/runs.py::ask` therefore checks what an answer is about. Several open interrupts are answered with `Command(resume={interrupt_id: value})`; those left out are asked again.
- It uses psycopg 3, not asyncpg. When creating a connection by hand, the page requires `autocommit=True` and `row_factory=dict_row`. `from_conn_string` handles this.
- The URL must be a plain `postgresql://...` URL (see `Settings.libpq_database_url`).
- A graph interrupted with one saver instance resumes with a new one: `tests/integration/test_postgres_contract.py::test_checkpointer_survives_a_new_saver_instance`.

**MCP Python SDK 2.4.1**
- v2 renamed `FastMCP` to `MCPServer` (`from mcp.server.mcpserver import MCPServer`); constructor arguments after `name` are keyword-only; transport is chosen in `run(transport="stdio")`.
- Client: `from mcp import ClientSession, StdioServerParameters`, `from mcp.client.stdio import stdio_client`; `await session.initialize()`, `list_tools()`, `call_tool(name, args)`.
- Result fields are snake_case in v2: `result.is_error`, `result.structured_content`.
- v2 also has a high-level `mcp.Client`; Polaris uses `ClientSession` because T2.5 needs explicit control over tool listing and namespacing.
- Checked by `tests/contract/test_mcp_contract.py`.
- From the source (T2.5): `stdio_client` closes stdin, waits 2 s, then stops the process group (SIGTERM, 2 s, SIGKILL). It is shielded against anyio's cancellation but not against `task.cancel()`, so `ext/mcp_host` ends a connection with a `CancelScope`. If the server itself has died, its own children are not stopped, but their stdin is closed.
- `ClientSession` tells nobody that the connection has ended unless a request is waiting; `ext/mcp_host/connection.py` watches the read stream. A crash before and after the server acted raises the same `ConnectionClosedError`.
- `stdio_client` has no limit for the length of a line, and a line nested deeper than about 200 levels is dropped, so the request gets no answer.
- mcp-server-fetch 2026.12.18 (MIT; 2026.12.25 was the newest on PyPI on 2026-12-26, but only hours old) runs through `uvx`, in an environment of its own.

**pgvector 0.8.7**
- `CREATE EXTENSION vector`; column `vector(1024)`; `CREATE INDEX ... USING hnsw (e vector_cosine_ops)`; cosine distance operator `<=>`.
- HNSW indexes `vector` up to 2,000 dimensions (`halfvec` up to 4,000), so 1024-dim embeddings fit.
- Python: `pgvector.sqlalchemy.Vector` is available for SQLAlchemy models (used from T1.5/T2.1).
- Checked by `tests/integration/test_postgres_contract.py::test_pgvector_extension_and_hnsw_index`.

**openai 3.76.1 (T1.2)**
- Built on `httpx2`, not `httpx`. `AsyncOpenAI(..., max_retries=0, http_client=httpx2.AsyncClient(...))`.
- Streaming: `chat.completions.create(stream=True, stream_options={"include_usage": True})`; usage arrives in a last chunk with empty `choices`.
- Errors seen in tests: 429 → `RateLimitError` (header `retry-after` readable from `e.response.headers`); timeout → `APITimeoutError`; a connection dropped mid-stream → `APIConnectionError` raised while iterating.
- **respx does not intercept openai 3.x** (it patches `httpx`; a respx route was never called and the SDK raised `APIConnectionError`). Tests use `httpx2.MockTransport` instead.

**Provider endpoints (T1.2, checked 2026-12-24)**
- DeepSeek: base URL `https://api.deepseek.com`, key in `DEEPSEEK_API_KEY` (api-docs.deepseek.com).
- DashScope (Qwen): OpenAI-compatible base URLs are now workspace- and region-specific (`https://{WorkspaceId}.{region}.maas.aliyuncs.com/compatible-mode/v1`), key in `DASHSCOPE_API_KEY`, and each key works only in its own region. Polaris therefore requires `DASHSCOPE_BASE_URL` to be set.
- Model names are not defaulted for either provider (`POLARIS_QWEN_MODEL`, `POLARIS_DEEPSEEK_MODEL`).

**OpenTelemetry 1.46.2 (T1.9, checked 2026-12-25)**
- The GenAI conventions moved to their own repository, `open-telemetry/semantic-conventions-genai` (v0.1.0). Every `gen_ai.*` attribute there is still "Development"; only `error.type` is stable. Polaris uses the basic ones (`gen_ai.operation.name`, `.provider.name`, `.request.model`, `.request.stream`, `.usage.*`, `.response.finish_reasons`, `.tool.name`, `.agent.name`) and `polaris.*` for the rest. They are all in `observability/tracing.py`.
- `BatchSpanProcessor.shutdown()` waits up to 30 seconds and takes no limit, so `observability/export.py` waits for it in a thread of its own.
- `start_as_current_span` records the text of exceptions by default. Polaris switches that off.
- FastAPI 0.168 has telemetry of its own. With `FASTAPI_OTEL_AUTO_CONFIGURE=true` it exports request spans, metrics and logs with exception messages. `create_app` switches it off.

**Document parsing (T2.1, checked 2026-12-25 on PyPI)**

| Package | Version | Licence | Used for |
|---|---|---|---|
| pypdfium2 | 5.16.0 | BSD-3-Clause / Apache-2.0 | PDF text and bookmarks (Chrome's PDFium) |
| python-pptx | 1.0.2 | MIT | PPTX; last release 2024-08, reads with lxml |
| markdown-it-py | 4.4.0 | MIT | Markdown blocks with their line numbers |
| jieba | 0.42.1 | MIT | Chinese words; last release 2020-01, pure Python |
| python-multipart | 0.0.37 | Apache-2.0 | uploads (was already installed through `mcp`) |
| pyyaml | 6.0.5 | MIT | front matter of skills, only `safe_load` (T2.4; was already installed) |
| reportlab (tests only) | 5.2.0 | BSD | generated PDF files |

- jsonschema 4.26.0 (MIT), referencing 0.37.0 (MIT) and anyio 4.16.0 (MIT) are direct dependencies since T2.5; `mcp` had installed them already. jsonschema checks the arguments of MCP tools. With an empty `referencing.Registry` it never fetches a `$ref`.
- PyMuPDF was left out because of its AGPL licence.
- PDFium reports a wrong or missing password as error 4 and a damaged file as error 3. A word divided at the end of a line comes back with U+FFFE in place of the hyphen.
- python-pptx sets `resolve_entities=False`, so external entities are not read. It does not limit the size of what it unpacks; `rag/parsing.py` checks that first.
- `jieba.initialize()` writes its dictionary to the shared temporary directory and later loads it from there with `marshal`. `rag/terms.py` builds the dictionary itself instead.

**DashScope, called for real (T2.7, 2026-12-25, Beijing region)**
- `kimi-k3.1-pro` and `qwen4-max` work with the provider as it is: streaming, tool calls, two calls at once, usage in a last chunk without choices. A wrong model name gives a 404.
- Both think first by default. The text comes as `reasoning_content`, which Polaris ignores and does not send back; the next request works without it. It counts as output, also towards `max_tokens`: with a limit of 20 the answer is empty. The limit for a summary therefore has 4,000 tokens on top.
- `enable_thinking: false` turns it off for `kimi-k3.1-pro`, and `temperature: 0` is accepted. Polaris sends the first only if `POLARIS_QWEN_THINKING` is set, and the second only in the evaluations.
- `glm-5.4`, from the documentation of [DashScope](https://help.aliyun.com/zh/model-studio/glm) and [Z.ai](https://docs.z.ai/guides/capabilities/thinking-mode) on 2026-12-26, not called yet: it always thinks, and thoughts are billed as output. `temperature: 0` is allowed. It wants its earlier `reasoning_content` back, or results may get worse. Polaris does not send it, so this model is measured without it.
- A used-up free quota is a 403 for chat, but a 400 with the code `AllocationQuota.FreeTierOnly` for embeddings. Both count as `fatal`, not as a rejected text.

**Ollama (T2.8, measured 2026-12-25 with 0.40.25 on an M3 Max)**
- `qwen3-embedding:8b` returns 1024 dimensions when asked, of length 1, in the order of the texts, with token counts. A cold start takes 1 to 4 s, ten passages of 800 Chinese characters about 9 s. A query that arrives during such a batch waits for all of it, so Polaris sends two texts per request.
- `/v1/embeddings` loads the model with a context of 32,768 (10 GB) and silently cuts longer texts: 60,000 characters came back as a vector of the first 32,767 tokens. Polaris uses `/api/embed` with `truncate: false` and `num_ctx: 8192` (6.3 GB), which answers 400 instead. The vectors are the same.
- The [model card](https://huggingface.co/Qwen/Qwen3-Embedding-8B) wants `Instruct: ...\nQuery:` in front of queries, in English, and nothing in front of documents. With six invented questions the right passage was first either way; the distance to the best wrong one grew for four and shrank for two. Too few to measure the gain.
- `/v1/chat/completions` with `qwen3:8b`: streaming, usage, one tool call and the answer after it work with the provider as it is. Thoughts come as `reasoning`, which Polaris ignores. The model was loaded with a context of 32,768; the compatible API [cannot change it](https://docs.ollama.com/api/openai-compatibility).

**text-embedding-v4 (T2.1, checked 2026-12-25, never answered for real yet: no free quota left)**
- `POST {base}/embeddings` with `dimensions: 1024` and `encoding_format: "float"`. At most 10 texts per request.
- 8,192 tokens at most. Alibaba's pages differ on whether that is per text or per request, so a request stays below 7,000 by an estimate that is rather too high.

**servers/study_mcp (T2.9)**
- A project with its own `pyproject.toml` and `uv.lock`. It has the same ranges as Polaris for the packages that both use (mcp, psycopg, alembic, pydantic, pytest, ruff, mypy); update both together.
- SQLAlchemy is only there because Alembic needs it for the migrations. The queries use psycopg directly.
- MCP SDK 2.4.1: when an argument does not fit a tool's Pydantic field, the SDK's error quotes the value. The study server therefore checks its limits itself.

**servers/agenda_mcp (T6.1, checked 2026-12-26)**
- `httpx2` for the model and Gmail; `mcp` needs it anyway. Google's own client libraries are not used: it takes four kinds of requests.
- Gmail over its API with the scope `gmail.readonly`, not over IMAP: IMAP needs an app password or the scope for everything, so Google would not enforce that it only reads.
- `after:` and `before:` take seconds; a date there means [midnight in California](https://developers.google.com/workspace/gmail/api/guides/filtering).
- Without Personal mode, an app in the state "Testing" [has to sign in again every 7 days](https://developers.google.com/identity/protocols/oauth2#expiration).
- `deepseek-v4.1-flash-1017` at DashScope: `temperature: 0` and `enable_thinking: false` are accepted; about 700 tokens for a short mail.

**Docker sandbox (T2.6)**
- `python:3.12-slim` (3.12.16), pinned by the digest of its multi-platform index in `tools/sandbox.py`. To update it, take the digest from `docker buildx imagetools inspect python:3.12-slim` and run the integration tests.
- The `docker` command is used directly, not the Docker SDK for Python: no new dependency, and it finds Docker the same way as your shell does.
- The CLI copies `proxies` from `~/.docker/config.json` into every container as variables.
- GNU `timeout -s KILL` ends with 137, the same as the kernel's out-of-memory kill, so the sandbox also reads how often the kernel did that (`memory.events`, or `memory.oom_control` with cgroup v1) and the clock.

**The chat page (T7.1, checked 2026-12-27 on npm)**

| Package | Version | Licence | Used for |
|---|---|---|---|
| react, react-dom | 19.3.1 | MIT | the page |
| react-markdown | 10.1.0 | MIT | Markdown as React elements, without raw HTML |
| remark-gfm | 4.0.1 | MIT | tables, task lists, bare links |
| remark-cjk-friendly | 2.3.4 (2.3.6 was three days old) | MIT | bold text that ends with Chinese punctuation |
| remark-parse, unified | 11.0.0, 11.0.5 | MIT | finds where a bare link has to end; react-markdown has them too |
| vite, @vitejs/plugin-react | 8.4.6, 6.4.0 | MIT | build |
| typescript | 7.1.2 | Apache-2.0 | type check |
| vitest, jsdom, @testing-library/react | 5.1.2, 31.3.0, 16.3.3 | MIT | tests |

- `package.json` has exact versions, and `package-lock.json` those of everything below them. jsdom 31 needs Node 22.22.2 or newer.
- react-markdown leaves HTML out, but `web/src/markdown.tsx` also switches it off in the parser, so that it is shown as text. Indented code and link definitions are off too, as in `rag/citations.py`: the page and the server have to find the same marks.
- Code is not highlighted, to keep the dependencies few.

## Decisions made in T0.1

1. **psycopg 3 instead of asyncpg.** The LangGraph checkpointer requires psycopg 3. Using it for SQLAlchemy too (`postgresql+psycopg://`) means one PostgreSQL driver instead of two. Plan.md §3 listed asyncpg; this replaces it and adds no component.
2. **Integration tests use docker compose locally and service containers in CI, not testcontainers.** Same coverage with one less dependency. Plan.md T1.5 mentioned testcontainers; this replaces it.
3. **Only the dependencies the plan already names are declared.** Libraries for later tasks (jieba, PDF/PPTX parsing, Docker SDK, OpenTelemetry) are added in their own tasks, after checking their versions the same way.

## Decisions made in T1.2

1. **httpx2.MockTransport instead of respx** for HTTP-level tests, because respx cannot patch httpx2. No new dependency: httpx2 already comes with openai and is now declared explicitly.
2. **The SDK's built-in retries are off**; only the gateway retries, so a failure is never retried twice over.

## Sources

- https://pypi.org/project/langgraph-checkpoint-postgres/
- https://pypi.org/project/mcp/
- https://py.sdk.modelcontextprotocol.io/v2/migration/
- https://github.com/pgvector/pgvector
- https://docs.langchain.com/oss/python/langgraph/durable-execution
- https://reference.langchain.com/python/langgraph/types/Durability
- https://api-docs.deepseek.com/
- https://www.alibabacloud.com/help/en/model-studio/compatibility-of-openai-with-dashscope
- https://www.alibabacloud.com/help/en/model-studio/embedding
- https://help.aliyun.com/en/model-studio/embedding-interfaces-compatible-with-openai
