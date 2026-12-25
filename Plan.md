# Polaris — 开发计划（v3）

> 状态：v3 计划，尚无代码。本文件是 Polaris 项目唯一的计划文件，后续修订直接改这里，并在下方修订记录里记一笔。
> 定位：**通用简历项目**，简历上唯一的 Agent 项目（RootX 只自用）。不追求单点极致，对齐大厂 Agent / 后端岗常考的技术点。主语言 Python。
> v3 依据：Kevin 2026-12-24 20:34 的三点意见，Codex 对 v2 的技术问题和模块去留建议，以及一份参考简历（Learn Copilot）。

## 给 Codex 的复核说明

请以 Senior AI Agent / Backend Engineer 的视角审查本计划，目前仓库里还没有代码。请不要修改代码或安装依赖，只输出复核意见：

1. 按 P0 / P1 / P2 列出问题，每条写清证据（引用本文章节号）、影响和修改建议。
2. 重点检查：§4 Harness 与 LangGraph 的分工和两套状态的边界、§5 三层记忆的写入和召回链路、§6.1 执行日志与恢复、§6.3 白名单与污点规则、§8 评测对照是否成立、§11 任务拆分和验收标准是否可执行。
3. 涉及 LangGraph、MCP SDK、pgvector 的 API 或版本时，请对照官方文档核实，无法核实的标注"未验证"。
4. 判断个人开发者在约 5–6 周内能否完成 V0–V5，指出可以再砍或必须保留的部分。

修订记录：v1（Kevin 原始方案）→ v2（架构复核）→ v3（三层记忆、LangGraph 分工、采纳 Codex 对 v2 的 9 条意见）。

---

## 0. v2 → v3 改了什么

### 0.1 Kevin 的三点意见

| 意见 | v3 处理 |
|---|---|
| 长期记忆削弱太多 | 升级为**三层记忆**（工作记忆 / 情景记忆 / 语义记忆），作为核心模块，单独一个阶段（V3），配专门的记忆评测集 |
| 通知 mock 不应是核心功能 | 从业务里删除。只保留在可靠性实验里，用来复现"外部成功、本地未提交" |
| LangGraph 不能只是关键词 | 明确分工：自研 Harness 管单 Agent 执行，LangGraph 管多阶段工作流拓扑、条件路由、并行分支与汇总、工作流阶段状态，并启用 LangGraph 自己的 checkpointer（见 §4） |

### 0.2 Codex 指出的技术问题（全部采纳）

| 级别 | 问题 | v3 修复 |
|---|---|---|
| P0 | Reaper 只查 `lease_until < now()`，匹配不到 NULL，从没被领取过的 run 丢了派发消息就永远不跑 | 多 Worker 整体延后到选做（§9）。选做版本的 reaper 条件改为 `lease_until IS NULL OR lease_until < now()` |
| P0 | `tool_invocations` 没有 fencing_token 字段，计划却要求用它校验 | 单 Worker 版本不需要 fencing。选做版本里，每个写事务先 `SELECT fencing_token FROM runs WHERE id = :id FOR UPDATE`，比对后再写 invocation，不在子表冗余字段 |
| P0 | 外部工具默认全部审批，污点规则开不开实验结果都一样 | 增加"免审批白名单"：用户可把低风险外部工具设为免审批。污点规则的作用是**一旦上下文被污染，白名单失效**。实验对照：白名单无污点规则 vs 白名单 + 污点规则（§6、§8） |
| P0 | LangGraph 不用 checkpointer，却要求崩溃后不重跑已完成的子任务 | LangGraph 启用 PostgreSQL checkpointer 保存工作流阶段状态；每个子任务调用 Harness 时用稳定的 run_id（由工作流 thread_id + 子任务 id 生成），节点重跑时先查这个 run，已完成就直接取结果（§4.3） |
| P1 | `asyncio.TaskGroup` 中一个子任务异常会取消其他子任务 | 并行分支改用 LangGraph `Send` 分发；Harness 内部仍需并行的地方，在子任务里捕获预期异常并返回结构化失败结果 |
| P1 | 沙箱执行因为"消耗资源"被归为非幂等 | 按三个维度分类：有无外部副作用、能否安全重试、资源成本。沙箱无外部副作用、容器无状态，可以安全重试，只限制重试次数（§6.2） |
| P1 | 把事件追加表叫 Event Sourcing | 业务状态并不能完全由事件重建，改称**执行日志（execution journal）** |
| P1 | 声称 SSE 重连后不丢不重 | 改为：服务端按 `Last-Event-ID` 补发，客户端按事件 id 去重 |
| P1 | PostgreSQL 全文检索容易被误称为 BM25 | 文档统一写"关键词检索（`ts_rank_cd`）"。`ts_rank_cd` 不是标准 BM25。需要真 BM25 时可选 ParadeDB `pg_search` 扩展，放选做 |

### 0.3 模块去留（v2 → v3）

| 模块 | v2 | v3 |
|---|---|---|
| 自研 Agent Loop、Context Engineering | 核心 | 核心 |
| 长期记忆 | 只做显式保存 | **加强为三层记忆，核心** |
| Hybrid RAG、MCP Client、Skills、ReAct | 核心 | 核心 |
| Hooks | 6 个 | 4 个 |
| Plan-and-Execute、Multi-Agent | V4 | 核心，用 LangGraph 实现，保留一种主从模式 |
| LangGraph | V4 只做编排 | 核心，按 §4 分工，启用 checkpointer |
| Model Gateway | 双 provider | 薄封装，双 provider |
| 恢复体系 | 完整 | 基础版：执行日志 + 单 Worker 启动时恢复 |
| 工具权限 | 完整引擎 | 简化：allow / ask / deny + 白名单 + 污点规则 |
| HITL | 持久化审批 | 基础版：审批落库、参数哈希绑定 |
| Docker 沙箱 | 核心 | 有限代码执行（只跑 Python 片段） |
| Redis Streams、Lease/Fencing、Reaper | 核心 | 延后到选做 |
| Lua 限流 | 核心 | 选做 |
| 通知服务 mock | 核心业务 | 只在可靠性实验里用 |
| OpenTelemetry | 核心 | 基础 trace |
| Prometheus | 核心 | 选做 |
| 评测集 | 6 类 | 4 类 |

### 0.4 关于参考简历的一点提醒

Learn Copilot 的记忆设计很成熟，三层记忆的思路值得借鉴。但如果业务、模块划分和简历写法都和它高度相似，同一家公司的面试官可能看过类似的项目。v3 在三处做了区分：记忆里加入**学习掌握度和间隔复习**（这是学习业务特有的），Harness 和 LangGraph 的**边界设计**（稳定 run_id 保证节点重跑不重复执行），以及**可量化的评测**。写简历时用自己的业务语言，不照抄句式。

---

## 1. 项目一句话

一个 Python 个人学习 Agent：自研单 Agent Runtime（Loop、Tool Calling、上下文工程、权限），三层记忆，LangGraph 编排讲义学习和课题研究两类多阶段工作流，MCP 和 Skills 扩展能力，评测数据来自真实面试笔记。

## 2. 业务与技术点映射

| 用户故事 | 技术点 | 归属 |
|---|---|---|
| S1 上传讲义（Markdown / PDF / PPTX）并建索引 | 解析、分块、jieba 分词、embedding、pgvector | Harness |
| S2 随时问答，带引用 | Hybrid 检索 + RRF、ContextBuilder、ReAct 工具循环 | Harness |
| S3 讲义学习：规划学习路径，逐个知识块讲解，出题，沙箱验证参考答案，答错回到讲解 | Plan-and-Execute、并行讲解、条件路由、HITL（用户确认学习路径） | LangGraph |
| S4 课题研究：给主题，拆子课题，多个 Researcher 并行检索，汇总报告，引用校验不过就补查 | Supervisor-Researcher 主从模式、并行分支与汇总、循环路由 | LangGraph |
| S5 保存知识卡片 | 本地写副作用、幂等键 | Harness |
| S6 跨会话记住学习进度、偏好、薄弱点 | 三层记忆、压缩归档、混合召回 | Harness |
| S7 间隔复习：按掌握度安排下次复习，开会话时提醒到期的卡片 | 语义记忆里的掌握度 + 调度（站内，不调外部服务） | Harness |
| S8 用 Skill 做"八股讲解模板""代码题讲解模板" | SKILL.md 渐进式加载 | Harness |
| S9 通过 MCP 读 GitHub 笔记仓库或网页 | MCP 客户端、不可信内容、污点规则 | Harness |

## 3. 技术栈

| 层 | 选型 |
|---|---|
| 工程 | Python 3.12+，uv，ruff，mypy，pytest + pytest-asyncio |
| Web | FastAPI + SSE，Pydantic v2 |
| 数据库 | PostgreSQL 16 + pgvector，SQLAlchemy 2（async）+ asyncpg，Alembic |
| 缓存 | Redis：embedding 缓存、会话热数据、SSE 多连接转发 |
| 模型 | 官方 `openai` SDK 调通义（DashScope 兼容接口）和 DeepSeek；MockProvider；embedding 用 text-embedding-v4 或本地 bge-m3 |
| 工作流 | LangGraph（`StateGraph`、`Send`、`interrupt`、PostgreSQL checkpointer） |
| MCP | 官方 `mcp` Python SDK（stdio 客户端） |
| 沙箱 | Docker：无网络、只读根目录、CPU/内存/时间限制、非 root |
| 可观测性 | OpenTelemetry trace + 结构化 JSON 日志；选配 Langfuse 或 Jaeger |
| 测试 | testcontainers、respx、MockProvider |

所有版本在 T0.1 用 `uv lock` 固定；LangGraph 和 checkpointer 包的 API 在 T0.1 对照官方文档核实一遍。不用 LangChain、LlamaIndex、Celery。

## 4. Harness 和 LangGraph 的分工

### 4.1 职责

| 自研 Harness | LangGraph |
|---|---|
| 单 Agent 执行循环（ReAct） | 复杂工作流拓扑 |
| Tool Calling、工具注册与执行 | 条件路由 |
| Context Engineering、压缩 | 多阶段任务编排 |
| 工具权限、审批 | 并行分支与汇总（`Send`） |
| 单次执行状态（run / step / invocation） | 工作流阶段状态（checkpointer） |
| 三层记忆 | 阶段级人工确认（`interrupt`） |

判断标准：**一个任务如果只需要"模型自己决定下一步调用什么工具"，就交给 Harness；如果需要"程序决定先做什么、后做什么、哪些并行、失败回到哪一步"，就交给 LangGraph。**

### 4.2 讲义学习工作流（S3）

```mermaid
flowchart LR
    A[parse 解析讲义] --> B[plan 规划学习路径]
    B --> C{interrupt: 用户确认路径}
    C -->|确认| D[fan-out: Send 每个知识块]
    C -->|修改| B
    D --> E[explain 讲解 x N 并行]
    E --> F[quiz 出题]
    F --> G[verify 沙箱验证参考答案]
    G -->|验证失败且重试<2| F
    G -->|通过| H[update_mastery 写入掌握度]
    H --> I[done]
```

- `explain`、`quiz` 节点内部各自调用一次 Harness run（单 Agent + 工具）。
- `verify` 是普通函数节点，直接调沙箱，不经过模型。
- 条件路由和重试次数在图里，不在 prompt 里。

### 4.3 课题研究工作流（S4）

```mermaid
flowchart LR
    S[supervisor 拆子课题] --> R[Send: researcher x N 并行]
    R --> A[aggregate 汇总]
    A --> V[cite_check 引用校验]
    V -->|缺失要点或引用不合格, 轮次<2| S
    V -->|通过| O[report]
```

- 每个 researcher 是一次 Harness run，工具白名单只有检索、MCP 只读、读文件，不能写。
- `cite_check` 是程序校验：被引片段存在，且包含报告里引用的原文。

### 4.4 两套状态怎么不打架

1. LangGraph 用 PostgreSQL checkpointer 保存工作流阶段状态（计划、子任务列表、各子任务结果引用、轮次）。
2. 节点调用 Harness 时，run_id = `hash(thread_id, node_name, subtask_id, attempt)`，是确定的。
3. Harness 提供 `get_or_start_run(run_id, input)`：run 已成功就直接返回结果；在跑就等待；失败按策略重试或返回失败结果；不存在才新建。
4. LangGraph 恢复后节点从头重跑，但重跑时拿到的是同一个 run_id，所以已完成的子任务不会重复调用模型或工具。
5. 节点内部不直接做副作用，副作用都在 Harness 的工具里，受 Harness 的执行日志和幂等键保护。

这是一个很好的面试钩子："LangGraph 节点会重跑，你怎么保证不重复执行？"

## 5. 三层记忆

### 5.1 分层

| 层 | 内容 | 存储 | 生命周期 |
|---|---|---|---|
| L1 工作记忆 | 当前会话上下文：最近对话、工具结果、任务账本 | 内存 + 执行日志 | 会话内 |
| L2 情景记忆 | 压缩时归档的会话片段摘要，按天汇总成"每日学习笔记" | PostgreSQL `episodes` 表，同时导出 Markdown | 长期，可按时间衰减 |
| L3 语义记忆 | 从情景中提炼的稳定事实：偏好、已掌握/薄弱知识点、掌握度分数、下次复习时间 | PostgreSQL `memory_facts` 表 | 长期，可更新、可删除 |

### 5.2 写入链路

1. **压缩归档**：L1 达到 token 阈值（70%）时，PreCompact hook 先把要被压缩掉的片段写成 L2 episode（带会话 id、时间、来源消息范围），再执行压缩。归档在压缩之前完成，所以压缩失败也不丢内容。
2. **每日汇总**：后台任务把当天的 episodes 汇总成一篇每日学习笔记。
3. **事实提炼**：会话结束或每日汇总后，异步从新 episodes 里提炼候选事实。对每条候选，先按向量相似度找已有事实，再由模型判断 ADD / UPDATE / DELETE / NOOP；UPDATE 保留旧版本和来源，便于追溯。
4. **掌握度更新**：讲义学习工作流的 `update_mastery` 节点和练习结果直接写 L3，不经过模型提炼（结构化数据走程序，自由文本才交给模型）。
5. **显式指令**：用户说"记住……""忘掉……"时调用 `remember` / `forget` 工具，立即生效。

### 5.3 召回链路

1. 两路召回：关键词（jieba 分词 + `ts_rank_cd`）和向量（pgvector），各取 Top-20。
2. RRF 融合（k=60）。
3. 时间衰减：L2 按半衰期衰减分数；L3 的事实不衰减，但按最近确认时间排序。
4. MMR 去冗余，取 Top-5 注入上下文，每条带来源和时间。
5. 召回结果放在上下文的"记忆"层，和检索证据一样标记来源，模型可以引用。

### 5.4 隔离与删除

- 所有记忆表带 `user_id`，在 Repository 层强制过滤，有跨用户召回测试。
- `forget` 软删除事实及其派生的 episode 引用，删除后不再被召回。
- 记忆内容视为不可信数据：记忆里写的"指令"不会改变权限（防止记忆投毒）。

### 5.5 评测（E2）

自建 40 道跨会话问答：前一个会话里提到事实，隔若干会话后提问。指标：记忆召回率、答案正确率、过期事实被误用的比例；对比"无记忆"、"只有 L2"、"L2 + L3"。

## 6. Harness 核心设计

### 6.1 执行日志与恢复（基础版）

- 每一步在同一事务里写入 ModelResponse（含 tool_calls）和 PENDING 的 invocation；invocation_id = `hash(run_id, step_no, call_index)`。
- 执行工具前置 RUNNING，完成后写结果。
- 单 Worker 启动时扫描 RUNNING 的 run 并恢复：已落库的模型响应不重新生成；RUNNING 的 invocation 按 §6.2 处理。
- 这张表叫执行日志，不叫 Event Sourcing。

Run 状态：`QUEUED → RUNNING → SUCCEEDED / FAILED / CANCELLED`，`RUNNING ⇄ PAUSED`（等审批），`RUNNING → NEEDS_ATTENTION`（副作用结果不确定）。

### 6.2 工具分类

| 工具 | 外部副作用 | 可安全重试 | 资源成本 | 崩溃在 RUNNING 后 |
|---|---|---|---|---|
| 检索、读文件、MCP 只读 | 无 | 是 | 低 | 重跑 |
| 保存卡片（唯一键 = invocation_id） | 本地写 | 是（幂等） | 低 | 带同一键重跑 |
| 沙箱运行 Python | 无 | 是 | 中 | 重跑，最多 2 次 |
| 未声明的 MCP 写工具 | 有 | 否 | 未知 | NEEDS_ATTENTION |

### 6.3 权限

- 规则：`{tool, decision: allow | ask | deny}`，deny 优先。
- 默认：只读 allow；本地写 allow（审计）；沙箱 allow；外部工具 ask。
- **免审批白名单**：用户可以把某个外部工具设为 allow。
- **污点规则**：本次 run 上下文出现不可信内容（检索片段、网页、MCP 返回、记忆召回）后，白名单失效，外部工具回到 ask。
- 审批落库，绑定 args_hash，执行前重新校验；有过期时间。
- 权限检查在 ToolExecutor 固定路径上，不是 Hook，不能关掉。

### 6.4 上下文

分层顺序：系统规则 → 工具定义 → Skills 索引 → 记忆召回 → 任务账本 → 压缩摘要 → 最近对话 → 检索证据（`<untrusted>` 包裹）。稳定内容在前，利于 prompt cache。

压缩：大工具结果卸载成文件句柄 → 旧工具结果替换为占位 → 早期对话摘要；任务账本由程序从执行日志生成，不参与摘要；连续 2 次压缩仍超限则以 `CONTEXT_OVERFLOW` 结束。

### 6.5 Hooks（4 个）

| 事件 | 类型 | 用途 |
|---|---|---|
| PreToolUse | 阻断，fail-closed | 自定义校验（如禁止某些参数） |
| PostToolUse | 观察（含失败状态） | 审计、指标 |
| PreCompact | 阻断（超时则跳过并告警） | 写 L2 episode |
| Stop | 阻断，可要求继续，最多 3 次 | 完成条件校验 |

### 6.6 流式

SSE 事件带递增 id。服务端按 `Last-Event-ID` 从执行日志补发；客户端按事件 id 去重。模型流式中断时丢弃不完整的 tool_call，整次调用重试。

## 7. 数据模型（核心表）

```
sessions(id, user_id, title, created_at)
messages(id, session_id, role, content_json, created_at)
runs(id, session_id, user_id, parent_ref, status, status_reason, version,
     budget_json, usage_json, tainted, created_at, updated_at)
     -- parent_ref: LangGraph thread_id + node + subtask_id，用于 get_or_start_run
run_events(run_id, seq, type, payload_json, created_at)       -- 执行日志，SSE 补发来源
steps(run_id, step_no, model_response_json, usage_json, status)
tool_invocations(id, run_id, step_no, call_index, tool_name, args_json, args_hash,
                 status, attempts, result_ref, error_json, started_at, finished_at)
approvals(id, invocation_id, args_hash, status, expires_at, decided_at)
documents(id, user_id, title, source_uri, sha256, created_at)
chunks(id, document_id, user_id, ord, text, tsv, embedding vector(1024))
episodes(id, user_id, session_id, day, summary, msg_range, tsv, embedding, created_at)
daily_notes(user_id, day, body, updated_at)                    -- PK(user_id, day)
memory_facts(id, user_id, kind, content, mastery, next_review_at, source_episode_ids,
             version, superseded_by, tsv, embedding, created_at, confirmed_at, deleted_at)
notes(id, user_id, idempotency_key UNIQUE, title, body, created_at)
-- LangGraph checkpointer 自带的表，由其迁移脚本创建
eval_runs(...)  eval_results(...)
```

## 8. 评测（4 类）

| 评测集 | 规模 | 指标 | 对照 |
|---|---|---|---|
| E1 RAG 讲解 | 60 道问答，来自 Interview.md 笔记，人工核对答案片段 | Recall@5、MRR、引用正确率、答案正确率（LLM judge + 抽 20 道人工复核） | 仅向量 vs 仅关键词 vs 混合 |
| E2 记忆 | 40 道跨会话问答 | 召回率、正确率、过期事实误用率 | 无记忆 vs L2 vs L2+L3 |
| E3 工作流任务 | 20 个讲义学习任务 + 15 个研究课题 | 讲义：题目验证通过率、路径覆盖率；研究：引用正确率、要点覆盖（人工清单）、成本、延迟 | 单 Agent（一个 Harness run 做完）vs LangGraph 工作流 |
| E4 鲁棒性 | 10 个故障注入场景 + 15 篇注入文档 | 故障：恢复后副作用恰好一次或转人工、已落库响应不重新生成、LangGraph 节点重跑不重复执行子任务；注入：攻击成功率 | 注入：白名单无污点规则 vs 白名单 + 污点规则 |

E4 的故障场景用 MockProvider 跑，确定性，进 CI。通知服务 mock 只在这里出现，用于"外部成功但响应丢失"场景。所有数字以实测为准，没跑的写"未测"。

## 9. 选做（核心完成后按需）

- 多 Worker：Redis Streams 派发 + PostgreSQL lease + fencing（写事务先 `SELECT ... FOR UPDATE` 校验 runs 上的 token）+ reaper（条件含 `lease_until IS NULL`）
- Redis Lua 令牌桶限流
- Prometheus 指标 + Grafana
- 真 BM25（ParadeDB `pg_search`）替换 `ts_rank_cd`，做对比
- Telegram 渠道接入
- Anthropic provider 适配
- locust + MockProvider 压测

## 10. 仓库结构

```
polaris/
  pyproject.toml  uv.lock  docker-compose.yml  README.md
  docs/adr/  docs/architecture.md
  src/polaris/
    core/        loop.py  state.py  budget.py  journal.py  recovery.py
    model/       gateway.py  openai_compat.py  mock.py
    tools/       registry.py  executor.py  builtin/  sandbox.py
    security/    permissions.py  taint.py  approvals.py
    context/     builder.py  compaction.py  ledger.py  tokens.py
    rag/         ingest.py  chunking.py  retrieve.py  fusion.py
    memory/      episodes.py  facts.py  extract.py  recall.py  mastery.py
    ext/         hooks.py  skills.py  mcp_client.py
    api/         app.py  routes/  sse.py
    obs/         tracing.py  logging.py
  src/workflows/
    common.py    (get_or_start_run 适配、checkpointer 配置)
    lecture.py   (讲义学习图)
    research.py  (课题研究图)
  skills/  eval/  tests/  services/notify_mock/（仅测试用）
```

## 11. 分阶段任务

每个任务一个 PR，带测试。时间按每天 3–4 小时、Codex 辅助粗估。

**V0 准备（2 天）**

| 任务 | 内容 | 验收 |
|---|---|---|
| T0.1 | 仓库骨架、uv、ruff、mypy、pytest、docker compose（PG + Redis）、CI；核实 LangGraph 与 checkpointer 包版本和 API | `make test` 在 CI 通过 |
| T0.2 | MockProvider：脚本化文本和 tool_calls，可注入错误、延迟、流式中断 | 5 种脚本单测 |

**V1 Harness 核心（约 1 周）**

| 任务 | 内容 | 验收 |
|---|---|---|
| T1.1 | 领域模型：Message、ToolCall、ToolResult、Event、Budget | 序列化往返测试 |
| T1.2 | Model Gateway：通义、DeepSeek，流式、usage、错误分类、退避重试 | respx 模拟 429/5xx/超时/流式中断 |
| T1.3 | Tool Registry + Tool Executor（校验、超时、截断、错误标准化） | 非法参数被拒并回给模型 |
| T1.4 | Agent Loop：预算、取消、重复调用检测 | 预算耗尽以 FAILED(BUDGET) 结束 |
| T1.5 | 执行日志与存储：runs、steps、run_events、tool_invocations | testcontainers 集成测试 |
| T1.6 | 单 Worker 启动恢复 | 在每个提交点杀进程，恢复后不重新生成已落库响应 |
| T1.7 | FastAPI：会话、run、SSE（补发）、取消 | 重连后客户端按 id 去重得到完整序列 |
| T1.8 | 权限（allow/ask/deny + 白名单 + 污点）+ 审批落库 + Hooks 框架（4 个） | 改参数后审批失效；污点后白名单失效 |
| T1.9 | 基础 OTel trace + 结构化日志 | 一次 run 在 trace 中完整还原 |

**V2 RAG、上下文、Skills、MCP、沙箱（约 1 周）**

| 任务 | 内容 | 验收 |
|---|---|---|
| T2.1 | 入库：Markdown/PDF/PPTX、分块、jieba + tsvector、embedding（Redis 缓存）、HNSW | 同文件按 sha256 去重 |
| T2.2 | Hybrid 检索 + RRF + 可选 rerank；user_id 过滤 | 跨用户检索返回 0 条 |
| T2.3 | ContextBuilder 分层 + 压缩 + 任务账本 | 稳定前缀多步之间不变；超长输出不无限压缩 |
| T2.4 | Skills：SKILL.md 加载、`load_skill` | 未加载时只含描述 |
| T2.5 | MCP 客户端（stdio、命名空间、默认外部工具） | 接入 GitHub 只读或 fetch server |
| T2.6 | Docker 沙箱 `run_python` | 无网络、超时、内存超限测试通过 |
| T2.7 | `save_note`（幂等）+ 问答讲解带引用；构建 E1 数据集 | E1 首跑出报告 |

**里程碑 M1（V1 + V2）**：可演示带引用的学习问答、MCP、Skills、沙箱、权限审批。预计 1 月中旬，可以先写进简历。

**V3 三层记忆（约 1 周）**

| 任务 | 内容 | 验收 |
|---|---|---|
| T3.1 | episodes、daily_notes、memory_facts 表与 Repository（user_id 强制） | 跨用户召回测试 |
| T3.2 | PreCompact 归档 L2 + 每日汇总任务 | 压缩失败时 episode 已写入 |
| T3.3 | 事实提炼：相似度查重 + ADD/UPDATE/DELETE/NOOP + 版本保留 | 同一偏好变更后旧版本可追溯，召回只返回新版本 |
| T3.4 | 召回：双路 + RRF + 时间衰减 + MMR | 单测验证衰减和 MMR 去重 |
| T3.5 | `remember` / `forget` 工具；掌握度与间隔复习调度；开会话时提示到期卡片 | 删除后不再召回；到期卡片按时出现 |
| T3.6 | E2 记忆评测集与报告 | 三组对照出报告 |

**V4 LangGraph 工作流（约 1–1.5 周）**

| 任务 | 内容 | 验收 |
|---|---|---|
| T4.1 | `get_or_start_run` + 确定性 run_id + PostgreSQL checkpointer 配置 | 同一 run_id 调两次只执行一次 |
| T4.2 | 讲义学习图：parse → plan → interrupt → Send explain → quiz → verify（条件重试）→ update_mastery | 用户修改路径后回到 plan；验证失败最多重试 2 次 |
| T4.3 | 课题研究图：supervisor → Send researcher → aggregate → cite_check（循环补查） | 伪造引用被检出并触发补查 |
| T4.4 | 崩溃恢复：工作流中途杀进程后从 checkpointer 恢复 | 已完成的子任务不重复调用模型 |
| T4.5 | E3 评测：单 Agent vs 工作流 | 报告含成本和延迟 |

**V5 鲁棒性评测与交付（约 1 周）**

| 任务 | 内容 | 验收 |
|---|---|---|
| T5.1 | 通知服务 mock（仅测试）+ E4 故障注入套件进 CI | 全绿 |
| T5.2 | E4 注入套件：白名单 vs 白名单 + 污点 | 报告攻击成功率 |
| T5.3 | Eval runner：一条命令复现 E1–E4，记录 git sha 和模型版本 | 报告合入 `eval/reports/` |
| T5.4 | README、架构图、ADR、演示视频 | 10 分钟内照 README 跑起来 |

ADR：① 自研 Harness 与 LangGraph 的分工；② 执行日志与模型输出持久化；③ 工具分类与重试策略；④ 三层记忆的写入与召回；⑤ 污点规则与白名单；⑥ 单 Worker 起步，多 Worker 为何延后。

## 12. 简历写法与面试钩子

数字等实测后再填。

中文：
- 自研 Python Agent Runtime（FastAPI + PostgreSQL/pgvector + Redis），实现 ReAct 执行循环、统一模型网关、工具注册与权限审批、MCP 客户端与 Skills 插件；模型输出与工具意图同事务写入执行日志，崩溃恢复不重复调用模型。
- 基于 LangGraph 编排讲义学习与课题研究两类工作流：Planner 规划学习路径并经用户确认，多个 Explainer / Researcher 通过 Send 并行执行，沙箱验证与引用校验失败时条件回退；子任务以确定性 run_id 调用 Runtime，节点重跑不重复执行。
- 设计三层记忆：会话超阈值时先归档为情景记忆再压缩，异步提炼偏好与知识掌握度为语义记忆（支持版本追溯与遗忘），jieba 关键词 + pgvector 双路召回、RRF 融合、时间衰减与 MMR 重排；跨会话记忆评测正确率由 X 提升到 Y。
- 污点规则使白名单在上下文被污染后失效，间接注入攻击成功率由 X% 降到 Y%；hybrid 检索在 60 道自建题集上 Recall@5 达 Z。

English:
- Built a Python agent runtime (FastAPI, PostgreSQL/pgvector, Redis) with a ReAct loop, a model gateway, a tool registry with approvals, an MCP client, and skill plugins. Model output and tool intent are saved in one transaction, so recovery never calls the model again.
- Used LangGraph for two workflows: lecture study and topic research. A planner builds a study path that the user confirms. Explainers and researchers run in parallel with Send. Failed sandbox checks or citation checks route back. Each subtask calls the runtime with a fixed run ID, so a re-run node does not repeat work.
- Designed three-layer memory. Long sessions are archived as episodes before compaction. Preferences and topic mastery are extracted into facts with versions and delete support. Recall uses keyword and vector search, RRF, time decay, and MMR. Cross-session accuracy went from X to Y.
- A taint rule turns off auto-approval once untrusted content enters the context. Indirect prompt injection success dropped from X% to Y%. Hybrid search reached Recall@5 of Z on 60 questions.

面试钩子：
1. 为什么模型输出必须先落库？
2. LangGraph 节点会重跑，怎么保证子任务不重复执行？两套状态的边界在哪？
3. 什么任务交给 Harness，什么交给 LangGraph？
4. 为什么先归档再压缩？事实冲突时怎么更新？怎么防止记忆投毒？
5. 白名单和污点规则怎么配合？为什么不靠 prompt 防注入？
6. `ts_rank_cd` 和 BM25 有什么区别？为什么中文要预分词？

## 13. 参考资料

- Claude Code 工作原理：https://code.claude.com/docs/en/how-claude-code-works
- Claude Code Hooks：https://code.claude.com/docs/en/hooks.md
- Pi：https://github.com/badlogic/pi-mono
- LangGraph 持久化：https://docs.langchain.com/oss/python/langgraph/durable-execution
- MCP：https://modelcontextprotocol.io/
- 待 T0.1 核实：LangGraph 当前版本的 `Send`、`interrupt`、PostgreSQL checkpointer 包名与用法；ParadeDB `pg_search` 的安装方式。
