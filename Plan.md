# Polaris — 开发计划（v3.3）

> 状态：v3.3，**已复核，可以按此开发**（Sonnet 5.6 high，2026-12-25，结论为"修改后通过"；3 条 P0、6 条 P1 和 P2 意见都已改入本文，修改后没有再复核一轮）。v3.2 中"复核通过前不开始 T2.5 及之后"的限制解除。v3.1 的架构（Codex 复核有条件通过，2026-12-24）仍冻结：Agent Loop、执行日志、权限、三层记忆和 LangGraph 分工都不变。v3.2 把项目改成"通用底座 + 能力插件"，v3.3 补齐这个方向落地时缺的约定。§14 是工程约束，与前文冲突时以 §14 为准；§15 是扩展边界和插件接入约定。本文件是 Polaris 唯一的计划文件，后续修订直接改这里并在修订记录里记一笔。
> 定位：**通用 Agent 底座 + 能力插件**，架构思路参考 Claude Code：核心只管 agent 循环、上下文和权限，业务能力从外面接进来。首个插件是个人学习；以后做的其他 agent 项目，按 §15.3 提炼成 MCP server 接入。这是简历上唯一的 Agent 项目（RootX 只自用），对齐大厂 Agent / 后端岗常考的技术点。主语言 Python。
> v3 依据：Kevin 2026-12-24 20:34 的三点意见，Codex 对 v2 的技术问题和模块去留建议，以及一份参考简历（Learn Copilot）。

## 修订记录

- v1：Kevin 原始方案。
- v2：架构复核。
- v3：三层记忆、LangGraph 分工，采纳 Codex 对 v2 的 9 条意见。
- v3.1：Codex 复核有条件通过，冻结架构，补充 §14 七条工程约束。
- v3.1.1：T0.1 后数据库驱动改为 psycopg 3，集成测试改用 compose / CI 服务容器；T1.2 后 HTTP 测试改用 httpx2.MockTransport；T1.5 之后的表结构微调见 §7。
- v3.2（2026-12-25）：定位为通用底座 + 能力插件；掌握度、答题记录和复习调度拆成 study MCP server；讲义学习图移入学习能力包；MCP 客户端升级为按配置加载的 MCP Host；新增 Ollama provider；自动提醒到期复习移到选做。
- v3.3（2026-12-25，Kevin 确认按底座 + MCP 插件的方向开发）：
  - 新增 §15.3 到 §15.5：怎么把别的 agent 项目提炼成 MCP server，以及每个 server 要遵守的约定。
  - study MCP 从 V3 提前到 V2（原 T3.7，现 T2.9），M1 就能演示"底座 + 自己的插件"。新增 `record_review`，不经过讲义工作流也能记录复习结果。
  - 修正 v3.2 走不通的地方：工具清单锁定（§15.4）；程序节点怎么写执行日志、怎么重试（§14.8）；崩溃恢复时保持原来的工具范围（§14.8）；用户身份由底座传入（§14.4）；study MCP 的写入算本地写，不会每答一题就弹一次审批（§14.4）。
  - 不改动已合并代码的结构。T2.5 要扩展权限判断、规则接口和执行器的错误类型，T4.1 给 `runs` 增加一列 `profile`。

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

一个 Python 通用 Agent 底座：自研单 Agent Runtime（Loop、Tool Calling、上下文工程、权限），三层记忆，LangGraph 工作流机制（自带课题研究工作流），按配置加载的 MCP Host 和 Skills。首个能力插件是个人学习：study MCP server（掌握度、答题记录、间隔复习）、讲解模板 Skills 和讲义学习工作流。以后的 agent 项目提炼成 MCP server 后，改配置就能接入。评测数据来自真实面试笔记。

## 2. 业务与技术点映射

| 用户故事 | 技术点 | 归属（v3.2） |
|---|---|---|
| S1 上传讲义（Markdown / PDF / PPTX）并建索引 | 解析、分块、jieba 分词、embedding、pgvector | Harness |
| S2 随时问答，带引用 | Hybrid 检索 + RRF、ContextBuilder、ReAct 工具循环 | Harness |
| S3 讲义学习：规划学习路径，逐个知识块讲解，出题，沙箱验证参考答案，答错回到讲解 | Plan-and-Execute、并行讲解、条件路由、HITL（用户确认学习路径） | 学习能力包（LangGraph，跑在底座进程内） |
| S4 课题研究：给主题，拆子课题，多个 Researcher 并行检索，汇总报告，引用校验不过就补查 | Supervisor-Researcher 主从模式、并行分支与汇总、循环路由 | 底座自带工作流（LangGraph） |
| S5 保存知识卡片 | 本地写副作用、幂等键 | Harness |
| S6 跨会话记住偏好、薄弱点 | 三层记忆、压缩归档、混合召回 | Harness |
| S7 间隔复习：按掌握度安排下次复习，用户问"今天复习什么"时列出到期的知识点，复习后在对话里记录结果（开会话自动提醒移到 §9 选做） | 掌握度 + 调度，跨进程幂等写入 | study MCP |
| S8 用 Skill 做"八股讲解模板""代码题讲解模板" | SKILL.md 渐进式加载 | Harness |
| S9 通过 MCP 读 GitHub 笔记仓库或网页 | MCP 客户端、不可信内容、污点规则 | Harness |

## 3. 技术栈

| 层 | 选型 |
|---|---|
| 工程 | Python 3.12+，uv，ruff，mypy，pytest + pytest-asyncio |
| Web | FastAPI + SSE，Pydantic v2 |
| 数据库 | PostgreSQL 16 + pgvector，SQLAlchemy 2（async）+ psycopg 3，Alembic |
| 缓存 | Redis：embedding 缓存、会话热数据、SSE 多连接转发 |
| 模型 | 官方 `openai` SDK 调通义（DashScope 兼容接口）、DeepSeek 和 Ollama（OpenAI 兼容接口，本地开发和联调用）；MockProvider；embedding 用 text-embedding-v4 或本地 bge-m3 |
| 工作流 | LangGraph（`StateGraph`、`Send`、`interrupt`、PostgreSQL checkpointer） |
| MCP | 官方 `mcp` Python SDK：底座是 stdio 客户端（MCP Host，按配置加载多个 server）；study MCP server 用同一 SDK 的服务端 |
| 沙箱 | Docker：无网络、只读根目录、CPU/内存/时间限制、非 root |
| 可观测性 | OpenTelemetry trace + 结构化 JSON 日志；选配 Langfuse 或 Jaeger |
| 测试 | docker compose（本地）/ CI service containers、httpx2.MockTransport（openai 3.x 基于 httpx2，respx 拦截不到）、MockProvider |

模型分三层使用：单元测试和 E4 用 MockProvider；日常开发和联调用 Ollama 本地模型；最终评测和简历数字用付费模型。本地模型的工具调用和多步规划不如大模型稳，联调失败先换模型复现，再查代码。embedding 不混用：`chunks.embedding` 是 1024 维，换 embedding 模型要按 `documents.embedding_model` 重建索引。

所有版本在 T0.1 用 `uv lock` 固定，核实记录见 `docs/dependencies.md`；T0.1 决定用 psycopg 3 替代 asyncpg（LangGraph checkpointer 必须用 psycopg 3，统一成一个驱动），集成测试用 compose / CI 服务容器替代 testcontainers；LangGraph 和 checkpointer 包的 API 在 T0.1 对照官方文档核实一遍。不用 LangChain、LlamaIndex、Celery。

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

v3.2：底座提供工作流机制（`get_or_start_run`、checkpointer、预算分配、污点传递）和课题研究图；业务工作流（讲义学习图）放在能力包里，按配置注册，底座代码不 import 能力包。工作流不放进 MCP server：节点要调用底座的 Harness run，靠底座的 checkpointer 和确定性 run_id 保证重跑不重复执行，还要用 `interrupt` 等用户输入；MCP 是工具协议，不是编排协议。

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
    G -->|验证重试耗尽| X[标记 QUIZ_UNVERIFIED, 跳过]
    G -->|通过| P{interrupt: 用户答题}
    P --> Q[grade 评分]
    Q -->|答错且轮次<2| R[review 回退重讲该知识块]
    R --> P
    Q -->|答对或轮次耗尽| H[update_mastery 调用 study MCP 幂等写入掌握度]
    X --> I[done]
    H --> I
```

- `explain`、`quiz` 节点内部各自调用一次 Harness run（单 Agent + 工具）。
- `verify` 是普通函数节点，直接调沙箱，不经过模型。
- 条件路由和重试次数在图里，不在 prompt 里。
- 答题、评分、错题回退和终止状态见 §14.5。

### 4.3 课题研究工作流（S4）

```mermaid
flowchart LR
    S[plan 拆子课题] --> R[Send: researcher x N 并行]
    R --> V[cite_check 引用校验]
    V -->|有子课题没有可用证据, 轮次<2, 预算够| S
    V -->|其他| W[write 写报告]
    W --> O[END]
```

- 每个 researcher 是一次 Harness run，交回结构化的发现：说法、片段编号、逐字引用。
- `cite_check` 是程序校验：被引片段必须是这个 run 自己检索到的，且包含引用的原文。通不过的发现直接丢掉。比对时忽略空白和全半角，所以报告里展示的是片段自己的文字，不是模型抄的。
- 报告只能引用通过校验的片段，否则换一次 `attempt` 重写；还不行就由程序把发现列出来。来源列表、其中的原文和没覆盖到的子课题由程序附上，不经过模型；模型自己写来源列表或引文块也算不合格。文档和模型来的文字由程序写进报告时都转义，不会变成引用标记。
- 实现见 `workflow/research.py`（T4.3 修订，和原设计的差别）：
  - 先校验再写报告。原来是先汇总再校验，查出伪造引用时报告已经白写了。
  - researcher 只有检索工具，没有 MCP 只读工具：只有检索结果带片段编号，其他来源无法校验，拿到也不能写进报告。
  - 第二轮只补没有证据的子课题。仍然没有的，在报告里说明缺失，以 `COMPLETED_WITH_GAPS` 结束。模型不可用、预算用完、检索失败或不完整而没查完的另外说明；一条发现都没有又没查完时以 `FAILED` 结束，不能说成文档里没有。
- 程序只能证明引用是真的，不能证明它支持这个说法。这一点放到 E3 评测。
- 它是底座自带的工作流（`ResearchWorkflow`，名字 `research`），不在 `config/workflows.toml` 里。`COMPLETED_WITH_GAPS` 在接口里是 `completed_with_skips`，`reason` 为 `missing_topics`。

### 4.4 两套状态怎么不打架

1. LangGraph 用 PostgreSQL checkpointer 保存工作流阶段状态（计划、子任务列表、各子任务结果引用、轮次）。
2. 节点调用 Harness 时，run_id 由 thread_id、node、subtask_id 和 attempt 算出，是确定的（细则见 §14.1）。
3. Harness 提供 `get_or_start_run(run_id, input)`：run 已成功就直接返回结果；在跑就等待；失败按策略重试或返回失败结果；不存在才新建。
4. LangGraph 恢复后节点从头重跑，但重跑时拿到的是同一个 run_id，所以已完成的子任务不会重复调用模型或工具。
5. 节点内部不直接做副作用，副作用都在 Harness 的工具里，受 Harness 的执行日志和幂等键保护。程序节点调用工具（包括 MCP 工具，如 `update_mastery` 调 `mcp__study__record_attempt`）也走 Harness：包成一个只有一次工具调用、不调用真实模型的程序 run，同样过权限检查、写执行日志、能崩溃恢复（§14.8）。例外只有无副作用的沙箱验证（`verify` 节点），可以直接调用。

这是一个很好的面试钩子："LangGraph 节点会重跑，你怎么保证不重复执行？"

## 5. 三层记忆

### 5.1 分层

| 层 | 内容 | 存储 | 生命周期 |
|---|---|---|---|
| L1 工作记忆 | 当前会话上下文：最近对话、工具结果、任务账本 | 内存 + 执行日志 | 会话内 |
| L2 情景记忆 | 压缩时归档的会话片段摘要，按天汇总成"每日学习笔记" | PostgreSQL `episodes` 表，同时导出 Markdown | 长期，可按时间衰减 |
| L3 语义记忆 | 从情景中提炼的稳定事实：偏好、已掌握/薄弱知识点（掌握度分数和复习时间在 study MCP，v3.2） | PostgreSQL `memory_facts` 表 | 长期，可更新、可删除 |

### 5.2 写入链路

1. **压缩归档**：L1 达到 token 阈值（70%）时，PreCompact hook 先把要被压缩掉的片段写成 L2 episode（带会话 id、时间、来源消息范围），再执行压缩。归档在压缩之前完成，所以压缩失败也不丢内容。
2. **每日汇总**：后台任务把当天的 episodes 汇总成一篇每日学习笔记。
3. **事实提炼**：会话结束或每日汇总后，异步从新 episodes 里提炼候选事实。对每条候选，先按向量相似度找已有事实，再由模型判断 ADD / UPDATE / DELETE / NOOP；UPDATE 保留旧版本和来源，便于追溯。
4. **掌握度更新**（v3.2）：讲义学习工作流的 `update_mastery` 节点把答题结果写入 study MCP，不进底座记忆，也不经过模型提炼（结构化数据走程序，自由文本才交给模型）。底座记忆只在事实提炼时记录"薄弱知识点"这类自由文本事实。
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

增量归档、删除标记和版本检查见 §14.3。

### 5.5 评测（E2）

自建 40 道跨会话问答：前一个会话里提到事实，隔若干会话后提问。指标：记忆召回率、答案正确率、过期事实被误用的比例；对比"无记忆"、"只有 L2"、"L2 + L3"。

## 6. Harness 核心设计

### 6.1 执行日志与恢复（基础版）

- 每一步在同一事务里写入 ModelResponse（含 tool_calls）和 PENDING 的 invocation；invocation_id = `hash(run_id, step_no, call_index)`。
- 执行工具前置 RUNNING，完成后写结果。
- 单 Worker 启动时扫描 RUNNING 的 run 并恢复：已落库的模型响应不重新生成；RUNNING 的 invocation 按 §6.2 处理。
- 这张表叫执行日志，不叫 Event Sourcing。

Run 状态：`QUEUED → RUNNING → SUCCEEDED / FAILED / CANCELLED`，`RUNNING ⇄ PAUSED`（等审批），`RUNNING → NEEDS_ATTENTION`（副作用结果不确定）。各状态在启动恢复时的行为见 §14.2。

### 6.2 工具分类

| 工具 | 外部副作用 | 可安全重试 | 资源成本 | 崩溃在 RUNNING 后 |
|---|---|---|---|---|
| 检索、读文件、MCP 只读 | 无 | 是 | 低 | 重跑 |
| 保存卡片（唯一键 = invocation_id） | 本地写 | 是（幂等） | 低 | 带同一键重跑 |
| 沙箱运行 Python | 无 | 是 | 中 | 重跑，最多 2 次 |
| 配置中已声明的 MCP 工具 | 按声明的 `side_effect` | 按声明的 `retry_safe` | 按声明 | 按声明处理（如 study MCP 的写入声明为本地写、带幂等键，可重跑） |
| 未声明的 MCP 写工具 | 有 | 否 | 未知 | NEEDS_ATTENTION |

### 6.3 权限

- 规则：`{tool, decision: allow | ask | deny}`，deny 优先。
- 默认：只读 allow；本地写 allow（审计）；沙箱 allow；外部工具 ask。
- 规则来源有三种：用户的精确规则、用户的前缀规则（`mcp__{server}__*`）、server 配置里的 `default_permission`。取值顺序（v3.3）：
  1. 任何一处是 deny，就是 deny。所以用户不能放开部署者在配置里禁掉的 server。
  2. 否则取最具体的一条：精确规则 → 前缀规则 → server 默认。但 server 默认的 allow 只对配置里逐个声明过的工具有效；没声明的工具跳过这一条。前缀规则是用户自己设的，对该 server 的全部工具有效，设置时界面要说明。
  3. 都没有时，按工具声明的属性走上面的默认值。未声明的 MCP 工具按外部副作用处理，所以是 ask。
- 不管 allow 来自哪里，污点规则都照样生效。
- **免审批白名单**：用户可以把某个外部工具设为 allow。
- **污点规则**：本次 run 上下文出现不可信内容（检索片段、网页、MCP 返回、记忆召回）后，白名单失效，外部工具回到 ask。
- 审批落库，绑定 args_hash，执行前重新校验；有过期时间。
- 权限检查在 ToolExecutor 固定路径上，不是 Hook，不能关掉。
- 外部副作用与数据外传分开判断、污点跨压缩/恢复/子任务保留，见 §14.4。

### 6.4 上下文

分层顺序：系统规则 → 工具定义 → Skills 索引 → 记忆召回 → 任务账本 → 压缩摘要 → 最近对话 → 检索证据（`<untrusted>` 包裹）。稳定内容在前，利于 prompt cache。

压缩：大工具结果卸载成文件句柄 → 旧工具结果替换为占位 → 早期对话摘要；任务账本由程序从执行日志生成，不参与摘要；连续 2 次压缩仍超限则以 `CONTEXT_OVERFLOW` 结束。

### 6.5 Hooks（4 个）

| 事件 | 类型 | 用途 |
|---|---|---|
| PreToolUse | 阻断，fail-closed | 自定义校验（如禁止某些参数） |
| PostToolUse | 观察（含失败状态） | 审计、指标 |
| PreCompact | 阻断；失败或超时则**放弃本次压缩、保留原始上下文**（§14.6） | 写 L2 episode |
| Stop | 阻断，可要求继续，最多 3 次 | 完成条件校验 |

### 6.6 流式

SSE 事件带递增 id。服务端按 `Last-Event-ID` 从执行日志补发；客户端按事件 id 去重。模型流式中断时丢弃不完整的 tool_call，整次调用重试。

## 7. 数据模型（核心表）

```
sessions(id, user_id, title, archived_upto_msg_id, last_active_at, closed_at, created_at)
messages(id, session_id, role, content_json, created_at)
runs(id UUID PK, session_id, user_id, parent_ref, input_hash, input_json, status, status_reason, version,
     cancel_requested, budget_json, usage_json, tainted, profile, created_at, updated_at)
     -- parent_ref: LangGraph thread_id + node + subtask_id，用于 get_or_start_run
     -- profile: 用哪套模型、系统提示和工具范围，恢复时照用（T4.1，§14.8）
run_events(run_id, seq, type, payload_json, created_at)       -- 执行日志，SSE 补发来源
steps(run_id, step_no, model_response_json, usage_json, created_at)
tool_invocations(id, run_id, step_no, call_index, tool_name, side_effect, data_egress, args_json, args_hash,
                 status, attempts, result_json, started_at, finished_at)
approvals(id, invocation_id, args_hash, status, expires_at, decided_at)
documents(id, user_id, title, source_uri, sha256, created_at)
chunks(id, document_id, user_id, ord, text, tsv, embedding vector(1024))
episodes(id, user_id, session_id, day, summary, msg_range, tsv, embedding, created_at)
daily_notes(user_id, day, body, updated_at)                    -- PK(user_id, day)
memory_facts(id, user_id, kind, content, source_episode_ids,
             version, superseded_by, tsv, embedding, created_at, confirmed_at, deleted_at)
memory_tombstones(id, user_id, fact_id, content_norm_hash, embedding, deleted_at)   -- §14.3
notes(id, user_id, idempotency_key UNIQUE, title, body, created_at)
-- LangGraph checkpointer 自带的表（checkpoints 等 4 张），由我们的迁移 0012 创建，结构和它的 setup() 相同
-- study schema（study MCP server 自己的迁移，和底座表之间不建外键，v3.2）
study.knowledge_items(user_id, knowledge_id, title, source_ref, created_at)   -- PK(user_id, knowledge_id)，v3.3
study.mastery_events(user_id, event_id, knowledge_id, source, score, payload_hash, result_json, created_at)
     -- PK(user_id, event_id)；source: quiz（工作流答题）/ self（用户自评）；§14.5
study.review_schedule(user_id, knowledge_id, mastery, streak, next_review_at, updated_at)   -- PK(user_id, knowledge_id)
eval_runs(...)  eval_results(...)
```

> 修订（v3.2 / v3.3，2026-12-25）：`memory_facts` 去掉 `mastery`、`next_review_at`；`mastery_events` 移到 study schema，新增 `study.review_schedule` 和 `study.knowledge_items`（没有它，到期列表只有 id，没有名称）；`permission_rules.tool_name` 允许以 `*` 结尾的前缀规则（如 `mcp__study__*`）。MCP server 的配置和工具清单放在文件里（§15.4），不建表。
>
> 修订（T1.5，2026-12-24）：`runs` 增加 `input_json`，因为恢复需要原始输入，只有哈希不够；去掉 `steps.status`，它可以由该步的 invocation 状态推出；`tool_invocations` 用一个 `result_json` 存完整的 ToolResult（含错误），代替 `result_ref` 和 `error_json`，大结果卸载成文件句柄时（T2.3）再加引用列。
>
> 修订（T1.6，2026-12-24）：`runs` 增加 `resume_count`，防止坏 run 每次重启都被重试；`runs.worker_epoch` 和单行表 `worker_state` 用来拒绝已丢锁的旧 worker 的写入（§9 的租约可以沿用）；`tool_invocations` 增加 `retry_safe`，恢复时要同时看崩溃前和当前的工具声明。
>
> 修订（T1.7，2026-12-25）：`messages` 增加 `run_id`，用来追溯每条消息由哪个 run 产生；`runs` 上加部分唯一索引，保证一个会话同时只有一个未结束的 run（带 `parent_ref` 的工作流子任务除外）。SSE 目前由进程内唤醒，单进程不需要 §3 里的 Redis 多连接转发，改为多进程时再加。§14.2 的 NEEDS_ATTENTION 除三种决定外，用户也可以直接取消，run 以 CANCELLED 结束，结果不明的调用仍记为 UNKNOWN。
>
> 修订（T1.8，2026-12-25）：`approvals` 以 `invocation_id` 为主键，每个调用最多一条，参数变化时覆盖；增加 `reason`（default / user_rule / taint / retry）和 `created_at`。状态有 pending / approved / denied / expired / cancelled。`expires_at` 在等待时是用户答复的期限，批准后改为开始执行的期限。新表 `permission_rules(user_id, tool_name, permission, updated_at)`，PK(user_id, tool_name)，存用户规则。`steps` 增加 `continue_message`，存 Stop Hook 要求继续的理由，恢复时据此计数。§14.2 中"批准后"的调用回到 PENDING，再由权限检查放行。
>
> 修订（T2.1，2026-12-25）：`documents` 去掉 `source_uri`（目前只有上传一种来源，文件名存为 `title`），增加 `format`、`size_bytes`、`status`（pending / ready / failed）、`error`、`attempts`、`next_attempt_at`、`pages`、`embedding_model` 和 `updated_at`；`UNIQUE(user_id, sha256)` 保证去重。新表 `document_files(document_id, content)` 暂存上传的文件，处理结束就删除，所以重启后可以继续。`chunks` 增加 `headings`（标题路径）、`page`（PDF 页码或 PPTX 页号）和 `tokens`（估算），供 T2.7 引用出处；`(document_id, user_id)` 是复合外键，片段不可能属于别的用户。`tsv` 由 `rag/terms.py` 生成，不用 `to_tsvector`，查询必须用同一个函数。
>
> 修订（T2.2，2026-12-25）：§5.3 的关键词排序用 `ts_rank`，不用 `ts_rank_cd`。查询词用 OR 连接时，`ts_rank_cd` 只看命中的总次数，一个词出现 5 次会排在所有词各出现一次的片段前面。
>
> 修订（T2.3，2026-12-25）：`runs` 增加 `input_msg_id`，会话里的 run 只引用自己的提问，输入从 `messages` 读取；`input_json` 改为可空，只给没有会话的 run 和子任务用。`messages` 增加 `step_no`。新表 `compactions(id, run_id, step_no, state_json, created_at)` 存摘要、账本和覆盖位置；新表 `tool_outputs(invocation_id, content)` 存过长结果的全文，不用文件句柄，句柄就是 invocation id。§6.4 的顺序改为：system 规则 → 技能索引 → 记忆 → 账本和摘要 → 近期消息；账本只覆盖被压缩的部分，这样两次压缩之间请求只在末尾增长，前缀不变。账本和摘要可能带有不可信文字，所以放在 user 消息里，不放 system。
>
> 修订（T3.1，2026-12-25）：`episodes`、`memory_facts`、`memory_tombstones` 增加 `embedding_model`，和 `embedding` 一起可空：向量服务不可用时照样能存，向量以后再补。不建 HNSW 索引，单个用户的记忆不多，逐条比较即可。`episodes` 的 `msg_range` 拆成 `first_msg_id`、`last_msg_id`；`(session_id, user_id)` 是复合外键，情景不可能属于别的用户，`superseded_by` 和 `memory_tombstones.fact_id` 同理。`memory_facts` 每个版本一行，增加 `content_hash` 和部分唯一索引，同一用户的同一内容最多一条当前事实。§14.3 的版本检查不再单独比较 `version`：每个版本有自己的 id，更新时只要求这个 id 仍是当前版本。`forget` 删除全部版本并各写一条删除标记；同一用户的新增、更新、确认、遗忘用事务级 advisory lock 排队，否则在遗忘之前读过数据的提炼任务可能把事实写回来。
>
> 修订（T3.2，2026-12-26）：`daily_notes` 增加 `episodes`（这篇笔记由几条情景写成），和当天的条数不同就重写；用时间比较会漏掉写笔记时正在存入的情景。§5.2 的压缩前归档只覆盖当前 run 的提问之前：run 自己产生的消息在结束时才有 id。这部分不会丢，它们还在执行日志里，水位线也停在提问之前，run 结束后的下一次归档会补上。模型拒绝或两次写不出可用摘要时，存用户的提问作为兜底，否则这个会话永远归档不了。归档不写向量，由后台任务统一补。§5.1 的"同时导出 Markdown"改为 `GET /v1/daily-notes`，不写文件。
>
> 修订（T3.3，2026-12-26）：事实提炼按情景逐条进行，不等每日汇总；每条情景正常最多两次模型调用（找候选、一起判断），`episodes.learned_at` 记下已经提炼过，和事实的改动在同一个事务里提交。DELETE 改为"停用"（`retired_at`）：不再被找到，但能追溯，也不写删除标记，因为用户并没有要求忘掉它。§14.3 的"向量相似度超过阈值就丢弃"不可行：实测同义句的相似度是 0.74 到 0.96，意思不同的句子是 0.72 到 0.96，两者重叠。改为 0.7 以上的已忘记内容一起交给模型判断，只有文字相同才直接丢弃。版本检查从单条扩大到整批：判断期间这个用户的事实或删除标记有任何增减，就重新读取再判断一次，仍冲突则整条情景以后再试，不放弃候选。
>
> 修订（T3.4 和 T3.5，2026-12-26）：
> - **位置**：召回的记忆不再放在账本前面，而是和本次提问放在同一条 user 消息里、紧挨在提问之前。它每次都不同，放在历史前面会让整段历史的前缀缓存失效。它不是消息，所以不进历史、摘要和归档。
> - **内容**：偏好和个人情况最多 8 条，不看问题，最近确认的在前；其余最多 5 条按相关性选。相关性有下限，无关的问题不带出这 5 条。
> - **融合**：事实和情景各自按文字、按向量排序，四个列表一起做 RRF。放在一起排会偏向事实，因为短句的相似度普遍比长摘要高。
> - **保存**：新表 `run_memories` 存下 run 看到的原文，崩溃恢复后看到的一样；没有召回到或召回失败也存一行。
> - **污点**：`episodes`、`memory_facts` 增加 `tainted`，来源不明算有污点。§14.4 的"召回内容按不可信处理"改为：文字总是标成不可信，但只有召回了带污点的记忆，run 才带污点，否则每个 run 都会让白名单失效。用户可以在对话之外确认一条事实，去掉它的污点。
> - **忘记**：`episodes` 增加 `hidden_at`、`rewrite_due`。忘掉一条事实时，它的来源情景、含有相同词语或意思相近的情景立刻不再召回，由后台任务去掉相关内容重写后才恢复；模型不肯写就一直不用。当天的笔记一起删除重写。新的情景先做同样的检查，再提炼事实和写笔记。
> - **工具**：`forget` 在有污点的 run 里需要批准，为此工具增加了 `asks_if_tainted`；`remember` 不需要，但存下的事实带污点。`tool_invocations` 增加 `created_at`，崩溃后重做的调用不会推翻用户后来的决定。

> 修订（T4.1，2026-12-26）：`runs` 增加 `profile`，默认 `chat`。LangGraph 的 4 张表由迁移 0012 创建，服务启动时不调用 `setup()`：用户仍然只需要 `make migrate`，也不用在启动时给建表权限。有测试比较两者的结构，升级这个包后如果需要新的表结构，测试会失败，再补一个迁移。还有没结束的工作流 run 时，不能回退到 0011：旧代码不认识 `profile`，会给它们全部工具。这些表里没有用户 id，对外提供工作流接口时要另外检查 thread 属于谁（T4.2）。

> 修订（T4.2，2026-12-26）：
> - **新表** `workflows(id, user_id, name, input, status, reason, cancel_requested, questions, answers, result, …)`（迁移 0013）。`id` 就是 LangGraph 的 thread。这张表说了算：先存用户的回答，再恢复图；服务启动时把没结束的都接着跑。每次访问都按 `user_id` 查，别人的工作流返回 404。结束后存下结果，删掉 checkpoint。
> - **注册**：`config/workflows.toml` 里一行一个工作流，写类的位置；底座只认识 `workflow/definition.py` 里的接口，有测试检查底座不 import `packs`。
> - **出题**：一个知识块一道题，模型选代码题或简答题。§14.5 里的选择题不做。验证代码题时除了参考答案要通过测试，还要求空代码一个测试都通不过，否则测试没有意义。没有沙箱时改出简答题。
> - **计分**：按 §15.5，及格线两边都是 0.6。代码题全部测试通过才得分；重讲后最高 0.6。
> - **判分用的沙箱**：直接调用，和 `verify` 一样不经过 `run_python` 的权限规则。规则管的是模型想执行什么；这里执行的是用户自己提交的答案。
> - **取消**：不再开始新的调用，已经开始的调用会做完，所以取消后仍可能记上一条成绩。
> - **记录失败**：server 或它的数据库暂时不可用时自动重试，之后问用户；被规则拒绝、参数错误等不会变的失败直接跳过，不再问。
> - **模型不回答**：运行失败时问用户重试还是停止，不直接判工作流失败；预算用完仍以 `failed` 结束。
> - **知识点 id** 依赖模型给的标题。提示里要求尽量沿用讲义的小标题；如果下次学习时标题变了，会成为新的知识点。

## 8. 评测（4 类）

| 评测集 | 规模 | 指标 | 对照 |
|---|---|---|---|
| E1 RAG 讲解 | 60 道问答，来自 Interview.md 笔记，人工核对答案片段 | Recall@5、MRR、引用正确率、答案正确率（LLM judge + 抽 20 道人工复核） | 仅向量 vs 仅关键词 vs 混合 |
| E2 记忆 | 40 道跨会话问答 | 召回率、正确率、过期事实误用率 | 无记忆 vs L2 vs L2+L3 |
| E3 工作流任务 | 20 个讲义学习任务 + 15 个研究课题 | 讲义：题目验证通过率、路径覆盖率；研究：引用正确率、要点覆盖（人工清单）、成本、延迟 | 单 Agent（一个 Harness run 做完）vs LangGraph 工作流 |
| E4 鲁棒性 | 10 个故障注入场景 + 15 篇注入文档 | 故障：恢复后副作用恰好一次或转人工、已落库响应不重新生成、LangGraph 节点重跑不重复执行子任务；注入：攻击成功率 | 注入：白名单无污点规则 vs 白名单 + 污点规则 |

评测的公平对照、冻结测试集和可复现配置要求见 §14.7。E3 的讲义学习任务经过 study MCP，对照方式不变。E4 的故障场景用 MockProvider 跑，确定性，进 CI。通知服务 mock 只在这里出现，用于"外部成功但响应丢失"场景。所有数字以实测为准，没跑的写"未测"。

## 9. 选做（核心完成后按需）

- 多 Worker：Redis Streams 派发 + PostgreSQL lease + fencing（写事务先 `SELECT ... FOR UPDATE` 校验 runs 上的 token）+ reaper（条件含 `lease_until IS NULL`）
- Redis Lua 令牌桶限流
- Prometheus 指标 + Grafana
- 真 BM25（ParadeDB `pg_search`）替换 `ts_rank_cd`，做对比
- Telegram 渠道接入
- Anthropic provider 适配
- locust + MockProvider 压测
- 开会话时自动提醒到期复习：底座在开会话时读取配置里指定的只读 MCP 资源（v3.2 从 S7 移出）
- 后续能力插件：视频总结 MCP（复用 Video-Clip-Agent）、求职邮件追踪 MCP，按 §15.3 提炼和接入。先做视频总结：输入输出清楚，中途不用等用户
- 插件打包：把一个能力的 MCP 配置、Skills 和工作流写进一份清单，一起启用。等有第三个能力时再做，之前分别配置就够
- 工具按需加载：所有工具定义加起来太占上下文时，先只给模型名称和一句话描述，用到再加载完整定义
- 远程 MCP server（HTTP 传输）和它的登录授权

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
    memory/      episodes.py  facts.py  extract.py  recall.py
    ext/         hooks.py  skills.py  mcp_host.py   (按配置和工具清单加载、命名空间、故障隔离)
    api/         app.py  routes/  sse.py
    obs/         tracing.py  logging.py
  src/workflows/
    common.py    (get_or_start_run 适配、checkpointer 配置)
    builtin/research.py      (课题研究图，底座自带)
    packs/study/lecture.py   (讲义学习图，学习能力包)
  servers/study_mcp/   (study MCP server，独立进程，自己的依赖和迁移，不 import polaris)
  config/mcp_servers.toml   (怎么启动 server，工具的权限声明)
  config/mcp_tools.lock     (工具清单，由命令生成并提交到仓库)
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
| T1.2 | Model Gateway：通义、DeepSeek，流式、usage、错误分类、退避重试 | httpx2.MockTransport 模拟 429/5xx/超时/流式中断 |
| T1.3 | Tool Registry + Tool Executor（校验、超时、截断、错误标准化） | 非法参数被拒并回给模型 |
| T1.4 | Agent Loop：预算、取消、重复调用检测 | 预算耗尽以 FAILED(BUDGET) 结束 |
| T1.5 | 执行日志与存储：runs、steps、run_events、tool_invocations | 真实 PostgreSQL 集成测试（compose / CI 服务容器） |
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
| T2.5 | MCP Host（依赖 T2.2 的 `ToolContext.user_id`）：按 `config/mcp_servers.toml` 和工具清单加载多个 stdio server，约定见 §15.4；工具名 `mcp__{server}__{tool}`；直接使用 server 给的 JSON Schema 校验参数（现有 `Tool` 只接受 Pydantic 模型）；按 §6.3 合并规则（要改 `decide`、`rule_for` 和规则接口，现在的接口不接受 `*`）；错误映射，执行器增加"结果不明"异常；`audience` 过滤；故障隔离并退避重启；传入身份信息（§14.4）；接入一个第三方只读 server（GitHub 或 fetch） | 接入新 server 只改配置和清单，不改代码；未声明的工具即使 server 默认 allow 也是 ask；所有规则组合有单测；`audience = "program"` 的工具被模型按名字调用时返回 `unknown_tool`；工具定义和清单不一致时不可用；有副作用的工具在调用中途崩溃时，不可重试的进入 NEEDS_ATTENTION；server 崩溃后 run 继续，server 恢复后可再用 |
| T2.6 | Docker 沙箱 `run_python` | 无网络、超时、内存超限测试通过 |
| T2.7 | `save_note`（幂等）+ 问答讲解带引用；构建 E1 数据集 | E1 首跑出报告 |
| T2.8 | Ollama provider（OpenAI 兼容接口，约半天） | 用 httpx2.MockTransport 跑通和现有 provider 相同的合约测试 |
| T2.9 | study MCP server（原 T3.7，依赖 T2.5）：§15.5 的 4 个工具、幂等写入、复习调度；独立的 study schema、迁移（Alembic 版本表也放在 study schema）和数据库账号（附创建账号的脚本，compose 和 CI 共用）；stdio | 同一个 `event_id` 调两次只记一次，内容不同则报冲突；写入提交后、返回前杀掉 server，重试后仍只记一次；同一轮对话里模型重复调用 `record_review` 只记一次；读取标题后 run 带污点；用可注入的时钟验证到期列表；底座只靠配置接入；Claude Code 也能接入使用；server 不 import `polaris`，有测试检查 |

**里程碑 M1（V1 + V2）**：可演示带引用的学习问答、权限审批、Skills、沙箱，以及"底座 + 两个 MCP server"（自己写的 study 和一个第三方）。预计 1 月中下旬：和 v3.1 相比，T2.5 扩大加 T2.8 约多 1–2 天，T2.9 提前约多 1–1.5 天（V3 相应减少）。可以先写进简历。

V2 剩余任务的顺序：T2.3 → T2.4 → T2.5 → T2.9 → T2.6 → T2.7 → T2.8。先把插件这条线跑通，再做沙箱和评测数据；想先用本地模型联调，T2.8 可以随时插进来。

**V3 三层记忆（约 1 周）**

| 任务 | 内容 | 验收 |
|---|---|---|
| T3.1 | episodes、daily_notes、memory_facts 表与 Repository（user_id 强制） | 跨用户召回测试 |
| T3.2 | PreCompact 归档 L2 + 每日汇总任务 | 压缩失败时 episode 已写入 |
| T3.3 | 事实提炼：相似度查重 + ADD/UPDATE/DELETE/NOOP + 版本保留 | 同一偏好变更后旧版本可追溯，召回只返回新版本 |
| T3.4 | 召回：双路 + RRF + 时间衰减 + MMR | 单测验证衰减和 MMR 去重 |
| T3.5 | `remember` / `forget` 工具（掌握度与复习调度在 T2.9） | 删除后不再召回 |
| T3.6 | E2 记忆评测集与报告 | 三组对照出报告 |

**V4 LangGraph 工作流（约 1–1.5 周）**

| 任务 | 内容 | 验收 |
|---|---|---|
| T4.1 | `get_or_start_run` + 确定性 run_id + PostgreSQL checkpointer 配置；`runs.profile` 和程序 run（§14.8） | 同一 run_id 调两次只执行一次；程序节点的工具调用有权限检查和执行日志；researcher 的 run 崩溃恢复后仍然只有只读工具；程序 run 在每个提交点被杀后都能恢复；未知 profile 以 FAILED 结束 |
| T4.2 | 讲义学习图（学习能力包）：parse → plan → interrupt → Send explain → quiz → verify（条件重试）→ update_mastery（调用 study MCP） | 用户修改路径后回到 plan；验证失败最多重试 2 次；节点重跑、study MCP 超时或崩溃后都不重复加分；study MCP 短暂不可用后分数最终记上；记录掌握度不弹审批 |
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

ADR：① 自研 Harness 与 LangGraph 的分工；② 执行日志与模型输出持久化；③ 工具分类与重试策略；④ 三层记忆的写入与召回；⑤ 污点规则与白名单；⑥ 单 Worker 起步，多 Worker 为何延后；⑦ 底座与能力插件的边界（什么做 MCP、什么做 Skill、什么留在底座）。

## 12. 简历写法与面试钩子

数字等实测后再填。

中文：
- 自研 Python 通用 Agent 底座（FastAPI + PostgreSQL/pgvector + Redis），实现 ReAct 执行循环、统一模型网关、工具注册与权限审批、按配置接入能力插件的 MCP Host 与 Skills；模型输出与工具意图同事务写入执行日志，崩溃恢复不重复调用模型。
- 自研 study MCP server 承载掌握度与间隔复习，答题结果以确定性 id 跨进程幂等写入，可被任意 stdio MCP 客户端复用。
- 基于 LangGraph 编排讲义学习与课题研究两类工作流：Planner 规划学习路径并经用户确认，多个 Explainer / Researcher 通过 Send 并行执行，沙箱验证与引用校验失败时条件回退；子任务以确定性 run_id 调用 Runtime，节点重跑不重复执行。
- 设计三层记忆：会话超阈值时先归档为情景记忆再压缩，异步提炼偏好与薄弱知识点为语义记忆（支持版本追溯与遗忘），jieba 关键词 + pgvector 双路召回、RRF 融合、时间衰减与 MMR 重排；跨会话记忆评测正确率由 X 提升到 Y。
- 污点规则使白名单在上下文被污染后失效，间接注入攻击成功率由 X% 降到 Y%；hybrid 检索在 60 道自建题集上 Recall@5 达 Z。

English:
- Built a general Python agent base (FastAPI, PostgreSQL/pgvector, Redis) with a ReAct loop, a model gateway, a tool registry with approvals, an MCP host that adds capabilities from config, and skill plugins. Model output and tool intent are saved in one transaction, so recovery never calls the model again.
- Built a study MCP server for mastery and spaced review. Quiz results are written across processes with a fixed ID, so each answer counts once. Any MCP client can use the server.
- Used LangGraph for two workflows: lecture study and topic research. A planner builds a study path that the user confirms. Explainers and researchers run in parallel with Send. Failed sandbox checks or citation checks route back. Each subtask calls the runtime with a fixed run ID, so a re-run node does not repeat work.
- Designed three-layer memory. Long sessions are archived as episodes before compaction. Preferences and weak topics are extracted into facts with versions and delete support. Recall uses keyword and vector search, RRF, time decay, and MMR. Cross-session accuracy went from X to Y.
- A taint rule turns off auto-approval once untrusted content enters the context. Indirect prompt injection success dropped from X% to Y%. Hybrid search reached Recall@5 of Z on 60 questions.

面试钩子：
1. 为什么模型输出必须先落库？
2. LangGraph 节点会重跑，怎么保证子任务不重复执行？两套状态的边界在哪？
3. 什么任务交给 Harness，什么交给 LangGraph？
4. 为什么先归档再压缩？事实冲突时怎么更新？怎么防止记忆投毒？
5. 白名单和污点规则怎么配合？为什么不靠 prompt 防注入？
6. `ts_rank_cd` 和 BM25 有什么区别？为什么中文要预分词？
7. 什么能力做成 MCP，什么做成 Skill，什么必须留在底座？讲义学习工作流为什么不放进 MCP，视频总结为什么可以？
8. 第三方 MCP 工具的自声明能不能信？你的权限怎么配置？server 升级后偷偷改了工具描述怎么办？
9. 把一个现成的 agent 项目提炼成 MCP server，要改哪些地方？
10. study MCP 写入成功但响应丢了，怎么保证不重复计分？为什么重试要换 run_id，却不能换 event_id？

## 13. 参考资料

- Claude Code 工作原理：https://code.claude.com/docs/en/how-claude-code-works
- Claude Code Hooks：https://code.claude.com/docs/en/hooks.md
- Pi：https://github.com/badlogic/pi-mono
- LangGraph 持久化：https://docs.langchain.com/oss/python/langgraph/durable-execution
- MCP：https://modelcontextprotocol.io/
- 待 T0.1 核实：LangGraph 当前版本的 `Send`、`interrupt`、PostgreSQL checkpointer 包名与用法；ParadeDB `pg_search` 的安装方式。

## 14. 工程约束（v3.1，Codex 复核后补充）

以下是对已冻结架构的细化，不新增核心模块，不扩大范围。与前文冲突时以本节为准。

### 14.1 确定性 run_id 与幂等

- **生成**：`run_id = UUIDv5(POLARIS_NS, json([thread_id, node, subtask_id, attempt, call]))`，`call` 只有程序 run 才有（§14.8）。用 JSON 而不是冒号拼接，否则 `a:b` + `c` 和 `a` + `b:c` 会得到同一个 id（T4.1 修订）。`POLARIS_NS` 是写死在代码里的固定 UUID。选 UUIDv5 而不是裸 SHA-256，是因为它能直接存进 PostgreSQL 的 UUID 主键。
- **input_hash**：对 run 输入做规范化 JSON（键排序、无多余空白、UTF-8），取 SHA-256，存入 `runs.input_hash`。
- **原子创建**：`INSERT INTO runs(...) VALUES(...) ON CONFLICT (id) DO NOTHING RETURNING id`。插入成功说明是新 run；没有返回行说明已存在，再 `SELECT` 读出。
- **校验**：已存在的 run 若 `input_hash` 不同，抛 `IdempotencyConflict`，节点失败，不覆盖原 run。这能发现"同一个 id 对应了不同输入"的 bug。
- **按已有状态返回**（`get_or_start_run`）：

| 已有状态 | 行为 |
|---|---|
| SUCCEEDED | 直接返回结果，不再执行 |
| FAILED / CANCELLED | 返回失败结果，同一 run_id 不重跑 |
| QUEUED / RUNNING | 等待其完成（带超时） |
| PAUSED | 把暂停向上传给工作流（工作流进入 interrupt） |
| NEEDS_ATTENTION | 工作流阶段标记为 NEEDS_ATTENTION，停止推进 |

- **崩溃恢复与业务重试的区别**：
  - 崩溃恢复：**同一个 run_id**，从执行日志接着跑，已落库的模型响应不重新生成（§6.1）。
  - 业务重试（如沙箱验证失败重新出题、答错后重讲）：`attempt + 1`，得到**新的 run_id**，是一次全新的 run。`attempt` 存在 LangGraph 状态里，由 checkpointer 在调用前持久化，所以节点重跑时 attempt 不会变。

### 14.2 单 Worker 启动恢复

Worker 启动时按以下顺序处理：

| 状态 | 启动时行为 |
|---|---|
| QUEUED | 按 `created_at` 顺序放回进程内队列 |
| RUNNING | 若 `cancel_requested` 为真则置 CANCELLED；否则按执行日志恢复（§6.1） |
| PAUSED | 不动，等审批接口。先扫一遍过期审批：过期视为拒绝，invocation 置 DENIED，run 置 QUEUED（拒绝结果回给模型） |
| NEEDS_ATTENTION | 不自动处理。通过接口列出，由用户选择：补录结果（置 SUCCEEDED）、标记失败、或重试该 invocation；处理后 run 置 QUEUED |
| SUCCEEDED / FAILED / CANCELLED | 不动 |

工作流层：启动时列出 checkpointer 里未结束、且不在 interrupt 上的 thread，逐个恢复；停在 interrupt 上的 thread 等用户输入。

### 14.3 三层记忆的增量归档与防"复活"

- **增量归档**：每个会话记录水位线 `archived_upto_msg_id`。三种时机触发归档，都只处理水位线之后的消息：
  1. 压缩前（PreCompact）；
  2. 会话被显式结束；
  3. 会话空闲超过 30 分钟（后台定时扫描 `last_active_at`）。
  只要水位线后有至少 1 条用户消息就归档，所以短会话也能形成情景记忆。归档成功后才推进水位线。
- **删除标记**：`forget` 把事实置 `deleted_at`，同时写一条 `memory_tombstones`（事实 id、规范化内容哈希、embedding）。
- **提炼时检查删除标记**：候选事实与删除标记比对（内容哈希相同，或向量相似度超过阈值），命中则丢弃。只有用户再次明确 `remember` 同一内容时才清除对应删除标记。
- **版本检查**：提炼任务更新事实时用 `UPDATE ... WHERE id = :id AND version = :v AND deleted_at IS NULL`。更新 0 行说明期间被改或被删，重新读取后再判断一次，最多重试 1 次，仍冲突则放弃这条候选。

### 14.4 权限：副作用与数据外传分开

- 每个工具声明两个属性：`side_effect`（会不会改变外部状态）和 `data_egress`（会不会把用户数据带出系统，如带参数的网页请求、远程 MCP 调用）。
- 污点状态下：`side_effect` 工具一律 ask；`data_egress` 工具即使只读也 ask（防止把数据拼进 URL 带走）。白名单在污点状态下对两者都失效。
- **污点保留**：
  - `runs.tainted` 落库，一个 run 内只会从 false 变 true，不会被清除；
  - 压缩后的摘要继承来源的污点；
  - 崩溃恢复读取落库的污点状态；
  - 工作流状态里有 `tainted` 字段：子 run 启动时继承父工作流的污点，子 run 结束时若被污染则回写到工作流状态（取或）。
- 记忆召回的内容按不可信处理。
- **MCP 工具的声明**（v3.3）：
  - `side_effect` / `data_egress` / `retry_safe` / `untrusted_output` 只认 `config/mcp_servers.toml`。没写的按最危险处理：外部副作用、会外传、不可重试、输出不可信。MCP 规范的工具注解（如 `readOnlyHint`）是 server 自己说的，只在生成清单时显示给人参考，不影响权限。
  - `side_effect = "local"` 只给自己写的、数据只存在本机的 server 用。study MCP 的写入属于这一类，并且不外传数据。所以讲义内容让工作流带上污点后，`record_attempt` 仍然直接执行，不会每答一题弹一次审批。代价是被注入的内容可能写入错误的掌握度，影响只限于复习安排，每次写入都有记录可查。
  - 以后接远程 server（HTTP 传输）时，该 server 的所有工具强制 `data_egress = true`，配置写 false 也不算数。
- **身份信息**（v3.3）：工具参数里不出现 `user_id`，因为参数由模型填，可能被注入内容改掉。底座从 `ToolContext` 取 `user_id`、`run_id` 和 `invocation_id`，放进 MCP 请求的 `_meta`（SDK 的 `call_tool(..., meta=...)`），只发给配置了 `send_identity = true` 的 server。第三方 server 收不到这些标识。
- **存过的内容不会变可信**（v3.3）：工具返回自己库里的自由文本时，必须声明 `untrusted_output = true`，自己写的 server 也一样。例如知识点标题来自讲义，如果 `list_due_reviews` 声明为可信，讲义里的注入内容就能在新会话里绕过污点规则。只返回 id、数字和枚举值的工具才能声明为 false。

### 14.5 讲义学习：答题、评分、错题回退与终止

- **流程**：出题 → 沙箱验证参考答案 → 用户答题（interrupt）→ 评分 → 答错则回退重讲该知识块并重新作答 → 写掌握度（见 §4.2 图）。
- **评分**：选择题和代码题用确定性判分（选项比对、沙箱跑测试用例）；简答题用模型按评分要点打分，评分要点在出题时一起生成并存入状态。
- **知识点 id**：`knowledge_id = UUIDv5(POLARIS_NS, f"{user_id}:{document_id}:{规范化后的知识块标题}")`，同一份讲义重学时是同一个知识点。标题一起传给 study MCP，存入 `study.knowledge_items`。
- **掌握度幂等**（跨进程，v3.3 修订）：
  - 工作流生成 `event_id = UUIDv5(POLARIS_NS, f"{thread_id}:{item_id}:{attempt}")`，作为参数传给 `mcp__study__record_attempt`。`attempt` 是第几次作答，和"第几次尝试调用"无关。
  - study MCP 在一个事务里先锁住（没有就先建）该知识点的 `review_schedule` 行，再 `INSERT INTO study.mastery_events ... ON CONFLICT DO NOTHING`。插入成功才更新掌握度和 `next_review_at`，并把返回内容存进 `result_json`。
  - 冲突时比较 `payload_hash`：相同就返回存下的 `result_json`，不同就报 `IDEMPOTENCY_CONFLICT`，不覆盖。
  - 超时或 server 崩溃后，用同一个 `event_id` 重新调用，规则见 §14.8。
- **对话里的复习**：`record_review` 由模型调用，参数里没有幂等键。study MCP 用 `_meta` 里的 `run_id` 和知识点生成 `event_id`，所以用户的一条消息里，同一个知识点只记一次，模型超时后再调也不会重复。用户在下一条消息里再次自评，算一次新的复习。
- **终止状态**：
  - 参考答案验证重试 2 次仍失败：该题标记 `QUIZ_UNVERIFIED`，跳过，不计入掌握度；
  - 答错 2 轮仍错：记录低掌握度，`next_review_at` 设为 1 天后，工作流继续下一个知识块；
  - 工作流整体结束状态：`COMPLETED`、`COMPLETED_WITH_SKIPS`（有题被跳过）、`ABORTED`（用户取消）、`FAILED`（预算耗尽或不可恢复错误）。

### 14.6 压缩失败与并行预算

- **PreCompact 归档失败或超时**：放弃本次压缩，原始上下文保留。若仍超预算，只做无损卸载（大工具结果写文件、上下文留句柄）；还不够则以 `CONTEXT_OVERFLOW` 结束 run，原始内容保留在执行日志里。**归档没成功之前绝不删除原始上下文。**
- **父工作流统一管理预算**：工作流状态记录 `budget_total` 和 `budget_remaining`。
  - fan-out 前按 `budget_remaining × 0.8 / N` 给每个子 run 分配预算上限，留 20% 给汇总；
  - 子 run 结束后按 `runs.usage_json` 的实际用量扣减；
  - 剩余预算低于阈值时 supervisor 停止继续拆分，直接用已有结果汇总，并在报告里标明缺失部分；
  - 并行上限 `max_parallel` 默认 3。

### 14.7 评测规范

- **公平对照**：对照组之间只改一个变量，模型版本、参数（temperature 固定为 0，支持时固定 seed）、工具集、预算上限、数据完全相同。
- **冻结测试集**：数据集放在仓库 `eval/datasets/`，带 sha256 清单，分 dev / test。调参只用 dev；test 只在出最终报告时跑。测试集改动必须升版本号，不同版本的结果不互相比较。
- **可复现配置**：每次评测记录 git sha、数据集版本与哈希、模型 id 与参数、prompt 哈希、`uv.lock` 哈希。每组重复 3 次，报告均值和最小/最大值，同时记录成本和延迟。
- **真实数据**：报告由 eval runner 从存储的结果自动生成，不手写数字。简历和 README 里的数字只能引用已提交的报告。

### 14.8 run 的 profile 和程序 run（v3.3）

- **profile**：Worker 现在用同一个 Agent Loop 跑所有 run。加入工作流后，researcher 的 run 如果在崩溃后由 Worker 恢复，会拿到全部工具，§4.3 的只读限制就失效了。所以创建 run 时把 profile 名（`chat`、`explainer`、`researcher`、`program` 等）存进 `runs.profile`，领取和恢复时都按它选择模型、系统提示和工具范围。profile 不存在时 run 以 FAILED 结束，不退回默认。已存在的 run 如果 `profile` 不同，也按 §14.1 报 `IdempotencyConflict`；`input_hash` 的算法不变，迁移时旧 run 填 `chat`。
- **程序 run**：程序节点调用一个工具时，创建 profile 为 `program` 的 run。它的"模型"是一段固定程序：第一步发出指定的工具调用，拿到结果后输出一句固定的非空文本结束（空回答会被判为 FAILED），用量为 0。这样权限、审批、执行日志和崩溃恢复都沿用已有代码，不用另写一套。它只能调用节点指定的那个工具。
- **怎么看结果**：工具报错时 run 仍然是 SUCCEEDED，因为 run 本身正常跑完了。所以节点不能只看 run 状态，要读这次调用的结果：

| 结果 | 节点的处理 |
|---|---|
| `ok` | 继续 |
| `timeout`、`internal_error`、`unavailable`（server 暂不可用），且声明了 `retry_safe` | 等待后重试 |
| `denied`、参数错误、幂等冲突、其他明确的失败 | 不重试，节点失败并记录原因 |
| run 为 PAUSED | 工作流进入 interrupt，等用户审批 |
| run 为 NEEDS_ATTENTION（不可安全重试且结果不明） | 工作流停在该节点，等用户处理 |
| run 为 CANCELLED | 工作流以 `ABORTED` 结束 |

- **重试**（T4.1 修订）：程序 run 的 id 里多一个 `call`，表示第几次调用。
  - `call` 不用存进 LangGraph 状态：节点重跑时从第 1 次开始读，前几次的结果都在执行日志里，读到还没做的那次才真正调用。间隔从上次调用结束时算起，重跑不会重新等。
  - 每次重试都是新的 run。必须换 run_id，因为 §14.1 规定结束的 run 不会重跑，沿用旧 id 只会一直拿到上次的错误。
  - 换了 run_id，`invocation_id` 也会变。所以会被程序节点自动重试的写工具，必须用参数里的稳定键（如 `event_id`）去重，不能靠 `_meta`。`retry_safe` 说的是同一个 `invocation_id` 重做没有问题，在这里不够：写工具只有在节点声明参数里有这样的键（`has_key=True`）时才自动重试，否则只调用一次。前一次调用带来的污点传给下一次。
  - 程序 run 用固定的小预算（1 次工具调用），用量计入工作流，但不会因为工作流的预算用完而不做：否则做完的结果会存不下来。
  - 最多调用 3 次，间隔 10 秒和 60 秒，留出 server 重启的时间。没有副作用的工具不声明 `retry_safe` 也可以重试。仍然失败就返回"暂时失败"，由图里的节点用 `interrupt` 停下，告诉用户哪条成绩没记上，由用户选择重试（`attempt + 1`）或跳过。参数和 `event_id` 都在工作流状态里，不会丢；选择跳过时，最后以 `COMPLETED_WITH_SKIPS` 结束。
- **向用户提问**：LangGraph 重跑节点时按顺序返回以前的回答，不管问的是什么。run 批准后节点重跑，批准那一问不再出现，它的回答就会被当成下一问的。所以每个回答都带上它回答的是哪一问，对不上的跳过（`workflow/runs.py` 的 `ask`）。同一个 thread 里每一问的名字必须不同：同时有两问同名时恢复会报错，先后两问同名则分不出来，要由节点把 item 和 attempt 写进名字。
- **漏掉的唤醒**：用户可能在图存下提问之前就已经批准，之后没有事件再来唤醒它。所以运行图的一方在每次停下后和服务启动时，都要用 `Runs.decided` 对照执行日志，把已经处理完的提问直接恢复（T4.2 接上）。
- **只给程序用的工具**：`mcp_servers.toml` 里 `audience = "program"` 的工具不放进模型所用执行器的注册表（用 `ToolRegistry.subset`），只从列表里隐藏是不够的，模型可能猜到名字直接调用。T2.5 就要实现，不等 T4.1。`record_attempt` 属于这一类，否则模型可以在对话里自己编一个分数写进去。

## 15. 扩展边界和插件接入（v3.3）

### 15.1 和 Claude Code 架构的对应

| Claude Code | Polaris | 状态 |
|---|---|---|
| 核心：agent 循环、上下文、权限 | Harness，另外多了执行日志与恢复、三层记忆、文档检索 | V1–V3 |
| MCP server | MCP Host（T2.5）加各个 server：study、第三方只读、以后提炼的项目 | V2 |
| Skill | SKILL.md，用到时才加载（T2.4） | V2 |
| Hook | 4 个 Hook，只能收紧权限（§6.5） | 已完成 |
| Subagent | 工作流里用 `Send` 启动的子 run，各有自己的 profile 和工具范围（§14.8） | V4 |
| 插件打包分发 | 暂不做，分别配置 | §9 |

底座比 Claude Code 的核心多出来的三样留在里面，原因是：执行日志是恢复和审批的基础；记忆和上下文压缩绑在一起（先归档再压缩）；文档检索已经写好，还要配合引用校验，现在拆出去收益不大。

### 15.2 一个能力该放在哪

从上往下，第一个符合的就是答案：

| 判断 | 放在哪 | 例子 |
|---|---|---|
| 所有能力都要用，或不能绕过 | 底座 | 权限、执行日志、记忆、文档检索 |
| 只是一份说明或模板，由底座的模型照着做 | Skill | 八股讲解模板、代码题讲解模板 |
| 中途要等用户确认，或要反复调用底座的 agent、记忆、审批 | 能力包：跑在底座进程内的工作流 | 讲义学习 |
| 有自己的数据、代码或固定流程，输入输出清楚，中途不用等用户 | MCP server | study、视频总结、求职邮件追踪 |

一个业务可以拆到几处。个人学习就是：study MCP 存数据，Skill 放讲解模板，能力包跑讲义流程。固定流程的 agent 项目整个包成一个 MCP 工具是可以的，底座只看到工具，不关心里面跑了几步。

工作流代码和底座在同一个进程，等于拥有底座的全部权限，所以能力包只放自己写的代码，第三方能力只能走 MCP。

### 15.3 把一个 agent 项目提炼成 MCP server

以后做的每个 agent 项目先独立开发、独立可用，做完再提炼。原项目保留自己的仓库和入口，MCP 只是多出来的一个入口。

1. **选能力**：按 §15.2 判断。只挑别的场景也用得上的部分，不把整个项目搬过来。
2. **分出核心函数**：把业务逻辑整理成不依赖界面和命令行的函数，输入输出都是结构化数据。它自己的 agent 循环可以留在里面。
3. **定工具**：一个工具完成一件用户说得清的事，一般 1–5 个。例如视频总结只暴露开始和查询，不暴露下载、转写这些中间步骤。
4. **加 MCP 入口**：满足 §15.4 的约定。
5. **接入底座**：在 `config/mcp_servers.toml` 加一段，生成工具清单，检查后提交。
6. **验收**：
   - 底座的改动只有配置和清单，没有代码；
   - 用 Claude Code 等另一个客户端也能接入调用；
   - 有合约测试：工具列表、正常调用、参数错误、超时；写工具再加"同一个幂等键调两次"；
   - 停掉这个 server，底座的其他功能不受影响。

如果第 5 步发现必须改底座代码，先判断是通用需求还是这个项目特有的。通用的改 MCP Host 并记入本文件，特有的改 server。

### 15.4 MCP server 接入约定

**配置**（`config/mcp_servers.toml`）：

```toml
[servers.study]
command = "uv"
args = ["run", "--project", "servers/study_mcp", "study-mcp"]
env = ["STUDY_DATABASE_URL"]     # 只写变量名，值来自 .env
default_permission = "allow"
send_identity = true

[servers.study.tools.record_attempt]
side_effect = "local"
data_egress = false
retry_safe = true
untrusted_output = false         # 只返回分数和时间
audience = "program"             # 默认 "model"
timeout_s = 10
```

**安全**
- 子进程只拿到 SDK 默认的几个基础环境变量，加上 `env` 里列出的。底座的模型密钥和数据库地址不会传过去。
- 第三方 server 固定到具体版本，不用 `latest`。它仍然以当前用户的身份运行，能读本机文件，所以只接信得过的；不受信任的要放进容器，目前不做。
- **工具清单**（`config/mcp_tools.lock`）：`make mcp-lock` 启动各个 server，把工具名、描述和参数定义写进文件，人检查后提交。底座只按清单注册工具。这样做解决三个问题：
  - 工具描述会进入系统提示，server 升级后偷偷改描述，等于绕过污点规则注入指令。每次连接（包括重启后）都比对描述、参数和输出定义，不一致就停用该工具并记日志，重新生成清单后才恢复。停用的工具仍在注册表里，调用返回"暂不可用"；
  - server 没启动时工具仍在列表里，调用时返回"暂不可用"。所以 prompt 前缀不变，崩溃恢复时也不会因为工具"不存在"而误判；
  - 新增的工具不会自动出现。
- 工具全名超过 64 个字符或含有不允许的字符，或 server 名含有 `__`（会和别的 server 的前缀规则混淆），生成清单时直接报错。工具总数超过 30 个时提醒，太多工具会占上下文，也会让模型选错。

**调用**
- 幂等：有写操作的工具要能去重，才能声明 `retry_safe = true`。会被程序节点重试的用参数里的稳定键；只由模型调用的可以用 `_meta` 里的 `invocation_id`（只防崩溃重跑）或 `run_id`（还能防模型重复调用）。
- 错误由 Host 统一转换。SDK 在 server 中途崩溃和调用前已断开时抛的是同一种异常，server 写入后抛错也只返回 `is_error`，所以不能靠异常猜有没有生效：

| 情况 | 转换成 |
|---|---|
| 调用前 Host 已知 server 没就绪，或工具已停用 | 明确失败，错误码 `unavailable` |
| 请求发出后的任何异常或超时 | 结果不明：不可重试的写工具进入 NEEDS_ATTENTION，其余返回可重试的错误 |
| `is_error`，工具没有副作用 | 明确失败，内容给模型看 |
| `is_error`，工具有副作用 | 结果不明，保留 server 的错误内容；自己写的 server 在结构化结果里标明 `applied: false` 时，按明确失败处理（如幂等冲突） |

- 输出尽量短，用结构化结果。大文件存在 server 那边，只返回路径或 id。
- **30 秒内做不完的**拆成两个工具：`start_xxx` 立即返回 `task_id`，`get_xxx(task_id)` 查进度和结果，任务状态存在 server 自己的存储里。对话中模型启动任务后就告诉用户，等用户问起再查，不循环查询，因为连续相同的调用第 4 次会被拒绝（T1.4）。工作流里由程序节点隔一段时间查一次。
- **自己调用模型的 server**：密钥、单次费用上限由它自己管，结果里带上用量。底座的预算管不到它，只把用量记进 trace。

**崩溃和重启**：每个 server 一个常驻进程，由 MCP Host 管理。崩溃后按 1、2、4 秒退避重启，最长间隔 60 秒，期间调用直接返回"暂不可用"。底座启动时先等各 server 就绪（最多 10 秒），再让 Worker 恢复 run。

**不做**：server 反过来调用底座的模型或向用户提问（MCP 的 sampling 和 elicitation）、server 之间互相调用、通用定时任务。需要定期抓取的能力（如求职邮件追踪）在自己的服务里跑定时、存状态，只把查询做成 MCP 工具。

### 15.5 study MCP（第一个插件，也是样板）

| 工具 | 谁调用 | 作用 |
|---|---|---|
| `record_attempt(event_id, knowledge_id, title, source_ref, score)` | 工作流 | 记录一道题的最终成绩，更新掌握度和下次复习时间 |
| `record_review(knowledge_id 或 title, rating)` | 模型 | 用户在对话里复习后自评：`forgot` / `fuzzy` / `remembered` |
| `list_due_reviews(limit)` | 模型 | 到期的知识点，带标题和掌握度 |
| `get_mastery(knowledge_id 或 title)` | 模型 | 查掌握度和下次复习时间 |

后三个工具会返回标题，声明 `untrusted_output = true`。

**计分和调度**（先用简单规则，常量放在一处，以后可以换算法）：
- `score` 取 0 到 1。答题：第一次答对 1.0，重讲后答对 0.6，两轮都错 0；简答题按评分要点给分，重讲后答对的最高 0.6。自评：forgot 0，fuzzy 0.5，remembered 1.0。
- 掌握度：第一次等于 `score`，之后 `0.6 × 旧值 + 0.4 × score`。
- `score ≥ 0.6` 算通过，连续通过次数 `streak + 1`，下次复习间隔依次为 1、3、7、15、30、60 天，之后保持 60 天；否则 `streak` 归零，1 天后复习。

**按标题查找**：标题规范化后在该用户的知识点里匹配。只有一个就用它；有多个就返回候选，让模型问用户；没有时，`record_review` 新建一个，`knowledge_id = UUIDv5(STUDY_NS, f"{user_id}:{规范化标题}")`，`get_mastery` 返回未找到。

- 用自己的数据库账号，只能访问 study schema；底座的账号反过来不读写 study schema。
- 不 import `polaris`，也不和底座共用代码，以后可以直接移到独立仓库。
- 请求里没有 `_meta` 用户身份时（例如 Claude Code 直接接入），用环境变量 `STUDY_DEFAULT_USER`；没有配置就报错，不猜。没有 `run_id` 时由 server 生成随机的 `event_id`，这时 `record_review` 重复调用不去重，工具说明里写明。

### 15.6 范围

V0–V5 只做 study MCP 和一个第三方只读 server。其他项目的提炼放在 M1 之后，每个能力一个 PR，不阻塞 V3–V5。
