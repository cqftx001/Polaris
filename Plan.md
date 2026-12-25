# Polaris — 开发计划（v3.2）

> 状态：v3.2，**待外部复核**。v3.1 的架构（Codex 复核有条件通过，2026-12-24）仍冻结；v3.2 只调整模块边界和归属（通用底座 + 能力插件），不新增核心技术组件，复核通过前不开始受影响的任务（T2.5 及之后）。§14 为复核后补充的工程约束，与正文冲突时以 §14 为准；§15 为 v3.2 的扩展边界。本文件是 Polaris 唯一的计划文件，后续修订直接改这里并在修订记录里记一笔。
> 定位：**通用简历项目**，简历上唯一的 Agent 项目（RootX 只自用）。v3.2 起定位为**通用 Agent 底座 + 能力插件**，首个能力插件是个人学习。不追求单点极致，对齐大厂 Agent / 后端岗常考的技术点。主语言 Python。
> v3 依据：Kevin 2026-12-24 20:34 的三点意见，Codex 对 v2 的技术问题和模块去留建议，以及一份参考简历（Learn Copilot）。

## 给 Codex 的复核说明

请以 Senior AI Agent / Backend Engineer 的视角审查本计划，目前仓库里还没有代码。请不要修改代码或安装依赖，只输出复核意见：

1. 按 P0 / P1 / P2 列出问题，每条写清证据（引用本文章节号）、影响和修改建议。
2. 重点检查：§4 Harness 与 LangGraph 的分工和两套状态的边界、§5 三层记忆的写入和召回链路、§6.1 执行日志与恢复、§6.3 白名单与污点规则、§8 评测对照是否成立、§11 任务拆分和验收标准是否可执行。
3. 涉及 LangGraph、MCP SDK、pgvector 的 API 或版本时，请对照官方文档核实，无法核实的标注"未验证"。
4. 判断个人开发者在约 5–6 周内能否完成 V0–V5，指出可以再砍或必须保留的部分。

### v3.2 复核说明（待外部复核）

v3.2 把项目改成"通用底座 + 能力插件"。请沿用上面的格式（P0 / P1 / P2，引用章节号）只复核这次改动，重点看：

1. §4.1、§4.4 第 5 条：工作流机制留在底座、讲义学习图移入能力包、程序节点经 ToolExecutor 调工具，这个边界是否成立。
2. §6.2、§6.3、§14.4：MCP 工具按配置声明副作用和数据外传、按 server 设默认权限、前缀规则的优先级，是否有绕过权限的路径。
3. §14.5：掌握度幂等改成跨进程调用 study MCP 后，节点重跑、server 崩溃、超时重试时是否仍只加一次分。
4. §11：T2.5、T2.8、T3.5、T3.7、T4.1、T4.2 的拆分和验收是否可执行；M1 是否仍可在 1 月中旬左右完成。
5. §15：skill、MCP、底座三者的划分是否清楚。

修订记录：v1（Kevin 原始方案）→ v2（架构复核）→ v3（三层记忆、LangGraph 分工、采纳 Codex 对 v2 的 9 条意见）→ v3.1（Codex 复核有条件通过，冻结架构，补充 §14 七条工程约束；不新增核心模块）→ v3.1.1（T0.1 后：数据库驱动改为 psycopg 3，集成测试改用 compose / CI 服务容器；T1.2 后：HTTP 测试改用 httpx2.MockTransport；T1.5 至 T1.8 后：§7 的表结构微调，见该节修订说明）→ v3.2（2026-12-25：定位为通用底座 + 能力插件；学习业务的掌握度、答题记录和复习调度拆成 study MCP server；讲义学习图移入学习能力包；MCP 客户端升级为按配置加载的 MCP Host；新增 Ollama provider；开会话自动提醒到期复习移到选做；新增 §15 扩展边界。不新增核心技术组件，已合并的代码不受影响。待外部复核）。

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

一个 Python 通用 Agent 底座：自研单 Agent Runtime（Loop、Tool Calling、上下文工程、权限），三层记忆，LangGraph 工作流机制（自带课题研究工作流），按配置加载的 MCP Host 和 Skills。首个能力插件是个人学习：study MCP server（掌握度、答题记录、间隔复习）加讲义学习工作流。评测数据来自真实面试笔记。

## 2. 业务与技术点映射

| 用户故事 | 技术点 | 归属（v3.2） |
|---|---|---|
| S1 上传讲义（Markdown / PDF / PPTX）并建索引 | 解析、分块、jieba 分词、embedding、pgvector | Harness |
| S2 随时问答，带引用 | Hybrid 检索 + RRF、ContextBuilder、ReAct 工具循环 | Harness |
| S3 讲义学习：规划学习路径，逐个知识块讲解，出题，沙箱验证参考答案，答错回到讲解 | Plan-and-Execute、并行讲解、条件路由、HITL（用户确认学习路径） | 学习能力包（LangGraph，跑在底座进程内） |
| S4 课题研究：给主题，拆子课题，多个 Researcher 并行检索，汇总报告，引用校验不过就补查 | Supervisor-Researcher 主从模式、并行分支与汇总、循环路由 | 底座自带工作流（LangGraph） |
| S5 保存知识卡片 | 本地写副作用、幂等键 | Harness |
| S6 跨会话记住偏好、薄弱点 | 三层记忆、压缩归档、混合召回 | Harness |
| S7 间隔复习：按掌握度安排下次复习，用户问"今天复习什么"时列出到期的卡片（开会话自动提醒移到 §9 选做） | 掌握度 + 调度，跨进程幂等写入 | study MCP |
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
2. 节点调用 Harness 时，run_id = `UUIDv5(POLARIS_NS, thread_id:node:subtask_id:attempt)`，是确定的（细则见 §14.1）。
3. Harness 提供 `get_or_start_run(run_id, input)`：run 已成功就直接返回结果；在跑就等待；失败按策略重试或返回失败结果；不存在才新建。
4. LangGraph 恢复后节点从头重跑，但重跑时拿到的是同一个 run_id，所以已完成的子任务不会重复调用模型或工具。
5. 节点内部不直接做副作用，副作用都在 Harness 的工具里，受 Harness 的执行日志和幂等键保护。程序节点调用工具（包括 MCP 工具，如 `update_mastery` 调 `mcp__study__record_attempt`）也必须经过 ToolExecutor：过权限检查、写执行日志，invocation id 由 `thread_id:node:item_id:attempt` 确定性生成。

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
| 配置中已声明的 MCP 工具 | 按声明的 `side_effect` | 按声明的 `retry_safe` | 按声明 | 按声明处理（如 `mcp__study__record_attempt` 带幂等键，可重跑） |
| 未声明的 MCP 写工具 | 有 | 否 | 未知 | NEEDS_ATTENTION |

### 6.3 权限

- 规则：`{tool, decision: allow | ask | deny}`，deny 优先。
- 默认：只读 allow；本地写 allow（审计）；沙箱 allow；外部工具 ask。MCP 工具按所属 server 在配置里的默认权限，未配置则 ask（v3.2）。
- 用户规则支持 `mcp__{server}__*` 前缀规则：deny 仍然最优先，其次精确规则优先于前缀规则（v3.2）。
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
     cancel_requested, budget_json, usage_json, tainted, created_at, updated_at)
     -- parent_ref: LangGraph thread_id + node + subtask_id，用于 get_or_start_run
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
-- LangGraph checkpointer 自带的表，由其迁移脚本创建
-- study schema（study MCP server 自己的迁移，和底座表之间不建外键，v3.2）
study.mastery_events(id UUID PK, user_id, knowledge_id, thread_id, item_id, attempt, score, created_at)  -- §14.5
study.review_schedule(user_id, knowledge_id, mastery, next_review_at, updated_at)   -- PK(user_id, knowledge_id)
eval_runs(...)  eval_results(...)
```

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
> 修订（v3.2，2026-12-25）：`memory_facts` 去掉 `mastery`、`next_review_at`；`mastery_events` 移到 study schema，新增 `study.review_schedule`；`permission_rules.tool_name` 允许以 `*` 结尾的前缀规则（如 `mcp__study__*`）。MCP server 的配置放在文件 `config/mcp_servers.toml` 里，不建表。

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
- 后续能力插件：求职邮件追踪 MCP、视频总结 MCP（复用 Video-Clip-Agent），按 §15 接入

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
    ext/         hooks.py  skills.py  mcp_host.py   (按配置加载、命名空间、故障隔离)
    api/         app.py  routes/  sse.py
    obs/         tracing.py  logging.py
  src/workflows/
    common.py    (get_or_start_run 适配、checkpointer 配置)
    builtin/research.py      (课题研究图，底座自带)
    packs/study/lecture.py   (讲义学习图，学习能力包)
  servers/study_mcp/   (study MCP server，独立进程，自己的迁移)
  config/mcp_servers.toml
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
| T2.5 | MCP Host：按 `config/mcp_servers.toml` 加载多个 stdio server；工具名 `mcp__{server}__{tool}`；按 server 默认权限和逐个工具的 `side_effect` / `data_egress` / `retry_safe` 声明（MCP 注解只作参考，不放宽权限）；server 启动失败或崩溃时故障隔离；接入一个第三方只读 server（GitHub 或 fetch） | 改配置接入新 server 不改代码；未声明的工具默认 ask 并按外部副作用处理；server 崩溃时工具返回结构化错误，run 继续 |
| T2.6 | Docker 沙箱 `run_python` | 无网络、超时、内存超限测试通过 |
| T2.7 | `save_note`（幂等）+ 问答讲解带引用；构建 E1 数据集 | E1 首跑出报告 |
| T2.8 | Ollama provider（OpenAI 兼容接口，约半天） | 用 httpx2.MockTransport 跑通和现有 provider 相同的合约测试 |

**里程碑 M1（V1 + V2）**：可演示带引用的学习问答、按配置接入的 MCP、Skills、沙箱、权限审批。预计 1 月中旬（v3.2 的 T2.5 扩大和 T2.8 约多 1–2 天），可以先写进简历。

**V3 三层记忆（约 1 周）**

| 任务 | 内容 | 验收 |
|---|---|---|
| T3.1 | episodes、daily_notes、memory_facts 表与 Repository（user_id 强制） | 跨用户召回测试 |
| T3.2 | PreCompact 归档 L2 + 每日汇总任务 | 压缩失败时 episode 已写入 |
| T3.3 | 事实提炼：相似度查重 + ADD/UPDATE/DELETE/NOOP + 版本保留 | 同一偏好变更后旧版本可追溯，召回只返回新版本 |
| T3.4 | 召回：双路 + RRF + 时间衰减 + MMR | 单测验证衰减和 MMR 去重 |
| T3.5 | `remember` / `forget` 工具（掌握度与复习调度移到 T3.7） | 删除后不再召回 |
| T3.6 | E2 记忆评测集与报告 | 三组对照出报告 |
| T3.7 | study MCP server：掌握度、答题记录（幂等）、复习调度、到期列表；独立 study schema 与迁移；stdio | 同一 `attempt_id` 调两次只加一次分；底座通过配置接入后能调用 |

**V4 LangGraph 工作流（约 1–1.5 周）**

| 任务 | 内容 | 验收 |
|---|---|---|
| T4.1 | `get_or_start_run` + 确定性 run_id + PostgreSQL checkpointer 配置；程序节点通过 ToolExecutor 调用工具 | 同一 run_id 调两次只执行一次；程序节点的工具调用有权限检查和执行日志 |
| T4.2 | 讲义学习图（学习能力包）：parse → plan → interrupt → Send explain → quiz → verify（条件重试）→ update_mastery（调用 study MCP） | 用户修改路径后回到 plan；验证失败最多重试 2 次；节点重跑不重复加分 |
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
- 自研 study MCP server 承载掌握度与间隔复习，答题结果以确定性 id 跨进程幂等写入，可被任意 MCP 客户端复用。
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
7. 什么能力做成 MCP，什么做成 Skill，什么必须留在底座？为什么工作流不放进 MCP？
8. 第三方 MCP 工具的自声明能不能信？你的权限怎么配置？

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

- **生成**：`run_id = UUIDv5(POLARIS_NS, f"{thread_id}:{node}:{subtask_id}:{attempt}")`。`POLARIS_NS` 是写死在代码里的固定 UUID。选 UUIDv5 而不是裸 SHA-256，是因为它能直接存进 PostgreSQL 的 UUID 主键。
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
- MCP 工具（v3.2）：`side_effect` / `data_egress` 来自 `config/mcp_servers.toml` 的声明，未声明按外部副作用且有数据外传处理；MCP 规范的工具注解（如 `readOnlyHint`）只作参考，不放宽权限；以后接远程 server（HTTP 传输）时，该 server 的所有工具 `data_egress = true`。MCP 返回内容按不可信处理。

### 14.5 讲义学习：答题、评分、错题回退与终止

- **流程**：出题 → 沙箱验证参考答案 → 用户答题（interrupt）→ 评分 → 答错则回退重讲该知识块并重新作答 → 写掌握度（见 §4.2 图）。
- **评分**：选择题和代码题用确定性判分（选项比对、沙箱跑测试用例）；简答题用模型按评分要点打分，评分要点在出题时一起生成并存入状态。
- **掌握度幂等**（v3.2，跨进程）：工作流生成 `attempt_id = UUIDv5(POLARIS_NS, f"{thread_id}:{item_id}:{attempt}")`，作为参数传给 `mcp__study__record_attempt`。study MCP 在自己的事务里 `INSERT INTO study.mastery_events ... ON CONFLICT DO NOTHING`，只有插入成功才更新 `study.review_schedule` 的掌握度和 `next_review_at`；冲突时返回已有结果。调用超时或 server 崩溃后，用同一个 `attempt_id` 重试，不会重复加分；节点重跑也一样。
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

## 15. 扩展边界（v3.2）

- **Skill**：固定流程、主要靠提示词的能力，如八股讲解模板、代码题讲解模板。
- **MCP server**：有自己的数据、代码或模型调用的能力，只暴露粗粒度工具。例如 study MCP 暴露 `record_attempt`、`list_due_reviews`、`get_mastery`；以后视频总结只暴露 `summarize_video`，内部流程由它自己跑。
- **留在底座**：Harness、权限、执行日志、三层记忆、RAG、工作流机制。业务工作流以能力包的形式跑在底座进程内（§4.1）。
- **不做通用定时任务**：需要定期抓取的能力（如求职邮件追踪）在自己的服务里跑定时、存状态，只把查询工具暴露成 MCP。底座已有的后台任务（入库、空闲归档、每日汇总）只服务底座自己。
- **范围**：V0–V5 只做 study MCP 和一个第三方只读 server；其他能力插件放在 §9 选做之后。
