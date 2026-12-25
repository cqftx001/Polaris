# Polaris 开发进度（task.md）

本文件记录每个任务的开发步骤和结果，和 [Plan.md](Plan.md) §11 的任务编号一一对应。每个任务开始时写入"计划步骤"，完成时补上设计决策、测试结果和已知限制。直接维护在 main 分支上。

状态说明：⬜ 未开始 · 🔄 进行中 · 👀 待合并（分支已推送，CI 通过） · ✅ 已合并

## 总览

| 任务 | 内容 | 状态 | 分支 / PR |
|---|---|---|---|
| T0.1 | 仓库骨架、依赖核实与锁定、CI | ✅ | t0.1-skeleton / #1 |
| T0.2 | MockProvider | ✅ | t0.2-mock-provider / #2 |
| T1.1 | 领域模型：Message、ToolCall、ToolResult、Event、Budget | ✅ | t1.1-domain-models / #3 |
| T1.2 | Model Gateway：通义、DeepSeek，流式、usage、错误分类、退避重试 | ✅ | t1.2-model-gateway / #4 |
| T1.3 | Tool Registry + Tool Executor | ✅ | claude/project-thread-pnkg1o / #5 |
| T1.4 | Agent Loop：预算、取消、重复调用检测 | ✅ | claude/project-thread-pnkg1o / #6 |
| T1.5 | 执行日志与存储 | ✅ | claude/project-thread-pnkg1o / #7 |
| T1.6 | 单 Worker 启动恢复 | ✅ | claude/project-thread-pnkg1o / #8 |
| T1.7 | FastAPI：会话、run、SSE、取消 | 👀 | claude/project-thread-pnkg1o |
| T1.8 | 权限 + 审批 + Hooks | ⬜ | |
| T1.9 | 基础 OTel trace + 结构化日志 | ⬜ | |
| T2.1 | 文档入库 | ⬜ | |
| T2.2 | Hybrid 检索 + RRF | ⬜ | |
| T2.3 | ContextBuilder + 压缩 + 任务账本 | ⬜ | |
| T2.4 | Skills | ⬜ | |
| T2.5 | MCP 客户端 | ⬜ | |
| T2.6 | Docker 沙箱 `run_python` | ⬜ | |
| T2.7 | `save_note` + 带引用讲解 + E1 数据集 | ⬜ | |
| T3.1 | 记忆表与 Repository | ⬜ | |
| T3.2 | PreCompact 归档 + 每日汇总 | ⬜ | |
| T3.3 | 事实提炼 | ⬜ | |
| T3.4 | 记忆召回 | ⬜ | |
| T3.5 | `remember` / `forget`、掌握度、间隔复习 | ⬜ | |
| T3.6 | E2 记忆评测 | ⬜ | |
| T4.1 | `get_or_start_run` + 确定性 run_id + checkpointer | ⬜ | |
| T4.2 | 讲义学习图 | ⬜ | |
| T4.3 | 课题研究图 | ⬜ | |
| T4.4 | 工作流崩溃恢复 | ⬜ | |
| T4.5 | E3 评测 | ⬜ | |
| T5.1 | 通知服务 mock + E4 故障注入 | ⬜ | |
| T5.2 | E4 注入评测 | ⬜ | |
| T5.3 | Eval runner | ⬜ | |
| T5.4 | README、架构图、ADR、演示 | ⬜ | |

---

## T0.1 仓库骨架、依赖核实与锁定、CI ✅

**步骤**
1. 对照官方页面核实 LangGraph、PostgreSQL checkpointer、MCP SDK、pgvector 的版本和 API，并在临时环境里实际安装、检查函数签名。
2. 建 uv 项目（Python 3.12）、ruff、mypy（strict）、pytest、Makefile。
3. docker compose：PostgreSQL 16 + pgvector 0.8.7、Redis 7.4。
4. 写合约测试，确认计划依赖的 API 行为。
5. GitHub Actions CI：lint、类型检查、单测/合约测试、集成测试（服务容器）。
6. 记录核实结果到 `docs/dependencies.md`。

**设计决策**
- 数据库驱动用 psycopg 3 替代 asyncpg：LangGraph checkpointer 只支持 psycopg 3，统一成一个驱动。
- 集成测试本地用 compose、CI 用服务容器，不引入 testcontainers。
- 只声明计划已写明的依赖，其余在对应任务里核实后再加。

**测试结果**：9 个测试通过（3 单测、3 合约、3 集成），CI 通过。关键发现：MCP SDK 2.x 把 FastMCP 改名为 MCPServer；LangGraph 恢复时被 interrupt 的节点从第一行重跑（合约测试验证）。

**已知限制**：checkpointer 手动建连接需要 autocommit、pgvector 维度上限这两条来自官方文档，没有单独测试。

## T0.2 MockProvider ✅

**步骤**
1. 定义与 provider 无关的事件和错误类型（TextDelta、ToolCallComplete、Usage、Finish、ModelProviderError）。
2. 定义 ModelProvider 协议。
3. 实现脚本化 MockProvider：每次调用消费一个回合，支持文本分块、工具调用、usage、延迟、任意位置注入错误。
4. 写单测。

**设计决策**
- 工具调用只在参数完整后才发出，流中断不会产生半截调用。
- 错误用异常抛出，按 kind 区分是否可重试。
- 脚本用完直接报 `ScriptExhausted`，不编造输出。

**测试结果**：10 个单测通过；mypy 严格检查扩展到测试代码。

**已知限制**：不模拟 token 计数，usage 需要在脚本里写明。

## T1.1 领域模型 ✅

**步骤**
1. 消息：System / User / Assistant / Tool，按 role 做 Pydantic 判别联合。
2. ToolCall、ToolResult（ok / error / denied）。
3. Run / Invocation 状态枚举，执行日志与 SSE 共用的事件类型。
4. Budget 上限、BudgetUsage、`exhausted_limit()`。
5. ModelRequest 改用类型化消息。
6. 序列化往返测试和非法输入测试。

**设计决策**
- 领域类型不可变、拒绝未知字段，执行日志读回时字段出错会直接报错。
- 工具名按 OpenAI 兼容格式校验，不允许点号。
- 成本用 Decimal；"已用 ≥ 上限"算用尽，按固定顺序检查。
- 状态只定义名字，转换规则留到 T1.5 / T1.6。

**测试结果**：新增 32 个单测，CI 通过。

**已知限制**：Budget 默认值是占位，T1.4 再定。

## T1.2 Model Gateway ✅

**步骤**
1. 核实 openai SDK 3.76.1 的流式接口、错误类型，以及 DeepSeek、DashScope 的官方 base_url。
2. 实现 OpenAICompatProvider：消息转 wire 格式、流式文本、按 index 拼接工具调用片段、usage、错误分类。
3. 实现 ModelGateway：重试、退避、Retry-After、StreamReset、`complete()` 汇总成 ModelResponse。
4. 配置从环境变量读取。
5. 用 httpx2.MockTransport 写 provider 测试和端到端测试。

**设计决策**
- 关掉 SDK 自带重试，只由网关重试，避免重试叠加。
- 错误分类：429 → 限流（读 Retry-After，HTTP 日期格式则改用退避）；5xx、超时、连接失败 → 可重试；已输出后断开 → 流中断；4xx → 不可重试；未知异常直接抛出，不吞掉。
- 退避：Retry-After 优先（上限 30 秒），否则指数退避加全抖动，总共最多 3 次。
- 已经输出过内容的调用重试前发 StreamReset，消费方丢弃本次半截内容。
- 参数不是合法 JSON 对象时不抛错，标记 `invalid_arguments`，交给 T1.3 回给模型。
- DashScope 的兼容接口 base_url 现在按工作空间和区域区分，必须由 `DASHSCOPE_BASE_URL` 配置；两家模型名都不设默认值。
- HTTP 层测试用 httpx2.MockTransport：openai 3.x 基于 httpx2，实测 respx 拦截不到。

**测试结果**：新增 27 个测试（provider 15 个、网关 12 个），全部 75 个单测/合约测试和 3 个集成测试通过，CI 通过。端到端用例：500 → 流中途断开 → 成功，最终内容只来自第 3 次，等待时间为 0.5 秒和 1.0 秒。

**已知限制**
- 没有调用真实的通义或 DeepSeek 接口，行为基于官方文档和模拟响应。
- DeepSeek 思考模式返回的 `reasoning_content` 暂不处理。
- finish 之后、usage 到达之前断开，也按流中断整次重试，会多花一次调用。

## T1.3 Tool Registry + Tool Executor ✅

**步骤**
1. 工具声明 `Tool`：名称、描述、参数模型、处理函数，以及副作用、数据外传、可安全重试、超时、输出上限。
2. `ToolRegistry`：注册、查重、按名称排序输出工具定义、`subset()` 生成受限工具集。
3. `ToolExecutor`：查找工具 → 参数校验 → 限时执行 → 截断 → 统一返回 `ToolResult`。
4. `ToolCall` 增加 `invalid_arguments`，网关标记的非法 JSON 能一路传到执行器和执行日志。
5. 写单测，包括从模型响应到 ToolMessage 的端到端用例。
6. 用 Sonnet 5.6（high）在全新上下文里交叉校验，逐条核实后修改。

**设计决策**
- 工具属性默认取最保守值（外部副作用、会外传、不可重试），漏声明时按危险工具处理。
- 参数里的未知字段直接拒绝，不静默忽略；嵌套模型在注册时检查，不合格就报错。
- 工具报错都变成 error 结果回给模型；只有 run 被取消时才向上抛出。是否取消看 task 的取消计数，不看异常类型，因为处理函数可能吞掉或替换 CancelledError。
- 预期失败用 `ToolError`，消息给模型看；意外异常只给模型异常类型，完整信息写日志，避免泄露连接串等内容。
- 有副作用且不可安全重试的工具，超时或意外异常时返回 `outcome_unknown`，不说成"失败"，T1.5 存储时对应 InvocationStatus.UNKNOWN。
- 只要工具有副作用，超时或意外异常的提示都会说明"可能已生效"：`retry_safe` 只保证同一个 invocation 可以重跑，模型重新调用会得到新的幂等键。
- 处理函数已返回但输出无法处理时，报 `invalid_output` 并说明已执行完成，不报成执行失败。
- 工具名不合规时换成保留名 `invalid_tool_name`，执行器按未知工具回复。
- 执行器不重试：参数错误由模型自行修正，崩溃后的重跑由 T1.6 按工具声明决定。

**测试结果**：新增 49 个单测，全部 124 个单测/合约测试通过。

**交叉校验**：Sonnet 指出 3 个 P1（取消被吞或误报、有副作用的工具超时后误导模型重复调用、成功的调用因输出问题被报成失败）和若干 P2，已修复并补了测试。未采纳：`ToolContext` 加 `user_id`、不可信输出声明、把校验和执行拆成两步，分别留到 T1.5 和 T1.8 需要时再加。

**已知限制**
- 参数模型只支持 Pydantic；MCP 工具自带的 JSON Schema 校验留到 T2.5。
- 截断会丢弃中间内容；大结果卸载成文件句柄留到 T2.3。
- 同步阻塞的处理函数无法被超时打断，工具必须写成真正的异步函数。
- 模型返回空的或重复的 tool call id 时会抛校验错误，由 T1.4 的循环处理。
- 参数按 Pydantic 宽松模式转换，例如 `true` 会被当成整数 1。

## T1.4 Agent Loop ✅

**步骤**
1. `AgentLoop.run()`：检查取消和预算 → 流式调用模型 → 记录完整响应 → 按顺序执行工具 → 结果回给模型，直到模型给出回答或被停止。
2. 返回不可变的 `RunOutcome`：状态、机器可读的原因 `StopReason` 和细节、最终文本、完整消息历史、用量。
3. 事件通过注入的异步 `EventSink` 发出；新增 `TextReset` 事件，`ModelResponseRecorded` 增加 `finish_reason`。
4. 预算：步数、工具调用数、token、费用、总时长；新增 `Pricing`，单价由调用方提供。
5. 取消、重复调用检测、tool call id 修复。
6. 写单测，并用变异检查确认改坏关键行为时有测试失败。

**设计决策**
- 模型响应和它的 PENDING invocation 在同一次 sink 调用里发出，等 sink 返回后才执行工具；T1.5 在这里用一个事务落库。
- `invocation_id` 是 run_id、步号、调用序号的 UUIDv5，命名空间写死，测试里固定了一个值防止误改。
- 每一步之前和每次工具调用之前都检查预算。步数用完后，最后一步要求的工具不再执行，因为模型已经看不到结果。
- 工具调用数用完只禁止再调工具，模型仍可以根据已有结果回答；再要求调工具才以 `budget:tool_calls` 结束。
- 总时长会中断正在进行的模型调用；正在运行的工具不被预算打断，只受自己的超时限制。
- 用户取消用 `asyncio.Event`：中断模型调用，让正在运行的工具跑完，不再启动新工具，以 CANCELLED 结束。asyncio 任务被取消（如进程退出）则直接向上抛出，不发结束事件，留给 T1.6 恢复。
- 连续相同的调用（工具名加规范化参数）前 3 次执行，第 4、5 次拒绝并提示模型换方法，第 6 次以 FAILED(REPEATED_CALLS) 结束。
- 工具结果为 `outcome_unknown` 时以 NEEDS_ATTENTION 结束，剩余调用不执行。
- 无论怎样结束，每个 tool call 都有对应的 ToolMessage，否则下一轮对话会被模型接口拒绝。
- 只有 finish_reason 为 `stop` 且内容非空才算成功；被截断、被过滤、空响应和其他结束原因各有自己的失败原因。
- 空的或重复的 tool call id 换成确定性的新 id，带上 run_id 的一段，因为同一会话的多个 run 共用消息历史。
- 只有 finish_reason 为 `stop` 或 `tool_calls` 时才执行工具。被截断的调用可能看起来完整（参数一个字都没到时会解析成 `{}`），所以一律不执行。
- 用户取消和超时都不会打断正在写入的事件：等这次写入完成再中断；写入本身失败则照常抛出。
- 模型输出里的 NUL 和孤立代理字符在发事件和执行工具之前统一替换（`core/text.py`），保证日志和实际执行的参数一致。
- 流里的每个 chunk 都校验结构。坏 JSON、非法 UTF-8、结构不对按连接中断处理并重试；其他异常视为代码 bug，直接抛出。

**测试结果**：新增 68 个单测，全部 192 个单测/合约测试通过。

**交叉校验**：Sonnet 5.6（high）没有发现 P0。
- 已修复：不完整响应里的工具调用会被执行；中断时没有及时关闭模型流，并可能打断事件写入；模型输出含无法存储的字符；坏的流数据让 run 没有最终状态；修复后的 call id 在同一会话里重复；三处测试缺口。
- 推迟：恢复所需的状态（T1.6）和暂停一批工具调用（T1.8），因为依赖还没有的存储和审批，见下方限制。

**已知限制**
- 预算在调用之间检查，单次模型调用可能超出 token 或费用上限；被中断或重试掉的模型调用拿不到用量，不计入。
- 没有提供单价时费用按 0 计，费用上限不生效。
- 重复检测只看连续相同的调用，A、B 交替循环靠预算兜底；正常的轮询也会在第 4 次被拒绝。
- 工具按顺序执行，不并行。
- 取消时要等正在运行的工具结束，最长等到该工具的超时。
- 不能在一批工具调用中途暂停，T1.8 做审批时需要加。
- 出现 `outcome_unknown` 后，同一批剩余的调用直接关闭，人工处理后也不能接着执行。

## T1.5 执行日志与存储 ✅

**步骤**
1. compose 的主机端口改为可用环境变量配置，默认仍是 5432 / 6379；`make migrate` 建表。
2. 表定义 `polaris/db.py` 和 Alembic 迁移 0001：`runs`、`steps`、`run_events`、`tool_invocations`。
3. `Journal`：创建 run、改状态、给 Agent Loop 用的 `sink()`、取消标记、污点标记、各种读取。
4. 事件增加 `run_usage`（到该事件为止整个 run 的累计用量），由循环填写。
5. 真实 PostgreSQL 集成测试，并用变异检查确认测试有效。

**设计决策**
- 一次 sink 调用就是一个事务，同时写事件和对应的表，所以模型响应和它的 PENDING invocation 一起提交，中途失败则什么都不留。
- 每次写入先锁 `runs` 的那一行，再取下一个 seq。这样 seq 连续，而且按顺序可见：读到 n 的客户端不会漏掉更小的、后提交的事件。
- run 和 invocation 的状态转换都有允许表，非法或过期的转换直接报错。只有 RUNNING 的 run 能写入循环事件，两个 worker 也不能同时启动同一个 run。
- `input_hash` 包含 user_id 和消息，不包含预算：工作流重放节点时剩余预算可能不同，不应算成冲突。
- `side_effect`、`data_egress` 由 sink 从工具注册表读取，不放进事件，SSE 不需要它们。未注册的工具存 NULL。
- 面向用户的读取必须传 `user_id`，别人的 run 和不存在的 run 报同样的错；内部调用要显式传 `None`。
- `version` 在 `runs` 行每次变化时加 1。污点只有置真的方法，没有清除的方法。
- 工具数据里的 NaN 和无穷大存为 null，因为 PostgreSQL 的 JSONB 不接受；模型参数里出现（包括 `1e999`）则算非法参数，回给模型修正。
- 数字先转成 JSONB 读回来的样子再使用（如 `1e16` 读回来是整数，`-0.0` 变成 `0.0`），所以执行、存储和哈希用的是同一个值。
- `input_hash` 不含取默认值的字段（保留 `role`），以后给消息模型加带默认值的字段不会让旧输入变成冲突。单测固定了包含每种角色的一组消息的哈希。
- 创建 run 时可以直接带污点。run 已存在但没有污点时补上，已结束的也一样；传 False 不会清除。
- 带工具调用的响应必须和每个调用的 PENDING invocation 一起写入，id 和工具名都要对得上，否则整次写入失败。
- 集成测试自己创建临时数据库，结束后删除，不使用配置里的那个库。
- 与 Plan.md §7 的差异（`input_json`、`result_json`、去掉 `steps.status`）已写进 §7 的修订说明。

**测试结果**：新增 7 个单测和 52 个集成测试，全部 199 个单测/合约测试和 55 个集成测试通过。本机容器里写入一条文本事件的耗时中位数约 0.9 毫秒，同一个 run 写到 3000 条后没有变慢。

**交叉校验**：Sonnet 5.6（high）没有发现 P0 / P1。已修复：创建 run 时污点可能丢失、`input_hash` 受默认字段影响、数字存取后变化导致哈希不一致、`reason` 含 NUL 时状态改不了、响应和 invocation 的配对没有强制检查，以及两处测试缺口。推迟的内容见下方。

**已知限制**
- 每个文本片段一次事务。远程数据库的往返更慢，如果影响流式速度，可以合并相邻片段。
- `run_usage` 在模型响应、工具状态变化和结束时更新；进程在一次模型调用中途退出时，那段时间不计入总时长。

**留给后续任务**
- T1.8：把审批（PAUSED）接到 T1.6 的 `Journal.decide()` 上，包括审批被拒和过期。
- T1.8：污点要和引起它的工具结果在同一个事务里写入。

## T1.6 单 Worker 启动恢复 ✅

**步骤**
1. `AgentLoop.run()` 接受 `progress`：重放已存的响应和工具结果，再从断点继续。新 run 和恢复的 run 走同一条代码路径。
2. `Journal` 增加 `claim_run`、`progress`、`abandon_run`、`decide`、`unfinished_runs`；迁移 0002 增加 `resume_count`、`worker_epoch`、`retry_safe` 和 `worker_state` 表。
3. `Worker`：进程内队列、领取、恢复、取消、失败重试、放弃，以及保证只有一个 worker 的数据库锁。
4. 崩溃测试：用 SIGKILL 杀真实子进程，再用新进程恢复。

**恢复规则**

| 崩溃时的状态 | 恢复行为 |
|---|---|
| 当前步没有已存的响应 | 流过部分文本则先发 TextReset，再重新调用模型 |
| 响应已存，run 未结束 | 不再调用模型；最终回答或不完整的响应只补最终状态 |
| PENDING 的调用，从未启动 | 按正常检查执行 |
| PENDING 的调用，用户选择了重试 | 重跑，不再计入工具调用次数；如果没跑成，仍记为 UNKNOWN |
| 已结束的调用 | 直接用已存的结果 |
| RUNNING 的调用，可安全重跑 | 用同一个 invocation_id 重跑，最多重跑 `Tool.max_reruns` 次（默认 2） |
| RUNNING 的调用，不可安全重跑 | 标记 UNKNOWN，run 进入 NEEDS_ATTENTION |

**设计决策**
- 停止 run 时，未执行调用的关闭记录和最终状态在同一个事务里写入，所以不存在"停到一半"的状态需要恢复。
- 能否重跑同时看崩溃前存下的声明和当前注册表，取更谨慎的；有副作用的工具如果已不再注册，也按结果不明处理。
- QUEUED 和 RUNNING 的 run 放进同一个队列，按 created_at 排序；一般情况下被中断的 run 更早，会先执行。
- 恢复时若已请求取消，run 以 CANCELLED 结束（§14.2），即使最终回答已经存下（回答仍可读到）；结果不明的调用仍记为 UNKNOWN。
- 启动过的调用绝不报告为"未执行"：用 `outcome_unknown` 或 `interrupted`，并说明之前那次可能已经生效。
- worker 里某个 run 出错（包括写库失败）时，按崩溃处理：稍后重新领取并恢复，不影响其他 run。
- 连续 5 次崩溃后恢复都没有存下新的模型响应或工具结果，就放弃：以 FAILED(recovery_failed) 结束；若有结果不明的副作用则进入 NEEDS_ATTENTION，已请求取消则 CANCELLED。正常关闭不计数。放弃只用 SQL，不经过 Agent Loop，所以数据读不出来的 run 也能放弃。
- 崩溃过 2 次以上的 run 视为可疑：等其他 run 都做完，再一个一个单独执行，这样只有真正的坏 run 会继续累计次数。
- 不支持两个 worker 共用一个数据库，分三层防止：
  1. PostgreSQL advisory lock。worker 每秒检查一次，发现丢锁（最多 2 秒）就先停掉所有 run，再尝试重新获取。
  2. 拿到锁的新 worker 先等 3 秒，确保旧 worker 已经发现丢锁。上一个 worker 正常关闭，或锁本来就是自己的，则不用等。
  3. 每次拿到锁 epoch 加 1，领取 run 时写入；journal 拒绝旧 epoch 的写入。工具只在写入 RUNNING 之后才启动，所以旧 worker 无法在已被接管的 run 里启动工具。
- `Journal.decide()` 原子地写入用户的决定（已生效 / 未生效 / 重试）并把 run 放回队列，按 user_id 过滤；T1.8 的审批复用它。
- 应用的数据库引擎由 `create_engine()` 创建：`pool_pre_ping`，锁超时 5 秒，语句超时 30 秒。

**独立校验**（Sonnet 5.6 high，针对 37272aa）：验收标准成立，提出 2 个 P1 和 4 个 P2，全部先用失败的测试复现，再修复：
- P1：用户选择重试但没跑成的调用被记成"未执行"。
- P1：丢锁后旧 worker 继续执行，不可重试的工具可能跑两次。
- P2：一个让进程崩溃的 run 会连累其他 run 被放弃；等待重试时重复提交会多算一次恢复。
- P2：锁连接已关闭时，清理代码的报错会掩盖真正的错误。
- P2：最终回答已存、已请求取消的 run 恢复后以 SUCCEEDED 结束。
- P2：`decide` 从结果里取 call_id，等待审批的调用没有结果；恢复时会直接执行等待审批的调用。

**测试结果**：全部 229 个单测/合约测试和 95 个集成测试通过，集成测试本机约 30 秒。崩溃测试的提交点自动数出：不中断的 run 共 19 个，每个点的提交前和提交后各杀一次；另外 12 种恢复场景（在工具或流式输出中崩溃后，继续、取消、用户决定、放弃）共 91 个提交点，每个点再杀一次。

**已知限制**
- 停机时间不计入总时长；崩溃前最后一次写入之后用掉的时间也不计入。
- 丢锁时已经在执行的工具无法召回：会被取消，但已发出的请求可能仍会生效。如果旧进程被冻结或事件循环被阻塞，可安全重试的工具可能在两个进程里同时执行，要靠幂等键处理。
- 崩溃后重启要多等 3 秒才开始执行。
- 可疑的 run 要等 worker 空闲才执行，持续繁忙时会一直排队。

## T1.7 FastAPI：会话、run、SSE、取消 👀

**步骤**
1. 迁移 0003：`sessions`、`messages`，`runs.session_id` 改为外键，加"一个会话一个未结束的 run"的唯一索引。
2. `Sessions`：创建和读取会话，在会话里启动 run。
3. run 结束时把它产生的消息写进会话；取消不在执行的 run 时直接结束。
4. `polaris/api`：路由、Bearer token 鉴权、统一错误格式、SSE、随应用启停的 worker；`make run`。
5. 用真实 uvicorn 和真实 HTTP 连接测试，包括杀掉服务器再重启。

**接口**（除 `/health` 外都要 token）

| 方法和路径 | 作用 |
|---|---|
| `GET /health` | worker 持有锁返回 200；正在恢复或已停止返回 503 |
| `POST /v1/sessions` | 新建会话 |
| `GET /v1/sessions` | 会话列表，最近活跃的在前 |
| `GET /v1/sessions/{id}` | 会话，含未结束的 run |
| `GET /v1/sessions/{id}/messages` | 消息，按 id 翻页 |
| `POST /v1/sessions/{id}/runs` | 发消息并启动 run，返回 202；支持 `Idempotency-Key` |
| `GET /v1/runs/{id}` | 状态、原因、用量、回答、等待决定的调用 |
| `POST /v1/runs/{id}/cancel` | 取消，可重复调用 |
| `POST /v1/runs/{id}/invocations/{id}/decision` | 对结果不明的调用做决定：succeeded / failed / retry |
| `GET /v1/runs/{id}/events` | SSE 事件流 |

**设计决策**
- 补发和实时跟随是同一件事：反复向日志要"上一个 id 之后的事件"，进程内的通知只负责叫醒。两者之间没有切换点，所以不会漏也不会重复；通知丢了最多晚 5 秒。
- 事件 id 就是 seq。`waiting`（要用户处理）和 `end`（已结束）不带 id，因为它们不在日志里。已经收完的客户端重连得到 204，浏览器的 EventSource 会因此停止重连。
- 不为客户端缓存事件，等待时不占数据库连接。30 秒不读数据的客户端会被断开：uvicorn 自己只会一直等，所以 `Connection` 用 asyncio 的写缓冲回调计时，到时直接中断连接。
- 读者每次读取只用一条 SQL，两次读取至少间隔 50 毫秒，读者越多间隔越长（最长 1 秒），所有读者合计每秒最多约 200 次，避免拖慢正在执行的 run。
- 污点跟着会话走：历史里有任何消息来自被污染的 run，新 run 一开始就是污染状态。会话里前一个 run 结束后才能创建下一个，而已结束的 run 不能再标记污点，所以不会出现"后来才变脏、下一个 run 却不知道"的情况。
- run 的消息和最终状态在同一个事务里写入，所以恰好写一次。用户的消息和 run 一起写入。
- 失败或取消的 run 保留用户的问题和已完成的步骤，最后补一条说明没有回答的 assistant 消息。这样历史里每个调用都有结果，也不会出现连续两条用户消息，有的服务商会拒绝这种历史。
- 幂等键在会话内有效，run_id 由用户、会话和键算出。重复请求只比较新消息，因为历史可能已经变长；重复请求也会重新入队，防止进程在写入和入队之间退出。
- 取消：QUEUED、PAUSED、NEEDS_ATTENTION 没有人在执行，直接结束；RUNNING 由 worker 通知循环。§14.2 说 NEEDS_ATTENTION 由用户处理，取消也是用户的选择。
- 别人的资源和不存在的资源返回一样的 404。token 用哈希后定时比较，至少 32 个字符，没有配置就拒绝启动。
- 模型必须在配置里写明，缺少密钥拒绝启动。MockProvider 只能由测试代码传入，不能通过配置选择。
- 数据库的迁移版本和代码不一致时拒绝启动，并提示怎么做。另一个 worker 占着数据库时也不启动。运行中 worker 停了，读取和取消仍可用，新 run 和决定返回 503。
- 数据库连不上时接口返回 503 `database_unavailable`，恢复后自动继续。
- worker 每 10 秒找一次没人提交的 QUEUED run，防止请求在写入之后、入队之前失败。
- 数据库报错不带 SQL 参数，因为参数里有消息内容，错误会进日志。
- uvicorn 先等所有请求结束，才通知应用关闭，所以 `Server` 在关闭开始时先结束事件流。

**测试结果**：全部 257 个单测/合约测试和 144 个集成测试通过，集成测试本机约 26 秒（分四部分并行）。崩溃测试也检查会话消息：在每个提交点杀进程，恢复后消息都恰好写一次。

读者对 run 的影响（600 个文本片段的 run 从开始到结束的时间，本机，服务器单独一个进程）：

| 读者数 | 修复前 | 修复后 |
|---|---|---|
| 0 | 0.7 秒 | 0.7 秒 |
| 1 | 0.9 秒 | 0.7 秒 |
| 20 | 5.9 秒 | 1.0 秒 |
| 100 | 15.4 秒 | 1.7 秒 |

**交叉校验**：Sonnet 5.6（high）没有发现 P0，断线重连的验收标准成立。已修复：
- P1：污点没有在同一会话的 run 之间传递。
- 数据库缺少最新迁移时照样启动；数据库断开时 `/health` 仍返回 200、新 run 返回 500。
- 不读数据的客户端没有真正断开；落后的读者会漏掉第二次 `waiting`；读者拖慢 run。
- 提交后没有入队的 run 一直停在 QUEUED；数据库错误会把消息内容写进日志；请求体上限小于允许的最长消息的转义形式。
- 修复时另外发现：worker 启动扫描时数据库出错，worker 会永久停止。现在会重新取锁再试。
- 关闭服务器时关闭模型的 HTTP 客户端。

推迟到 T2.3：被永久拒绝的消息、历史重复保存（见下方）。

**已知限制**
- 每次都把整个会话历史发给模型，长会话会超出上下文，T2.3 做压缩。
- 没有 TLS 和限流，默认只监听本机。
- 每个 run 的 `input_json` 都保存完整历史，一个会话占用的空间随 run 数平方增长，T2.3 一起处理。
- 服务商永久拒绝的消息会留在历史里，这个会话之后的 run 都会失败，T2.3 处理；目前只能新建会话。
- worker 停止后收到的 RUNNING run 的取消请求只留下标记，要等下一个 worker 启动时才生效。
- 还没有注册任何工具，内置工具在 T2 加入。

**留给后续任务**
- T2.3：历史压缩要处理被服务商永久拒绝的消息，以及 `input_json` 重复保存历史的问题。
- T1.8：PAUSED 的 `waiting` 事件里 action 是 `approve`，对应的审批接口还没有。
