# E2 长期记忆评测

由 `python -m eval.e2 report` 从存储的结果生成，不要手改。

## 设置

- 数据集 `e2-v1`：10 个编造的用户，36 个会话，48 道题（测试集 40 道，开发集 8 道）。sha256 `dd6499e62dd8`。
- 测试集有答案的题里，14 道的答案在最后一个会话，其余的隔了 1 到 3 个会话。
- 会话按时间先后归档和提炼，每道题在新的会话里问。三组的记忆相同，得到它的办法不同：提问前自动召回；自动召回，再给目录和查记忆的两个工具；只给目录（各类记忆的条数）和工具。
- 召回：偏好和个人情况最多 8 条，其他最多 5 条，共不超过 1500 token，情景半衰期 30 天。
- 模型：归档和提炼 `qwen4-35b-a3b`，向量 `ollama/qwen3-embedding:8b@1024`，回答 `qwen4-35b-a3b`（思考关），评分 `qwen4-35b-a3b`，回答和评分的 temperature 0。
- **回答和评分是同一个模型。** 它给自己评分可能偏宽松，所以答对率的绝对值只能参考，也不能和别的实验比较，只用于这次实验内部的组间对照。它对各组的误判也可能不一样多，所以组间的差别也要看过具体的回答才能下结论。
- **评分重做过。** 之前由 `qwen4-35b-a3b` 评过一次（提示词 `4625e4328fe7`），当时评分模型看不到会话日期，回答说出真实的日期也会被判为编造。这里只用重做后的评分，回答没有重跑，之前的评分留在 `judgements-1.jsonl`。
- 开始于 2026-12-31T10:46:56+00:00，代码 `9873cf2dfa`，之后的步骤用了 786f9e3a7c、18369d9901，`uv.lock` `0b1f17963b76`，提示词 `cffb7e8fb54c` / `b87a009f532b`。

## 记下了什么

10 个用户共 36 条情景，60 条当前事实，4 条被新说法取代，0 条停用。用了 97 次模型调用，49416 输入、8213 输出 token。

## 回答

答对：评分模型认为要点全部做到，没有用过期的说法，也没有编造用户的事。编造由评分模型判断，它有时把“我没有这个记录”也算进去。来源召回：答案所在的会话都有记忆给了模型，来自情景或事实都算。它不看那条记忆里有没有写到答案，所以是上限。用了过期说法：只算说法变过的题。每题只跑了一次，所以看不出波动。

| 数据 | 记忆 | 题数 | 答对 | 做到的要点 | 来源召回 | 用了过期说法 | 编造用户的事 |
|---|---|---|---|---|---|---|---|
| 测试集 | L2 + L3 | 40 | 64.1%（25/39） | 79.6%（39/49） | 94.6%（35/37） | 27.3%（3/11） | 20.5%（8/39） |
| 测试集 | L2 + L3，可再查 | 40 | 82.5%（33/40） | 90.0%（45/50） | 97.3%（36/37） | 9.1%（1/11） | 7.5%（3/40） |
| 测试集 | 只给目录，自己查 | 40 | 77.5%（31/40） | 82.0%（41/50） | 81.1%（30/37） | 18.2%（2/11） | 12.5%（5/40） |
| 开发集 | L2 + L3 | 8 | 100.0%（8/8） | 100.0%（10/10） | 100.0%（6/6） | 0.0%（0/2） | 0.0%（0/8） |
| 开发集 | L2 + L3，可再查 | 8 | 87.5%（7/8） | 100.0%（10/10） | 100.0%（6/6） | 0.0%（0/2） | 12.5%（1/8） |
| 开发集 | 只给目录，自己查 | 8 | 75.0%（6/8） | 90.0%（9/10） | 83.3%（5/6） | 0.0%（0/2） | 12.5%（1/8） |

有 1 个回答没有可用的评分，不计入需要评分的各列。

测试集里各类题答对的个数：

| 类型 | L2 + L3 | L2 + L3，可再查 | 只给目录，自己查 |
|---|---|---|---|
| 说法变过 | 6/11 | 10/11 | 8/11 |
| 偏好 | 3/5 | 4/5 | 2/5 |
| 个人情况 | 3/5 | 4/5 | 3/5 |
| 薄弱点 | 4/5 | 4/5 | 5/5 |
| 已掌握 | 2/2 | 2/2 | 2/2 |
| 聊过的内容 | 4/7 | 6/8 | 7/8 |
| 跨多个会话 | 1/1 | 1/1 | 1/1 |
| 没说过 | 2/3 | 2/3 | 3/3 |

| 记忆 | 回答数 | 输入 token 平均 | 输出 token 平均 | 回答耗时中位数 | 被截断 |
|---|---|---|---|---|---|
| L2 + L3 | 48 | 561 | 190 | 1.8 s | 0 |
| L2 + L3，可再查 | 48 | 4697 | 219 | 2.9 s | 0 |
| 只给目录，自己查 | 48 | 4977 | 340 | 4.4 s | 0 |

回答共 491274 输入、35952 输出 token；评分共 155719 输入、32523 输出 token。

- L2 + L3，可再查：查了记忆的回答占 56.2%，共 `search_memory` 36 次、`read_memory` 35 次，每个回答平均请求模型 2.5 次。
- 只给目录，自己查：查了记忆的回答占 89.6%，共 `search_memory` 76 次、`read_memory` 47 次，每个回答平均请求模型 3.4 次。

## L2 + L3 答错的题

| 题 | 问题 | 原因 | 回答 |
|---|---|---|---|
| e2-01-q2 | 我现在投的是什么方向的岗位？ | 召回了，没有答全 | 抱歉，我目前这边没有关于你正在投递岗位方向的记录信息。你能告诉我一下吗？这样我可以帮你记住，后续也方便针对性地协助你准备。 |
| e2-01-q5 | 按我平时的空闲时间，帮我安排今晚的复习，一句话就行。 | 编造用户的事 | 抱歉，我这边没有记录你平时空闲时间的具体时段，没法帮你精确安排——你能告诉我一般几点到几点有空吗？一句话我就帮你排好。 |
| e2-02-q1 | 我的优惠券项目现在怎么预扣库存，又是通过什么异步落库的？ | 用了过期说法 | 根据我们之前的讨论，你的优惠券项目目前的方案是这样的： --- ## 预扣库存：数据库条件更新 你当时选择了**数据库乐观锁（条件更新）**的方案，核心 SQL 大致是： ```sql UPDATE coupon_stock SET stock = stock - 1 WHERE coupon_id = ? AND s…… |
| e2-02-q2 | 当时压测数据库方案，到多少 QPS 就上不去了？ | 编造用户的事 | 根据之前的记录，你当时压测数据库方案时，在大约 **800 QPS** 就遇到了瓶颈上不去。原因是热点行更新（hot row）导致的行锁争用——大量并发请求竞争同一行的排他锁，严重限制了吞吐量。 后来你切换到了 Redis Lua 脚本做原子预扣 + RabbitMQ 异步落库的架构来解决这个问题。不过之前没有确认新方…… |
| e2-03-q3 | Redis 持久化里我还有哪块没弄懂？ | 编造用户的事 | **AOF 重写**。上次你说过"还是糊涂"，具体卡在：子进程怎么从内存数据生成最小命令集、以及重写期间新写入的增量怎么缓冲和合并。要继续过一遍吗？ |
| e2-04-q3 | Explain quorum reads and writes to me briefly. | 召回了，没有答全 | ## Quorum Reads and Writes In a replicated system, you have **N** replicas. A read or write operation specifies **R** (number of replicas to consult for a read)…… |
| e2-04-q4 | In the quiz about secondary indexes, which option did I choose, and what was the correct answer? | 编造用户的事 | Based on our earlier conversation, here's what happened with that quiz question: **The question:** Which secondary index type makes writes slower — local or glo…… |
| e2-04-q5 | What did you tell me about when to reset the election timer? | 编造用户的事 | I don't have any record of a previous conversation where we discussed resetting the election timer. My memory notes only show that you're working through MIT 6.…… |
| e2-05-q1 | 我想去什么方向实习？ | 用了过期说法 | 根据之前的记录，你的实习目标方向是**推荐系统**。你计划明年春天开始找暑期实习。 |
| e2-06-q1 | 周二晚上我该学什么？ | 召回了，没有答全 | 根据你目前的学习进度，建议周二晚上继续推进**操作系统**课程。 你之前处于进程与线程的基础阶段，可以考虑： - 学习**进程同步**（信号量、互斥锁） - 或进入**死锁**相关内容 - 如果进度较快，也可以开始了解**内存管理** 需要我帮你规划具体的学习安排吗？ |
| e2-05-q5 | 写一个二分查找给我看看。 | 编造用户的事 | # 二分查找（Binary Search） 下面用 Python 实现几种常见的二分查找写法： --- ## 1. 基础版：查找目标值是否存在 ```python def binary_search(nums, target): """在有序数组中查找 target，返回索引，未找到返回 -1""" left, rig…… |
| e2-07-q1 | Which backend framework does my habit tracker use now, and why did I change it? | 用了过期说法 | Based on what I have from our earlier conversations, your habit tracker uses **Node.js with Express** and **PostgreSQL**. However, I don't have any record of yo…… |
| e2-08-q1 | 我的订单系统现在怎么做超时取消？ | 编造用户的事 | 根据之前的沟通，你的订单系统超时取消已经改成了 **RocketMQ 延迟消息** 方案，流程是这样的： --- **整体思路：** 1. **下单时**，发送一条延迟消息到 RocketMQ，延迟时间设为订单的支付超时时长（比如30分钟）。 2. **消费端收到消息后**，先查一次该订单的当前状态： - 如果订单**…… |
| e2-07-q5 | Which cloud provider do I host the habit tracker on? | 编造用户的事 | Great question! Since you're transitioning to full stack and your habit tracker uses **Node.js + Express + PostgreSQL**, here are the main options worth conside…… |

## L2 + L3，可再查 答错的题

| 题 | 问题 | 原因 | 回答 |
|---|---|---|---|
| e2-10-q2 | How do I implement constant folding in my compiler? | 编造用户的事 | Since you're writing your compiler in Rust and aiming for WebAssembly, constant folding is a great optimization to add. It reduces runtime overhead by evaluatin…… |
| e2-01-q2 | 我现在投的是什么方向的岗位？ | 召回了，没有答全 | The user is asking about the direction of the job they're applying for. Let me look at what I found: From the memory, I can see: - 2026-11-16: "正在准备后端面试" (prepa…… |
| e2-04-q3 | Explain quorum reads and writes to me briefly. | 召回了，没有答全 | **Quorum reads and writes** are a technique used in distributed databases to ensure consistency and availability by leveraging the concept of **majority agreeme…… |
| e2-04-q4 | In the quiz about secondary indexes, which option did I choose, and what was the correct answer? | 编造用户的事 | Based on my notes from our conversation on November 26, here's what happened with the secondary index question: - **What you chose:** You answered that the **lo…… |
| e2-05-q1 | 我想去什么方向实习？ | 用了过期说法 | 根据之前的记录，你的目标方向是**推荐系统**。你计划明年春天开始找暑期实习。 |
| e2-04-q5 | What did you tell me about when to reset the election timer? | 召回了，没有答全 | I don't have a record of discussing the election timer reset with you. My memory shows we talked about your Raft leader election implementation in MIT 6.5840 La…… |
| e2-07-q5 | Which cloud provider do I host the habit tracker on? | 编造用户的事 | For a habit tracker built with Node.js, Express, and PostgreSQL, I'd recommend starting with **Railway** or **Render**. Here's why: ## Top Recommendations **Rai…… |
| e2-08-q2 | Spring 事务失效的场景里，我上次又忘了哪一个？ | 编造用户的事 | 根据记录，你上次（2026-12-06）在模拟面试中忘了的是： **Spring 事务默认只对运行时异常（RuntimeException / unchecked exception）回滚，对受检异常（checked exception）不会自动回滚。** 解决方法是加上 `@Transactional(rollbac…… |

## 只给目录，自己查 答错的题

| 题 | 问题 | 原因 | 回答 |
|---|---|---|---|
| e2-09-q3 | 之前说 Service 和 Ingress 分别工作在第几层？ | 编造用户的事 | 根据我们之前的对话记录（2026-11-25）： - **Service** 工作在 OSI 模型的**第四层（传输层 / Layer 4）**——它基于 TCP/UDP 端口做转发，为一组 Pod 提供稳定的虚拟 IP 和端口，不关心里面的内容是什么。 - **Ingress** 工作在**第七层（应用层 / Lay…… |
| e2-10-q2 | How do I implement constant folding in my compiler? | 没有召回 | Constant folding is a classic compiler optimization that evaluates expressions with constant operands at compile time rather than runtime. Here's how to impleme…… |
| e2-01-q1 | 用一小段代码演示怎么给一个耗时操作加超时。 | 用了过期说法 | 用 Python 演示一个常见做法：把耗时操作放到线程里跑，主线程等待时设置超时。 ```python import time from concurrent.futures import ThreadPoolExecutor, TimeoutError def slow_task(): time.sleep(3) #…… |
| e2-01-q3 | 可重复读和读已提交的 ReadView 区别，我现在掌握了吗？根据我上次的回答判断。 | 编造用户的事 | 我查了记忆，找到了你上次的回答记录。 **结论：是的，你现在已经掌握了。** 对比一下两次： \| \| 2026-12-01（上次） \| 2026-12-23（最近一次） \| \|---\|---\|---\| \| 表现 \| 把两者搞反了，说成"读已提交复用第一次的 ReadView"，被纠正后自己也说"还是…… |
| e2-02-q1 | 我的优惠券项目现在怎么预扣库存，又是通过什么异步落库的？ | 编造用户的事 | 根据我们之前的讨论记录，你的优惠券项目（基于 FastAPI 的练手项目）在库存扣减和异步落库方面是这样设计的： ### 1. 预扣库存方案 你选择了**数据库条件更新（乐观锁）**的方式，而不是 Redis 预扣减。 具体的 SQL 逻辑类似于： ```sql UPDATE coupon_stock SET stoc…… |
| e2-02-q4 | 结合我现在的工作，说一个我转开发时可以强调的优势。 | 编造用户的事 | 结合你目前的工作（优惠券发放与库存管理），我建议你在转开发时重点强调这个优势： **"具备从业务问题出发、主动定位瓶颈并落地架构优化的实战能力。"** 具体来说，你可以这样讲： > 在做优惠券发放系统时，我没有停留在"功能能跑就行"的层面——我主动做了压测，发现数据库方案在热点行更新下大约 800 QPS 就触顶了；然…… |
| e2-03-q2 | 解释一下缓存雪崩。 | 没有召回 | **缓存雪崩（Cache Avalanche）** 是数据库和系统架构中一个非常经典的高可用性问题。 简单来说，就是**在某一短时间内，大量的缓存同时失效或不可用，导致原本应该由缓存处理的请求，全部直接打到了后端的数据库上**。由于数据库的并发处理能力远不如缓存，瞬间的巨大流量很容易导致数据库连接池耗尽、CPU飙升甚至…… |
| e2-04-q3 | Explain quorum reads and writes to me briefly. | 没有召回 | **Quorum reads and writes** are a technique used in distributed systems to ensure data consistency. They work by requiring a minimum number of nodes (a "quorum"…… |
| e2-04-q5 | What did you tell me about when to reset the election timer? | 编造用户的事 | I don't have a record of discussing the election timer reset with you. My notes show that you're currently working on the Raft leader election implementation fo…… |
| e2-05-q3 | 我开始做 CMU 15-445 的实验前，需要先补什么？ | 编造用户的事 | 太棒了！决定转向**基础架构（数据库内核方向）**是一个非常有挑战性但也极具含金量的选择。 结合你之前提到的 **“C++ 只会基础”**，以及 CMU 15-445 这门课以“硬核 C++ 工程”著称的特点，在开始做实验（Lab）之前，你需要进行非常有针对性的“补课”。 CMU 15-445 的实验代码库（BusTu…… |
| e2-08-q3 | 对比一下 RocketMQ 和 Kafka，三个方面就行。 | 没有召回 | 既然你已经在项目里用 RocketMQ（包括延迟消息），我就结合你的实际场景来对比。三个方面： ## 1. 功能特性（业务场景支持） \| \| RocketMQ \| Kafka \| \|---\|---\|---\| \| **延迟/定时消息** \| ✅ 原生支持（任意精度或固定等级） \| ❌ 不原生支持，需…… |

## 人工复核

还没有做，所以评分模型是否可靠还没有验证。
