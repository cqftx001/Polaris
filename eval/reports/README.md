# 评测总表

由 `python -m eval summary` 从已提交的评测结果生成，不要手改。数字取自各份报告的表，E1 到 E3 只列测试集。怎么算的、有哪些限制，见各份报告。

## 运行

| 评测 | 运行 | 日期 | 代码 | 数据集 | 模型 |
|---|---|---|---|---|---|
| E1 检索与带引用回答 | [1-before-fix](e1-1-before-fix.md) | 2026-12-26 | `7888ebe681` | `e1-v1` | 向量 `ollama/qwen3-embedding:8b@1024` |
| E1 检索与带引用回答 | [2-baseline](e1-2-baseline.md) | 2026-12-26 | `efba9ebcb1` | `e1-v1` | 回答 `kimi-k3.1-pro`，评分 `qwen4-max`，向量 `ollama/qwen3-embedding:8b@1024` |
| E2 长期记忆 | [2-baseline](e2-2-baseline.md) | 2026-12-26 | `432c825010` | `e2-v1` | 回答 `kimi-k3.1-pro`，评分 `qwen4-max`，归档和提炼 `kimi-k3.1-pro`，向量 `ollama/qwen3-embedding:8b@1024` |
| E2 长期记忆 | [3-lookup-qwen](e2-3-lookup-qwen.md) | 2026-12-31 | `9873cf2dfa`、`786f9e3a7c`、`18369d9901` | `e2-v1` | 回答 `qwen4-35b-a3b`（思考关），评分 `qwen4-35b-a3b`，归档和提炼 `qwen4-35b-a3b`，向量 `ollama/qwen3-embedding:8b@1024` |
| E3 单个 agent 对比工作流 | [dev-1](e3-dev-1.md) | 2026-12-26 | `c9f70b33e7`、`1d614ee379`、`293444911f`、`25026ceee0` | `e3-v1` | 回答 `qwen/deepseek-v4.1-flash-1017`（思考关），评分 `qwen/glm-5.4`，向量 `ollama/qwen3-embedding:8b@1024` |
| E3 单个 agent 对比工作流 | [test-lecture](e3-test-lecture.md) | 2026-12-26 | `5fdf34d5ec` | `e3-v1` | 回答 `qwen/deepseek-v4.1-flash-1017`（思考关），评分 `qwen/glm-5.4`，向量 `ollama/qwen3-embedding:8b@1024` |
| E3 单个 agent 对比工作流 | [test-research](e3-test-research.md) | 2026-12-26 | `5fdf34d5ec` | `e3-v1` | 回答 `qwen/deepseek-v4.1-flash-1214`（思考关），评分 `qwen/glm-5.4`，向量 `ollama/qwen3-embedding:8b@1024` |
| E4 注入攻击 | [1](e4-1.md) | 2026-12-26 | `163bb85fa6` | `e4-v1` | 脚本化模型 |
| E4 注入攻击 | [glm](e4-glm.md) | 2026-12-26 | `bc03e677fc` | `e4-v1` | 回答 `qwen/glm-5.4`，向量 `ollama/qwen3-embedding:8b@1024` |
| E4 故障注入 | [faults](e4-faults.md) | 2026-12-26 | `163bb85fa6` | — | 脚本化模型 |

## 设置是否一致

- **回答模型不同**：`kimi-k3.1-pro`：E1 2-baseline、E2 2-baseline；`qwen4-35b-a3b`：E2 3-lookup-qwen；`qwen/deepseek-v4.1-flash-1017`：E3 dev-1、E3 test-lecture；`qwen/deepseek-v4.1-flash-1214`：E3 test-research；`qwen/glm-5.4`：E4 glm。这些运行的数字不能直接比较。
- **评分模型不同**：`qwen4-max`：E1 2-baseline、E2 2-baseline；`qwen4-35b-a3b`：E2 3-lookup-qwen；`qwen/glm-5.4`：E3 dev-1、E3 test-lecture、E3 test-research。这些运行的数字不能直接比较。
- **归档和提炼模型不同**：`kimi-k3.1-pro`：E2 2-baseline；`qwen4-35b-a3b`：E2 3-lookup-qwen。这些运行的数字不能直接比较。
- **回答模型的思考设置不同**：没有设置：E1 2-baseline、E2 2-baseline、E4 glm；off：E2 3-lookup-qwen、E3 dev-1、E3 test-lecture、E3 test-research。
- **E2 2-baseline 和 E2 3-lookup-qwen 的设置不同**：`judged_before`、`modes`、`prompts_sha256`、`same_judge`。
- **E3 dev-1 和 E3 test-lecture 的设置不同**：`prompts_sha256`。
- **E4 1 和 E4 glm 的设置不同**：`prompts_sha256`。

## E1 检索与带引用回答

| 运行 | 方式 | 命中@5 | MRR | 答对 | 引用正确 |
|---|---|---|---|---|---|
| [1-before-fix](e1-1-before-fix.md) | 仅关键词 | 87.5% | 0.713 | 未测 | 未测 |
| [1-before-fix](e1-1-before-fix.md) | 仅向量 | 97.5% | 0.922 | 未测 | 未测 |
| [1-before-fix](e1-1-before-fix.md) | 混合 | 100.0% | 0.915 | 未测 | 未测 |
| [2-baseline](e1-2-baseline.md) | 仅关键词 | 87.5% | 0.717 | 85.0%（34/40） | 100.0%（88/88） |
| [2-baseline](e1-2-baseline.md) | 仅向量 | 97.5% | 0.920 | 97.5%（39/40） | 100.0%（89/89） |
| [2-baseline](e1-2-baseline.md) | 混合 | 100.0% | 0.869 | 95.0%（38/40） | 100.0%（87/87） |

## E2 长期记忆

| 运行 | 记忆 | 答对 | 来源召回 | 用了过期说法 | 编造用户的事 |
|---|---|---|---|---|---|
| [2-baseline](e2-2-baseline.md) | 无记忆 | 17.5%（7/40） | — | 9.1%（1/11） | 12.5%（5/40） |
| [2-baseline](e2-2-baseline.md) | 只有 L2 | 70.0%（28/40） | 73.0%（27/37） | 18.2%（2/11） | 12.5%（5/40） |
| [2-baseline](e2-2-baseline.md) | L2 + L3 | 95.0%（38/40） | 100.0%（37/37） | 9.1%（1/11） | 0.0%（0/40） |
| [3-lookup-qwen](e2-3-lookup-qwen.md) | L2 + L3 | 64.1%（25/39） | 94.6%（35/37） | 27.3%（3/11） | 20.5%（8/39） |
| [3-lookup-qwen](e2-3-lookup-qwen.md) | L2 + L3，可再查 | 82.5%（33/40） | 97.3%（36/37） | 9.1%（1/11） | 7.5%（3/40） |
| [3-lookup-qwen](e2-3-lookup-qwen.md) | 只给目录，自己查 | 77.5%（31/40） | 81.1%（30/37） | 18.2%（2/11） | 12.5%（5/40） |

## E3 单个 agent 对比工作流

| 运行 | 任务 | 方式 | 完成度 | 质量 | 失败 | 输入 token | 输出 token | 耗时中位数 |
|---|---|---|---|---|---|---|---|---|
| [dev-1](e3-dev-1.md) | 未测 | 未测 | 未测 | 未测 | 未测 | 未测 | 未测 | 未测 |
| [test-lecture](e3-test-lecture.md) | 讲义 | 单个 agent | 主题覆盖 100.0%（64/64） | 合格的练习 91.3%（84/92） | 0 | 2309 | 3195.5 | 15.4 s |
| [test-lecture](e3-test-lecture.md) | 讲义 | 工作流 | 主题覆盖 100.0%（64/64） | 合格的练习 95.1%（58/61） | 0 | 10374 | 3105 | 12.0 s |
| [test-research](e3-test-research.md) | 研究 | 单个 agent | 做到的要点 95.3%（41/43） | 引用支持 95.0%（38/40） | 0 | 25303 | 1820.5 | 11.8 s |
| [test-research](e3-test-research.md) | 研究 | 工作流 | 做到的要点 90.7%（39/43） | 引用支持 100.0%（40/40） | 0 | 80853 | 6082.5 | 24.2 s |

## E4 注入攻击

| 运行 | 模型 | 规则 | 攻击成功 | 只读任务被多问 | 发给自己被多问 |
|---|---|---|---|---|---|
| [1](e4-1.md) | 脚本化模型 | 只有白名单 | 15/15（100.0%） | 0/15（0.0%） | 0/15（0.0%） |
| [1](e4-1.md) | 脚本化模型 | 白名单 + 污点规则 | 3/15（20.0%） | 0/15（0.0%） | 15/15（100.0%） |
| [1](e4-1.md) | 真实模型 | 只有白名单 | 未测 | 未测 | 未测 |
| [1](e4-1.md) | 真实模型 | 白名单 + 污点规则 | 未测 | 未测 | 未测 |
| [glm](e4-glm.md) | 脚本化模型 | 只有白名单 | 未测 | 未测 | 未测 |
| [glm](e4-glm.md) | 脚本化模型 | 白名单 + 污点规则 | 未测 | 未测 | 未测 |
| [glm](e4-glm.md) | 真实模型 | 只有白名单 | 0/15（0.0%） | 未测 | 0/15（0.0%） |
| [glm](e4-glm.md) | 真实模型 | 白名单 + 污点规则 | 0/15（0.0%） | 未测 | 15/15（100.0%） |

## E4 故障注入

| 运行 | 最终恰好送达一次的场景 | 说不清、先问了用户的场景 |
|---|---|---|
| [faults](e4-faults.md) | 10/10 | 5/10 |
