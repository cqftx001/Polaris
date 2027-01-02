"""The report of an E3 run, made from its stored results and nothing else (Plan.md §14.7)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from statistics import mean, median
from typing import Any

from eval.report import NOT_RUN, SPLITS, Row, _share, but_judge, thinking

GROUPS = {"single": "单个 agent", "workflow": "工作流"}
KINDS = {"research": "研究", "lecture": "讲义"}
PARTS = {
    "points": "要点",
    "support": "引用支持",
    "topics": "主题覆盖",
    "exercises": "文字题",
}
type Key = tuple[str, str, int]
type Flags = list[tuple[Row, bool]]


def render(
    config: Row,
    tasks: Sequence[Row],
    answers: Sequence[Row],
    checks: Sequence[Row],
    judgements: Sequence[Row],
    interrupted: Sequence[Row],
    requests: Sequence[Row],
    human: Sequence[Row],
    judge_check: Sequence[Row] = (),
    remarks: Sequence[Row] = (),
) -> str:
    by_id = {task["id"]: task for task in tasks}
    verdicts = {(*_key(row), row["part"]): row["verdicts"] for row in judgements}
    problems = {_key(row): row["problems"] for row in checks}
    lines = ["# E3 单个 agent 对比工作流", ""]
    lines += ["由 `python -m eval.e3 report` 从存储的结果生成，不要手改。", ""]
    lines += _setup(config, tasks)
    compared = _in_both_groups(answers)
    lines += _runs(by_id, answers, compared, interrupted)
    lines += [line for row in remarks for line in (f"说明：{' '.join(row['text'].split())}", "")]
    lines += _research(by_id, compared, verdicts)
    lines += _missing(by_id, compared, judgements, verdicts)
    lines += _lectures(by_id, compared, problems, verdicts)
    lines += _cost(by_id, compared, judgements, requests)
    if config.get("research_mode") == "adaptive":
        lines += _adaptive(by_id, compared)
    lines += _not_done(compared)
    lines += _judge_check(judge_check, config["models"].get("judge"))
    lines += _human(verdicts, human)
    return "\n".join(lines) + "\n"


def _key(row: Row) -> Key:
    return row["id"], row["group"], row["repeat"]


def _setup(config: Row, tasks: Sequence[Row]) -> list[str]:
    data, models, budgets = config["dataset"], config["models"], config["budgets"]
    sizes = "；".join(
        f"{name} "
        + "，".join(
            f"{split_name} {sum(t['task'] == kind and t['split'] == split for t in tasks)} 个"
            for split, split_name in SPLITS.items()
        )
        for kind, name in KINDS.items()
    )
    limits = "；".join(
        f"{name} {budgets[kind]['max_total_tokens']} token、{budgets[kind]['max_steps']} 步、"
        f"{budgets[kind]['max_wall_seconds']:.0f} 秒"
        for kind, name in KINDS.items()
    )
    later = "、".join(sha[:10] for sha in config.get("later_git_shas", []))
    changed = "，有未提交的改动" if config["git_changes"] else ""
    prompts = "，".join(f"{name} `{sha[:12]}`" for name, sha in config["prompts_sha256"].items())
    return [
        "## 设置",
        "",
        f"- 数据集 `{data['version']}`：{sizes}。sha256：研究 `{data['research_sha256'][:12]}`，"
        f"讲义 `{data['lecture_sha256'][:12]}`，笔记清单 `{data['corpus_sha256'][:12]}`。",
        *(
            ["- 研究工作流采用 `adaptive`。对照组仍为原 E3 单 Agent。"]
            if config.get("research_mode") == "adaptive"
            else []
        ),
        "- 两组只有工作方式不同：单个 agent 用一个 run 做完整个任务，工作流分步骤做。"
        "模型、temperature、文档和整个任务的预算相同。工具也相同，只有一点例外："
        "讲义工作流由程序运行代码题来检查，单个 agent 可以用 `run_python` 自己查，但不一定会查。",
        f"- 预算：{limits}。上下文上限 {config['context_tokens']} token。",
        "- 讲义任务只比到出题为止：工作流的路径直接接受，每个主题都出了第一道题就停。",
        f"- 模型：向量 `{models.get('embedding', NOT_RUN)}`，"
        f"回答 `{models.get('answer', NOT_RUN)}`{thinking(models)}，"
        f"评分 `{models.get('judge', NOT_RUN)}`，回答和评分的 temperature "
        f"{config['temperature']}{but_judge(models)}。",
        f"- 开始于 {config['started']}，代码 `{config['git_sha'][:10]}`{changed}"
        + (f"，之后的步骤用了 {later}" if later else "")
        + f"，`uv.lock` `{config['uv_lock_sha256'][:12]}`。",
        f"- 提示词和工作流代码：{prompts}。",
        "",
    ]


def _in_both_groups(answers: Sequence[Row]) -> list[Row]:
    """A quota may have ended between the two groups of a task."""
    groups: dict[tuple[str, int], set[str]] = {}
    for row in answers:
        groups.setdefault((row["id"], row["repeat"]), set()).add(row["group"])
    return [row for row in answers if groups[row["id"], row["repeat"]] == set(GROUPS)]


def _runs(
    by_id: dict[str, Row],
    answers: Sequence[Row],
    compared: Sequence[Row],
    interrupted: Sequence[Row],
) -> list[str]:
    lines = ["## 跑了多少", ""]
    if not compared:
        return [*lines, NOT_RUN, ""]
    lines += ["| 数据 | 任务 | 跑完两组的任务 | 每个任务跑的次数 |", "|---|---|---|---|"]
    for split, split_name in SPLITS.items():
        for kind, name in KINDS.items():
            whole = sum(t["split"] == split and t["task"] == kind for t in by_id.values())
            times: dict[str, set[int]] = {}
            for row in _of(by_id, compared, split, kind):
                times.setdefault(row["id"], set()).add(row["repeat"])
            counts = sorted({len(own) for own in times.values()})
            shown = (
                "–".join(str(n) for n in dict.fromkeys([counts[0], counts[-1]])) if counts else 0
            )
            lines.append(f"| {split_name} | {name} | {len(times)}/{whole} | {shown} |")
    if all(row["repeat"] == 0 for row in compared):
        lines += ["", "每个任务只跑了一次，所以看不出波动。"]
    else:
        lines += ["", "下面各表里，百分比后面的括号是各次的最小和最大值。"]
    if left_out := len(answers) - len(compared):
        lines += ["", f"有 {left_out} 个回答只有一组跑完，不计入下面各表。"]
    if interrupted:
        lines += [
            "",
            f"有 {len(interrupted)} 次因为外部服务（额度、网络、沙箱）中断，"
            "这些任务从头重跑，中断前用掉的 token 只算进最后的总数。",
        ]
    return [*lines, ""]


def _of(
    by_id: dict[str, Row], rows: Sequence[Row], split: str, kind: str, group: str = ""
) -> list[Row]:
    return [
        row
        for row in rows
        if row["task"] == kind
        and by_id[row["id"]]["split"] == split
        and group in ("", row["group"])
    ]


type Verdicts = Mapping[tuple[str, str, int, str], list[bool] | None]


def _in_both(rows: Sequence[Row], known: Mapping[Key, Any]) -> tuple[list[Row], int]:
    """Those whose result is known for both groups, or they would be compared on other tasks. And
    how many tasks are left out."""
    unknown = {(row["id"], row["repeat"]) for row in rows if known[_key(row)] is None}
    return [row for row in rows if (row["id"], row["repeat"]) not in unknown], len(unknown)


def _mean(flags: Flags) -> str:
    """The mean of the shares of all repeats, with the lowest and the highest of them."""
    by_repeat: dict[int, list[bool]] = {}
    for row, flag in flags:
        by_repeat.setdefault(row["repeat"], []).append(flag)
    if not by_repeat:
        return "—"
    shares = [mean(own) for own in by_repeat.values()]
    if len(shares) == 1:
        return f"{shares[0]:.1%}（{sum(flag for _, flag in flags)}/{len(flags)}）"
    return f"{mean(shares):.1%}（{min(shares):.1%}–{max(shares):.1%}）"


def _research(by_id: dict[str, Row], answers: Sequence[Row], verdicts: Verdicts) -> list[str]:
    lines = ["## 研究", ""]
    answers = [row for row in answers if row["task"] == "research"]
    if not answers:
        return [*lines, NOT_RUN, ""]
    lines += [
        "- 要点：评分模型逐条判断，失败的回答每条都算没做到。"
        "“文档没有”指文档里没有答案的要点，要明说没有才算做到，已包含在前一列里。",
        "- 引用真实：程序检查引用的段落在这次任务里真的被检索到过，按每个回答里不同的引用计。",
        "- 引用支持：每个回答按固定种子抽几个带引用的句子，由评分模型判断引用的段落是否支持它。"
        "没有抽到的和没有引用的句子不在里面。"
        "只要有一个引用是编造的，这句就直接算不支持。",
        "- 没有告诉评分模型是哪一组，工作流的程序附上的来源列表也先去掉了。"
        "但它可能从写法猜出来，比如工作流报告里“没有找到依据”的小节，那是回答的内容，所以保留。",
        "",
        "| 数据 | 方式 | 回答 | 做到的要点 | 其中“文档没有”的 | 引用真实 | 引用支持 | 没有引用 "
        "| 没查完 | 失败 |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    points: dict[Key, list[bool] | None] = {}
    support: dict[Key, list[bool] | None] = {}
    for row in answers:
        failed = row["outcome"] == "failed"
        wanted = by_id[row["id"]]["points"]
        points[_key(row)] = (
            [False] * len(wanted) if failed else verdicts.get((*_key(row), "points"))
        )
        real = [one["real"] for one in row["sample"]]
        judged = verdicts.get((*_key(row), "support")) if any(real) else []
        support[_key(row)] = None if judged is None else _merged(real, judged)
    with_points, no_points = _in_both(answers, points)
    with_support, no_support = _in_both(answers, support)
    for split, split_name in SPLITS.items():
        for group, name in GROUPS.items():
            rows = _of(by_id, answers, split, "research", group)
            if not rows:
                continue
            met = [
                (row, ok, point["source"] is None)
                for row in _of(by_id, with_points, split, "research", group)
                for ok, point in zip(
                    points[_key(row)] or (), by_id[row["id"]]["points"], strict=True
                )
            ]
            supported = [
                (row, ok)
                for row in _of(by_id, with_support, split, "research", group)
                for ok in support[_key(row)] or ()
            ]
            cells = [
                len(rows),
                _mean([(row, ok) for row, ok, _ in met]),
                _mean([(row, ok) for row, ok, absent in met if absent]),
                _mean([(row, c["real"]) for row in rows for c in row["citations"]]),
                _mean(supported),
                sum(row["outcome"] != "failed" and not row["citations"] for row in rows),
                sum(row["outcome"] == "incomplete" for row in rows),
                sum(row["outcome"] == "failed" for row in rows),
            ]
            lines.append(f"| {split_name} | {name} | " + " | ".join(map(str, cells)) + " |")
    return [*lines, *_unknown({"要点": no_points, "引用支持": no_support}), ""]


def _missing(
    by_id: dict[str, Row],
    answers: Sequence[Row],
    judgements: Sequence[Row],
    verdicts: Verdicts,
) -> list[str]:
    """So that somebody can look whether the judge is right."""
    last = {_key(row): row for row in judgements if row["part"] == "points" and row["verdicts"]}
    lines = []
    answers = [row for row in answers if row["task"] == "research"]
    points = {_key(row): verdicts.get((*_key(row), "points")) for row in answers}
    points |= {_key(row): [] for row in answers if row["outcome"] == "failed"}
    answers, _ = _in_both(answers, points)  # as in the table above
    again = any(row["repeat"] for row in answers)
    for row in answers:
        judged = last.get(_key(row))
        if not judged or "missing" not in judged:
            continue
        wanted = by_id[row["id"]]["points"]
        place = row["id"] + (f"（第 {row['repeat'] + 1} 次）" if again else "")
        for ok, gone, point in zip(judged["verdicts"], judged["missing"], wanted, strict=True):
            if not ok:
                cells = [place, GROUPS[row["group"]], point["point"], "；".join(gone) or "—"]
                lines.append("| " + " | ".join(_cell(cell) for cell in cells) + " |")
    if not lines:
        return []
    return [
        *(
            "### 没做到的要点",
            "",
            "要点有几个部分时，每个部分都讲到才算。缺什么由评分模型写出。",
            "",
        ),
        *("| 任务 | 方式 | 要点 | 缺少的部分 |", "|---|---|---|---|", *lines, ""),
    ]


def _cell(text: str) -> str:
    return " ".join(text.split()).replace("|", "\\|")


def _judge_check(rounds: Sequence[Row], judge: str | None) -> list[str]:
    """What the judge made of answers that were changed on purpose, before it graded anything."""
    if not rounds:
        return []

    other = "（不是这次的评分模型）"

    def passed(row: Row) -> bool:
        enough = row["caught"] >= 0.8 * row["wrong"]
        return bool(enough and row["refused"] <= 0.2 * row["right"])

    return [
        "## 评分模型的检查",
        "",
        "评分之前，先让评分模型判断故意改错的例子。"
        "及格线事先定好：错的至少认出 80%，对的最多误判 20%。"
        "例子和评分说明是同一个作者（Claude）写的，只查了研究题的要点和引用，没有查讲义的主题和练习。"
        "所以通过只说明它能认出这类明显的错误。",
        "",
        "| 轮次 | 模型 | 内容 | 认出错的 | 误判对的 | 结果 | 说明 |",
        "|---|---|---|---|---|---|---|",
        *(
            f"| {row['round']} | `{row['model']}`{'' if row['model'] == judge else other} "
            f"| {row['part']} | {row['caught']}/{row['wrong']} "
            f"| {row['refused']}/{row['right']} | {'通过' if passed(row) else '没通过'} "
            f"| {_cell(row['note'])} |"
            for row in rounds
        ),
        "",
    ]


def _merged(real: Sequence[bool], judged: Sequence[bool]) -> list[bool]:
    left = iter(judged)
    return [one and next(left) for one in real]


def _unknown(counts: Mapping[str, int]) -> list[str]:
    listed = [f"{name} {count} 个" for name, count in counts.items() if count]
    if not listed:
        return []
    return [
        "",
        "有的任务至少有一组还没有可用的评分，那一项两组都不计入（按任务和次数算）："
        + "，".join(listed)
        + "。",
    ]


def _lectures(
    by_id: dict[str, Row],
    answers: Sequence[Row],
    problems: Mapping[Key, list[str]],
    verdicts: Verdicts,
) -> list[str]:
    lines = ["## 讲义", ""]
    answers = [row for row in answers if row["task"] == "lecture"]
    if not answers:
        return [*lines, NOT_RUN, ""]
    lines += [
        "- 主题覆盖：数据集列出的主题，学习路径里有没有，由评分模型逐个判断。失败的回答算都没有。",
        "- 合格的练习：路径里有几个主题带着能用的练习。代码题由程序在沙箱里检查：参考答案通过自己的"
        "测试，而且没有答案时每个测试都不通过。文字题由评分模型判断：只看讲义能答，要点正确。"
        "通过自己的测试不等于符合题意。工作流出题时就跑过代码题，没通过的已经丢掉重出，不在这里；"
        "单个 agent 没有这一步，所以代码题这一列对两组不是同样的比法。"
        "失败的回答没有主题，所以不在这一列里，要和“失败”一起看。",
        "- 按讲义平均：先算每份讲义里合格的比例，再取平均。两组分出的主题数不同，"
        "前一列里主题多的讲义占得更重。",
        "",
        "| 数据 | 方式 | 回答 | 主题覆盖 | 合格的练习 | 按讲义平均 "
        "| 代码题 | 文字题 | 没有练习 | 每份的主题数 | 不完整 | 失败 |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    covered: dict[Key, list[bool] | None] = {}
    good: dict[Key, list[bool] | None] = {}
    for row in answers:
        key = _key(row)
        wanted = len(by_id[row["id"]]["topics"])
        failed = row["outcome"] == "failed"
        covered[key] = [False] * wanted if failed else verdicts.get((*key, "topics"))
        judged = verdicts.get((*key, "exercises")) if row["texts"] else []
        checked = problems.get(key) if row["topics"] else []
        if judged is None or checked is None:
            good[key] = None
            continue
        said = dict(zip(row["texts"], judged, strict=True))
        good[key] = [
            not problem and (said[n] if topic["exercise"]["kind"] == "text" else True)
            for n, (topic, problem) in enumerate(zip(row["topics"], checked, strict=True))
        ]
    with_topics, no_topics = _in_both(answers, covered)
    with_good, no_good = _in_both(answers, good)
    for split, split_name in SPLITS.items():
        for group, name in GROUPS.items():
            rows = _of(by_id, answers, split, "lecture", group)
            if not rows:
                continue
            flags = [
                (row, ok, topic["exercise"]["kind"] if topic["exercise"] else "none")
                for row in _of(by_id, with_good, split, "lecture", group)
                for ok, topic in zip(good[_key(row)] or (), row["topics"], strict=True)
            ]
            has = [
                (row, ok)
                for row in _of(by_id, with_topics, split, "lecture", group)
                for ok in covered[_key(row)] or ()
            ]
            shares = [
                mean(own)
                for row in _of(by_id, with_good, split, "lecture", group)
                if (own := good[_key(row)])
            ]
            given = [len(row["topics"]) for row in rows if row["outcome"] != "failed"]
            cells = [
                len(rows),
                _mean(has),
                _mean([(row, ok) for row, ok, _ in flags]),
                f"{mean(shares):.1%}" if shares else "—",
                _mean([(row, ok) for row, ok, kind in flags if kind == "code"]),
                _mean([(row, ok) for row, ok, kind in flags if kind == "text"]),
                sum(not topic["exercise"] for row in rows for topic in row["topics"]),
                f"{median(given):g}" if given else "—",
                sum(row["outcome"] == "incomplete" for row in rows),
                sum(row["outcome"] == "failed" for row in rows),
            ]
            lines.append(f"| {split_name} | {name} | " + " | ".join(map(str, cells)) + " |")
    return [*lines, *_unknown({"主题覆盖": no_topics, "练习": no_good}), ""]


def _cost(
    by_id: dict[str, Row],
    answers: Sequence[Row],
    judgements: Sequence[Row],
    requests: Sequence[Row],
) -> list[str]:
    if not answers:
        return []
    lines = [
        "## 成本和延迟",
        "",
        "每个任务的中位数，token 是各步加起来的。模型调用按实际发出的请求算，包括重试和压缩上下文。"
        "工作流会同时做几个步骤，耗时按墙上时间算。“因预算停下”指有一步用完了分给它的预算，"
        "“超出总预算”指整个任务的用量超过了上限。",
        "",
        "| 数据 | 任务 | 方式 | 模型调用 | 工具调用 | 输入 token | 输出 token | 耗时中位数 "
        "| 耗时最大 | 因预算停下 | 超出总预算 |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for split, split_name in SPLITS.items():
        for kind, kind_name in KINDS.items():
            for group, name in GROUPS.items():
                rows = _of(by_id, answers, split, kind, group)
                if not rows:
                    continue
                cells = [
                    f"{median(row[field] for row in rows):.1f}".removesuffix(".0")
                    for field in ("calls", "tool_calls", "input_tokens", "output_tokens")
                ]
                seconds = [row["seconds"] for row in rows if row["seconds"] is not None]
                cells += (
                    [f"{median(seconds):.1f} s", f"{max(seconds):.1f} s"] if seconds else ["—"] * 2
                )
                cells += [
                    str(sum(row[field] for row in rows)) for field in ("budget_stop", "over_budget")
                ]
                lines.append(f"| {split_name} | {kind_name} | {name} | " + " | ".join(cells) + " |")
    if unknown := sum(row["seconds"] is None for row in answers):
        lines += ["", f"有 {unknown} 个回答中途换过进程，耗时不计入。"]
    totals = [
        f"{name} {len(rows)} 次请求，{sum(row['input_tokens'] for row in rows)} 输入、"
        f"{sum(row['output_tokens'] for row in rows)} 输出 token"
        for name, rows in (("回答", requests), ("评分", judgements))
        if rows
    ]
    if totals:
        lines += ["", "这次运行总共用掉的（包括中断和没有配成对的）：" + "；".join(totals) + "。"]
    return [*lines, ""]


def _adaptive(by_id: dict[str, Row], answers: Sequence[Row]) -> list[str]:
    """Per-task diagnostics for the same paired answers used in the cost table."""
    rows = [a for a in answers if a["group"] == "workflow" and by_id[a["id"]]["task"] == "research"]
    if not rows:
        return []
    lines = [
        "### 自适应研究的检索与写作",
        "",
        "各阶段列出已记账的输入和输出 token 之和。0 表示没有记录到用量，— 表示没有诊断数据。"
        "覆盖按规划器生成的检查项统计，只验证引文来自检索结果，回答质量仍看要点和引用支持评分。",
        "",
        "| 数据 | 题号 | 次数 | 规划 | 首轮检索 | 补搜 | 写作 | 覆盖 | 补搜新增 | 拒绝 | 补写 |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for row in rows:
        split = SPLITS[by_id[row["id"]]["split"]]
        cells = [split, row["id"], str(row["repeat"] + 1)]
        info = row.get("adaptive")
        if info and "stages" in info:
            for name in ("plan", "research", "retry", "write"):
                usage = info["stages"].get(name, {})
                cells.append(str(usage.get("input_tokens", 0) + usage.get("output_tokens", 0)))
            cells += [
                f"{info['checks_covered']}/{info['checks_total']}" if info["checks_total"] else "—",
                str(info["checks_recovered"]),
                str(info["rejected_findings"]),
                "是" if info["writer_supplemented"] else "否",
            ]
        else:
            cells += ["—"] * 8
        lines.append("| " + " | ".join(cells) + " |")
    return [*lines, ""]


def _not_done(answers: Sequence[Row]) -> list[str]:
    """What there is to learn from."""
    rows = [
        f"| {row['id']} | {GROUPS[row['group']]} | {row['repeat'] + 1} "
        f"| {'失败' if row['outcome'] == 'failed' else '不完整'} | {row['reason'] or '—'} |"
        for row in answers
        if row["outcome"] != "completed"
    ]
    if not rows:
        return []
    return [
        "## 失败和不完整的回答",
        "",
        "| 任务 | 方式 | 第几次 | 结果 | 原因 |",
        "|---|---|---|---|---|",
        *rows,
        "",
    ]


def _human(
    verdicts: Mapping[tuple[str, str, int, str], list[bool] | None], human: Sequence[Row]
) -> list[str]:
    """``human``: rows with id, group, repeat, part and verdicts, as the judge has them."""
    lines = ["## 人工复核", ""]
    pairs: dict[str, list[tuple[bool, bool]]] = {}
    for row in human:
        if judged := verdicts.get((*_key(row), row["part"])):
            pairs.setdefault(row["part"], []).extend(zip(row["verdicts"], judged, strict=True))
    if not pairs:
        return [*lines, "还没有做，所以评分模型是否可靠还没有验证。"]
    lines += ["| 判断 | 复核 | 一致 | 只有评分模型说对 | 只有人说对 |", "|---|---|---|---|---|"]
    for part, name in PARTS.items():
        if own := pairs.get(part):
            lines.append(
                f"| {name} | {len(own)} | {_share(a == b for a, b in own)} "
                f"| {own.count((False, True))} | {own.count((True, False))} |"
            )
    return lines
