"""The report of an E1 run, made from its stored results and nothing else (Plan.md §14.7)."""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from math import ceil
from statistics import mean, median
from typing import Any

from eval import reviews as other_models

Row = dict[str, Any]

MODES = {"keyword": "仅关键词", "vector": "仅向量", "hybrid": "混合"}
SPLITS = {"test": "测试集", "dev": "开发集"}
CATEGORIES = {
    "mysql": "MySQL",
    "redis": "Redis",
    "network": "网络",
    "os": "操作系统",
    "java": "Java 与并发",
    "jvm": "JVM",
    "spring": "Spring",
    "distributed": "分布式",
    "ai": "AI 与 Agent",
}
NOT_RUN = "未测"
THINKING = {"on": "（思考开）", "off": "（思考关）"}


def thinking(models: Mapping[str, str]) -> str:
    """Whether the model that answers was told to think. Nothing if it was not told."""
    return THINKING.get(models.get("answer_thinking", ""), "")


def but_judge(models: Mapping[str, str]) -> str:
    """After the temperature: it is not that of a judge that is asked through ``claude``."""
    by_program = models.get("judge", "").startswith("claude-code/")
    return "（评分除外：经 Claude Code，不能设）" if by_program else ""


def render(
    config: Row,
    questions: Sequence[Row],
    searches: Sequence[Row],
    answers: Sequence[Row],
    judgements: Sequence[Row],
    human: Sequence[Row],
    reviews: Sequence[Row] = (),
) -> str:
    by_id = {question["id"]: question for question in questions}
    lines = ["# E1 检索与带引用回答评测", ""]
    lines += ["由 `python -m eval.e1 report` 从存储的结果生成，不要手改。", ""]
    lines += _setup(config, questions)
    lines += _searches(by_id, searches)
    lines += _answers(by_id, answers, judgements)
    lines += _human(judgements, human)
    # Not those without an answer in the notes: they are not part of what counts as right.
    judged = [row for row in judgements if row["verdict"] and by_id[row["question"]]["answerable"]]
    lines += other_models.section(
        reviews, {_key(row): _right(row["verdict"]) for row in judged}, MODES
    )
    return "\n".join(lines) + "\n"


def _setup(config: Row, questions: Sequence[Row]) -> list[str]:
    data, models, search = config["dataset"], config["models"], config["search"]
    answerable = [q for q in questions if q["answerable"]]
    sizes = "，".join(
        f"{name} {sum(q['split'] == split for q in answerable)} 道"
        for split, name in SPLITS.items()
    )
    later = "、".join(sha[:10] for sha in config.get("later_git_shas", []))
    changed = "，有未提交的改动" if config["git_changes"] else ""
    return [
        "## 设置",
        "",
        f"- 数据集 `{data['version']}`：{len(answerable)} 道有答案的题（{sizes}），"
        f"另有 {len(questions) - len(answerable)} 道笔记里没有答案的题。"
        f"题目 sha256 `{data['questions_sha256'][:12]}`。",
        f"- 笔记：{data['corpus']} 的 `{data['corpus_folder']}/`，"
        f"提交 `{data['corpus_commit'][:10]}`。",
        f"- 三组只有检索方式不同。切块上限 {search['chunk_chars']} 字、重叠 "
        f"{search['overlap_chars']} 字，每路取前 {search['candidates']} 个，"
        f"RRF k={search['rrf_k']}，"
        f"给模型前 {search['passages_in_prompt']} 段。",
        f"- 模型：向量 `{models.get('embedding', NOT_RUN)}`，"
        f"回答 `{models.get('answer', NOT_RUN)}`{thinking(models)}，"
        f"评分 `{models.get('judge', NOT_RUN)}`，temperature {config['temperature']}"
        f"{but_judge(models)}。",
        f"- 开始于 {config['started']}，代码 `{config['git_sha'][:10]}`{changed}"
        + (f"，之后的步骤用了 {later}" if later else "")
        + f"，`uv.lock` `{config['uv_lock_sha256'][:12]}`，"
        f"提示词 `{config['prompts_sha256']['answer'][:12]}` / "
        f"`{config['prompts_sha256']['judge'][:12]}`。",
        "",
    ]


# --- search ---


def _searches(by_id: dict[str, Row], rows: Sequence[Row]) -> list[str]:
    lines = ["## 检索", ""]
    rows = [row for row in rows if by_id[row["question"]]["answerable"]]
    if not rows:
        return [*lines, NOT_RUN, ""]
    lines += [
        "命中指前 N 段里至少有一段含有标注的答案原文（计划里的 Recall@5 就是这里的命中@5）。"
        "MRR 看前 20 段。检索没有随机性，所以每题只跑一次。",
        "",
        "| 数据 | 方式 | 题数 | 命中@1 | 命中@3 | 命中@5 | MRR | 耗时中位数 | 耗时 P95 |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for split, split_name in SPLITS.items():
        for mode, name in MODES.items():
            found = _of(by_id, rows, split, mode)
            if not found:
                continue
            ranks = [row["rank"] for row in found]
            times = sorted(row["seconds"] for row in found)
            hits = " | ".join(_share(_hit(rank, n) for rank in ranks) for n in (1, 3, 5))
            mrr = mean(1 / rank if rank else 0 for rank in ranks)
            lines.append(
                f"| {split_name} | {name} | {len(found)} | {hits} | {mrr:.3f} "
                f"| {1000 * median(times):.0f} ms | {1000 * _p95(times):.0f} ms |"
            )
    lines += ["", "同一道题上比较命中@5（两个数据集合计）：", ""]
    lines += ["| 比较 | 都命中 | 只有前者 | 只有后者 | 都没有 |", "|---|---|---|---|---|"]
    hit = {(row["question"], row["mode"]): _hit(row["rank"], 5) for row in rows}
    for a, b in (("hybrid", "keyword"), ("hybrid", "vector"), ("vector", "keyword")):
        pairs = [(hit[id_, a], hit[id_, b]) for id_ in by_id if (id_, a) in hit and (id_, b) in hit]
        counts = [pairs.count(pair) for pair in ((True, True), (True, False), (False, True))]
        counts.append(pairs.count((False, False)))
        lines.append(f"| {MODES[a]} 对 {MODES[b]} | " + " | ".join(map(str, counts)) + " |")
    lines += ["", "按主题的命中@5（两个数据集合计，每类题很少，只作参考）：", ""]
    lines += ["| 主题 | 题数 | " + " | ".join(MODES.values()) + " |", "|---|---|---|---|---|"]
    for category, name in CATEGORIES.items():
        ids = [id_ for id_, q in by_id.items() if q["answerable"] and q["category"] == category]
        cells = [[hit[id_, mode] for id_ in ids if (id_, mode) in hit] for mode in MODES]
        lines.append(
            f"| {name} | {len(ids)} | "
            + " | ".join(f"{sum(cell)}/{len(cell)}" if cell else NOT_RUN for cell in cells)
            + " |"
        )
    missed = [row for row in rows if row["mode"] == "hybrid" and not _hit(row["rank"], 5)]
    if missed:
        lines += ["", "混合检索前 5 段没有命中的题：", ""]
        for row in missed:
            place = f"第 {row['rank']} 段" if row["rank"] else "前 20 段都没有"
            lines.append(f"- {row['question']} {by_id[row['question']]['question']}（{place}）")
    return [*lines, ""]


# --- answers ---


def _answers(by_id: dict[str, Row], answers: Sequence[Row], judgements: Sequence[Row]) -> list[str]:
    lines = ["## 回答", ""]
    if not answers:
        return [*lines, NOT_RUN, ""]
    verdicts = {_key(row): row["verdict"] for row in judgements}
    repeats = sorted({row["repeat"] for row in answers})
    lines += [
        "答对：评分模型认为要点全部说到，而且没有错误。引用有效：标记指向真的给过它的段落。"
        "引用正确：评分模型认为被引用的段落支持那句话。"
        + (
            f"每题 {len(repeats)} 次，括号里是各次的最小和最大值。"
            if len(repeats) > 1
            else "每题只跑了一次，所以看不出波动。"
        ),
        "",
        "| 数据 | 方式 | 题数 | 答对 | 说到的要点 | 有错误 | 引用有效 | 引用正确 | 没有引用 "
        "| 误说没有答案 | 没有答案的题答“没有” |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for split, split_name in SPLITS.items():
        for mode, name in MODES.items():
            rows = _of(by_id, answers, split, mode)
            if not rows:
                continue
            graded = [
                (row, by_id[row["question"]]["answerable"], verdicts.get(_key(row))) for row in rows
            ]
            known = [(row, v) for row, answerable, v in graded if answerable and v]
            unknown = [(row, v) for row, answerable, v in graded if not answerable and v]
            marks = [(row, s == "valid") for row, _, _ in graded for s in row["citations"].values()]
            supported = [(row, ok) for row, v in known + unknown for ok in v["citations"].values()]
            points = [(row, ok) for row, v in known for ok in v["points"]]
            silent = [(row, not row["citations"]) for row, answerable, _ in graded if answerable]
            cells = [
                len({row["question"] for row in rows}),
                _spread([(row, _right(v)) for row, v in known], repeats),
                _spread(points, repeats),
                _spread([(row, v["wrong"]) for row, v in known], repeats),
                _spread(marks, repeats),
                _spread(supported, repeats),
                _spread(silent, repeats),
                _spread([(row, v["declined"]) for row, v in known], repeats),
                _spread([(row, v["declined"]) for row, v in unknown], repeats),
            ]
            lines.append(f"| {split_name} | {name} | " + " | ".join(map(str, cells)) + " |")
    ungraded = sum(not verdicts.get(_key(row)) for row in answers)
    if ungraded:
        lines += ["", f"有 {ungraded} 个回答没有可用的评分，不计入需要评分的各列。"]
    lines += ["", "| 方式 | 回答数 | 输入 token 平均 | 输出 token 平均 | 耗时中位数 | 被截断 |"]
    lines += ["|---|---|---|---|---|---|"]
    for mode, name in MODES.items():
        rows = [row for row in answers if row["mode"] == mode]
        if rows:
            lines.append(
                f"| {name} | {len(rows)} | {mean(r['input_tokens'] for r in rows):.0f} "
                f"| {mean(r['output_tokens'] for r in rows):.0f} "
                f"| {median(r['seconds'] for r in rows):.1f} s "
                f"| {sum(r['finish'] == 'length' for r in rows)} |"
            )
    totals = [
        f"{name}共 {sum(r['input_tokens'] for r in rows)} 输入、"
        f"{sum(r['output_tokens'] for r in rows)} 输出 token"
        for name, rows in (("回答", answers), ("评分", judgements))
        if rows
    ]
    return [*lines, "", "；".join(totals) + "。", ""]


def _human(judgements: Sequence[Row], human: Sequence[Row]) -> list[str]:
    """``human``: rows with question, mode, repeat and right (a flag)."""
    lines = ["## 人工复核", ""]
    verdicts = {_key(row): row["verdict"] for row in judgements}
    pairs = [(row["right"], _right(v)) for row in human if (v := verdicts.get(_key(row)))]
    if not pairs:
        return [*lines, "还没有做，所以评分模型是否可靠还没有验证。"]
    same = sum(a == b for a, b in pairs)
    return [
        *lines,
        f"复核了 {len(pairs)} 个回答，{same} 个和评分模型一致。"
        f"评分模型判对而人判错 {pairs.count((False, True))} 个，"
        f"评分模型判错而人判对 {pairs.count((True, False))} 个。",
    ]


# --- numbers ---


def _of(by_id: dict[str, Row], rows: Iterable[Row], split: str, mode: str) -> list[Row]:
    return [r for r in rows if r["mode"] == mode and by_id[r["question"]]["split"] == split]


def _key(row: Row) -> tuple[str, str, int]:
    return row["question"], row["mode"], row["repeat"]


def _right(verdict: Row) -> bool:
    return all(verdict["points"]) and not verdict["wrong"] and not verdict["declined"]


def _hit(rank: int | None, n: int) -> bool:
    return rank is not None and rank <= n


def _share(flags: Iterable[bool]) -> str:
    listed = list(flags)
    return f"{sum(listed) / len(listed):.1%}" if listed else "—"


def _spread(flags: Sequence[tuple[Row, bool]], repeats: Sequence[int]) -> str:
    """The share over all repeats, and the lowest and highest of one repeat."""
    if not flags:
        return "—"
    shares = [
        mean(own) for n in repeats if (own := [flag for row, flag in flags if row["repeat"] == n])
    ]
    share = _share(flag for _, flag in flags)
    counts = f"{sum(flag for _, flag in flags)}/{len(flags)}"
    if len(shares) == 1:
        return f"{share}（{counts}）"
    return f"{share}（{min(shares):.1%}–{max(shares):.1%}）"


def _p95(ordered: Sequence[float]) -> float:
    return ordered[ceil(0.95 * len(ordered)) - 1]
