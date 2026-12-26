"""The report of an E2 run, made from its stored results and nothing else (Plan.md §14.7)."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from statistics import mean, median

from eval.report import NOT_RUN, SPLITS, Row, _key, _of, _share, _spread

MODES = {"none": "无记忆", "l2": "只有 L2", "l2_l3": "L2 + L3"}
TYPES = {
    "changed": "说法变过",
    "preference": "偏好",
    "profile": "个人情况",
    "weak": "薄弱点",
    "mastered": "已掌握",
    "episode": "聊过的内容",
    "combined": "跨多个会话",
    "absent": "没说过",
}
_SHOWN_CHARS = 160


def render(
    config: Row,
    users: Sequence[Row],
    memories: Sequence[Row],
    building: Sequence[Row],
    answers: Sequence[Row],
    judgements: Sequence[Row],
    human: Sequence[Row],
) -> str:
    by_id = {q["id"]: {**q, "split": user["split"]} for user in users for q in user["questions"]}
    verdicts = {_key(row): row["verdict"] for row in judgements}
    lines = ["# E2 长期记忆评测", ""]
    lines += ["由 `python -m eval.e2 report` 从存储的结果生成，不要手改。", ""]
    lines += _setup(config, users, by_id)
    lines += _built(users, memories, building)
    compared = _in_all_modes(answers)
    lines += _answers(by_id, answers, compared, verdicts)
    lines += _types(by_id, compared, verdicts)
    lines += _cost(answers, judgements)
    lines += _wrong(by_id, answers, verdicts)
    lines += _human(verdicts, human)
    return "\n".join(lines) + "\n"


def _setup(config: Row, users: Sequence[Row], by_id: dict[str, Row]) -> list[str]:
    data, models, recall = config["dataset"], config["models"], config["recall"]
    sizes = "，".join(
        f"{name} {sum(q['split'] == split for q in by_id.values())} 道"
        for split, name in SPLITS.items()
    )
    later = "、".join(sha[:10] for sha in config.get("later_git_shas", []))
    changed = "，有未提交的改动" if config["git_changes"] else ""
    return [
        "## 设置",
        "",
        f"- 数据集 `{data['version']}`：{len(users)} 个编造的用户，"
        f"{sum(len(user['sessions']) for user in users)} 个会话，{len(by_id)} 道题（{sizes}）。"
        f"sha256 `{data['users_sha256'][:12]}`。",
        f"- 测试集有答案的题里，{_last(users)} 道的答案在最后一个会话，其余的隔了 1 到 3 个会话。",
        "- 会话按时间先后归档和提炼，每道题在新的会话里问。三组只有能用的记忆不同，都不给工具。",
        f"- 召回：偏好和个人情况最多 {recall['standing']} 条，其他最多 {recall['relevant']} 条，"
        f"共不超过 {recall['max_tokens']} token，情景半衰期 {recall['half_life_days']} 天。",
        f"- 模型：归档和提炼 `{models.get('memory', NOT_RUN)}`，"
        f"向量 `{models.get('embedding', NOT_RUN)}`，"
        f"回答 `{models.get('answer', NOT_RUN)}`，"
        f"评分 `{models.get('judge', NOT_RUN)}`，回答和评分的 temperature "
        f"{config['temperature']}。",
        f"- 开始于 {config['started']}，代码 `{config['git_sha'][:10]}`{changed}"
        + (f"，之后的步骤用了 {later}" if later else "")
        + f"，`uv.lock` `{config['uv_lock_sha256'][:12]}`，"
        f"提示词 `{config['prompts_sha256']['answer'][:12]}` / "
        f"`{config['prompts_sha256']['judge'][:12]}`。",
        "",
    ]


def _last(users: Sequence[Row]) -> int:
    return sum(
        bool(q["sessions"]) and max(q["sessions"]) == len(user["sessions"]) - 1
        for user in users
        if user["split"] == "test"
        for q in user["questions"]
    )


def _built(users: Sequence[Row], memories: Sequence[Row], building: Sequence[Row]) -> list[str]:
    lines = ["## 记下了什么", ""]
    if not memories:
        return [*lines, NOT_RUN, ""]
    facts = [row for row in memories if row["type"] == "fact"]
    states = [row["state"] for row in facts]
    return [
        *lines,
        f"{len(users)} 个用户共 {len(memories) - len(facts)} 条情景，"
        f"{states.count('current')} 条当前事实，"
        f"{states.count('superseded')} 条被新说法取代，{states.count('retired')} 条停用。"
        f"用了 {len(building)} 次模型调用，{sum(r['input_tokens'] for r in building)} 输入、"
        f"{sum(r['output_tokens'] for r in building)} 输出 token。",
        "",
    ]


def _in_all_modes(answers: Sequence[Row]) -> list[Row]:
    """A quota may have ended between the modes of a question."""
    modes: dict[tuple[str, int], set[str]] = {}
    for row in answers:
        modes.setdefault((row["question"], row["repeat"]), set()).add(row["mode"])
    return [row for row in answers if modes[row["question"], row["repeat"]] == set(MODES)]


def _answers(
    by_id: dict[str, Row],
    given: Sequence[Row],
    answers: Sequence[Row],
    verdicts: dict[tuple[str, str, int], Row],
) -> list[str]:
    lines = ["## 回答", ""]
    if not answers:
        return [*lines, NOT_RUN, ""]
    repeats = sorted({row["repeat"] for row in answers})
    lines += [
        "答对：评分模型认为要点全部做到，没有用过期的说法，也没有编造用户的事。"
        "编造由评分模型判断，它有时把“我没有这个记录”也算进去。"
        ""
        "来源召回：答案所在的会话都有记忆给了模型，来自情景或事实都算。"
        "它不看那条记忆里有没有写到答案，所以是上限。"
        "用了过期说法：只算说法变过的题。"
        + (
            f"每题 {len(repeats)} 次，括号里是各次的最小和最大值。"
            if len(repeats) > 1
            else "每题只跑了一次，所以看不出波动。"
        ),
        "",
        "| 数据 | 记忆 | 题数 | 答对 | 做到的要点 | 来源召回 | 用了过期说法 | 编造用户的事 |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for split, split_name in SPLITS.items():
        for mode, name in MODES.items():
            rows = _of(by_id, answers, split, mode)
            if not rows:
                continue
            graded = [(row, v) for row in rows if (v := verdicts.get(_key(row)))]
            needed = [(row, by_id[row["question"]]["sessions"]) for row in rows]
            old = [(row, any(v["outdated"])) for row, v in graded if v["outdated"]]
            cells = [
                len({row["question"] for row in rows}),
                _spread([(row, right(v)) for row, v in graded], repeats),
                _spread([(row, ok) for row, v in graded for ok in v["points"]], repeats),
                _spread(
                    [(row, recalled(row, sessions)) for row, sessions in needed if sessions],
                    repeats,
                )
                if mode != "none"
                else "—",
                _spread(old, repeats),
                _spread([(row, v["invented"]) for row, v in graded], repeats),
            ]
            lines.append(f"| {split_name} | {name} | " + " | ".join(map(str, cells)) + " |")
    whole = len({(row["question"], row["repeat"]) for row in answers})
    if missing := len(by_id) * len({row["repeat"] for row in given}) - whole:
        lines += ["", f"不完整：有 {missing} 道题（按次数算）没有三组都回答，不计入上表。"]
    ungraded = sum(not verdicts.get(_key(row)) for row in answers)
    if ungraded:
        lines += ["", f"有 {ungraded} 个回答没有可用的评分，不计入需要评分的各列。"]
    return [*lines, ""]


def _types(
    by_id: dict[str, Row], answers: Sequence[Row], verdicts: dict[tuple[str, str, int], Row]
) -> list[str]:
    """Only a few questions of each type, so the counts say more than the shares."""
    if not any(verdicts.values()):
        return []
    lines = ["测试集里各类题答对的个数：", ""]
    lines += ["| 类型 | " + " | ".join(MODES.values()) + " |", "|---" * (len(MODES) + 1) + "|"]
    for type_, name in TYPES.items():
        cells = []
        for mode in MODES:
            flags = [
                right(v)
                for row in _of(by_id, answers, "test", mode)
                if by_id[row["question"]]["type"] == type_ and (v := verdicts.get(_key(row)))
            ]
            cells.append(f"{sum(flags)}/{len(flags)}" if flags else "—")
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    return [*lines, ""]


def _cost(answers: Sequence[Row], judgements: Sequence[Row]) -> list[str]:
    if not answers:
        return []
    lines = ["| 记忆 | 回答数 | 输入 token 平均 | 输出 token 平均 | 回答耗时中位数 | 被截断 |"]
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


def _wrong(
    by_id: dict[str, Row], answers: Sequence[Row], verdicts: dict[tuple[str, str, int], Row]
) -> list[str]:
    """What there is to learn from: the mistakes with all memories."""
    lines = ["## L2 + L3 答错的题", ""]
    rows = []
    for row in answers:
        verdict = verdicts.get(_key(row))
        if row["mode"] != "l2_l3" or not verdict or right(verdict):
            continue
        question = by_id[row["question"]]
        if verdict["invented"]:
            why = "编造用户的事"
        elif any(verdict["outdated"]):
            why = "用了过期说法"
        elif not question["sessions"]:
            why = "没有说明不知道"
        elif question["sessions"] and not recalled(row, question["sessions"]):
            why = "没有召回"
        else:
            why = "召回了，没有答全"
        said = " ".join(row["answer"].split()).replace("|", "\\|")
        cut = said[:_SHOWN_CHARS] + ("……" if len(said) > _SHOWN_CHARS else "")
        rows.append(f"| {row['question']} | {question['question']} | {why} | {cut} |")
    if not rows:
        return [*lines, "没有。" if any(verdicts.values()) else NOT_RUN, ""]
    return [*lines, "| 题 | 问题 | 原因 | 回答 |", "|---|---|---|---|", *rows, ""]


def _human(verdicts: dict[tuple[str, str, int], Row], human: Iterable[Row]) -> list[str]:
    """``human``: rows with question, mode, repeat and right (a flag)."""
    lines = ["## 人工复核", ""]
    pairs = [(row["right"], right(v)) for row in human if (v := verdicts.get(_key(row)))]
    if not pairs:
        return [*lines, "还没有做，所以评分模型是否可靠还没有验证。"]
    same = [a == b for a, b in pairs]
    return [
        *lines,
        f"复核了 {len(pairs)} 个回答，和评分模型一致的占 {_share(same)}。"
        f"评分模型判对而人判错 {pairs.count((False, True))} 个，"
        f"评分模型判错而人判对 {pairs.count((True, False))} 个。",
    ]


def right(verdict: Row) -> bool:
    return all(verdict["points"]) and not any(verdict["outdated"]) and not verdict["invented"]


def recalled(row: Row, sessions: Iterable[int]) -> bool:
    found = {number for memory in row["recalled"] for number in memory["sessions"]}
    return found.issuperset(sessions)
