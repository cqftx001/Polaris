"""What other models say about the grades of the judge in E1 and E2: a section of the report.

``reviews.jsonl`` in the folder of a run has a row for each answer that a reviewer has graded:
question, mode, repeat, reviewer, right (a flag) and reason. A row with nothing but a remark is
shown as it is. A model is no person: what people
say is in ``human.jsonl``.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

Key = tuple[str, str, int]


def section(
    reviews: Sequence[Mapping[str, Any]], judge: Mapping[Key, bool], modes: Mapping[str, str]
) -> list[str]:
    """``judge``: for each answer that could have been chosen, whether the judge says right."""
    by_reviewer: dict[str, dict[Key, Mapping[str, Any]]] = {}
    remarks = [row["remark"] for row in reviews if "remark" in row]
    for row in reviews:
        if "remark" in row:
            continue
        key = (row["question"], row["mode"], row["repeat"])
        if key not in judge:
            raise ValueError(f"a review of an answer that has no grade: {key}")
        if key in by_reviewer.setdefault(row["reviewer"], {}):
            raise ValueError(f"{row['reviewer']} has reviewed {key} twice")
        by_reviewer[row["reviewer"]][key] = row
    if not by_reviewer:
        if remarks:
            raise ValueError("there are remarks about reviews, but no reviews")
        return []
    seen = [key for key in judge if any(key in rows for rows in by_reviewer.values())]
    right = [key for key in seen if judge[key]]
    lines = [
        "",
        "## 其他模型的复核",
        "",
        "复核的都是模型，不是人，所以不能代替人工复核。模型可能犯一样的错，同一家的模型更是这样。"
        "评分模型的结果和上面的数字都没有因此改动。",
        "",
        f"只复核了一部分回答：评分模型判错的 {len(judge) - sum(judge.values())} 个里有 "
        f"{len(seen) - len(right)} 个，判对的 {sum(judge.values())} 个里有 {len(right)} 个。"
        "所以下面的比例只说明这些回答，不是全部回答的比例。",
        "",
        "| 复核的模型 | 回答 | 和评分模型一致 | kappa | 评分判对，它判错 | 评分判错，它判对 |",
        "|---|---|---|---|---|---|",
    ]
    for name, rows in by_reviewer.items():
        pairs = [(judge[key], bool(row["right"])) for key, row in rows.items()]
        same = sum(a == b for a, b in pairs)
        lines.append(
            f"| {name} | {len(pairs)} | {same / len(pairs):.1%}（{same}/{len(pairs)}） | "
            f"{_kappa(pairs)} | {pairs.count((True, False))} | {pairs.count((False, True))} |"
        )
    lines += [line for remark in remarks for line in ("", f"说明：{remark}")]
    lines += ["", *_majority(by_reviewer, judge, seen)]
    return lines + _disagreements(by_reviewer, judge, modes, seen)


def _kappa(pairs: Sequence[tuple[bool, bool]]) -> str:
    """How much more they agree than by chance. Unknown if both always say the same."""
    n = len(pairs)
    a, b = sum(x for x, _ in pairs) / n, sum(y for _, y in pairs) / n
    chance = a * b + (1 - a) * (1 - b)
    if chance == 1:
        return "—"
    return f"{(sum(x == y for x, y in pairs) / n - chance) / (1 - chance):.2f}"


def _verdict(
    by_reviewer: Mapping[str, Mapping[Key, Mapping[str, Any]]], judge: Mapping[Key, bool], key: Key
) -> bool | None:
    """What more than half of all models say, the judge among them. None if there is no such."""
    votes = [judge[key], *(bool(rows[key]["right"]) for rows in by_reviewer.values())]
    return None if 2 * sum(votes) == len(votes) else 2 * sum(votes) > len(votes)


def _majority(
    by_reviewer: Mapping[str, Mapping[Key, Mapping[str, Any]]],
    judge: Mapping[Key, bool],
    seen: Sequence[Key],
) -> list[str]:
    if len(by_reviewer) < 2:
        return ["只有一个模型复核过，所以还没有多数意见。", ""]
    shared = [key for key in seen if all(key in rows for rows in by_reviewer.values())]
    verdicts = {key: _verdict(by_reviewer, judge, key) for key in shared}
    clear = {key: verdict for key, verdict in verdicts.items() if verdict is not None}
    same = sum(judge[key] == verdict for key, verdict in clear.items())
    return [
        f"{len(shared)} 个回答所有模型都看过。连评分模型一共 {len(by_reviewer) + 1} 个模型，"
        f"超过一半意见相同才算多数：{len(clear)} 个有多数意见，其中 {same} 个和评分模型一致；"
        f"{len(shared) - len(clear)} 个票数相同，算有争议。",
        "",
    ]


def _disagreements(
    by_reviewer: Mapping[str, Mapping[Key, Mapping[str, Any]]],
    judge: Mapping[Key, bool],
    modes: Mapping[str, str],
    seen: Sequence[Key],
) -> list[str]:
    def word(flag: bool) -> str:
        return "对" if flag else "错"

    table = []
    for key in sorted(seen):
        others = [(n, rows[key]) for n, rows in by_reviewer.items() if key in rows]
        against = [(name, row) for name, row in others if row["right"] != judge[key]]
        if not against:
            continue
        said = {name: word(row["right"]) for name, row in others}
        repeat = f" #{key[2] + 1}" if any(other[2] for other in judge) else ""
        cells = [key[0] + repeat, modes[key[1]], word(judge[key])]
        cells += [said.get(name, "—") for name in by_reviewer]
        if len(by_reviewer) > 1:
            verdict = _verdict(by_reviewer, judge, key) if len(others) == len(by_reviewer) else None
            missing = "—" if len(others) < len(by_reviewer) else "有争议"
            cells.append(missing if verdict is None else word(verdict))
        cells.append(" ".join(f"{name}：{row['reason']}" for name, row in against))
        table.append(
            "| " + " | ".join(" ".join(c.split()).replace("|", "\\|") for c in cells) + " |"
        )
    if not table:
        return ["没有和评分模型不一致的。"]
    names = ["题", "方式", "评分模型", *by_reviewer]
    names += ["多数"] if len(by_reviewer) > 1 else []
    names.append("和评分模型不一致的理由")
    return [
        "和评分模型不一致的：",
        "",
        "| " + " | ".join(names) + " |",
        "|" + "---|" * len(names),
        *table,
    ]
