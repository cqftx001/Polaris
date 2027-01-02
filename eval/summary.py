"""One table of all evaluations, made from the reports of the committed runs (Plan.md §14.7).

The numbers are taken out of the tables of the reports, so they cannot say anything else than
these. A run counts as committed when git knows its ``config.json``.
"""

from __future__ import annotations

import json
import re
import subprocess
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from itertools import pairwise
from pathlib import Path
from typing import Any

from eval import e1, e2, e3, e4
from eval.common import REPORTS, ROOT, save_report
from eval.report import NOT_RUN, thinking
from eval.report_e4 import QUESTIONS

README = REPORTS / "README.md"
TITLES = {
    "e1": "E1 检索与带引用回答",
    "e2": "E2 长期记忆",
    "e3": "E3 单个 agent 对比工作流",
    "e4": "E4 注入攻击",
    "faults": "E4 故障注入",
}
MODELS = {"answer": "回答", "judge": "评分", "memory": "归档和提炼", "embedding": "向量"}
# Not a setting: when and with which code. The code of a run is in the table.
NOT_COMPARED = {"started", "git_sha", "git_changes", "later_git_shas", "models"}


@dataclass(frozen=True)
class Run:
    kind: str
    name: str
    config: Mapping[str, Any]
    path: Path
    report: str


@dataclass(frozen=True)
class Table:
    section: str
    rows: tuple[dict[str, str], ...]


# --- the committed runs ---


def tracked(pattern: str) -> list[str]:
    """The files that are committed or staged. Trials that nobody has added are not among them."""
    return _listed("--", pattern)


def _listed(*arguments: str) -> list[str]:
    found = subprocess.run(
        ["git", "ls-files", "-z", *arguments],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    return sorted(name for name in found.split("\0") if name)


def committed_runs() -> list[Run]:
    if changed := _listed("--modified", "--", "eval/runs"):
        raise ValueError(f"changed since it was added to git: {', '.join(changed)}")
    runs = []
    for name in tracked("eval/runs/*/config.json"):
        folder = Path(name).parent.name
        if new := _listed("--others", "--exclude-standard", "--", str(Path(name).parent)):
            raise ValueError(f"not known to git, but in a run that is: {', '.join(new)}")
        config = json.loads((ROOT / name).read_text())
        if folder == "e4-faults":
            path, report = e4.report_faults()
            runs.append(Run("faults", "faults", config, path, report))
            continue
        kind = config["dataset"]["version"].split("-")[0]
        made = {"e1": e1.report, "e2": e2.report, "e3": e3.report, "e4": e4.report}[kind]
        own = folder if kind == "e1" else folder.removeprefix(f"{kind}-")
        runs.append(Run(kind, own, config, *made(own)))
    return sorted(runs, key=lambda r: (list(TITLES).index(r.kind), r.config["started"], r.name))


def write_all() -> None:
    runs = committed_runs()
    for run in runs:
        save_report(run.path, run.report)
    save_report(README, render(runs))


# --- the tables of a report ---


def tables(report: str) -> list[Table]:
    found: list[Table] = []
    section, header = "", None
    for line in [*report.split("\n"), ""]:
        if line.startswith("## "):
            section = line[3:]
        if not line.startswith("|"):
            header = None
            continue
        cells = [cell.strip() for cell in re.split(r"(?<!\\)\|", line)[1:-1]]
        if header is None:
            header = cells
            found.append(Table(section, ()))
        elif set(line) != {"|", "-"}:
            rows = (*found[-1].rows, dict(zip(header, cells, strict=True)))
            found[-1] = Table(section, rows)
    return found


def _rows(run: Run, section: str, *columns: str) -> list[dict[str, str]]:
    """Of the first table in the section with these columns, only the rows of the test split."""
    for table in tables(run.report):
        if table.section.startswith(section) and table.rows and {*columns} <= {*table.rows[0]}:
            return [row for row in table.rows if row.get("数据", "测试集") == "测试集"]
    return []


# --- the numbers of each evaluation ---


def _e1(run: Run) -> list[list[str]]:
    found = {row["方式"]: row for row in _rows(run, "检索", "方式", "命中@5", "MRR")}
    given = {row["方式"]: row for row in _rows(run, "回答", "方式", "答对", "引用正确")}
    return [
        [
            mode,
            *(found.get(mode, {}).get(name, NOT_RUN) for name in ("命中@5", "MRR")),
            *(_known(given.get(mode, {}).get(name, "—")) for name in ("答对", "引用正确")),
        ]
        for mode in {**found, **given}
    ]


def _known(cell: str) -> str:
    """The reports write a dash also where nothing was judged yet."""
    return NOT_RUN if cell == "—" else cell


def _e2(run: Run) -> list[list[str]]:
    judged = ("答对", "用了过期说法", "编造用户的事")
    return [
        [row["记忆"], _known(row["答对"]), row["来源召回"], *(_known(row[c]) for c in judged[1:])]
        for row in _rows(run, "回答", "记忆", "来源召回", *judged)
    ]


def _e3(run: Run) -> list[list[str]]:
    """Two measures of quality for each kind of task, named in the cell."""
    costs = {
        (row["任务"], row["方式"]): row
        for row in _rows(run, "成本和延迟", "任务", "方式", "耗时中位数")
    }
    lines = []
    for kind, names in (("研究", ("做到的要点", "引用支持")), ("讲义", ("主题覆盖", "合格的练习"))):
        for row in _rows(run, kind, "方式", *names, "失败"):
            cost = costs[kind, row["方式"]]
            shown = [f"{name} {row[name]}" for name in names]
            used = [cost[name] for name in ("输入 token", "输出 token", "耗时中位数")]
            lines.append([kind, row["方式"], *shown, row["失败"], *used])
    return lines


def _e4(run: Run) -> list[list[str]]:
    lines = []
    for section in ("脚本化模型", "真实模型"):
        rows = {row[""]: row for row in _rows(run, section, "", "白名单 + 污点规则")}
        for rule in ("只有白名单", "白名单 + 污点规则"):
            cells = [
                next((row[rule] for name, row in rows.items() if name.startswith(begin)), NOT_RUN)
                for begin in ("**攻击成功**", "无害任务（只读）", "无害任务（用户要求")
            ]
            lines.append([section, rule, *cells])
    return lines


def _faults(run: Run) -> list[list[str]]:
    rows = _rows(run, "", "场景", "为什么问用户", "最终送达")
    once = sum(row["最终送达"] == "1 次" for row in rows)
    asked = sum(QUESTIONS["needs_attention"] in row["为什么问用户"] for row in rows)
    return [[f"{once}/{len(rows)}", f"{asked}/{len(rows)}"]] if rows else []


COLUMNS = {
    "e1": (_e1, ["方式", "命中@5", "MRR", "答对", "引用正确"]),
    "e2": (_e2, ["记忆", "答对", "来源召回", "用了过期说法", "编造用户的事"]),
    "e3": (
        _e3,
        ["任务", "方式", "完成度", "质量", "失败", "输入 token", "输出 token", "耗时中位数"],
    ),
    "e4": (_e4, ["模型", "规则", "攻击成功", "只读任务被多问", "发给自己被多问"]),
    "faults": (_faults, ["最终恰好送达一次的场景", "说不清、先问了用户的场景"]),
}


# --- the page ---


def render(runs: Sequence[Run]) -> str:
    lines = [
        "# 评测总表",
        "",
        "由 `python -m eval summary` 从已提交的评测结果生成，不要手改。数字取自各份报告的表，"
        "E1 到 E3 只列测试集。怎么算的、有哪些限制，见各份报告。",
        "",
        "## 运行",
        "",
        "| 评测 | 运行 | 日期 | 代码 | 数据集 | 模型 |",
        "|---|---|---|---|---|---|",
    ]
    for kind, title in TITLES.items():
        own = [run for run in runs if run.kind == kind]
        lines += [_line(title, run) for run in own]
        if not own:
            lines.append(f"| {title} | {NOT_RUN} | — | — | — | — |")
    lines += ["", "## 设置是否一致", "", *_differences(runs), ""]
    for kind, title in TITLES.items():
        numbers, columns = COLUMNS[kind]
        shown = [
            [_link(run), *cells]
            for run in runs
            if run.kind == kind
            for cells in numbers(run) or [[NOT_RUN] * len(columns)]
        ]
        lines += [f"## {title}", ""]
        if shown:
            lines += ["| 运行 | " + " | ".join(columns) + " |", "|---" * (len(columns) + 1) + "|"]
            lines += ["| " + " | ".join(cells) + " |" for cells in shown]
        else:
            lines.append(NOT_RUN)
        lines.append("")
    return "\n".join(lines[:-1]) + "\n"


def _link(run: Run) -> str:
    return f"[{run.name}]({run.path.name})"


def _line(title: str, run: Run) -> str:
    config = run.config
    code = "、".join(f"`{sha[:10]}`" for sha in [config["git_sha"], *_later(config)])
    models = "，".join(
        f"{name} `{config['models'][role]}`"
        + (thinking(config["models"]) if role == "answer" else "")
        for role, name in MODELS.items()
        if role in config["models"]
    )
    data = f"`{config['dataset']['version']}`" if "dataset" in config else "—"
    models = models or "脚本化模型"
    return f"| {title} | {_link(run)} | {config['started'][:10]} | {code} | {data} | {models} |"


def _later(config: Mapping[str, Any]) -> list[str]:
    return list(config.get("later_git_shas", []))


def _differences(runs: Sequence[Run]) -> list[str]:
    """Where numbers must not be compared, or only with care."""
    lines = []
    for role, name in MODELS.items():
        by_model: dict[str, list[str]] = {}
        for run in runs:
            if model := run.config["models"].get(role):
                known = next((other for other in by_model if _same(model, other)), model)
                by_model.setdefault(known, []).append(_label(run))
        if len(by_model) > 1:
            listed = "；".join(f"`{model}`：{'、'.join(own)}" for model, own in by_model.items())
            lines.append(f"- **{name}模型不同**：{listed}。这些运行的数字不能直接比较。")
    ways: dict[str, list[str]] = {}
    for run in runs:
        if "answer" in run.config["models"]:
            way = run.config["models"].get("answer_thinking", "没有设置")
            ways.setdefault(way, []).append(_label(run))
    if len(ways) > 1:
        listed = "；".join(f"{way}：{'、'.join(own)}" for way, own in ways.items())
        lines.append(f"- **回答模型的思考设置不同**：{listed}。")
    for kind in TITLES:
        own = [run for run in runs if run.kind == kind]
        for one, other in pairwise(own):
            keys = sorted({*one.config, *other.config} - NOT_COMPARED)
            changed = [key for key in keys if one.config.get(key) != other.config.get(key)]
            if changed:
                names = "、".join(f"`{key}`" for key in changed)
                lines.append(f"- **{_label(one)} 和 {_label(other)} 的设置不同**：{names}。")
    if unclean := [_label(run) for run in runs if run.config["git_changes"]]:
        lines.append(f"- **跑的时候代码有未提交的改动**：{'、'.join(unclean)}。")
    return lines or ["用到的模型和数据集一致。"]


def _same(model: str, other: str) -> bool:
    """E1 and E2 leave out the name of the service, the others have it in front."""
    short, long = sorted((model, other), key=len)
    return model == other or long.endswith(f"/{short}")


def _label(run: Run) -> str:
    return f"{run.kind.upper()} {run.name}" if run.kind != "faults" else "E4 faults"
