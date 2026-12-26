"""The base knows workflows only by the configuration."""

from __future__ import annotations

import ast
from pathlib import Path
from typing import Any

import pytest

from polaris.workflow.definition import load_workflows
from polaris.workflow.manager import Workflows
from polaris.workflow.research import ResearchWorkflow

ROOT = Path(__file__).parents[3]


def test_the_shipped_configuration() -> None:
    assert [w.name for w in load_workflows(ROOT / "config/workflows.toml")] == ["lecture"]


@pytest.mark.parametrize(
    ("line", "problem"),
    [
        ('lecture = "packs.study.lecture"', "must be"),
        ('lecture = "packs.nowhere:Lecture"', "cannot be loaded"),
        ('lecture = "packs.study.lecture:Nothing"', "cannot be loaded"),
        ('other = "packs.study.lecture:Lecture"', "calls itself lecture"),
        ("lecture = ", "not valid TOML"),
    ],
)
def test_a_wrong_line(tmp_path: Path, line: str, problem: str) -> None:
    path = tmp_path / "workflows.toml"
    path.write_text(f"[workflows]\n{line}\n")
    with pytest.raises(ValueError, match=problem):
        load_workflows(path)


def test_nothing_configured(tmp_path: Path) -> None:
    path = tmp_path / "workflows.toml"
    path.write_text("")
    assert load_workflows(path) == []


def test_polaris_imports_no_pack() -> None:
    for path in (ROOT / "src").rglob("*.py"):
        for node in ast.walk(ast.parse(path.read_text())):
            names = [alias.name for alias in node.names] if isinstance(node, ast.Import) else []
            if isinstance(node, ast.ImportFrom):
                names = [node.module or ""]
            assert not any(name.split(".")[0] == "packs" for name in names), path


def test_a_pack_cannot_take_the_name_of_another_workflow() -> None:
    nothing: Any = None
    with pytest.raises(ValueError, match="the same name"):
        Workflows(nothing, [ResearchWorkflow(), ResearchWorkflow()], nothing, nothing, nothing)
