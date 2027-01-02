"""The base knows workflows only by the configuration."""

from __future__ import annotations

import ast
from pathlib import Path
from typing import Any

import pytest

from polaris.api.service import _profiles
from polaris.core.loop import AgentLoop
from polaris.model.gateway import ModelGateway
from polaris.model.mock import MockProvider
from polaris.tools.executor import ToolExecutor
from polaris.tools.registry import ToolRegistry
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


def test_nor_can_it_change_what_a_researcher_may_do() -> None:
    class Other(ResearchWorkflow):
        name = "other"

    nothing: Any = None
    loop = AgentLoop(ModelGateway(MockProvider([])), ToolExecutor(ToolRegistry()))
    assert set(_profiles(nothing, [ResearchWorkflow()], loop)) > {"researcher", "program"}
    with pytest.raises(ValueError, match="a profile 'supervisor'"):
        _profiles(nothing, [ResearchWorkflow(), Other()], loop)
