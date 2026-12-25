import pytest
from pydantic import BaseModel

from polaris.tools.registry import SideEffect, Tool, ToolArgs, ToolContext, ToolRegistry


class Args(ToolArgs):
    query: str


async def handler(args: Args, ctx: ToolContext) -> str:
    return args.query


def make(name: str) -> Tool[Args]:
    return Tool(name=name, description="d", args_model=Args, handler=handler)


def test_undeclared_tools_get_the_cautious_defaults() -> None:
    tool = make("t")
    assert tool.side_effect is SideEffect.EXTERNAL
    assert tool.data_egress
    assert not tool.retry_safe
    assert tool.failure_is_ambiguous


@pytest.mark.parametrize(
    ("side_effect", "retry_safe", "ambiguous"),
    [
        (SideEffect.NONE, False, False),
        (SideEffect.LOCAL, True, False),
        (SideEffect.LOCAL, False, True),
        (SideEffect.EXTERNAL, False, True),
    ],
)
def test_failure_is_ambiguous(side_effect: SideEffect, retry_safe: bool, ambiguous: bool) -> None:
    tool = Tool("t", "d", Args, handler, side_effect=side_effect, retry_safe=retry_safe)
    assert tool.failure_is_ambiguous is ambiguous


@pytest.mark.parametrize("name", ["", "a.b", "a b", "a\n", "x" * 65, "invalid_tool_name"])
def test_invalid_names_are_rejected(name: str) -> None:
    with pytest.raises(ValueError, match="invalid tool name"):
        make(name)


def test_invalid_declarations_are_rejected() -> None:
    with pytest.raises(ValueError, match="description"):
        Tool("t", " ", Args, handler)
    for timeout in (0, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="timeout_s"):
            Tool("t", "d", Args, handler, timeout_s=timeout)
    with pytest.raises(ValueError, match="max_output_chars"):
        Tool("t", "d", Args, handler, max_output_chars=10)


def test_duplicate_names_are_rejected() -> None:
    with pytest.raises(ValueError, match="already registered"):
        ToolRegistry([make("a"), make("a")])


def test_definitions_do_not_depend_on_registration_order() -> None:
    first = ToolRegistry([make("b"), make("a")]).definitions()
    assert first == ToolRegistry([make("a"), make("b")]).definitions()
    function = first[0]["function"]
    assert first[0]["type"] == "function"
    assert function["name"] == "a"
    assert function["parameters"]["required"] == ["query"]
    assert function["parameters"]["additionalProperties"] is False


def test_subset() -> None:
    registry = ToolRegistry([make("a"), make("b")])
    assert registry.subset(["a"]).names == ["a"]
    assert registry.names == ["a", "b"]
    with pytest.raises(KeyError, match="nope"):
        registry.subset(["a", "nope"])


def test_nested_models_must_reject_unknown_fields() -> None:
    class Loose(BaseModel):
        path: str

    class Strict(ToolArgs):
        path: str

    class LooseArgs(ToolArgs):
        items: list[Loose]

    class StrictArgs(ToolArgs):
        items: list[Strict]

    async def run(args: ToolArgs, ctx: ToolContext) -> str:
        return ""

    with pytest.raises(ValueError, match="Loose in tool 't' must reject unknown fields"):
        Tool("t", "d", LooseArgs, run)
    Tool("t", "d", StrictArgs, run)
