from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from polaris.ext.mcp_host.config import (
    LockedTool,
    SchemaArgs,
    canonical,
    check_tool,
    dump_lock,
    load_config,
    load_lock,
)
from polaris.tools.registry import InvalidArguments, SideEffect

ROOT = Path(__file__).parents[3]
OBJECT = {"type": "object"}


def config(tmp_path: Path, text: str) -> Path:
    path = tmp_path / "mcp_servers.toml"
    path.write_text(text)
    return path


def tool(schema: dict[str, Any] | None = None, **values: Any) -> LockedTool:
    return LockedTool(description="T.", input_schema=schema or OBJECT, **values)


def test_what_is_not_configured_counts_as_dangerous(tmp_path: Path) -> None:
    path = config(tmp_path, '[servers.a]\ncommand = "x"\n[servers.a.tools.t]\ntimeout_s = 5')
    server = load_config(path)["a"]
    assert (server.default_permission, server.send_identity, server.env) == (None, False, ())
    declared = server.tools["t"]
    assert (declared.side_effect, declared.data_egress) == (None, True)
    assert (declared.retry_safe, declared.untrusted_output) == (False, True)
    assert declared.audience == "model"


@pytest.mark.parametrize(
    "text",
    [
        '[servers.a__b]\ncommand = "x"',
        '[servers.a_]\ncommand = "x"',
        '[servers.A]\ncommand = "x"',
        "[servers.a]\nargs = []",
        '[servers.a]\ncommand = "x"\nurl = "SECRET"',
        '[servers.a]\ncommand = "x"\nenv = ["KEY=SECRET"]',
        '[servers.a]\ncommand = "x"\nsend_identity = "SECRET"',
        '[servers.a]\ncommand = "x"\ndefault_permission = "SECRET"',
        '[servers.a]\ncommand = "x"\n[servers.a.tools.t]\nretry_safe = "false"',
        '[servers.a]\ncommand = "x"\n[servers.a.tools.t]\nside_effect = "SECRET"',
        '[servers.a]\ncommand = "x"\n[servers.a.tools.t]\ntimeout_s = 0',
        "SECRET",
    ],
)
def test_a_wrong_configuration_is_an_error_without_values(tmp_path: Path, text: str) -> None:
    with pytest.raises(ValueError, match=r"mcp_servers\.toml") as error:
        load_config(config(tmp_path, text))
    assert "SECRET" not in str(error.value)


def test_the_shipped_configuration() -> None:
    fetch = load_config(ROOT / "config/mcp_servers.toml")["fetch"]
    assert fetch.default_permission == "ask"
    declared = fetch.tools["fetch"]
    assert (declared.side_effect, declared.data_egress) == (SideEffect.NONE, True)
    assert declared.untrusted_output
    assert any("==" in arg for arg in fetch.args)  # one exact version


def test_every_change_to_the_agenda_asks_first() -> None:
    agenda = load_config(ROOT / "config/mcp_servers.toml")["agenda"]
    for name, declared in agenda.tools.items():
        reads = name in {"list_agenda", "get_briefing"}
        assert declared.untrusted_output, name
        assert (declared.side_effect, declared.permission) == (
            (SideEffect.NONE, None) if reads else (SideEffect.LOCAL, "ask")
        ), name


def test_the_shipped_lock_file_has_the_tools_of_the_shipped_configuration() -> None:
    servers = load_config(ROOT / "config/mcp_servers.toml")
    locked = load_lock(ROOT / "config/mcp_tools.lock")
    assert {name: set(server.tools) for name, server in servers.items()} == {
        name: set(tools) for name, tools in locked.items()
    }


def test_the_lock_file_has_a_stable_text(tmp_path: Path) -> None:
    one, two = tool(), tool({"type": "object", "properties": {"b": {}, "a": {}}})
    text = dump_lock({"b": {"y": one, "x": two}, "a": {}})
    assert text == dump_lock({"a": {}, "b": {"x": two, "y": one}})
    path = tmp_path / "mcp_tools.lock"
    path.write_text(text)
    assert load_lock(path) == {"a": {}, "b": {"x": two, "y": one}}
    assert load_lock(tmp_path / "missing") == {}


def test_text_hidden_in_characters_without_a_shape_is_escaped() -> None:
    """Variation selectors can encode any bytes, and fillers look like nothing."""
    hidden = "\ufe00\ufe0f\U000e0100\U000e01ef\u3164\u115f\u2800\u034f\u180b\uffa0"
    text = dump_lock({"a": {"t": LockedTool(description=hidden, input_schema=OBJECT)}})
    assert text.isascii()
    assert json.loads(text)["servers"]["a"]["t"]["description"] == hidden


def test_a_reader_of_the_lock_file_sees_hidden_characters(tmp_path: Path) -> None:
    hidden = "搜索\u200b\u202e\U000e0041\u00a0é"
    text = dump_lock({"a": {"t": LockedTool(description=hidden, input_schema=OBJECT)}})
    assert "搜索\\u200b\\u202e\\udb40\\udc41\\u00a0é" in text
    assert json.loads(text)["servers"]["a"]["t"]["description"] == hidden


@pytest.mark.parametrize("text", ["{", "[]", '{"version": 2}', '{"servers": {"a": {"t": {}}}}'])
def test_a_damaged_lock_file_is_an_error(tmp_path: Path, text: str) -> None:
    path = tmp_path / "mcp_tools.lock"
    path.write_text(text)
    with pytest.raises(ValueError, match=r"mcp_tools\.lock"):
        load_lock(path)


def nested(levels: int) -> dict[str, Any]:
    schema: dict[str, Any] = {}
    for _ in range(levels):
        schema = {"not": schema}
    return {"type": "object", **schema}


@pytest.mark.parametrize(
    ("name", "schema", "reason"),
    [
        ("bad name", OBJECT, "name of a tool"),
        ("x" * 60, OBJECT, "name of a tool"),
        ("t", {"type": "string"}, "not an object"),
        ("t", {"type": "object", "properties": 5}, "not a valid JSON Schema"),
        ("t", {"type": "object", "$ref": "https://example.org/s"}, "outside itself"),
        ("t", {"type": "object", "properties": {"a": {"$ref": "file:///etc"}}}, "outside itself"),
        ("t", {"type": "object", "$ref": "#"}, "unusable schema"),
        ("t", nested(40), "too deeply"),
        ("t", {"type": "object", "description": "x" * 30_001}, "characters"),
    ],
)
def test_an_unusable_tool_cannot_be_locked(name: str, schema: dict[str, Any], reason: str) -> None:
    with pytest.raises(ValueError, match=reason):
        check_tool("srv", name, tool(schema))
    if name == "t" and schema.get("type") == "object":
        with pytest.raises(ValueError, match=reason):
            check_tool("srv", name, tool(output_schema=schema))


def test_comparing_ignores_the_order_only() -> None:
    a = tool({"type": "object", "properties": {"a": {"default": 1}, "b": {}}})
    assert canonical(a) == canonical(
        tool({"properties": {"b": {}, "a": {"default": 1}}, "type": "object"})
    )
    for other in (
        tool({"type": "object", "properties": {"a": {"default": True}, "b": {}}}),
        a.model_copy(update={"description": "T. "}),
        a.model_copy(update={"output_schema": OBJECT}),
    ):
        assert canonical(a) != canonical(other)


def test_arguments_are_checked_with_the_schema() -> None:
    args = SchemaArgs(
        {
            "type": "object",
            "properties": {"n": {"$ref": "#/$defs/n"}},
            "required": ["n"],
            "$defs": {"n": {"type": "integer", "minimum": 1}},
        }
    )
    assert args.model_validate({"n": 1}) == {"n": 1}
    for wrong in ({}, {"n": "1"}, {"n": 0}):
        with pytest.raises(InvalidArguments, match="n"):
            args.model_validate(wrong)
