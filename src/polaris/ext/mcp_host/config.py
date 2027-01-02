"""Which MCP servers there are, and which of their tools (Plan.md §14.4, §15.4).

Two files, both under version control:

- ``mcp_servers.toml`` is written by hand: how to start a server and what its tools may do. What
  it does not say counts as dangerous. What a server says about itself has no effect.
- ``mcp_tools.lock`` is written by ``make mcp-lock`` and read by a person before it is committed:
  the names, descriptions and schemas of the tools. Only what is in it reaches the model, so a
  server cannot change its description later to slip in instructions.
"""

from __future__ import annotations

import json
import re
import tomllib
import unicodedata
from collections.abc import Collection, Iterator
from itertools import islice
from pathlib import Path
from typing import Annotated, Any, Literal

from jsonschema.exceptions import SchemaError
from jsonschema.validators import Draft202012Validator, validator_for
from pydantic import BaseModel, ConfigDict, Field, StrictBool, ValidationError
from referencing import Registry

from polaris.core.messages import TOOL_NAME_PATTERN
from polaris.tools.registry import InvalidArguments, Permission, SideEffect

LOCK_FILE = "mcp_tools.lock"
MAX_TOOL_CHARS = 30_000  # of one entry in the lock file; the model gets most of it every time
MAX_DEPTH = 30
MANY_TOOLS = 30

# No double underscore and none at an end: ``mcp__a__b`` must have one meaning only.
SERVER_NAME = r"[a-z0-9]+(?:[_-][a-z0-9]+)*"
_ENV_NAME = r"^[A-Za-z_][A-Za-z0-9_]*$"
_MAX_ERRORS = 5
# Marks and letters without a shape, which Unicode mostly lists as "default ignorable".
# Variation selectors, for one, can encode whole sentences.
_BLANK = re.compile(
    "[\u034f\u115f\u1160\u17b4\u17b5\u180b-\u180f\u2800\u3164\ufe00-\ufe0f\uffa0"
    "\U000e0000-\U000e0fff]"
)


def full_name(server: str, tool: str) -> str:
    return f"mcp__{server}__{tool}"


class _Model(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class ToolConfig(_Model):
    """The defaults are the cautious ones, as in ``Tool``."""

    side_effect: SideEffect | None = None  # None: not declared, so external
    data_egress: StrictBool = True
    retry_safe: StrictBool = False
    untrusted_output: StrictBool = True
    # "program": not for the model, which cannot call it even if it guesses the name.
    audience: Literal["model", "program"] = "model"
    permission: Permission | None = None  # instead of the server's default_permission
    timeout_s: float = Field(default=30.0, gt=0, le=120)


class ServerConfig(_Model):
    command: str = Field(min_length=1)
    args: tuple[str, ...] = ()
    env: tuple[Annotated[str, Field(pattern=_ENV_NAME)], ...] = ()  # only names
    default_permission: Permission | None = None
    send_identity: StrictBool = False
    tools: dict[str, ToolConfig] = Field(default_factory=dict)


class _ConfigFile(_Model):
    servers: dict[
        Annotated[str, Field(pattern=f"^{SERVER_NAME}$", max_length=32)], ServerConfig
    ] = Field(default_factory=dict)


class LockedTool(_Model):
    description: str
    input_schema: dict[str, Any]
    output_schema: dict[str, Any] | None = None


class _LockFile(_Model):
    version: Literal[1] = 1
    servers: dict[str, dict[str, LockedTool]] = Field(default_factory=dict)


Lock = dict[str, dict[str, LockedTool]]


def load_config(path: Path) -> dict[str, ServerConfig]:
    """Raises ValueError. The message has no values, which could be secrets."""
    try:
        return _ConfigFile.model_validate(tomllib.loads(path.read_text("utf-8"))).servers
    except ValidationError as error:
        raise ValueError(f"{path}: {_describe(error)}") from None
    except (OSError, ValueError) as error:  # not UTF-8, or not TOML
        raise ValueError(f"{path} cannot be read ({type(error).__name__})") from None


def load_lock(path: Path) -> Lock:
    """Empty if there is no such file. Raises ValueError if it is damaged."""
    try:
        lock = _LockFile.model_validate(json.loads(path.read_text("utf-8"))).servers
    except FileNotFoundError:
        return {}
    except ValidationError as error:
        raise ValueError(f"{path}: {_describe(error)}") from None
    except (OSError, ValueError, RecursionError) as error:
        raise ValueError(f"{path} cannot be read ({type(error).__name__})") from None
    for server, tools in lock.items():
        for name, tool in tools.items():
            check_tool(server, name, tool)
    return lock


def dump_lock(lock: Lock) -> str:
    """The same text for the same tools. Characters that a reader would not see are escaped."""
    servers = {
        server: {name: tool.model_dump() for name, tool in tools.items()}
        for server, tools in lock.items()
    }
    text = json.dumps(
        {"version": 1, "servers": servers},
        ensure_ascii=False,
        indent=2,
        sort_keys=True,
        allow_nan=False,
    )
    return re.sub(r"[^\n -~]", lambda match: visible(match[0]), text) + "\n"


def visible(char: str) -> str:
    """The character itself, or its JSON escape if it is invisible or changes the direction."""
    category = unicodedata.category(char)
    hidden = category in {"Cc", "Cf", "Cn", "Co", "Cs", "Zl", "Zp", "Zs"} or _BLANK.match(char)
    return json.dumps(char)[1:-1] if hidden else char


def check_tool(server: str, name: str, tool: LockedTool) -> None:
    """Raises ValueError if Polaris cannot offer this tool, or if its schema is not safe to use."""
    known_as = full_name(server, name)
    if not re.fullmatch(TOOL_NAME_PATTERN, known_as):
        raise ValueError(
            f"{known_as!r} cannot be the name of a tool: at most 64 of A-Z, a-z, 0-9, _ and -"
        )
    try:
        if _depth(tool.input_schema) > MAX_DEPTH or _depth(tool.output_schema) > MAX_DEPTH:
            raise ValueError("it is nested too deeply")
        if len(canonical(tool)) > MAX_TOOL_CHARS:
            raise ValueError(f"it has more than {MAX_TOOL_CHARS} characters")
        if tool.input_schema.get("type") != "object":
            raise ValueError("its arguments are not an object")
        for schema in filter(None, (tool.input_schema, tool.output_schema)):
            if any(not ref.startswith("#") for ref in _refs(schema)):
                raise ValueError("a schema refers to something outside itself")
            validator = _validator(schema)
            validator.check_schema(schema)
            list(islice(validator.iter_errors({}), _MAX_ERRORS))  # an endless $ref fails here
    except SchemaError:
        raise ValueError(f"{known_as}: not a valid JSON Schema") from None
    except ValueError as error:
        raise ValueError(f"{known_as}: {error}") from None
    except Exception as error:  # from the validator, e.g. RecursionError
        raise ValueError(f"{known_as}: unusable schema ({type(error).__name__})") from None


def check_declared(server: str, config: ServerConfig, tools: Collection[str]) -> None:
    """Raises ValueError if something is declared about a tool that does not exist.

    With a typo in its name, the real tool would get the defaults. Then the model could call a
    tool that is only for programs.
    """
    if missing := sorted(config.tools.keys() - set(tools)):
        names = ", ".join(full_name(server, name) for name in missing)
        raise ValueError(f"configured, but the server has no such tool: {names}")


def canonical(tool: LockedTool) -> str:
    """To compare: unlike ``==`` it tells ``1`` from ``true``, and the order does not matter."""
    return json.dumps(tool.model_dump(), sort_keys=True)


class SchemaArgs:
    """Checks arguments with the JSON Schema of a server, in place of a Pydantic model.

    The schema is from the lock file, so ``check_tool`` has seen it. Nothing is ever fetched:
    the registry for references is empty.
    """

    def __init__(self, schema: dict[str, Any]):
        self._schema = schema
        self._validator = _validator(schema)

    def model_json_schema(self) -> dict[str, Any]:
        return self._schema

    def model_validate(self, arguments: Any) -> dict[str, Any]:
        errors = list(islice(self._validator.iter_errors(arguments), _MAX_ERRORS))
        if errors:
            lines = (f"- {e.json_path.removeprefix('$.')}: {e.message[:300]}" for e in errors)
            raise InvalidArguments("\n".join(lines))
        return dict(arguments)


def _validator(schema: dict[str, Any]) -> Any:
    return validator_for(schema, default=Draft202012Validator)(schema, registry=Registry())


def _depth(value: Any) -> int:
    depth, level = 0, [value]
    while level and depth <= MAX_DEPTH:
        depth += 1
        level = [child for each in level for child in _children(each)]
    return depth


def _children(value: Any) -> list[Any]:
    if isinstance(value, dict):
        return list(value.values())
    return value if isinstance(value, list) else []


def _refs(value: Any) -> Iterator[str]:
    if isinstance(value, dict):
        for key in ("$ref", "$dynamicRef", "$recursiveRef"):
            if isinstance(ref := value.get(key), str):
                yield ref
    for child in _children(value):
        yield from _refs(child)


def _describe(error: ValidationError) -> str:
    found = error.errors(include_url=False, include_context=False, include_input=False)[0]
    return f"{'.'.join(map(str, found['loc'])) or 'the file'}: {found['msg']}"
