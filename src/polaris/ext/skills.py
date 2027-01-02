"""Skills: instructions for particular tasks that the model loads when it needs them (T2.4).

A skill is a folder with a ``SKILL.md`` in the common Agent Skills format, and maybe more text
files. The model sees them in three steps, so that skills it does not use cost next to nothing:

1. the index in the system message: only names and descriptions,
2. ``load_skill(name)``: the text of ``SKILL.md`` and the names of the other files,
3. ``load_skill(name, file)``: one of these.

Everything is read once, at the start. So a running server always shows the same, and a request
can only name what was found then: no path from the model ever reaches the file system. Scripts
are text like any other file. Nothing here runs them, and no key can give a permission.
"""

from __future__ import annotations

import logging
import os
import re
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path

import yaml
from pydantic import Field

from polaris.core.text import storable
from polaris.tools.executor import ToolError
from polaris.tools.registry import SKILL_TOOL, SideEffect, Tool, ToolArgs, ToolContext

logger = logging.getLogger(__name__)

SKILL_FILE = "SKILL.md"
MAX_NAME_CHARS = 64
MAX_DESCRIPTION_CHARS = 1_024
MAX_TEXT_CHARS = 15_000  # of one file, so that the executor never cuts it
MAX_FILES = 40  # besides SKILL.md
MAX_PATH_CHARS = 100
MAX_INDEX_CHARS = 8_000  # it is part of every request

_NAME = re.compile(r"[a-z0-9]+(-[a-z0-9]+)*")
_FRONT_MATTER = re.compile(r"---[ \t]*\n(.*?)\n---[ \t]*(?:\n|\Z)(.*)", re.DOTALL)

_INDEX = """\
Skills are instructions for particular kinds of tasks. This list only has their names and what \
they are for. If the user's request fits one, call load_skill with its name before you answer, \
and follow its text. Load it again if its text is no longer in the conversation.

"""


class BadSkill(ValueError):
    """The message says what is wrong, for the log."""


@dataclass(frozen=True)
class Skill:
    name: str
    description: str  # on one line
    text: str = field(repr=False)
    files: Mapping[str, str] = field(default_factory=dict, repr=False)  # by path in the folder

    @property
    def entry(self) -> str:
        return f"- {self.name}: {self.description}\n"


def load_skills(directory: Path) -> tuple[Skill, ...]:
    """All usable skills, by name. A broken one is left out, so that the others still work."""
    where = directory.absolute()  # the default depends on where the server was started
    try:
        folders = sorted(directory.iterdir())
    except OSError as error:
        logger.warning("no skills: cannot read %s (%s)", where, type(error).__name__)
        return ()
    found: list[Skill] = []
    size = 0
    for folder in folders:
        try:
            if folder.name.startswith(".") or not (folder.is_dir() or folder.is_symlink()):
                continue
            skill = _load(folder)
            if size + len(skill.entry) > MAX_INDEX_CHARS:
                raise BadSkill(f"the index would have more than {MAX_INDEX_CHARS} characters")
        except (BadSkill, OSError) as error:
            _left_out(f"skill {folder.name!r}", error)
            continue
        size += len(skill.entry)
        found.append(skill)
    logger.info("%d skills loaded from %s", len(found), where)
    return tuple(found)


def _left_out(what: str, error: BadSkill | OSError) -> None:
    reason = error if isinstance(error, BadSkill) else type(error).__name__
    logger.warning("%s is left out: %s", what, reason)


def _load(folder: Path) -> Skill:
    if folder.is_symlink():
        raise BadSkill("it is a symbolic link")
    name, description, text = parse(_read(folder / SKILL_FILE))
    if name != folder.name:
        raise BadSkill("its name differs from the name of the folder")
    return Skill(name, description, text, _files(folder))


def parse(source: str) -> tuple[str, str, str]:
    """Name, description and text of a ``SKILL.md``. Raises BadSkill."""
    match = _FRONT_MATTER.fullmatch(source)
    if not match:
        raise BadSkill(f"{SKILL_FILE} does not begin with front matter between two lines of ---")
    try:
        meta = yaml.safe_load(match[1])
    except Exception:  # not only YAMLError: `!!bool maybe` is a KeyError
        raise BadSkill("its front matter is not valid YAML") from None
    if not isinstance(meta, dict):
        raise BadSkill("its front matter has no keys")
    name, description = meta.get("name"), meta.get("description")
    if not isinstance(name, str) or not _NAME.fullmatch(name) or len(name) > MAX_NAME_CHARS:
        raise BadSkill("its name must be lower-case letters, digits and single hyphens")
    if not isinstance(description, str) or not description.strip():
        raise BadSkill("it has no description")
    if len(description := " ".join(storable(description).split())) > MAX_DESCRIPTION_CHARS:
        raise BadSkill(f"its description has more than {MAX_DESCRIPTION_CHARS} characters")
    if not (text := match[2].strip()):
        raise BadSkill(f"{SKILL_FILE} has no text after the front matter")
    return name, description, text


def render(name: str, description: str, text: str) -> str:
    """The ``SKILL.md`` that ``parse`` reads."""
    meta = yaml.safe_dump(
        {"name": name, "description": description}, allow_unicode=True, sort_keys=False, width=10**6
    )
    return f"---\n{meta}---\n\n{text}\n"


def _files(folder: Path) -> dict[str, str]:
    """The other text files. One that cannot be used is left out, the skill stays."""
    files: dict[str, str] = {}

    def unreadable(error: OSError) -> None:
        name = Path(error.filename).name
        _left_out(f"skill {folder.name!r}: folder {name!r}", error)

    for parent, folders, names in os.walk(folder, onerror=unreadable):
        folders[:] = sorted(name for name in folders if not name.startswith("."))
        links = [name for name in folders if Path(parent, name).is_symlink()]  # not followed
        for name in sorted([*names, *links]):
            path = Path(parent, name)
            shown = path.relative_to(folder).as_posix()
            if name.startswith(".") or shown == SKILL_FILE:
                continue
            try:
                if len(shown) > MAX_PATH_CHARS or not shown.isprintable():
                    raise BadSkill("its path is too long or has odd characters")
                if len(files) == MAX_FILES:
                    raise BadSkill(f"there are more than {MAX_FILES} files")
                files[shown] = _read(path)
            except (BadSkill, OSError) as error:
                _left_out(f"skill {folder.name!r}: file {shown!r}", error)
    return files


def _read(path: Path) -> str:
    if path.is_symlink():  # it could show the model any file of this computer
        raise BadSkill(f"{path.name} is a symbolic link")
    if not path.is_file():
        raise BadSkill(f"there is no file {path.name}")
    if path.stat().st_size > 4 * MAX_TEXT_CHARS:  # before it is read; a character has 4 bytes
        raise BadSkill(f"{path.name} is too large")
    try:
        text = path.read_text("utf-8-sig")
    except UnicodeDecodeError:
        raise BadSkill(f"{path.name} is not UTF-8 text") from None
    if "\x00" in text:
        raise BadSkill(f"{path.name} is not a text file")
    if len(text) > MAX_TEXT_CHARS:
        raise BadSkill(f"{path.name} has more than {MAX_TEXT_CHARS} characters")
    return text


def skill_index(skills: Sequence[Skill]) -> str:
    """For the system message. Empty without skills."""
    entries = "".join(skill.entry for skill in sorted(skills, key=lambda skill: skill.name))
    return (_INDEX + entries).rstrip() if entries else ""


class LoadArgs(ToolArgs):
    name: str = Field(max_length=MAX_NAME_CHARS, description="A name from the list of skills.")
    file: str | None = Field(
        default=None,
        max_length=MAX_PATH_CHARS,
        description="One of the further files that the skill names. Leave it out at first.",
    )


def skill_tool(
    skills: Sequence[Skill],
    loaded: Callable[[Skill, ToolContext], Awaitable[None]] | None = None,
) -> Tool[LoadArgs]:
    """``loaded`` is told each time that the text of a skill is given to the model."""
    by_name = {skill.name: skill for skill in skills}

    async def load(args: LoadArgs, ctx: ToolContext) -> str:
        skill = by_name.get(args.name)
        if skill is None:
            raise ToolError("There is no skill with this name. Use a name from the list.")
        if args.file is not None:
            if args.file not in skill.files:
                raise ToolError("This skill has no such file. Load it without a file to see them.")
            return skill.files[args.file]
        if loaded:
            await loaded(skill, ctx)
        if not skill.files:
            return skill.text
        listed = "\n".join(f"- {path}" for path in skill.files)
        return f"{skill.text}\n\nFurther files, to load with ``file`` when needed:\n{listed}"

    return Tool(
        SKILL_TOOL,
        "Load the instructions of a skill, or one of its further files.",
        LoadArgs,
        load,
        side_effect=SideEffect.NONE,
        data_egress=False,
        # The files belong to whoever runs the server, like the rules in the system message.
        # Nothing that a document or a web page says can get into them. Those that were learned come
        # from runs without such text, and the user has read them, see ``polaris.skills``.
        untrusted_output=False,
        retry_safe=True,
    )
