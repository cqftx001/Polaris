from __future__ import annotations

import logging
import os
from pathlib import Path
from uuid import UUID

import pytest

from polaris.context.builder import Context, Layers, RunInput
from polaris.context.entries import Entry
from polaris.context.ledger import Ledger
from polaris.core.messages import AssistantMessage, ToolCall, ToolMessage, UserMessage
from polaris.ext.skills import (
    MAX_FILES,
    MAX_INDEX_CHARS,
    MAX_TEXT_CHARS,
    load_skills,
    skill_index,
    skill_tool,
)
from polaris.tools.executor import ToolExecutor
from polaris.tools.registry import SKILL_TOOL, SideEffect, ToolContext, ToolRegistry

SHIPPED = Path(__file__).parents[3] / "skills"
CTX = ToolContext("u", UUID(int=1), UUID(int=2))


def write(
    root: Path, name: str, content: str | bytes | None = None, file: str = "SKILL.md"
) -> Path:
    path = root / name / file
    path.parent.mkdir(parents=True, exist_ok=True)
    if content is None:
        content = f"---\nname: {name}\ndescription: About {name}.\n---\nText of {name}."
    path.write_bytes(content if isinstance(content, bytes) else content.encode())
    return path


async def load(root: Path, **arguments: object) -> tuple[str, str]:
    executor = ToolExecutor(ToolRegistry([skill_tool(load_skills(root))]))
    call = ToolCall(id="c", name=SKILL_TOOL, arguments=arguments)  # type: ignore[arg-type]
    result = await executor.execute(call, CTX)
    assert not result.truncated
    return result.status, result.content


async def test_a_skill_is_shown_in_three_steps(tmp_path: Path) -> None:
    write(tmp_path, "trees", "the details", "references/deep/more.md")
    write(tmp_path, "trees")
    index = skill_index(load_skills(tmp_path))
    assert "- trees: About trees." in index
    assert "Text of" not in index and "more.md" not in index
    status, text = await load(tmp_path, name="trees")
    assert (status, text.startswith("Text of trees.")) == ("ok", True)
    assert "- references/deep/more.md" in text and "the details" not in text
    assert await load(tmp_path, name="trees", file="references/deep/more.md") == (
        "ok",
        "the details",
    )


def test_the_index_is_sorted_and_on_one_line_each(tmp_path: Path) -> None:
    for name in ("b", "a-2", "a"):
        write(tmp_path, name)
    text = "---\nname: c\ndescription: |\n  Two\n  lines.\nallowed-tools: mail\n---\nText."
    write(tmp_path, "c", text.replace("\n", "\r\n"))
    skills = load_skills(tmp_path)
    lines = skill_index(skills).splitlines()[-4:]
    assert [line.split(":")[0] for line in lines] == ["- a", "- a-2", "- b", "- c"]
    assert lines[-1] == "- c: Two lines."
    assert skill_index(skills[::-1]) == skill_index(skills)


def test_no_skills_leave_no_trace(tmp_path: Path) -> None:
    assert load_skills(tmp_path) == load_skills(tmp_path / "missing") == ()
    assert skill_index(()) == ""


@pytest.mark.parametrize(
    ("content", "reason"),
    [
        ("Just text.", "front matter"),
        ("---\nname: bad\ndescription: x\n", "front matter"),
        ("---\n- a list\n---\nText.", "no keys"),
        ("---\nname: [\n---\nText.", "not valid YAML"),
        ("---\nname: !!python/object/apply:os.getcwd []\n---\nText.", "not valid YAML"),
        ("---\nname: bad\nflag: !!bool maybe\n---\nText.", "not valid YAML"),
        ("---\nname: bad\nsize: !!int ''\n---\nText.", "not valid YAML"),
        ("---\nname: Bad\ndescription: x\n---\nText.", "lower-case"),
        ("---\nname: other\ndescription: x\n---\nText.", "differs"),
        ("---\nname: bad\n---\nText.", "no description"),
        (f"---\nname: bad\ndescription: {'x' * 1025}\n---\nText.", "1024"),
        ("---\nname: bad\ndescription: x\n---\n \n", "no text"),
        (f"---\nname: bad\ndescription: x\n---\n{'x' * MAX_TEXT_CHARS}", "more than"),
        (b"---\nname: bad\ndescription: x\n---\n\xff\xfe", "UTF-8"),
    ],
)
def test_a_broken_skill_does_not_hurt_the_others(
    tmp_path: Path, caplog: pytest.LogCaptureFixture, content: str | bytes, reason: str
) -> None:
    write(tmp_path, "bad", content)
    write(tmp_path, "good")
    with caplog.at_level(logging.WARNING):
        assert [skill.name for skill in load_skills(tmp_path)] == ["good"]
    [record] = caplog.records
    assert "'bad'" in record.getMessage() and reason in record.getMessage()


def test_the_index_has_a_limit(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    for n in range(12):
        name = f"s{n:02}"
        write(tmp_path, name, f"---\nname: {name}\ndescription: {'x' * 1000}\n---\nText.")
    skills = load_skills(tmp_path)
    assert 0 < len(skills) < 12
    assert sum(len(skill.entry) for skill in skills) <= MAX_INDEX_CHARS
    assert len(caplog.records) == 12 - len(skills)


async def test_only_plain_files_of_the_skill_can_be_read(tmp_path: Path) -> None:
    secret = tmp_path / "secret.md"
    secret.write_text("SECRET")
    root = tmp_path / "skills"
    folder = write(root, "s").parent
    (folder / "link.md").symlink_to(secret)
    (folder / "linked").symlink_to(tmp_path)
    outside = write(tmp_path / "elsewhere", "linked").parent  # a valid skill
    (root / "linked").symlink_to(outside)
    write(root, "s", b"\x89PNG\x00\xff", "image.png")
    write(root, "s", "a\x00b", "nul.md")
    write(root, "s", "x" * (MAX_TEXT_CHARS + 1), "large.md")
    write(root, "s", "hidden", ".git/config")
    write(root, "s", "fine", "fine.md")
    [skill] = load_skills(root)
    assert dict(skill.files) == {"fine.md": "fine"}
    # Added later, so not known: nothing is read after the start.
    tool = skill_tool([skill])
    write(root, "s", "late", "late.md")
    for file in ("../../secret.md", str(secret), "link.md", "late.md", "SKILL.md", "./fine.md", ""):
        call = ToolCall(id="c", name=SKILL_TOOL, arguments={"name": "s", "file": file})
        result = await ToolExecutor(ToolRegistry([tool])).execute(call, CTX)
        assert result.status == "error"
        assert "SECRET" not in result.content and result.content != "late"
    assert (await load(root, name="nope"))[0] == "error"


def test_a_skill_has_a_limited_number_of_files(tmp_path: Path) -> None:
    for n in range(MAX_FILES + 5):
        write(tmp_path, "s", "x", f"f{n:03}.md")
    write(tmp_path, "s")
    [skill] = load_skills(tmp_path)
    assert len(skill.files) == MAX_FILES


def test_the_tool_needs_no_approval_and_does_not_taint() -> None:
    tool = skill_tool(())
    assert (tool.side_effect, tool.data_egress, tool.untrusted_output) == (
        SideEffect.NONE,
        False,
        False,
    )


def test_a_cleared_skill_is_loaded_again_not_read_as_a_result() -> None:
    """``read_tool_result`` would call it untrusted and taint the run."""
    run = UUID(int=7)
    entries = []
    for step, name in enumerate((SKILL_TOOL, "look", "look"), 1):
        asked = AssistantMessage(tool_calls=(ToolCall(id="c", name=name, arguments={}),))
        result = ToolMessage(tool_call_id="c", name=name, content="x" * 2_000)
        entries += [Entry(asked, None, run, step), Entry(result, None, run, step, 0)]
    context = Context.start(RunInput.of([UserMessage(content="q")]), Layers()).extended(entries)
    skill, look, last = (
        m.content
        for m in context.clear(context.older_than(1)).messages
        if isinstance(m, ToolMessage)
    )
    assert "call load_skill with the same arguments" in skill
    assert "read_tool_result" not in skill and "read_tool_result" in look
    assert last == "x" * 2_000


def test_the_shipped_skills_are_usable(caplog: pytest.LogCaptureFixture) -> None:
    skills = {skill.name: skill for skill in load_skills(SHIPPED)}
    assert sorted(skills) == ["coding-problem", "interview-concept"]
    assert caplog.records == []
    concept = skills["interview-concept"]
    assert list(concept.files) == ["references/spoken-english.md"]
    # What the text refers to exists.
    assert all(path in concept.text for path in concept.files)
    for skill in skills.values():
        assert "search_documents" in skill.text
        assert "英文" in skill.text


def test_a_description_can_always_be_sent(tmp_path: Path) -> None:
    """Half an emoji, as some generators escape it, would make every request fail."""
    write(tmp_path, "s", '---\nname: s\ndescription: "a \\ud83d b \\0 c"\n---\nText.')
    assert "- s: a \ufffd b \ufffd c" in skill_index(load_skills(tmp_path)).encode().decode()


@pytest.mark.skipif(os.geteuid() == 0, reason="root can read everything")
def test_unreadable_folders_are_named_in_the_log(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    root = tmp_path / "skills"
    folder = write(root, "s").parent
    write(root, "s", "x", "closed/x.md")
    (folder / "linked").symlink_to(tmp_path)
    (folder / "closed").chmod(0)
    try:
        assert [skill.files for skill in load_skills(root)] == [{}]
        assert "'closed'" in caplog.text and "'linked'" in caplog.text
        root.chmod(0)
        assert load_skills(root) == ()
        assert str(root) in caplog.text
    finally:
        root.chmod(0o700)
        (folder / "closed").chmod(0o700)


def test_the_ledger_does_not_offer_to_read_a_skill_as_a_result() -> None:
    asked = AssistantMessage(tool_calls=(ToolCall(id="c", name=SKILL_TOOL, arguments={}),))
    result = ToolMessage(tool_call_id="c", name=SKILL_TOOL, content="x")
    run = UUID(int=7)
    entries = [Entry(asked, None, run, 1), Entry(result, None, run, 1, 0)]
    assert Ledger().extended(entries).lines == ("- Tool load_skill {}: ok",)
