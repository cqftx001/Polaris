"""Acceptance for T2.4, on the requests that the provider gets."""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path

import pytest

from polaris.ext.skills import load_skills
from polaris.model.openai_compat import to_wire_messages
from polaris.model.types import ModelRequest
from tests.integration.api_server import running_server
from tests.unit.ext.test_skills import write

pytestmark = pytest.mark.integration


def wire(request: ModelRequest) -> str:
    """Everything the model gets, with the definitions of the tools."""
    return json.dumps([to_wire_messages(request.messages), request.tools], ensure_ascii=False)


async def test_only_the_description_is_sent_until_a_skill_is_loaded(
    new_database: Callable[..., str], tmp_path: Path
) -> None:
    write(tmp_path, "explain", "---\nname: explain\ndescription: When to.\n---\nSTEPS to follow")
    write(tmp_path, "explain", "DETAILS", "more/x.md")
    write(tmp_path, "unused")
    async with running_server(new_database(), skills=load_skills(tmp_path)) as server:
        api = server.api
        listed = await api.call("GET", "/v1/skills")
        assert listed == {
            "skills": [
                {"name": "explain", "description": "When to."},
                {"name": "unused", "description": "About unused."},
            ]
        }
        await api.call("PUT", "/v1/permissions/mail", json={"permission": "allow"})
        session = await api.session()
        await api.wait(await api.ask("hello", session), "succeeded")
        # Loading a skill does not taint the run, so the rule for mail still holds.
        await api.wait(await api.ask("explain", session), "succeeded", "paused", "failed")

    hello, before, loaded, detailed, last = map(wire, server.provider.requests)
    for request in (hello, before):
        assert "- explain: When to." in request and "- unused: About unused." in request
        assert "STEPS" not in request and "more/x.md" not in request
    assert "STEPS to follow" in loaded and "more/x.md" in loaded and "DETAILS" not in loaded
    assert "DETAILS" in detailed
    assert "sent to ann" in last
    assert "Text of unused" not in last
    systems = {request.messages[0].content for request in server.provider.requests}
    assert len(systems) == 1


async def test_without_skills_nothing_mentions_them(new_database: Callable[..., str]) -> None:
    async with running_server(new_database()) as server:
        await server.api.wait(await server.api.ask("hello"), "succeeded")
        assert await server.api.call("GET", "/v1/skills") == {"skills": []}
    assert "skill" not in wire(server.provider.requests[0]).lower()
