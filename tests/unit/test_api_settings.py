from __future__ import annotations

from datetime import timedelta
from pathlib import Path

import pytest

from polaris.api import __main__ as entry
from polaris.api.auth import Authenticator
from polaris.config import load_api_settings, parse_tokens

GOOD, OTHER = "g" * 32, "o" * 32


def test_the_server_is_local_by_default() -> None:
    settings = load_api_settings({"POLARIS_PROVIDER": "qwen", "POLARIS_API_TOKENS": f"me:{GOOD}"})
    assert (settings.host, settings.port, settings.tokens) == ("127.0.0.1", 8000, {GOOD: "me"})
    assert GOOD not in repr(settings)


def test_users_can_have_several_tokens() -> None:
    assert parse_tokens(f"me:{GOOD}, me:{OTHER},") == {GOOD: "me", OTHER: "me"}


@pytest.mark.parametrize(
    "value", ["", " , ", GOOD, f":{GOOD}", "me:short", f"a:{GOOD},b:{GOOD}", f"me:{'é' * 32}"]
)
def test_bad_tokens_are_refused_and_not_quoted(value: str) -> None:
    with pytest.raises(ValueError, match="POLARIS_API_TOKENS") as error:
        parse_tokens(value)
    assert GOOD not in str(error.value)


@pytest.mark.parametrize("port", ["", "x", "0", "65536", "-1"])
def test_bad_ports_are_refused(port: str) -> None:
    with pytest.raises(ValueError, match="POLARIS_PORT"):
        load_api_settings(
            {"POLARIS_PROVIDER": "qwen", "POLARIS_API_TOKENS": f"me:{GOOD}", "POLARIS_PORT": port}
        )


def test_approvals_expire_after_a_day_by_default() -> None:
    env = {"POLARIS_PROVIDER": "qwen", "POLARIS_API_TOKENS": f"me:{GOOD}"}
    assert load_api_settings(env).approval_ttl == timedelta(hours=24)
    env["POLARIS_APPROVAL_HOURS"] = "0.5"
    assert load_api_settings(env).approval_ttl == timedelta(minutes=30)


@pytest.mark.parametrize("hours", ["", "x", "0", "-1", "nan", "inf", "1e300", "9000"])
def test_bad_expiry_times_are_refused(hours: str) -> None:
    env = {"POLARIS_PROVIDER": "qwen", "POLARIS_API_TOKENS": f"me:{GOOD}"}
    with pytest.raises(ValueError, match="POLARIS_APPROVAL_HOURS"):
        load_api_settings({**env, "POLARIS_APPROVAL_HOURS": hours})


def test_the_size_of_the_context_is_checked() -> None:
    env = {"POLARIS_PROVIDER": "qwen", "POLARIS_API_TOKENS": f"me:{GOOD}"}
    assert load_api_settings(env).context_tokens == 64_000
    assert load_api_settings({**env, "POLARIS_CONTEXT_TOKENS": "32000"}).context_tokens == 32_000
    ollama = {**env, "POLARIS_PROVIDER": "ollama"}
    assert load_api_settings(ollama).context_tokens == 32_000
    assert load_api_settings({**ollama, "POLARIS_CONTEXT_TOKENS": "64000"}).context_tokens == 64_000
    for wrong in ("x", "31999", "1000001", "-1"):
        with pytest.raises(ValueError, match="POLARIS_CONTEXT_TOKENS"):
            load_api_settings({**env, "POLARIS_CONTEXT_TOKENS": wrong})


def test_a_configured_directory_for_skills_must_exist(tmp_path: Path) -> None:
    env = {"POLARIS_PROVIDER": "qwen", "POLARIS_API_TOKENS": f"me:{GOOD}"}
    assert load_api_settings(env).skills_dir == Path("skills")
    assert load_api_settings({**env, "POLARIS_SKILLS_DIR": ""}).skills_dir == Path("skills")
    env["POLARIS_SKILLS_DIR"] = str(tmp_path)
    assert load_api_settings(env).skills_dir == tmp_path
    env["POLARIS_SKILLS_DIR"] = str(tmp_path / "missing")
    with pytest.raises(ValueError, match="POLARIS_SKILLS_DIR"):
        load_api_settings(env)


def test_an_authenticator_needs_a_token() -> None:
    with pytest.raises(ValueError):
        Authenticator({})


@pytest.mark.parametrize(
    ("env", "missing"),
    [
        ({}, "POLARIS_PROVIDER"),
        ({"POLARIS_PROVIDER": "deepseek"}, "POLARIS_API_TOKENS"),
        ({"POLARIS_PROVIDER": "deepseek", "POLARIS_API_TOKENS": f"me:{GOOD}"}, "DEEPSEEK_API_KEY"),
        ({"POLARIS_PROVIDER": "mock", "POLARIS_API_TOKENS": f"me:{GOOD}"}, "unknown provider"),
    ],
)
def test_the_server_does_not_start_without_its_configuration(
    env: dict[str, str],
    missing: str,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    for name in ("POLARIS_PROVIDER", "POLARIS_API_TOKENS", "DEEPSEEK_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    assert entry.main() == 2
    assert missing in capsys.readouterr().err
