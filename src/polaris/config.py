"""Runtime settings read from environment variables.

Kept deliberately small: later tasks add fields as they need them.
"""

from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import timedelta
from decimal import Decimal, InvalidOperation
from pathlib import Path
from zoneinfo import ZoneInfo

from polaris.context.compaction import MAX_CONTEXT_TOKENS, THINKING_TOKENS
from polaris.core.budget import Pricing
from polaris.core.quota import MAX_OUTPUT_TOKENS
from polaris.observability import logs

DEFAULT_DATABASE_URL = "postgresql+psycopg://polaris:polaris@localhost:5432/polaris"
DEFAULT_REDIS_URL = "redis://localhost:6379/0"


@dataclass(frozen=True)
class Settings:
    database_url: str
    redis_url: str

    @property
    def libpq_database_url(self) -> str:
        """The database URL without the SQLAlchemy driver suffix.

        psycopg and the LangGraph Postgres checkpointer expect a plain
        ``postgresql://`` URL, while SQLAlchemy needs ``postgresql+psycopg://``.
        """
        return self.database_url.replace("postgresql+psycopg://", "postgresql://", 1)


def load_settings(env: dict[str, str] | None = None) -> Settings:
    source = os.environ if env is None else env
    return Settings(
        database_url=source.get("POLARIS_DATABASE_URL", DEFAULT_DATABASE_URL),
        redis_url=source.get("POLARIS_REDIS_URL", DEFAULT_REDIS_URL),
    )


@dataclass(frozen=True)
class LogSettings:
    format: str = "json"
    level: str = "INFO"


def load_log_settings(env: Mapping[str, str] | None = None) -> LogSettings:
    source = os.environ if env is None else env
    format = source.get("POLARIS_LOG_FORMAT") or "json"
    if format not in logs.FORMATS:
        raise ValueError(f"POLARIS_LOG_FORMAT must be one of {', '.join(logs.FORMATS)}")
    level = (source.get("POLARIS_LOG_LEVEL") or "INFO").upper()
    if level not in logs.LEVELS:
        raise ValueError(f"POLARIS_LOG_LEVEL must be one of {', '.join(logs.LEVELS)}")
    return LogSettings(format, level)


MIN_TOKEN_CHARS = 32


@dataclass(frozen=True)
class ApiSettings:
    host: str
    port: int
    provider: str
    tokens: Mapping[str, str] = field(repr=False)  # token to user id
    approval_ttl: timedelta = timedelta(hours=24)
    context_tokens: int = 64_000
    skills_dir: Path = Path("skills")  # there may be none
    mcp_config: Path = Path("config/mcp_servers.toml")  # there may be none
    workflows_config: Path = Path("config/workflows.toml")  # there may be none
    memory: bool = True
    skill_learning: bool = True
    agents: bool = False
    timezone: ZoneInfo | None = None  # None: the one of this computer
    daily_tokens: int | None = None  # for each user. None: no limit
    output_tokens: int = MAX_OUTPUT_TOKENS  # of one answer, if there is a daily limit
    pricing: Pricing | None = None  # None: not known, so costs are not limited


def load_api_settings(env: Mapping[str, str] | None = None) -> ApiSettings:
    """Raises ValueError, without quoting any token, if something is missing or wrong."""
    source = os.environ if env is None else env
    provider = source.get("POLARIS_PROVIDER", "")
    if not provider:
        raise ValueError("POLARIS_PROVIDER is required: qwen, deepseek or ollama")
    port = source.get("POLARIS_PORT", "8000")
    if not port.isascii() or not port.isdigit() or not 0 < int(port) < 65536:
        raise ValueError("POLARIS_PORT must be a port number")
    try:
        approval_ttl = timedelta(hours=float(source.get("POLARIS_APPROVAL_HOURS", "24")))
        valid = timedelta(0) < approval_ttl <= timedelta(days=365)
    except (ValueError, OverflowError):
        valid = False
    if not valid:
        raise ValueError("POLARIS_APPROVAL_HOURS must be a number above 0, at most a year")
    context_tokens = load_context_tokens(source)
    return ApiSettings(
        host=source.get("POLARIS_HOST", "127.0.0.1"),
        port=int(port),
        provider=provider,
        tokens=parse_tokens(source.get("POLARIS_API_TOKENS", "")),
        approval_ttl=approval_ttl,
        context_tokens=context_tokens,
        skills_dir=_skills_dir(source.get("POLARIS_SKILLS_DIR")),
        mcp_config=mcp_config_path(source),
        workflows_config=_file(source, "POLARIS_WORKFLOWS_CONFIG", "config/workflows.toml"),
        memory=_on(source, "POLARIS_MEMORY"),
        skill_learning=_on(source, "POLARIS_SKILL_LEARNING"),
        agents=_on(source, "POLARIS_AGENTS", default="off"),
        timezone=_timezone(source.get("POLARIS_TIMEZONE")),
        daily_tokens=_daily_tokens(source.get("POLARIS_DAILY_TOKENS"), context_tokens),
        output_tokens=_output_tokens(source.get("POLARIS_MAX_OUTPUT_TOKENS"), context_tokens),
        pricing=load_pricing(source),
    )


DEFAULT_DAILY_TOKENS = 1_000_000


def _daily_tokens(value: str | None, context_tokens: int) -> int | None:
    if value == "off":
        return None
    # A single request can take the whole context, and must fit with its answer.
    least = 2 * context_tokens
    if not value:
        return max(DEFAULT_DAILY_TOKENS, least)
    if not (value.isascii() and value.isdigit() and least <= int(value) <= 10**12):
        raise ValueError(
            f"POLARIS_DAILY_TOKENS must be off or a number from {least}, "
            "which is twice POLARIS_CONTEXT_TOKENS"
        )
    return int(value)


# The longest summaries and notes ask for so much, with the thoughts before them.
MIN_OUTPUT_TOKENS = 2_000 + THINKING_TOKENS


def _output_tokens(value: str | None, context_tokens: int) -> int:
    if not value:
        return MAX_OUTPUT_TOKENS  # less than the smallest context
    if not (
        value.isascii() and value.isdigit() and MIN_OUTPUT_TOKENS <= int(value) <= context_tokens
    ):
        raise ValueError(
            f"POLARIS_MAX_OUTPUT_TOKENS must be a number from {MIN_OUTPUT_TOKENS} to "
            f"POLARIS_CONTEXT_TOKENS, which is {context_tokens}"
        )
    return int(value)


def load_pricing(env: Mapping[str, str]) -> Pricing | None:
    names = ("POLARIS_USD_PER_MILLION_INPUT", "POLARIS_USD_PER_MILLION_OUTPUT")
    given = [env.get(name) or "" for name in names]
    if not any(given):
        return None
    try:
        prices = [Decimal(value) for value in given]
        valid = all(price.is_finite() and price >= 0 for price in prices)
    except InvalidOperation:
        valid = False
    if not valid:
        raise ValueError(f"{' and '.join(names)} must both be numbers, or both be empty")
    return Pricing(usd_per_million_input=prices[0], usd_per_million_output=prices[1])


def _on(source: Mapping[str, str], name: str, *, default: str = "on") -> bool:
    value = source.get(name) or default
    if value not in ("on", "off"):
        raise ValueError(f"{name} must be on or off")
    return value == "on"


def _timezone(name: str | None) -> ZoneInfo | None:
    try:
        return ZoneInfo(name) if name else None
    except (KeyError, ValueError, OSError):
        raise ValueError(
            "POLARIS_TIMEZONE must be the name of a time zone, e.g. Asia/Shanghai"
        ) from None


def _skills_dir(value: str | None) -> Path:
    if not value:
        return Path("skills")
    if not Path(value).is_dir():
        raise ValueError("POLARIS_SKILLS_DIR is not a directory")
    return Path(value)


def mcp_config_path(env: Mapping[str, str] | None = None) -> Path:
    """The lock file is next to it. ``/dev/null`` is a way to have no servers."""
    source = os.environ if env is None else env
    return _file(source, "POLARIS_MCP_CONFIG", "config/mcp_servers.toml")


def _file(source: Mapping[str, str], name: str, default: str) -> Path:
    value = source.get(name)
    if value and (not Path(value).exists() or Path(value).is_dir()):
        raise ValueError(f"{name} is not a file")
    return Path(value or default)


# One tool result can take 20,000 of them, and it must fit beside the rest.
_MIN_CONTEXT_TOKENS = 32_000


def load_context_tokens(env: Mapping[str, str]) -> int:
    # Ollama loads models with up to 32k, and drops the beginning of what is longer.
    default = "32000" if env.get("POLARIS_PROVIDER") == "ollama" else "64000"
    value = env.get("POLARIS_CONTEXT_TOKENS") or default
    low, high = _MIN_CONTEXT_TOKENS, MAX_CONTEXT_TOKENS
    if not (value.isascii() and value.isdigit() and low <= int(value) <= high):
        raise ValueError(f"POLARIS_CONTEXT_TOKENS must be a number from {low} to {high}")
    return int(value)


def parse_tokens(value: str) -> dict[str, str]:
    """Parse ``user:token,user:token``. A user can have several tokens."""
    tokens: dict[str, str] = {}
    for position, entry in enumerate(filter(None, (e.strip() for e in value.split(","))), 1):
        user, separator, token = entry.partition(":")
        if not separator or not user or not token.isascii() or len(token) < MIN_TOKEN_CHARS:
            raise ValueError(
                f"POLARIS_API_TOKENS entry {position} must be user:token, "
                f"with a token of at least {MIN_TOKEN_CHARS} ASCII characters"
            )
        if token in tokens:
            raise ValueError(f"POLARIS_API_TOKENS entry {position} repeats a token")
        tokens[token] = user
    if not tokens:
        raise ValueError("POLARIS_API_TOKENS is required: user:token, separated by commas")
    return tokens
