"""Structured logs: one JSON object per line, without any content of a conversation (T1.9).

Messages, tool arguments, results and keys can hide in the text of any exception: a
database error quotes its parameters, a provider quotes the request. So of an exception the
log shows only the type and the lines of code it passed through, whoever logs it.
"""

from __future__ import annotations

import errno
import json
import logging
import re
import sys
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from datetime import UTC, datetime
from typing import Any

FORMATS = ("json", "plain")
LEVELS = ("DEBUG", "INFO", "WARNING", "ERROR")

_MAX_FRAMES = 8
_WARNING = re.compile(r".*?:\d+: \w+(?=:)")  # file, line and category
_context: ContextVar[Mapping[str, object]] = ContextVar("log_context", default={})  # noqa: B039


@contextmanager
def bind(**fields: object) -> Iterator[None]:
    """Add the fields to everything this task, and the tasks it starts, log meanwhile."""
    token = _context.set({**_context.get(), **fields})
    try:
        yield
    finally:
        _context.reset(token)


def configure(format: str = "json", level: str = "INFO") -> None:
    """Send the logs of the whole process to stderr. ``level`` is that of Polaris itself.

    Other libraries only get to log warnings: at lower levels some of them, such as the
    OpenAI client, log whole requests.
    """
    handler = logging.StreamHandler(sys.stderr)
    handler.setFormatter(JsonFormatter() if format == "json" else PlainFormatter())
    handler.addFilter(_wanted)
    root = logging.getLogger()
    root.handlers = [handler]
    root.setLevel(logging.WARNING)
    logging.getLogger("polaris").setLevel(level)
    logging.getLogger("uvicorn").setLevel(logging.INFO)
    logging.captureWarnings(True)
    # Otherwise a record that cannot be written is printed, with its arguments.
    logging.raiseExceptions = False


def _wanted(record: logging.LogRecord) -> bool:
    # Checked here too, because a library can lower the level of its own loggers.
    return record.levelno >= logging.WARNING or _part_of(record, "polaris", "uvicorn")


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        fields = {
            "time": _time(record),
            "level": record.levelname,
            "logger": record.name,
            "message": _message(record),
            **_context.get(),
            **_error(record),
        }
        return json.dumps(fields, default=str)


class PlainFormatter(logging.Formatter):
    """For people. It leaves out the same things."""

    def format(self, record: logging.LogRecord) -> str:
        fields = {**_context.get(), **_error(record)}
        context = " ".join(f"{name}={value}" for name, value in fields.items())
        line = f"{_time(record)} {record.levelname:<8} {record.name}: {_message(record)}"
        return f"{line} [{context}]" if context else line


def _time(record: logging.LogRecord) -> str:
    return datetime.fromtimestamp(record.created, UTC).isoformat(timespec="milliseconds")


def _message(record: logging.LogRecord) -> str:
    args = record.args
    if record.name == "py.warnings":  # the text of a warning can quote a value
        found = _WARNING.match(record.getMessage())
        return found[0] if found else "a Python warning"
    if record.name == "uvicorn.access" and isinstance(args, tuple) and len(args) == 5:
        path = str(args[2]).partition("?")[0]  # a client can put anything in the query
        args = (*args[:2], path, *args[3:])
    clean = _harmless if _part_of(record, "polaris", "uvicorn") else _hidden
    if isinstance(args, Mapping):
        args = {name: clean(value) for name, value in args.items()}
    elif args:
        args = tuple(clean(value) for value in args)
    message = str(_harmless(record.msg))
    if args:
        try:
            message = message % args
        except Exception:  # a mistake in the logging call
            message += " (its arguments do not fit)"
    if not _part_of(record, "polaris"):
        # Some put a traceback, or the repr of a task with its exception, on further lines.
        message = message.partition("\n")[0]
    if _part_of(record, "asyncio"):
        message = message.partition("(")[0]  # the arguments of a callback
    return message


def _harmless(value: object) -> object:
    return describe(value) if isinstance(value, BaseException) else value


def _hidden(value: object) -> object:
    """For libraries: OpenTelemetry, for one, logs a header it cannot parse, with the key."""
    if value is None or isinstance(value, int | float | BaseException):
        return _harmless(value)
    return "..."


def _error(record: logging.LogRecord) -> dict[str, object]:
    error = record.exc_info[1] if record.exc_info else None
    if error is None:
        return {}
    places = []
    trace = error.__traceback__
    while trace:
        places.append(f"{trace.tb_frame.f_globals.get('__name__')}:{trace.tb_lineno}")
        trace = trace.tb_next
    return {"error": describe(error), "error_at": places[-_MAX_FRAMES:]}


def describe(error: BaseException) -> str:
    """The type of the error and of what caused it."""
    name = type(error).__name__
    if isinstance(error, OSError) and error.errno and error.errno in errno.errorcode:
        name += f" {errno.errorcode[error.errno]}"  # e.g. EADDRINUSE
    if isinstance(error, BaseExceptionGroup):
        name += f"({', '.join(describe(each) for each in error.exceptions)})"
    cause: Any = error.__cause__
    return f"{name} from {type(cause).__name__}" if cause else name


def _part_of(record: logging.LogRecord, *packages: str) -> bool:
    return record.name.partition(".")[0] in packages
