from __future__ import annotations

import asyncio
import errno
import io
import json
import logging
import warnings
from collections.abc import Callable, Iterator
from typing import Any

import pytest

from polaris.config import LogSettings, load_log_settings
from polaris.observability import logs

SECRET = "tell-nobody"


@pytest.fixture
def written(request: pytest.FixtureRequest) -> Iterator[Callable[[], str]]:
    names = ("", "polaris", "uvicorn", "openai")
    levels = {name: logging.getLogger(name).level for name in names}
    root = logging.getLogger()
    handlers, raising = root.handlers, logging.raiseExceptions
    logs.configure(getattr(request, "param", "json"))
    [handler] = root.handlers
    assert isinstance(handler, logging.StreamHandler)
    stream = io.StringIO()
    handler.setStream(stream)
    yield stream.getvalue
    logging.captureWarnings(False)
    root.handlers, logging.raiseExceptions = handlers, raising
    for name, level in levels.items():
        logging.getLogger(name).setLevel(level)


def test_a_line_is_an_object_with_the_context(written: Callable[[], str]) -> None:
    logger = logging.getLogger("polaris.x")
    with logs.bind(run_id="r"), logs.bind(step=2):
        logger.warning("two\nlines, %d\ud800", 3)
    logger.info("after")
    first, second = map(json.loads, written().splitlines())
    assert first.pop("time").endswith("+00:00")
    assert first == {
        "level": "WARNING",
        "logger": "polaris.x",
        "message": "two\nlines, 3\ud800",
        "run_id": "r",
        "step": 2,
    }
    assert second.keys() == {"time", "level", "logger", "message"}


async def test_the_context_belongs_to_a_task(written: Callable[[], str]) -> None:
    logger = logging.getLogger("polaris.x")
    both = asyncio.Barrier(2)

    async def work(name: str) -> None:
        with logs.bind(run_id=name):
            await both.wait()
            await asyncio.create_task(child(name))

    async def child(name: str) -> None:
        logger.info(name)

    await asyncio.gather(work("a"), work("b"))
    lines = [json.loads(line) for line in written().splitlines()]
    assert sorted((line["message"], line["run_id"]) for line in lines) == [("a", "a"), ("b", "b")]


def fail() -> None:
    try:
        raise KeyError(SECRET)
    except KeyError as error:
        raise ExceptionGroup(SECRET, [ValueError(SECRET), OSError(SECRET)]) from error


@pytest.mark.parametrize("written", ["json", "plain"], indirect=True)
def test_only_the_type_and_place_of_an_exception(written: Callable[[], str]) -> None:
    logger = logging.getLogger("polaris.x")
    try:
        fail()
    except ExceptionGroup as error:
        logger.exception("failed")
        logger.error("because of %s, %r", error, error)
        logger.error(error)
        logger.error("%(why)s", {"why": error})
        logger.error("does not fit %d", error)
    text = written()
    assert SECRET not in text
    kind = "ExceptionGroup(ValueError, OSError) from KeyError"
    lines = text.splitlines()
    assert len(lines) == 5
    assert kind in lines[0]
    assert f"{__name__}:" in lines[0]  # where it was raised
    assert all(kind in line for line in lines[1:4])


def test_other_libraries(written: Callable[[], str]) -> None:
    logging.getLogger("openai").setLevel(logging.DEBUG)  # OPENAI_LOG=debug does this
    logging.getLogger("openai._base_client").debug("Request options: %s", {"content": SECRET})
    logging.getLogger("uvicorn.error").error(f"Traceback (most recent call last):\n{SECRET}")
    logging.getLogger("asyncio").error(f"Task exception was never retrieved\nfuture: {SECRET}")
    logging.getLogger("asyncio").error(f"Exception in callback f({SECRET!r})\nhandle: ...")
    logging.getLogger("uvicorn.access").info(
        '%s - "%s %s HTTP/%s" %d', "1.2.3.4:5", "GET", f"/v1/runs?q={SECRET}", "1.1", 200
    )
    warnings.warn(f"look\n{SECRET}", stacklevel=1)
    text = written()
    assert SECRET not in text
    messages = [json.loads(line)["message"] for line in text.splitlines()]
    assert messages[1:4] == [
        "Task exception was never retrieved",
        "Exception in callback f",
        '1.2.3.4:5 - "GET /v1/runs HTTP/1.1" 200',
    ]
    assert len(messages) == 5


def test_other_libraries_on_a_single_line(written: Callable[[], str]) -> None:
    from opentelemetry.util.re import parse_env_headers

    parse_env_headers(f"Authorization: Bearer {SECRET}", liberal=True)
    logging.getLogger("some.library").warning("%s failed with %d for %s", "It", 401, SECRET)
    warnings.warn(f"unexpected value {SECRET}", stacklevel=1)
    text = written()
    assert SECRET not in text
    messages = [json.loads(line)["message"] for line in text.splitlines()]
    assert len(messages) == 3
    assert "401" in messages[1]
    assert messages[2].endswith(": UserWarning")
    assert "test_logs.py:" in messages[2]


def test_a_system_error_says_which(written: Callable[[], str]) -> None:
    logging.getLogger("uvicorn.error").error(OSError(errno.EADDRINUSE, SECRET))  # as uvicorn does
    assert json.loads(written())["message"] == "OSError EADDRINUSE"


def test_settings() -> None:
    assert load_log_settings({}) == LogSettings("json", "INFO")
    env = {"POLARIS_LOG_FORMAT": "plain", "POLARIS_LOG_LEVEL": "debug"}
    assert load_log_settings(env) == LogSettings("plain", "DEBUG")
    for name in env:
        with pytest.raises(ValueError, match=name):
            load_log_settings({name: "loud"})


def test_a_record_that_cannot_be_written_is_not_printed(
    written: Callable[[], str], capsys: pytest.CaptureFixture[Any]
) -> None:
    handler = logging.getLogger().handlers[0]  # pytest has added its own
    assert isinstance(handler, logging.StreamHandler)
    stream = io.StringIO()
    stream.close()
    handler.setStream(stream)
    logging.getLogger("polaris.x").error("%s", SECRET)
    assert capsys.readouterr().err == ""
    handler.setStream(io.StringIO())
