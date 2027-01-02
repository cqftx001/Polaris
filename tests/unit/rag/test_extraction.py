from __future__ import annotations

import asyncio
import os
import signal
import sys
import time
from pathlib import Path

import pytest

from polaris.rag.extraction import ExtractionFailed, extract
from polaris.rag.parsing import DocumentError, Format, UnusableDocument
from tests.files import MARKDOWN, pdf, slides


async def test_formats() -> None:
    found = await extract(MARKDOWN.encode(), Format.MARKDOWN)
    assert [item.chunk.headings for item in found.chunks] == [("索引",), ("索引", "Hash 索引")]
    assert "'gethashindex'" in found.chunks[1].tsv
    assert "'索引'" in found.chunks[0].tsv
    assert found.chunks[0].tokens > 10
    assert (await extract(pdf(["第一页"], ["第二页"]), Format.PDF)).chunks[1].chunk.page == 2
    assert (await extract(slides(), Format.PPTX)).pages == 3


async def test_a_server_with_the_lowest_priority(monkeypatch: pytest.MonkeyPatch) -> None:
    start = asyncio.create_subprocess_exec

    async def run(*args: str, **options: object) -> asyncio.subprocess.Process:
        return await start("nice", "-n", "40", *args, **options)  # type: ignore[arg-type]

    monkeypatch.setattr(asyncio, "create_subprocess_exec", run)
    assert len((await extract(b"text", Format.MARKDOWN)).chunks) == 1


async def test_errors_come_back() -> None:
    with pytest.raises(UnusableDocument) as error:
        await extract(pdf(["x"], password="pw"), Format.PDF)
    assert error.value.reason is DocumentError.ENCRYPTED


async def test_what_cannot_be_stored_is_replaced() -> None:
    found = await extract(b"a\x00b", Format.MARKDOWN)
    assert found.chunks[0].chunk.text == "a\ufffdb"


def replace_process(monkeypatch: pytest.MonkeyPatch, code: str) -> None:
    """Run this instead of the parser."""
    start = asyncio.create_subprocess_exec

    async def run(*args: str, **options: object) -> asyncio.subprocess.Process:
        return await start(sys.executable, "-c", code, **options)  # type: ignore[arg-type]

    monkeypatch.setattr(asyncio, "create_subprocess_exec", run)


async def test_a_parser_that_hangs_is_killed(monkeypatch: pytest.MonkeyPatch) -> None:
    replace_process(monkeypatch, "import time; time.sleep(60)")
    began = time.monotonic()
    with pytest.raises(ExtractionFailed) as error:
        await extract(b"x", Format.PDF, timeout_s=0.3)
    assert error.value.reason is DocumentError.TOO_SLOW
    assert time.monotonic() - began < 5


# Not SIGSEGV: macOS would show a crash report for each run of the tests.
@pytest.mark.parametrize(
    ("number", "expected"),
    [(signal.SIGKILL, DocumentError.BROKEN), (signal.SIGXCPU, DocumentError.TOO_SLOW)],
)
async def test_a_parser_that_dies(
    monkeypatch: pytest.MonkeyPatch, number: int, expected: DocumentError
) -> None:
    replace_process(monkeypatch, f"import os; os.kill(os.getpid(), {int(number)})")
    with pytest.raises(ExtractionFailed) as error:
        await extract(b"x" * 1_000_000, Format.PDF)
    assert error.value.reason is expected


async def test_the_process_ends_with_the_task(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    file = tmp_path / "pid"
    file.touch()
    code = f"import os, time; open({str(file)!r}, 'w').write(str(os.getpid())); time.sleep(60)"
    replace_process(monkeypatch, code)
    task = asyncio.create_task(extract(b"x", Format.PDF))
    async with asyncio.timeout(10):
        while not (pid := file.read_text()):
            await asyncio.sleep(0.01)
    task.cancel()
    await asyncio.wait({task})
    with pytest.raises(ProcessLookupError):
        os.kill(int(pid), 0)


async def test_the_process_gets_no_keys(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DASHSCOPE_API_KEY", "tell-nobody")
    code = (
        "import json, os; names = sorted(os.environ); "
        "print(json.dumps({'pages': 'DASHSCOPE_API_KEY' in names, 'chunks': []}))"
    )
    replace_process(monkeypatch, code)
    assert (await extract(b"x", Format.PDF)).pages is False
