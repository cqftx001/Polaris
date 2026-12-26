"""Reads a file in a process of its own (T2.1).

A file can crash or hang a parser, or use it for an attack. So the process gets no keys, has
limits, and can be killed. It also does the other slow work: dividing the text into chunks
and finding the search terms.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import os
import resource
import signal
import sys
from dataclasses import dataclass

from polaris.context.tokens import estimate_tokens
from polaris.core.text import storable
from polaris.rag.chunking import Chunk, split
from polaris.rag.parsing import DocumentError, Format, UnusableDocument, parse
from polaris.rag.terms import terms, tsvector

TIMEOUT_S = 120.0
_MAX_MEMORY_BYTES = 2 * 1024**3
_ENVIRONMENT = ("PATH", "PYTHONPATH", "LANG", "LC_ALL", "TMPDIR")


@dataclass(frozen=True)
class IndexedChunk:
    chunk: Chunk
    tokens: int  # an estimate, of the text to embed
    tsv: str


@dataclass(frozen=True)
class Extracted:
    chunks: list[IndexedChunk]
    pages: int | None


class ExtractionFailed(UnusableDocument):
    """The process did not answer. ``cause`` says how it ended, for the log."""

    def __init__(self, reason: DocumentError, cause: str):
        super().__init__(reason)
        self.cause = cause


async def extract(data: bytes, format: Format, *, timeout_s: float = TIMEOUT_S) -> Extracted:
    process = await asyncio.create_subprocess_exec(
        *(sys.executable, "-P", "-m", "polaris.rag.extraction", format.value),
        str(max(1, int(timeout_s))),
        stdin=asyncio.subprocess.PIPE,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.DEVNULL,  # it may quote the file
        env={name: os.environ[name] for name in _ENVIRONMENT if name in os.environ},
    )
    try:
        async with asyncio.timeout(timeout_s):
            output, _ = await process.communicate(data)
    except TimeoutError:
        raise ExtractionFailed(DocumentError.TOO_SLOW, "timeout") from None
    finally:
        if process.returncode is None:
            with contextlib.suppress(ProcessLookupError):
                process.kill()
            await process.wait()
    if process.returncode == -signal.SIGXCPU:
        raise ExtractionFailed(DocumentError.TOO_SLOW, "CPU time")
    if process.returncode:
        raise ExtractionFailed(DocumentError.BROKEN, f"exit status {process.returncode}")
    return await asyncio.to_thread(_decode, output)


def _decode(output: bytes) -> Extracted:
    answer = json.loads(output)
    if reason := answer.get("error"):
        raise UnusableDocument(DocumentError(reason))
    return Extracted(
        [
            IndexedChunk(Chunk(text, tuple(headings), page), tokens, tsv)
            for text, headings, page, tokens, tsv in answer["chunks"]
        ],
        answer["pages"],
    )


def _run(data: bytes, format: Format) -> dict[str, object]:
    try:
        parsed = parse(data, format)
        chunks = split(parsed.sections)
        if not chunks:
            raise UnusableDocument(DocumentError.NO_TEXT)
        rows = []
        for chunk in chunks:
            text = storable(chunk.search_text)
            tsv = tsvector(terms(text))
            rows.append(
                (chunk.text, chunk.headings, chunk.page, estimate_tokens(text), tsv),
            )
    except UnusableDocument as error:
        return {"error": error.reason.value}
    except MemoryError:
        return {"error": DocumentError.TOO_LARGE.value}
    cleaned = [[storable(list(v) if isinstance(v, tuple) else v) for v in row] for row in rows]
    return {"chunks": cleaned, "pages": parsed.pages}


def _limit(timeout_s: int) -> None:
    with contextlib.suppress(OSError):  # it is as low as it can be
        os.nice(10)
    # Ends the process even if the server that started it has died.
    limits = [(resource.RLIMIT_CPU, timeout_s), (resource.RLIMIT_CORE, 0)]
    if sys.platform == "linux":  # macOS does not enforce it
        limits.append((resource.RLIMIT_AS, _MAX_MEMORY_BYTES))
    for limit, value in limits:
        with contextlib.suppress(ValueError, OSError):
            resource.setrlimit(limit, (value, value))


if __name__ == "__main__":
    _limit(int(sys.argv[2]))
    answer = _run(sys.stdin.buffer.read(), Format(sys.argv[1]))
    # Escaped, so that it is valid whatever the locale is.
    sys.stdout.write(json.dumps(answer))
