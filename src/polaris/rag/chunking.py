"""Sections to chunks: by structure first, then by size (T2.1). Deterministic.

A chunk never goes beyond its section, so its heading path and page number are exact. Code
and tables stay in one piece up to ``HARD_MAX_CHARS``. Other text is divided between
sentences, and the next chunk repeats the last ones.
"""

from __future__ import annotations

import re
from collections.abc import Iterator
from dataclasses import dataclass

from polaris.rag.parsing import MAX_TEXT_CHARS, Block, DocumentError, Section, UnusableDocument

MAX_CHARS = 1000
HARD_MAX_CHARS = 4000  # well below the 8,192 tokens that the embedding model takes
OVERLAP_CHARS = 120
MAX_CHUNKS = 10_000
_MAX_PATH_CHARS = 300

_SENTENCE = re.compile(r".*?(?:[。！？；!?]+[”’」』）)\"']*\s*|\.\s+|\n+|\Z)", re.DOTALL)
_CHEAP = re.compile(r"[A-Za-z ]+")


@dataclass(frozen=True)
class Chunk:
    text: str  # as in the document, for quotes
    headings: tuple[str, ...]
    page: int | None

    @property
    def search_text(self) -> str:
        """What is embedded and indexed: the headings say what the text is about."""
        path = " > ".join(self.headings)[-_MAX_PATH_CHARS:]
        return f"{path}\n{self.text}" if path and path != self.text else self.text


def estimate_tokens(text: str) -> int:
    """Rather too many than too few: there is no public tokenizer for the model."""
    cheap = sum(len(run) for run in _CHEAP.findall(text))
    return len(text) - cheap + (cheap + 2) // 3


def split(sections: list[Section]) -> list[Chunk]:
    chunks: list[Chunk] = []
    total = 0
    for i, section in enumerate(sections):
        if section.blocks:
            texts = _pack(section.blocks)
        elif section.headings and not _continues(section, sections[i + 1 : i + 2]):
            texts = iter([section.headings[-1]])  # a heading or slide with nothing below it
        else:
            continue
        for text in texts:
            chunks.append(Chunk(text, section.headings, section.page))
            total += len(text)
            # Overlaps and repeated table headers add to the text that was checked before.
            if len(chunks) > MAX_CHUNKS or total > 2 * MAX_TEXT_CHARS:
                raise UnusableDocument(DocumentError.TOO_LARGE)
    return chunks


def _continues(section: Section, following: list[Section]) -> bool:
    """The next section is below this one, so its path has this heading too."""
    depth = len(section.headings)
    return any(
        len(other.headings) > depth and other.headings[:depth] == section.headings
        for other in following
    )


def _pack(blocks: list[Block]) -> Iterator[str]:
    current: list[str] = []
    size = 0
    fresh = False  # there is more in it than the overlap
    for block in blocks:
        for i, unit in enumerate(_units(block)):
            gap = "\n\n" if i == 0 and current else ""
            if fresh and size + len(gap) + len(unit) > MAX_CHARS:
                yield "".join(current).strip()
                current = [] if block.whole else _tail(current)
                size, fresh, gap = sum(map(len, current)), False, gap if current else ""
                if size + len(gap) + len(unit) > MAX_CHARS:
                    current, size, gap = [], 0, ""
            current.append(gap + unit)
            size += len(gap) + len(unit)
            fresh = True
    if fresh:
        yield "".join(current).strip()


def _tail(units: list[str]) -> list[str]:
    """The last sentences, as many as fit into the overlap."""
    size = 0
    for start in range(len(units) - 1, -1, -1):
        size += len(units[start])
        if size > OVERLAP_CHARS:
            return units[start + 1 :]
    return units


def _units(block: Block) -> Iterator[str]:
    if block.whole:
        yield from _keep_whole(block)
        return
    for sentence in _SENTENCE.findall(block.text):
        if sentence.strip():
            for start in range(0, len(sentence), MAX_CHARS):
                yield sentence[start : start + MAX_CHARS]


def _keep_whole(block: Block) -> Iterator[str]:
    if len(block.text) <= HARD_MAX_CHARS:
        yield block.text
        return
    header = block.header + "\n" if 0 < len(block.header) < MAX_CHARS else ""
    part = ""
    for line in block.text.splitlines(keepends=True):
        for start in range(0, len(line), MAX_CHARS):
            piece = line[start : start + MAX_CHARS]
            if part and len(part) + len(piece) > HARD_MAX_CHARS:
                yield part
                part = header
            part += piece
    yield part
