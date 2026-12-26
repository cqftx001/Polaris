"""Files to text with structure: Markdown, PDF and PPTX (Plan.md §11, T2.1).

Files are untrusted. ``parse`` only runs in a process of its own, see ``extraction``. It never
opens a link or an external entity.
"""

from __future__ import annotations

import io
import re
import zipfile
import zlib
from collections.abc import Iterator
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any

MAX_FILE_BYTES = 20 * 1024 * 1024
MAX_PAGES = 1000
MAX_TEXT_CHARS = 2_000_000
MAX_HEADING_CHARS = 200
_MAX_HEADINGS = 6  # levels
_MAX_UNPACKED_BYTES = 50 * 1024 * 1024
_MAX_PART_BYTES = 10 * 1024 * 1024  # XML takes many times its size in memory
_MEDIA = ("ppt/media/", "ppt/embeddings/", "ppt/fonts/")
_ZIP_METHODS = {zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED}
_MAX_ZIP_ENTRIES = 10_000

_TEXT_SUFFIXES = (".md", ".markdown", ".txt")
_OLE = b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1"


class Format(StrEnum):
    MARKDOWN = "markdown"
    PDF = "pdf"
    PPTX = "pptx"


class DocumentError(StrEnum):
    """Why a document cannot be used. The user sees ``MESSAGES``."""

    UNSUPPORTED = "unsupported_format"
    EMPTY = "empty_file"
    ENCRYPTED = "encrypted"
    BROKEN = "broken_file"
    NO_TEXT = "no_text"
    TOO_LARGE = "too_large"
    TOO_SLOW = "too_slow"
    EMBEDDING_REFUSED = "embedding_refused"
    EMBEDDING_UNAVAILABLE = "embedding_unavailable"
    GAVE_UP = "gave_up"


MESSAGES = {
    DocumentError.UNSUPPORTED: "Only Markdown (.md, .txt; UTF-8), PDF and PPTX files work.",
    DocumentError.EMPTY: "The file is empty.",
    DocumentError.ENCRYPTED: "The file has a password. Upload a copy without one.",
    DocumentError.BROKEN: "The file is damaged or is not what its name says.",
    DocumentError.NO_TEXT: "The file has no text. Scanned pages need text recognition first.",
    DocumentError.TOO_LARGE: (
        f"The file is too large: at most {MAX_FILE_BYTES // 1024**2} MB, {MAX_PAGES} pages "
        f"and {MAX_TEXT_CHARS:,} characters of text."
    ),
    DocumentError.TOO_SLOW: "Reading the file took too long.",
    DocumentError.EMBEDDING_REFUSED: (
        "The embedding service refused the request, for example because its quota is used up or "
        "the model is missing. Upload it again when that is solved."
    ),
    DocumentError.EMBEDDING_UNAVAILABLE: "The embedding service did not answer. Upload it again.",
    DocumentError.GAVE_UP: "Processing was interrupted too often. Upload it again.",
}


class UnusableDocument(Exception):
    def __init__(self, reason: DocumentError):
        super().__init__(reason.value)
        self.reason = reason


@dataclass(frozen=True)
class Block:
    text: str
    whole: bool = False  # code or a table: kept in one piece if possible
    header: str = ""  # of a table, repeated if it has to be split


@dataclass
class Section:
    """The text under one heading, or on one page or slide."""

    headings: tuple[str, ...]  # from the top level down
    page: int | None = None  # of a PDF or slide of a PPTX, from 1
    blocks: list[Block] = field(default_factory=list)


@dataclass(frozen=True)
class Parsed:
    sections: list[Section]
    pages: int | None  # pages or slides


def detect(name: str, data: bytes) -> Format:
    """By content. Only plain text needs the right name. Quick."""
    if not data:
        raise UnusableDocument(DocumentError.EMPTY)
    is_text = name.lower().endswith(_TEXT_SUFFIXES)  # which may be about PDF files
    if data.removeprefix(b"\xef\xbb\xbf").lstrip().startswith(b"%PDF-") or (
        not is_text and b"%PDF-" in data[:1024]
    ):
        return Format.PDF
    if data.startswith(b"PK\x03\x04") and name.lower().endswith(".pptx"):
        return Format.PPTX
    if data.startswith(_OLE) and name.lower().endswith(".pptx"):  # how Office encrypts
        raise UnusableDocument(DocumentError.ENCRYPTED)
    if is_text:
        return Format.MARKDOWN
    raise UnusableDocument(DocumentError.UNSUPPORTED)


def parse(data: bytes, format: Format) -> Parsed:
    match format:
        case Format.MARKDOWN:
            parsed = _markdown(data)
        case Format.PDF:
            parsed = _pdf(data)
        case Format.PPTX:
            parsed = _pptx(data)
    if not any(section.blocks or section.headings for section in parsed.sections):
        raise UnusableDocument(DocumentError.NO_TEXT)
    return parsed


class _Budget:
    def __init__(self) -> None:
        self._left = MAX_TEXT_CHARS

    def take(self, text: str) -> str:
        self._left -= len(text)
        if self._left < 0:
            raise UnusableDocument(DocumentError.TOO_LARGE)
        return text


def _heading(text: str) -> str:
    return " ".join(text.split())[:MAX_HEADING_CHARS]


def _is_cut(heading: str) -> bool:
    """The rest must be in the text then."""
    return len(" ".join(heading.split())) > MAX_HEADING_CHARS


# --- Markdown ---

_FRONT_MATTER = re.compile(r"\A---\n(.*?\n)---(?:\n|\Z)", re.DOTALL)
_EMBEDDED_DATA = re.compile(r"(data:[\w.+/-]{1,100};base64,)[A-Za-z0-9+/=]+")
_TAG = re.compile(r"<[^<>]*>")  # or a comment


def _shows_nothing(token: Any, following: list[Any]) -> bool:
    """A line, a comment or an anchor. A chunk of these has only its headings to be embedded,
    so vector search ranks it first for questions that the heading fits, with nothing to read."""
    if token.type == "html_block":
        return not _TAG.sub("", token.content).strip()
    if token.type == "paragraph_open":
        return not any(
            part.type == "image" or (part.type != "html_inline" and part.content.strip())
            for inline in following
            for part in inline.children
        )
    return bool(token.type == "hr")


def _markdown(data: bytes) -> Parsed:
    from markdown_it import MarkdownIt

    try:
        text = data.decode("utf-8-sig")
    except UnicodeDecodeError:
        raise UnusableDocument(DocumentError.UNSUPPORTED) from None
    text = text.replace("\r\n", "\n").replace("\r", "\n").replace("\x00", "\ufffd")
    text = _Budget().take(_EMBEDDED_DATA.sub(r"\1...", text))
    sections = [Section(())]
    if front := _FRONT_MATTER.match(text):
        text = text[front.end() :]
        if front[1].strip():
            sections[0].blocks.append(Block(front[1].strip("\n")))

    lines = text.split("\n")
    path: list[tuple[int, str]] = []
    # Definitions of links have no token, so they would be lost. They stay ordinary text.
    tokens = MarkdownIt("commonmark").enable("table").disable("reference").parse(text)
    for i, token in enumerate(tokens):
        if token.level or not token.map:
            continue
        if token.type == "heading_open":
            level = int(token.tag[1:])
            title = _heading(tokens[i + 1].content)
            path = [entry for entry in path if entry[0] < level]
            if title:
                path.append((level, title))
            sections.append(Section(tuple(name for _, name in path)))
            if _is_cut(tokens[i + 1].content):
                sections[-1].blocks.append(Block(tokens[i + 1].content))
            continue
        source = lines[token.map[0] : token.map[1]]
        block = "\n".join(source).strip("\n")
        if not block.strip() or _shows_nothing(token, tokens[i + 1 : i + 2]):
            continue
        table = token.type == "table_open"
        sections[-1].blocks.append(
            Block(
                block,
                whole=table or token.type in {"fence", "code_block"},
                header="\n".join(source[:2]) if table else "",
            )
        )
    return Parsed(sections, None)


# --- PDF ---

# A line break in a Chinese sentence is not a space.
_WRAPPED = re.compile(r"(?<=[\u3400-\u9fff，、；：])\n(?=[\u3400-\u9fff])")
_FULL_LINE = 0.7  # of the longest line on the page. A shorter one is a heading or an end.


def _pdf(data: bytes) -> Parsed:
    import pypdfium2
    from pypdfium2 import raw

    try:
        pdf = pypdfium2.PdfDocument(data)
        pages = len(pdf)
    except pypdfium2.PdfiumError as error:
        locked = getattr(error, "err_code", None) in {raw.FPDF_ERR_PASSWORD, raw.FPDF_ERR_SECURITY}
        reason = DocumentError.ENCRYPTED if locked else DocumentError.BROKEN
        raise UnusableDocument(reason) from None
    if not pages:
        raise UnusableDocument(DocumentError.BROKEN)
    if pages > MAX_PAGES:
        raise UnusableDocument(DocumentError.TOO_LARGE)
    outline = _outline(pdf)
    budget = _Budget()
    sections: list[Section] = []
    readable = 0
    for index in range(pages):
        try:
            page = pdf[index]
            text = budget.take(page.get_textpage().get_text_range())
            page.close()
        except pypdfium2.PdfiumError:
            continue  # one bad page does not spoil the rest
        readable += 1
        if text := _join_lines(text):
            headings = outline.get(index, ())
            sections.append(Section(headings, index + 1, [Block(text)]))
    if not readable:
        raise UnusableDocument(DocumentError.BROKEN)
    return Parsed(sections, pages)


def _outline(pdf: Any) -> dict[int, tuple[str, ...]]:
    """The bookmarks that hold for each page: the first on it, else the last before it."""
    first: dict[int, tuple[str, ...]] = {}
    last: dict[int, tuple[str, ...]] = {}
    path: list[str] = []
    for count, mark in enumerate(pdf.get_toc(max_depth=_MAX_HEADINGS)):
        if count >= 10_000:
            break
        title = _heading(mark.get_title() or "")
        path = [*path[: mark.level], title]
        target = mark.get_dest()
        index = target.get_index() if target else None
        if title and index is not None and index >= 0:
            headings = tuple(filter(None, path))
            first.setdefault(index, headings)
            last[index] = headings
    result: dict[int, tuple[str, ...]] = {}
    current: tuple[str, ...] = ()
    for index in range(len(pdf)):
        if headings := first.get(index, current):
            result[index] = headings
        current = last.get(index, current)
    return result


def _join_lines(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n").replace("\x00", "\ufffd")
    text = text.replace("\ufffe", "")  # a word divided at the end of a line
    lines = [line.rstrip() for line in text.split("\n")]
    full = _FULL_LINE * max(map(len, lines))
    joined = "".join(line + ("\n" if len(line) >= full else "\n\n") for line in lines)
    # Only full lines go on in the next one.
    joined = _WRAPPED.sub("", joined)
    return re.sub(r"\n{2,}", "\n", joined).strip()


# --- PPTX ---


def _pptx(data: bytes) -> Parsed:
    data = _repack(data)
    import pptx

    try:
        slides = list(pptx.Presentation(io.BytesIO(data)).slides)
        if len(slides) > MAX_PAGES:
            raise UnusableDocument(DocumentError.TOO_LARGE)
        budget = _Budget()
        sections = [_slide(slide, number, budget) for number, slide in enumerate(slides, 1)]
    except (UnusableDocument, MemoryError):
        raise
    except Exception as error:  # it does not check what it reads
        raise UnusableDocument(DocumentError.BROKEN) from error
    return Parsed(sections, len(slides))


def _repack(data: bytes) -> bytes:
    """A harmless copy, against zip bombs.

    ``ZipFile.read`` unpacks everything before it compares the size with the declared one, so
    python-pptx must not get the original. Reading in pieces stops at the declared size.
    Pictures, films and embedded files are left empty: nothing here looks at them.
    """
    copy = io.BytesIO()
    try:
        with zipfile.ZipFile(io.BytesIO(data)) as source, zipfile.ZipFile(copy, "w") as target:
            entries = {entry.filename: entry for entry in source.infolist()}
            used = [entry for name, entry in entries.items() if not name.startswith(_MEDIA)]
            if any(entry.flag_bits & 1 for entry in entries.values()):
                raise UnusableDocument(DocumentError.ENCRYPTED)
            if (
                len(source.infolist()) > _MAX_ZIP_ENTRIES
                or any(entry.file_size > _MAX_PART_BYTES for entry in used)
                or sum(entry.file_size for entry in used) > _MAX_UNPACKED_BYTES
            ):
                raise UnusableDocument(DocumentError.TOO_LARGE)
            # Python cannot unpack the other methods in pieces, and Office does not use them.
            if any(entry.compress_type not in _ZIP_METHODS for entry in used):
                raise UnusableDocument(DocumentError.BROKEN)
            for name in entries.keys() - {entry.filename for entry in used}:
                target.writestr(name, b"")
            for entry in used:
                with source.open(entry) as part:
                    target.writestr(entry.filename, b"".join(iter(lambda: part.read(65536), b"")))
    except (zipfile.BadZipFile, zlib.error, ValueError, NotImplementedError, EOFError, OSError):
        raise UnusableDocument(DocumentError.BROKEN) from None
    return copy.getvalue()


def _slide(slide: Any, number: int, budget: _Budget) -> Section:
    _choose_alternatives(slide.shapes._spTree)
    title = slide.shapes.title
    heading = _heading(title.text_frame.text) if title is not None else ""
    section = Section((heading,) if heading else (), number)
    if title is not None and _is_cut(title.text_frame.text):
        _add_text(section, title.text_frame, budget)
    for shape in _shapes(slide.shapes):
        if title is not None and shape.shape_id == title.shape_id:
            continue
        if getattr(shape, "has_table", False):
            rows = [[_cell(cell.text) for cell in row.cells] for row in shape.table.rows]
            if any(any(row) for row in rows):
                lines = [f"| {' | '.join(row)} |" for row in rows]
                lines.insert(1, "|" + " --- |" * len(rows[0]))
                table = budget.take("\n".join(lines))
                header = "\n".join(lines[:2])
                section.blocks.append(Block(_clean(table), whole=True, header=_clean(header)))
        elif getattr(shape, "has_text_frame", False):
            _add_text(section, shape.text_frame, budget)
    if slide.has_notes_slide and (notes := slide.notes_slide.notes_text_frame) is not None:
        _add_text(section, notes, budget)
    return section


def _choose_alternatives(tree: Any) -> None:
    """Replace each group of alternatives by its first. python-pptx skips all of them.

    PowerPoint writes them for features that older programs lack, e.g. a text with a formula.
    """
    namespace = "{http://schemas.openxmlformats.org/markup-compatibility/2006}"
    while (group := tree.find(f".//{namespace}AlternateContent")) is not None:
        at = group.getparent().index(group)
        group.getparent()[at : at + 1] = list(group[0]) if len(group) else []


def _shapes(shapes: Any) -> Iterator[Any]:
    for shape in shapes:
        if hasattr(shape, "shapes"):  # a group
            yield from _shapes(shape.shapes)
        else:
            yield shape


def _add_text(section: Section, frame: Any, budget: _Budget) -> None:
    lines = [
        "  " * paragraph.level + _clean(paragraph.text)
        for paragraph in frame.paragraphs
        if paragraph.text.strip()
    ]
    if lines:
        section.blocks.append(Block(budget.take("\n".join(lines))))


def _clean(text: str) -> str:
    return text.replace("\v", "\n")  # a line break within a paragraph


def _cell(text: str) -> str:
    return " ".join(text.split()).replace("|", "\\|")
