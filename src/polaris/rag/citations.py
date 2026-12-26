"""Citations: marks such as ``[c41]`` in an answer, for the passage with the chunk id 41
(Plan.md §4.3, T2.7).

The model writes them, so it can invent them. What counts is what the conversation was really
shown: the stored results of ``search_documents`` in this run and in the earlier runs of its
session, whether or not a compaction has taken them out of the context since.

Those results hold everything about a passage already. Only its place in the text is stored
with them (``Shown``), not the text a second time. So a citation still resolves when the
document has been deleted.
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum
from functools import cache
from typing import TYPE_CHECKING, Any
from uuid import UUID

from pydantic import ValidationError
from sqlalchemy import ColumnElement, and_, cast, func, or_, select, true
from sqlalchemy.dialects.postgresql import JSONB, JSONPATH
from sqlalchemy.ext.asyncio import AsyncEngine

from polaris.core._base import DomainModel
from polaris.core.events import InvocationStatus
from polaris.db import runs, tool_invocations
from polaris.tools.registry import SEARCH_TOOL

if TYPE_CHECKING:
    from markdown_it import MarkdownIt

MAX_CITED = 200  # different passages in one text; what comes after them is not checked
EXCERPT_CHARS = 200

# Also several in one bracket, and the brackets that Chinese texts use. 30 digits are more
# than any id has; a longer number is no mark.
_NUMBER = r"[cC][0-9]{1,30}"
_MARK = re.compile(rf"[\[【]\s*({_NUMBER}(?:[\s,，、;；]+{_NUMBER})*)\s*[\]】]")

_SHOWS = "$.data.chunks[*].chunk_id ? (@ == $ids[*])"


class Shown(DomainModel):
    """A passage in the ``data`` of a stored result."""

    chunk_id: int
    document_id: UUID
    title: str
    headings: tuple[str, ...]
    page: int | None
    start: int  # of its text in the ``content`` of the result
    end: int


@dataclass(frozen=True)
class Passage:
    document_id: UUID
    title: str
    headings: tuple[str, ...]
    page: int | None
    text: str


class CitationStatus(StrEnum):
    VALID = "valid"
    GONE = "gone"  # it was shown, but what is stored does not say any more what it was
    UNKNOWN = "unknown"  # never shown in this conversation: the model made it up


class Citation(DomainModel):
    mark: str  # "c41"
    status: CitationStatus
    # Only for a valid one:
    document_id: UUID | None = None
    title: str | None = None
    headings: tuple[str, ...] = ()
    page: int | None = None
    excerpt: str | None = None  # how the passage begins


def cited(text: str) -> list[int]:
    """The chunk ids in the marks, each once, in the order of the text. Not those in code."""
    ids: dict[int, None] = {}
    for part in _prose(text):
        for mark in _MARK.finditer(part):
            for number in re.findall(r"[0-9]+", mark[1]):
                ids[int(number)] = None
                if len(ids) == MAX_CITED:
                    return list(ids)
    return list(ids)


def check(text: str, shown: Mapping[int, Passage | None]) -> list[Citation]:
    """What the marks in the text refer to. ``shown``: by chunk id, None if it is gone."""
    found = []
    for id_ in cited(text):
        mark = f"c{id_}"
        passage = shown.get(id_)
        if passage is None:
            status = CitationStatus.GONE if id_ in shown else CitationStatus.UNKNOWN
            found.append(Citation(mark=mark, status=status))
            continue
        found.append(
            Citation(
                mark=mark,
                status=CitationStatus.VALID,
                document_id=passage.document_id,
                title=passage.title,
                headings=passage.headings,
                page=passage.page,
                excerpt=_excerpt(passage.text),
            )
        )
    return found


def has_quote(passage: str, quote: str) -> bool:
    """Is the quote in the passage, word by word?

    Full-width and half-width characters count as the same, and white space does not count:
    a PDF breaks lines anywhere, also within Chinese sentences.
    """
    wanted = _normalized(quote)
    return bool(wanted) and wanted in _normalized(passage)


def _normalized(text: str) -> str:
    return "".join(unicodedata.normalize("NFKC", text).split())


def _excerpt(text: str) -> str:
    short = " ".join(text[: 4 * EXCERPT_CHARS].split())
    return short if len(short) <= EXCERPT_CHARS else short[: EXCERPT_CHARS - 1] + "…"


def _prose(text: str) -> Iterable[str]:
    """The text without code, in pieces."""
    if not _MARK.search(text):  # as in most answers
        return
    for token in _markdown().parse(text):
        if token.type == "inline":
            pieces = (
                "\0" if part.type == "code_inline" else part.content or "\n"
                for part in token.children or []
            )
            yield "".join(pieces)


@cache
def _markdown() -> MarkdownIt:
    """Finds code, and leaves everything else as it is. Indented text counts as text: a model
    that means code writes a fence."""
    from markdown_it import MarkdownIt

    parser = MarkdownIt("commonmark", {"maxNesting": 200}).enable("table")
    parser.disable(["reference", "code", "html_block"])
    return parser.disable(
        ["escape", "emphasis", "link", "image", "autolink", "html_inline", "entity"]
    )


class Citations:
    """Checks texts against the stored results."""

    def __init__(self, engine: AsyncEngine):
        self._engine = engine

    async def of_answer(self, run_id: UUID, answer: str, *, user_id: str) -> list[Citation]:
        ids = cited(answer)
        if not ids:
            return []
        own = runs.alias("own")
        earlier = and_(
            runs.c.session_id == own.c.session_id,
            runs.c.input_msg_id <= own.c.input_msg_id,
        )
        belongs = select(own.c.id).where(
            own.c.id == run_id, own.c.user_id == user_id, or_(runs.c.id == own.c.id, earlier)
        )
        found = await self._shown(ids, belongs.exists(), user_id)
        return check(answer, {id_: passage for id_, (_, passage) in found.items()})

    async def of_messages(
        self, session_id: UUID, texts: Sequence[tuple[int, str]], *, user_id: str
    ) -> list[list[Citation]]:
        """``texts``: messages of the session with their ids. One query for all of them."""
        ids = {id_ for _, text in texts for id_ in cited(text)}
        if not ids:
            return [[] for _ in texts]
        # Subtasks (parent_ref) are not part of the conversation, and have no question in it.
        of_session = and_(runs.c.session_id == session_id, runs.c.input_msg_id.is_not(None))
        found = await self._shown(ids, of_session, user_id)
        return [
            check(
                text,
                # A run's question comes before what the run adds, and after all earlier ones.
                {id_: passage for id_, (since, passage) in found.items() if since < message_id},
            )
            for message_id, text in texts
        ]

    async def of_run(self, run_id: UUID, ids: Iterable[int]) -> dict[int, Passage | None]:
        """Those of the passages that this very run was shown, by chunk id. For subtasks, which
        have no conversation. Whose run it is, the caller has to know."""
        found = await self._shown(ids, runs.c.id == run_id, None)
        return {id_: passage for id_, (_, passage) in found.items()}

    async def _shown(
        self, ids: Iterable[int], where: ColumnElement[bool], user_id: str | None
    ) -> dict[int, tuple[int, Passage | None]]:
        """By chunk id: the question of the run that was the first to see it, and the passage."""
        wanted = set(ids)
        call = tool_invocations.c
        query = (
            select(runs.c.input_msg_id, call.result_json)
            .join_from(tool_invocations, runs, runs.c.id == call.run_id)
            .where(
                where,
                true() if user_id is None else runs.c.user_id == user_id,
                call.tool_name == SEARCH_TOOL,
                call.status == InvocationStatus.SUCCEEDED,
                # One condition, so that a stored result is read once and not once per id.
                func.jsonb_path_exists(
                    call.result_json, cast(_SHOWS, JSONPATH), cast({"ids": list(wanted)}, JSONB)
                ),
            )
            .order_by(runs.c.input_msg_id, call.step_no, call.call_index)
        )
        found: dict[int, tuple[int, Passage | None]] = {}
        if not wanted:
            return found
        async with self._engine.connect() as conn:
            for since, result in await conn.execute(query):
                for chunk in result["data"]["chunks"]:
                    id_ = chunk["chunk_id"]
                    if id_ in wanted and (id_ not in found or found[id_][1] is None):
                        first = found[id_][0] if id_ in found else since or 0
                        found[id_] = first, _passage(chunk, result["content"])
        return found


def _passage(chunk: Any, content: str) -> Passage | None:
    try:
        shown = Shown.model_validate(chunk)
    except ValidationError:  # stored before T2.7, with nothing but the ids
        return None
    return Passage(
        document_id=shown.document_id,
        title=shown.title,
        headings=shown.headings,
        page=shown.page,
        text=content[shown.start : shown.end],
    )
