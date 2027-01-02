"""The tools ``search_memory`` and ``read_memory`` (T9.1).

A run is told in advance what fits its question, see ``recall``. With these the model can look for
the rest, in three steps that each cost more: the overview in front of the question only has
numbers, a search gives the beginnings with their ids, and what it reads then comes in full.

They only read. As with ``recall``, what comes back may have words of others: it is marked as
untrusted, and the run is tainted if one of the memories is (§14.4).
"""

from __future__ import annotations

import asyncio
from collections.abc import Sequence
from datetime import date, datetime, timedelta
from itertools import cycle
from typing import Annotated, Any, Literal, Self
from uuid import UUID

from pydantic import Field, JsonValue, StringConstraints, model_validator
from sqlalchemy import ColumnElement

from polaris.db import episodes as episode_rows
from polaris.db import memory_facts
from polaris.memory.curator import MemoryOptions
from polaris.memory.episodes import USABLE, Episode, Episodes
from polaris.memory.facts import LABELS, Fact, FactNotFound, Facts
from polaris.memory.kinds import FactKind
from polaris.memory.recall import CONVERSATION, cut, is_about, may_be_about, quick_vector
from polaris.memory.rows import CANDIDATES
from polaris.model.embedding import EmbeddingGateway
from polaris.rag.fusion import fuse
from polaris.rag.terms import query_terms
from polaris.security.untrusted import escaped, untrusted
from polaris.tools.registry import (
    READ_MEMORY_TOOL,
    SEARCH_MEMORY_TOOL,
    SideEffect,
    Tool,
    ToolArgs,
    ToolContext,
    ToolOutput,
)

PAGE = 10
MAX_PAGE = 50
MAX_READ = 5
_MAX_QUERY_CHARS = 500
_HEAD_TOKENS = 60  # of each one in the result of a search
_MAX_OUTPUT_CHARS = 20_000
_MAX_TEXT_CHARS = _MAX_OUTPUT_CHARS - 2_000  # the executor would cut through the closing tag
_MAX_VERSIONS = 5

_SEARCH = (
    "Look into your long-term memory: facts about the user, and notes of earlier conversations "
    "with them. What fits the message best was already given to you with it, so only call this if "
    "that is not enough: the user refers to something from before that you do not see, or asks "
    "what you remember. With a query it finds what is about it, by words and by meaning, however "
    "long ago; without one it lists everything, the newest first. The result has the beginning of "
    f"each one and its id. Call {READ_MEMORY_TOOL} for the whole text. It is not for the user's "
    "documents."
)
_READ = (
    f"Read memories in full, by their ids from {SEARCH_MEMORY_TOOL}. A fact comes with what it "
    "said before it was changed, and with the ids of the conversations it is from, whose notes you "
    "can read as well."
)

_CUT_OFF = (
    "These were the best matches, and there may be more: ask for a kind or for days, or use "
    "more specific words."
)

Memory = Fact | Episode


class SearchMemoryArgs(ToolArgs):
    query: (
        Annotated[
            str, StringConstraints(strip_whitespace=True, min_length=1, max_length=_MAX_QUERY_CHARS)
        ]
        | None
    ) = Field(default=None, description="Short and specific, in the language of the user.")
    kind: FactKind | Literal["conversation"] | None = Field(
        default=None,
        description="Only these. preference, profile (goals, circumstances), weak (topics they "
        "have trouble with), mastered, or conversation (notes of what was talked about).",
    )
    since: date | None = Field(default=None, description="Not older than this day.")
    until: date | None = Field(default=None, description="Not newer than this day.")
    page: int = Field(default=1, ge=1, le=MAX_PAGE)

    @model_validator(mode="after")
    def _in_order(self) -> Self:
        if self.since and self.until and self.since > self.until:
            raise ValueError("since must not be after until")
        return self


class ReadMemoryArgs(ToolArgs):
    ids: list[UUID] = Field(min_length=1, max_length=MAX_READ)


def lookup_tools(
    episodes: Episodes,
    facts: Facts,
    embeddings: EmbeddingGateway | None,
    options: MemoryOptions,
) -> list[Tool[Any]]:
    async def search(args: SearchMemoryArgs, ctx: ToolContext) -> ToolOutput:
        begin, wanted = (args.page - 1) * PAGE, args.page * PAGE + 1  # one more, to see if there is
        note = ""
        if args.query:
            words = await asyncio.to_thread(query_terms, args.query)
            # The model wants to know this, so it is worth waiting for a service that has to start.
            patience = embeddings.query_timeout_s if embeddings else None
            vector = await quick_vector(embeddings, args.query, query=True, timeout_s=patience)
            rankings: list[list[Any]] = []
            if args.kind != CONVERSATION:
                rankings += await facts.search(
                    words, vector, *_of_facts(args, options), user_id=ctx.user_id
                )
            if args.kind in (None, CONVERSATION):
                rankings += await episodes.search(
                    words, vector, *_of_episodes(args), user_id=ctx.user_id
                )
            floor = embeddings.related_question if embeddings else 0.0
            hits = {hit.record.id: hit for ranking in rankings for hit in ranking}
            about = [
                [hit.record.id for hit in ranking if is_about(hit, words, floor)]
                for ranking in rankings
            ]
            found: list[Memory] = [hits[id_].record for id_, _ in fuse(about)]
            cut_off = any(
                len(ranking) == CANDIDATES and (by_words or may_be_about(ranking[-1], floor))
                for ranking, by_words in zip(rankings, cycle([True, False]), strict=False)
            )
            if vector is None:
                note = " Only the exact words were searched for, so try others too."
        else:
            found, cut_off = [], False
            if args.kind != CONVERSATION:
                where = _of_facts(args, options)
                found += await facts.latest(*where, user_id=ctx.user_id, limit=wanted)
            if args.kind in (None, CONVERSATION):
                where = _of_episodes(args)
                found += await episodes.latest(*where, user_id=ctx.user_id, limit=wanted)
            found.sort(key=lambda memory: _day(memory, options), reverse=True)
        shown = found[begin : begin + PAGE]
        last = len(found) <= begin + PAGE
        if last and cut_off:
            note += f" {_CUT_OFF}"
        elif not last:
            more = f"page {args.page + 1}" if args.page < MAX_PAGE else "narrow it down by days"
            note += f" There are more: {more}."
        if not shown:
            nothing = "No more pages." if begin else "Nothing found."
            again = "Try other words, or list all without a query." if args.query else ""
            return ToolOutput(f"{nothing}{note} {again}".rstrip())
        lines = [
            f"- {memory.id} [{_label(memory, options)}] "
            f"{cut(' '.join(_text(memory).split()), _HEAD_TOKENS)}"
            for memory in shown
        ]
        return _marked(f"{len(shown)} found.{note}", "\n".join(lines), shown)

    async def read(args: ReadMemoryArgs, ctx: ToolContext) -> ToolOutput:
        ids = list(dict.fromkeys(args.ids))
        notes = {episode.id: episode for episode in await episodes.usable(ids, user_id=ctx.user_id)}
        parts: list[str] = []
        used: list[Memory] = []
        missing: list[UUID] = []
        room = _MAX_TEXT_CHARS // len(ids)
        for id_ in ids:
            if episode := notes.get(id_):
                parts.append(_section(episode, options, room))
                used.append(episode)
                continue
            try:
                versions = await facts.history(id_, user_id=ctx.user_id)
            except FactNotFound:
                missing.append(id_)
                continue
            versions = versions[: _MAX_VERSIONS + 1]
            sources = {source for fact in versions for source in fact.source_episode_ids}
            origins = await episodes.usable(sources, user_id=ctx.user_id)
            text, shown = _with_history(versions, origins, options, room)
            parts.append(text)
            used += shown
        gone = [f"There is no memory with the id {id_}." for id_ in missing]
        if not used:
            return ToolOutput(" ".join(gone))
        return _marked(" ".join([f"{len(parts)} read.", *gone]), "\n\n".join(parts), used)

    common: Any = {
        "side_effect": SideEffect.NONE,
        "data_egress": False,  # like search_documents: only the operator chooses the services
        "untrusted_output": False,  # see _marked
        "retry_safe": True,
        "max_output_chars": _MAX_OUTPUT_CHARS,
    }
    return [
        Tool(SEARCH_MEMORY_TOOL, _SEARCH, SearchMemoryArgs, search, **common),
        Tool(READ_MEMORY_TOOL, _READ, ReadMemoryArgs, read, **common),
    ]


def _of_facts(args: SearchMemoryArgs, options: MemoryOptions) -> list[ColumnElement[bool]]:
    said = memory_facts.c.confirmed_at
    where: list[ColumnElement[bool]] = []
    if args.kind:
        where.append(memory_facts.c.kind == args.kind)
    if args.since:
        where.append(said >= _moment(options, args.since))
    if args.until and args.until < date.max:
        where.append(said < _moment(options, args.until + timedelta(days=1)))
    return where


def _of_episodes(args: SearchMemoryArgs) -> list[ColumnElement[bool]]:
    where: list[ColumnElement[bool]] = [*USABLE]
    if args.since:
        where.append(episode_rows.c.day >= args.since)
    if args.until:
        where.append(episode_rows.c.day <= args.until)
    return where


def _moment(options: MemoryOptions, day: date) -> datetime:
    """A year such as 1 has no moment in every time zone."""
    return options.begins(min(max(day, date(1970, 1, 2)), date(9999, 12, 30)))


def _day(memory: Memory, options: MemoryOptions) -> date:
    return memory.day if isinstance(memory, Episode) else options.local_day(memory.confirmed_at)


def _text(memory: Memory) -> str:
    return memory.summary if isinstance(memory, Episode) else memory.content


def _label(memory: Memory, options: MemoryOptions) -> str:
    what = CONVERSATION if isinstance(memory, Episode) else LABELS[memory.kind]
    return f"{what}, {_day(memory, options)}"


def _section(memory: Memory, options: MemoryOptions, room: int) -> str:
    text = escaped(_text(memory))  # now, or it would get longer after it was measured
    if len(text) > room:
        text = f"{text[:room]} [... the rest is left out: read it on its own]"
    return f"{memory.id} [{_label(memory, options)}]\n{text}"


def _with_history(
    versions: Sequence[Fact], origins: Sequence[Episode], options: MemoryOptions, room: int
) -> tuple[str, list[Fact]]:
    """``versions``: the one that holds now first. Also returns those of which something is left
    after the text was cut."""
    now, *before = versions
    text, shown = _section(now, options, room), [now]
    if now.retired_at:
        text += f"\nIt does not hold any more, since {options.local_day(now.retired_at)}."
    for old in before[:_MAX_VERSIONS]:
        text += f"\nBefore that [{_label(old, options)}]: "
        if len(text) < room:
            shown.append(old)
        text += escaped(" ".join(old.content.split()))
    if origins:
        listed = ", ".join(f"{episode.id} ({episode.day})" for episode in origins[:MAX_READ])
        text += f"\nFrom the conversations {listed}"
    return (text if len(text) <= room else f"{text[:room]} [...]"), shown


def _marked(note: str, text: str, used: Sequence[Memory]) -> ToolOutput:
    tainted = any(memory.tainted for memory in used)
    data: JsonValue = {"ids": [str(memory.id) for memory in used]}
    return ToolOutput(f"{note}\n{untrusted(text, 'memory')}", data, tainted=tainted)
