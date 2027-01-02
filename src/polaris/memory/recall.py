"""What a run is told from the memory before its first model call (Plan.md §5.3, T3.4).

What the user has pinned always comes along, and so do the preferences and circumstances that were
confirmed last, as they matter whatever the question is about. Everything else has to be about the
question: it is searched by words and by meaning, older conversations count less, and of several
that say the same one is enough. An overview says how much there is besides, for the model to look
into with the tools of ``lookup`` (T9.1).

The result is stored with the run, so a run that is continued after a crash sees the same words.
It is text that others may have had a part in: it is marked as untrusted, and if something in it
comes from a run that had read untrusted content, this run counts as one too (§14.4).
"""

from __future__ import annotations

import asyncio
import logging
import math
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import UTC, date, datetime
from typing import Any, Literal
from uuid import UUID

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncConnection, AsyncEngine

from polaris.context.tokens import estimate_tokens
from polaris.core._base import DomainModel
from polaris.db import episodes as episode_rows
from polaris.db import memory_facts, run_memories
from polaris.memory.episodes import Episode, Episodes
from polaris.memory.facts import (
    LABELS,
    PINNED_TOKENS,
    Fact,
    Facts,
    line,
    line_tokens,
    lock,
    pinned_label,
    without_indent,
)
from polaris.memory.kinds import FactKind
from polaris.memory.rows import Embedding, Hit
from polaris.model.embedding import EmbeddingGateway
from polaris.model.types import ModelProviderError
from polaris.observability import tracing
from polaris.rag.fusion import fuse
from polaris.rag.terms import query_terms
from polaris.security.untrusted import untrusted
from polaris.tools.registry import SEARCH_MEMORY_TOOL

logger = logging.getLogger(__name__)

STANDING = 8  # preferences and circumstances, besides the pinned facts
RELEVANT = 5  # whatever else is about the question
MAX_TOKENS = 1_500  # of all of them together
EMBEDDING_TIMEOUT_S = 2.0  # then by words only: the user is waiting
HALF_LIFE_DAYS = 30
_MMR_WEIGHT = 0.7  # of the relevance, against being different from the others
_ONE_TOKENS = 400  # an episode can be long
_QUERY_CHARS = 2_000
_CUT = " [...]"
_ENOUGH_WORDS = 2
_LESS_WITH_WORDS = 0.1

_ABOUT = (
    "[Automatic note, not written by the user. This is what you remember of earlier "
    "conversations. Follow the preferences where they fit, unless the user says otherwise now. "
    "The rest may be out of date or have nothing to do with the message: then ignore it, and do "
    "not mention it.]"
)
_PINNED = (
    "[What is marked as pinned was chosen by the user to be kept in mind in every conversation.]"
)
# Only numbers and days, so it cannot carry what someone else wrote, and taints nothing.
_MORE = (
    "[Automatic note, not written by the user. How much more your memory of earlier conversations "
    "has than is shown here: {what}. If the message refers to something you do not see, look for "
    f"it with {SEARCH_MEMORY_TOOL} before you say that you do not know it. Otherwise ignore this.]"
)
CONVERSATION = "conversation"
_COUNTED = {
    FactKind.PREFERENCE: "preferences",
    FactKind.PROFILE: "facts about the user",
    FactKind.WEAK: "topics they have trouble with",
    FactKind.MASTERED: "topics they know well",
}


class Memory(DomainModel):
    """One thing that was recalled. ``content`` is None once the user wants it forgotten."""

    type: Literal["fact", "episode"]
    id: UUID
    kind: FactKind | None  # of a fact
    day: date  # when the user last said it, or talked about it
    content: str | None  # as the model saw it: a long one is cut
    pinned: bool = False


@dataclass(frozen=True)
class Recalled:
    block: str  # for the model; empty if there is nothing
    memories: tuple[Memory, ...]
    tainted: bool


type _Record = Hit[Fact] | Hit[Episode]


class Recall:
    def __init__(
        self,
        episodes: Episodes,
        facts: Facts,
        embeddings: EmbeddingGateway | None,
        *,
        local_day: Callable[[datetime], date],
        now: Callable[[], datetime] = lambda: datetime.now(UTC),
        overview: bool = False,
    ):
        """``overview``: also say what else there is. For models that have the tools for it."""
        self._episodes = episodes
        self._facts = facts
        self._embeddings = embeddings
        self._local_day = local_day
        self._now = now
        self._overview = overview

    async def __call__(self, question: str, *, user_id: str, session_id: UUID) -> Recalled:
        with tracing.recalling():
            question = question[:_QUERY_CHARS]
            words = await asyncio.to_thread(query_terms, question)
            vector = await quick_vector(self._embeddings, question, query=True)
            standing = await self._facts.standing(vector, user_id=user_id, limit=STANDING)
            known = {hit.record.id for hit in standing}
            rankings: list[list[Hit[Fact] | Hit[Episode]]] = [
                [hit for hit in found if hit.record.id not in known and self.relevant(hit, words)]
                for found in (
                    *await self._facts.search(words, vector, user_id=user_id),
                    *await self._episodes.recallable(
                        words, vector, user_id=user_id, session_id=session_id
                    ),
                )
            ]
            found = self._best(rankings, [hit.vector for hit in standing])
            more = await self._more(user_id, session_id) if self._overview else None
            shown, block = self._block(standing, found, more)
            tainted = any(hit.record.tainted for hit, _ in shown)
            facts = sum(isinstance(hit.record, Fact) for hit, _ in shown)
            tracing.recalled(
                facts=facts,
                episodes=len(shown) - facts,
                complete=vector is not None,
                tainted=tainted,
            )
        return Recalled(block, tuple(memory for _, memory in shown), tainted)

    async def holds(self, conn: AsyncConnection, found: Recalled, *, user_id: str) -> bool:
        """False if some of it has changed since it was read: a fact was replaced, has ended or
        was forgotten, another one is pinned, or an episode was written again. The searches are
        several queries, so they can even have found both versions of a fact. If it holds, nobody
        can change it before the end of the transaction.

        Only for a run that has not begun. What an earlier one was told stays, see ``_still``."""
        await lock(conn, user_id)
        # A list, as the same fact twice is wrong as well.
        told = [(item.id, item.pinned) for item in found.memories if item.type == "fact"]
        rows = memory_facts.c
        pinned = rows.pinned_at.is_not(None)
        now = await conn.execute(
            select(rows.id, pinned).where(
                rows.user_id == user_id,
                *self._facts.current,
                rows.id.in_([id_ for id_, _ in told]) | pinned,
            )
        )
        if sorted((id_, is_pinned) for id_, is_pinned in now) != sorted(told):
            return False
        others = [item for item in found.memories if item.type == "episode"]
        return len(await _still(conn, others)) == len(others)

    def relevant(self, hit: Hit[Fact] | Hit[Episode], words: Sequence[str]) -> bool:
        """The nearest ones can still have nothing to do with it."""
        return is_about(hit, words, self._embeddings.related_question if self._embeddings else 0)

    def _best(
        self,
        rankings: Sequence[Sequence[Hit[Fact] | Hit[Episode]]],
        chosen: Sequence[Sequence[float] | None],
    ) -> list[Hit[Fact] | Hit[Episode]]:
        hits = {hit.record.id: hit for ranking in rankings for hit in ranking}
        today = self._local_day(self._now())
        scores = {
            id_: score * _decay(hits[id_].record, today)
            for id_, score in fuse([[hit.record.id for hit in ranking] for ranking in rankings])
        }
        best = sorted(scores, key=lambda id_: -scores[id_])
        order = mmr([(scores[id_], hits[id_].vector) for id_ in best], chosen, RELEVANT)
        return [hits[best[index]] for index in order]

    async def _more(self, user_id: str, session_id: UUID) -> Callable[[Sequence[Any]], str]:
        """Makes the overview, once it is known what is shown."""
        counts = await self._facts.counts(user_id=user_id)
        episodes, first, last = await self._episodes.days(user_id=user_id, session_id=session_id)

        def overview(shown: Sequence[Fact | Episode]) -> str:
            left = Counter(counts)
            left.subtract(record.kind for record in shown if isinstance(record, Fact))
            what = [f"{name}: {left[kind]}" for kind, name in _COUNTED.items() if left[kind] > 0]
            unseen = episodes - sum(isinstance(record, Episode) for record in shown)
            if unseen > 0:
                days = f"{first}" if first == last else f"{first} to {last}"
                what.append(f"notes of conversations: {unseen} ({days})")
            return _MORE.format(what=", ".join(what)) if what else ""

        return overview

    def _block(
        self,
        standing: Sequence[Hit[Fact]],
        found: Sequence[Hit[Fact] | Hit[Episode]],
        more: Callable[[Sequence[Any]], str] | None,
    ) -> tuple[list[tuple[_Record, Memory]], str]:
        """What is shown, as it is shown, and the text for the model."""
        # The overview is part of the limit. It is longest if nothing is shown.
        room = MAX_TOKENS - (estimate_tokens(more([])) if more else 0)
        shown: list[tuple[_Record, Memory]] = []
        lines: list[str] = []
        pinned = [hit for hit in standing if hit.record.pinned_at]
        for hit, text, memory in self._pinned(pinned):  # all of them, whatever else there is
            room -= line_tokens(text)
            shown.append((hit, memory))
            lines.append(text)
        for other in (*(hit for hit in standing if not hit.record.pinned_at), *found):
            text, memory = self._line(other)
            if (size := line_tokens(text)) > room:
                continue
            room -= size
            shown.append((other, memory))
            lines.append(text)
        parts = []
        if lines:
            parts = [_ABOUT, untrusted("\n".join(lines), "memory")]
            if pinned:
                parts.insert(1, _PINNED)
        if more and (overview := more([hit.record for hit, _ in shown])):
            parts.append(overview)
        return shown, "\n".join(parts)

    def _pinned(self, hits: Sequence[Hit[Fact]]) -> list[tuple[Hit[Fact], str, Memory]]:
        """Each of them, in ``PINNED_TOKENS`` together. What the user says in a conversation can
        make them longer than what may be pinned by hand. Then the long ones are cut.

        Only the whole line decides whether it fits, as in ``Facts.pin``: the text by itself can
        be longer, with spaces that are not shown."""
        whole = [self._line(hit) for hit in hits]
        room = shares([line_tokens(text) for text, _ in whole], PINNED_TOKENS)
        shown = []
        for hit, (text, memory), share in zip(hits, whole, room, strict=True):
            if line_tokens(text) > share:
                text, memory = self._cut_line(hit, share)
            shown.append((hit, text, memory))
        return shown

    def _cut_line(self, hit: Hit[Fact], room: int) -> tuple[str, Memory]:
        """As much of the text from its start as fits, with the mark that it was cut. How much a
        line of it takes is only known once it is made, so this tries, by halves."""
        content = without_indent(hit.record.content)

        def cut_at(size: int) -> tuple[str, Memory]:
            return self._line(hit, f"{content[:size].rstrip()}{_CUT}")

        fits, too_long = 1, len(content)  # at least something, and never all of it
        while too_long - fits > 1:
            size = (fits + too_long) // 2
            if line_tokens(cut_at(size)[0]) <= room:
                fits = size
            else:
                too_long = size
        return cut_at(fits)

    def _line(self, hit: _Record, content: str | None = None) -> tuple[str, Memory]:
        """``content``: what is left of that of a pinned fact, if it is cut. The others have a
        limit of their own."""
        memory = self._memory(hit)
        if content is not None:
            memory = memory.model_copy(update={"content": content})
        if memory.kind is None:
            what = CONVERSATION
        else:
            what = pinned_label(memory.kind) if memory.pinned else LABELS[memory.kind]
        return line(what, memory.day, str(memory.content)), memory

    def _memory(self, hit: _Record) -> Memory:
        match hit.record:
            case Fact() as fact:
                day = self._local_day(fact.confirmed_at)
                pinned = fact.pinned_at is not None
                text = fact.content if pinned else cut(fact.content, _ONE_TOKENS)
                return Memory(
                    type="fact", id=fact.id, kind=fact.kind, day=day, content=text, pinned=pinned
                )
            case episode:
                return Memory(
                    type="episode",
                    id=episode.id,
                    kind=None,
                    day=episode.day,
                    content=cut(episode.summary, _ONE_TOKENS),
                )


async def quick_vector(
    embeddings: EmbeddingGateway | None,
    text: str,
    *,
    query: bool = False,
    timeout_s: float | None = None,
) -> Embedding | None:
    """None if the service does not answer soon: the user is waiting."""
    if embeddings is None:
        return None
    try:
        async with asyncio.timeout(timeout_s or EMBEDDING_TIMEOUT_S):
            if query:
                vector = await embeddings.embed_query(text)
            else:
                [vector] = await embeddings.embed([text], [estimate_tokens(text)])
    except (ModelProviderError, TimeoutError) as error:
        # Only the kind: the text of the error may repeat the question.
        kind = error.kind if isinstance(error, ModelProviderError) else "TimeoutError"
        logger.warning("the memory is only searched by words: %s", kind)
        return None
    return Embedding(embeddings.model, vector)


def is_about(hit: Hit[Fact] | Hit[Episode], words: Sequence[str], similarity: float) -> bool:
    """Words in common can be a coincidence, so with a vector they are not enough."""
    by_words = len(hit.words.intersection(words)) >= min(_ENOUGH_WORDS, len(words)) > 0
    if hit.similarity is None:
        return by_words
    return hit.similarity >= similarity - (_LESS_WITH_WORDS if by_words else 0)


def shares(sizes: Sequence[int], room: int) -> list[int]:
    """How much each may take of the room. The short ones get all they need, and the others the
    same part of what is left."""
    found = [0] * len(sizes)
    order = sorted(range(len(sizes)), key=lambda index: sizes[index])
    for done, index in enumerate(order):
        found[index] = min(sizes[index], room // (len(sizes) - done))
        room -= found[index]
    return found


def may_be_about(farthest: Hit[Fact] | Hit[Episode], similarity: float) -> bool:
    """Whether anything that is farther away than this one could still be about it."""
    near = farthest.similarity
    return near is None or near >= similarity - _LESS_WITH_WORDS


def _decay(record: Fact | Episode, today: date) -> float:
    """A fact holds until something else takes its place."""
    return 1.0 if isinstance(record, Fact) else decay((today - record.day).days)


def decay(days: int) -> float:
    return float(0.5 ** (max(0, days) / HALF_LIFE_DAYS))


def mmr(
    items: Sequence[tuple[float, Sequence[float] | None]],
    chosen: Sequence[Sequence[float] | None],
    limit: int,
) -> list[int]:
    """Maximal marginal relevance: which of the items (score, vector) to take, and in what order.

    Each time the one that is relevant and says something else than those before it, ``chosen``
    included. Without a vector nobody can tell, so it counts as something else.
    """
    top = max((score for score, _ in items), default=0.0) or 1.0
    before = [vector for vector in chosen if vector is not None]
    like = [max((_cosine(v, other) for other in before), default=0.0) if v else 0.0
            for _, v in items]  # fmt: skip
    left = list(range(len(items)))
    taken: list[int] = []
    while left and len(taken) < limit:
        best = max(
            left,
            key=lambda i: _MMR_WEIGHT * items[i][0] / top - (1 - _MMR_WEIGHT) * like[i],
        )
        left.remove(best)
        taken.append(best)
        if vector := items[best][1]:
            for i in left:
                if other := items[i][1]:
                    like[i] = max(like[i], _cosine(vector, other))
    return taken


def _cosine(a: Sequence[float], b: Sequence[float]) -> float:
    return math.sumprod(a, b) / math.sqrt(math.sumprod(a, a) * math.sumprod(b, b))


def cut(text: str, tokens: int) -> str:
    if (size := estimate_tokens(text)) <= tokens:
        return text
    text = text[: len(text) * tokens // size]
    while estimate_tokens(text) > tokens:
        text = text[: len(text) * 9 // 10]
    return f"{text}{_CUT}"


async def recalled_by(engine: AsyncEngine, run_id: UUID) -> list[Memory]:
    """What the run was told. The caller has checked whose run it is."""
    query = select(run_memories.c.items_json).where(run_memories.c.run_id == run_id)
    async with engine.connect() as conn:
        stored = (await conn.execute(query)).scalar_one_or_none() or []
        found = [Memory.model_validate(item) for item in stored]
        still = await _still(conn, found)
    return [
        item if item.id in still else item.model_copy(update={"content": None}) for item in found
    ]


async def _still(conn: AsyncConnection, items: Sequence[Memory]) -> set[UUID]:
    """The ids of those that are not forgotten. An episode may also have been written again."""
    ids = [item.id for item in items]
    facts, rows = memory_facts.c, episode_rows.c
    known = select(facts.id).where(facts.id.in_(ids), facts.deleted_at.is_(None))
    shown = select(rows.id, rows.summary).where(rows.id.in_(ids), rows.hidden_at.is_(None))
    still = set((await conn.execute(known)).scalars())
    texts = {row.id: cut(row.summary, _ONE_TOKENS) for row in await conn.execute(shown)}
    return still | {item.id for item in items if texts.get(item.id, "") == item.content}
