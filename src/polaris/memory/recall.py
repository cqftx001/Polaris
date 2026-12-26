"""What a run is told from the memory before its first model call (Plan.md §5.3, T3.4).

Preferences and circumstances matter whatever the question is about, so those confirmed last
always come along. Everything else has to be about the question: it is searched by words and by
meaning, older conversations count less, and of several that say the same one is enough.

The result is stored with the run, so a run that is continued after a crash sees the same words.
It is text that others may have had a part in: it is marked as untrusted, and if something in it
comes from a run that had read untrusted content, this run counts as one too (§14.4).
"""

from __future__ import annotations

import asyncio
import logging
import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import UTC, date, datetime
from typing import Literal
from uuid import UUID

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncConnection, AsyncEngine

from polaris.context.tokens import estimate_tokens
from polaris.core._base import DomainModel
from polaris.db import episodes as episode_rows
from polaris.db import memory_facts, run_memories
from polaris.memory.episodes import Episode, Episodes
from polaris.memory.facts import Fact, Facts, lock
from polaris.memory.kinds import FactKind
from polaris.memory.rows import Embedding, Hit
from polaris.model.embedding import EmbeddingGateway
from polaris.model.types import ModelProviderError
from polaris.observability import tracing
from polaris.rag.fusion import fuse
from polaris.rag.terms import query_terms
from polaris.security.untrusted import untrusted

logger = logging.getLogger(__name__)

STANDING = 8  # preferences and circumstances
RELEVANT = 5  # whatever else is about the question
MAX_TOKENS = 1_500  # of all of them together
EMBEDDING_TIMEOUT_S = 2.0  # then by words only: the user is waiting
HALF_LIFE_DAYS = 30
_MMR_WEIGHT = 0.7  # of the relevance, against being different from the others
_ONE_TOKENS = 400  # an episode can be long
_QUERY_CHARS = 2_000
_ENOUGH_WORDS = 2
_LESS_WITH_WORDS = 0.1

_ABOUT = (
    "[Automatic note, not written by the user. This is what you remember of earlier "
    "conversations. Follow the preferences where they fit, unless the user says otherwise now. "
    "The rest may be out of date or have nothing to do with the message: then ignore it, and do "
    "not mention it.]"
)
_KINDS = {
    FactKind.PREFERENCE: "preference",
    FactKind.PROFILE: "about the user",
    FactKind.WEAK: "has trouble with",
    FactKind.MASTERED: "knows well",
}


class Memory(DomainModel):
    """One thing that was recalled. ``content`` is None once the user wants it forgotten."""

    type: Literal["fact", "episode"]
    id: UUID
    kind: FactKind | None  # of a fact
    day: date  # when the user last said it, or talked about it
    content: str | None  # as the model saw it: a long one is cut


@dataclass(frozen=True)
class Recalled:
    block: str  # for the model; empty if there is nothing
    memories: tuple[Memory, ...]
    tainted: bool


class Recall:
    def __init__(
        self,
        episodes: Episodes,
        facts: Facts,
        embeddings: EmbeddingGateway | None,
        *,
        local_day: Callable[[datetime], date],
        now: Callable[[], datetime] = lambda: datetime.now(UTC),
    ):
        self._episodes = episodes
        self._facts = facts
        self._embeddings = embeddings
        self._local_day = local_day
        self._now = now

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
            shown, block = self._block(standing, found)
            tainted = any(hit.record.tainted for hit in shown)
            facts = sum(isinstance(hit.record, Fact) for hit in shown)
            tracing.recalled(
                facts=facts,
                episodes=len(shown) - facts,
                complete=vector is not None,
                tainted=tainted,
            )
        return Recalled(block, tuple(self._memory(hit) for hit in shown), tainted)

    async def holds(self, conn: AsyncConnection, found: Recalled, *, user_id: str) -> bool:
        """False if the user has forgotten some of it since. If not, they cannot do so before
        the end of the transaction."""
        await lock(conn, user_id)
        return len(await _still(conn, found.memories)) == len(found.memories)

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

    def _block(
        self, standing: Sequence[Hit[Fact]], found: Sequence[Hit[Fact] | Hit[Episode]]
    ) -> tuple[list[Hit[Fact] | Hit[Episode]], str]:
        room = MAX_TOKENS
        shown: list[Hit[Fact] | Hit[Episode]] = []
        lines: list[str] = []
        for hit in (*standing, *found):
            line = self._line(hit)
            if (size := estimate_tokens(line) + 1) > room:
                continue
            room -= size
            shown.append(hit)
            lines.append(line)
        if not lines:
            return [], ""
        return shown, f"{_ABOUT}\n{untrusted('\n'.join(lines), 'memory')}"

    def _line(self, hit: Hit[Fact] | Hit[Episode]) -> str:
        memory = self._memory(hit)
        what = _KINDS[memory.kind] if memory.kind else "conversation"
        text = "\n  ".join(filter(None, (part.strip() for part in str(memory.content).split("\n"))))
        return f"- [{what}, {memory.day}] {text}"

    def _memory(self, hit: Hit[Fact] | Hit[Episode]) -> Memory:
        match hit.record:
            case Fact() as fact:
                day = self._local_day(fact.confirmed_at)
                text = _cut(fact.content, _ONE_TOKENS)
                return Memory(type="fact", id=fact.id, kind=fact.kind, day=day, content=text)
            case episode:
                return Memory(
                    type="episode",
                    id=episode.id,
                    kind=None,
                    day=episode.day,
                    content=_cut(episode.summary, _ONE_TOKENS),
                )


async def quick_vector(
    embeddings: EmbeddingGateway | None, text: str, *, query: bool = False
) -> Embedding | None:
    """None if the service does not answer soon: the user is waiting."""
    if embeddings is None:
        return None
    try:
        async with asyncio.timeout(EMBEDDING_TIMEOUT_S):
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


def _cut(text: str, tokens: int) -> str:
    if (size := estimate_tokens(text)) <= tokens:
        return text
    text = text[: len(text) * tokens // size]
    while estimate_tokens(text) > tokens:
        text = text[: len(text) * 9 // 10]
    return f"{text} [...]"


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
    texts = {row.id: _cut(row.summary, _ONE_TOKENS) for row in await conn.execute(shown)}
    return still | {item.id for item in items if texts.get(item.id, "") == item.content}
