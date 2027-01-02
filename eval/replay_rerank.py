"""Replay E1 search results with fixed candidates. No network or model calls.

Run python -m eval.replay_rerank /path/to/Interview.md/notes at E1's pinned commit.
Only direct hits contribute to ranks. Window coverage and cost are separate measurements.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any
from uuid import UUID

from eval.common import read, sha256
from eval.e1 import load_corpus, load_questions, rank_of
from polaris.rag.chunking import split
from polaris.rag.fusion import RRF_K
from polaris.rag.parsing import Format, parse
from polaris.rag.refine import MAX_PARENT_RADIUS, local_rank
from polaris.rag.retrieve import Hit, SearchMode, parent_context
from polaris.rag.terms import query_terms

DEFAULT_SAVED = Path(__file__).parent / "runs/2-baseline/search.jsonl"
BASELINE_SHA256 = "31a06fb3ba141dc5d37c7dabd51bd8d4f21b8e49be24d0f9d0382d0d735bae26"


@dataclass(frozen=True)
class Trial:
    question: str
    split: str
    ranks: dict[str, int | None]
    # Evidence among the top child and its window, before tool formatting.
    windows: dict[int, tuple[bool, int]]


class Corpus:
    """Rebuild the exact section and neighbors without assuming database IDs are stable."""

    def __init__(self, notes: Path):
        self.positions: dict[tuple[str, str, tuple[str, ...]], list[Hit]] = {}
        self.chunks: dict[int, Hit] = {}
        for number, (name, data) in enumerate(load_corpus(notes).items(), 1):
            for chunk in split(parse(data, Format.MARKDOWN).sections):
                index = len(self.chunks)
                hit = Hit(index, UUID(int=number), name, chunk.headings, chunk.page, chunk.text, 0)
                self.chunks[index] = hit
                key = (name, sha256(chunk.text.encode())[:16], chunk.headings)
                self.positions.setdefault(key, []).append(hit)

    def restore(self, row: dict[str, Any]) -> Hit:
        key = (row["title"], row["text_sha256"], tuple(row["headings"]))
        matches = self.positions.get(key, [])
        if len(matches) != 1:
            raise ValueError(f"missing or ambiguous saved passage: {key}")
        word, vector = row["keyword_rank"], row["vector_rank"]
        score = sum(1 / (RRF_K + r) for r in (word, vector) if r is not None)
        return replace(matches[0], score=score, keyword_rank=word, vector_rank=vector)

    def window(self, top: Hit, radius: int) -> list[Hit]:
        neighbors = {
            (top.chunk_id, offset): nearby
            for offset in range(-radius, radius + 1)
            if offset and (nearby := self.chunks.get(top.chunk_id + offset)) is not None
        }
        return parent_context([top], neighbors, radius)


def replay(notes: Path, saved: Path) -> list[Trial]:
    if saved.resolve() == DEFAULT_SAVED.resolve() and sha256(saved.read_bytes()) != BASELINE_SHA256:
        raise ValueError("SHA-256 mismatch for the default search baseline")
    corpus = Corpus(notes)
    records = {}
    for record in read(saved):
        key = (record["question"], record["mode"])
        if key in records:
            raise ValueError(f"duplicate search record: {key}")
        records[key] = record
    trials = []
    for q in load_questions():
        if not q.answerable:
            continue
        ranks = {}
        ranked: list[Hit] = []
        for mode in SearchMode:
            row = records.get((q.id, mode))
            if row is None:
                raise ValueError(f"missing search record: {q.id} {mode}")
            hits = [corpus.restore(h) for h in row["hits"]]
            rank = rank_of(q.evidence, [h.text for h in hits])
            if rank != row["rank"]:
                raise ValueError(f"{q.id} {mode}: original rank could not be reproduced")
            ranks[mode.value] = rank
            if mode is SearchMode.HYBRID:
                ranked = local_rank(hits, query_terms(q.question))
        ranks["local"] = rank_of(q.evidence, [h.text for h in ranked])
        windows = {}
        for radius in range(1, MAX_PARENT_RADIUS + 1):
            window = corpus.window(ranked[0], radius) if ranked else []
            covered = (
                ranks["local"] == 1 or rank_of(q.evidence, [h.text for h in window]) is not None
            )
            windows[radius] = (covered, sum(len(h.text) for h in window))
        trials.append(Trial(q.id, q.split, ranks, windows))
    return trials


def metrics(ranks: Sequence[int | None]) -> dict[str, float]:
    if not ranks:
        raise ValueError("no answerable questions")
    values = {
        f"Hit@{k}": sum(r is not None and r <= k for r in ranks) / len(ranks) for k in (1, 3, 5)
    }
    return {**values, "MRR": round(sum(1 / r for r in ranks if r) / len(ranks), 4)}


def summary(rows: Sequence[Trial]) -> dict[str, Any]:
    if not rows:
        raise ValueError("no answerable questions")
    modes = ("keyword", "vector", "hybrid", "local")
    movement: dict[str, dict[str, list[str]]] = {}
    for baseline in ("hybrid", "vector"):
        improved, regressed = [], []
        for row in rows:
            before = row.ranks[baseline] or float("inf")
            after = row.ranks["local"] or float("inf")
            if after < before:
                improved.append(row.question)
            elif after > before:
                regressed.append(row.question)
        movement[baseline] = {"improved": improved, "regressed": regressed}
    return {
        "answerable": len(rows),
        "direct": {mode: metrics([row.ranks[mode] for row in rows]) for mode in modes},
        "local_vs": movement,
        "local_top1_with_neighbors": {
            radius: {
                "covered": sum(row.windows[radius][0] for row in rows),
                "additional": [
                    r.question for r in rows if r.windows[radius][0] and r.ranks["local"] != 1
                ],
                "mean_extra_chars": round(
                    sum(row.windows[radius][1] for row in rows) / len(rows), 1
                ),
            }
            for radius in range(1, MAX_PARENT_RADIUS + 1)
        },
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("notes", type=Path)
    parser.add_argument("--saved", type=Path, default=DEFAULT_SAVED)
    args = parser.parse_args()
    trials = replay(args.notes, args.saved)
    report = {group: summary([r for r in trials if r.split == group]) for group in ("dev", "test")}
    print(json.dumps(report, ensure_ascii=False, indent=2))
