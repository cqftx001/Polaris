"""Reciprocal rank fusion (Plan.md §5.3, T2.2). Also for the memory recall in T3.4."""

from __future__ import annotations

import math
from collections.abc import Hashable, Sequence

RRF_K = 60


def fuse[T: Hashable](rankings: Sequence[Sequence[T]], k: int = RRF_K) -> list[tuple[T, float]]:
    """Merge rankings, each with the best first, into one with scores.

    An item gets 1 / (k + rank) from each ranking it is in, counting from 1. Only ranks
    count, because scores of different searches cannot be compared. Items with equal scores
    stay in the order in which the rankings, one after the other, first name them.
    """
    ranks: dict[T, list[int]] = {}
    for ranking in rankings:
        for rank, item in enumerate(dict.fromkeys(ranking), 1):
            ranks.setdefault(item, []).append(rank)
    scored = [(item, math.fsum(1 / (k + rank) for rank in found)) for item, found in ranks.items()]
    return sorted(scored, key=lambda entry: -entry[1])
