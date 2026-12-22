"""Two classic random-sampling techniques built from scratch:

- `AliasMethod` (Vose's algorithm): O(n) one-time setup, then O(1)
  per draw for sampling from a fixed, known set of weighted items -
  dramatically faster per-draw than repeatedly doing a linear or
  binary search over cumulative weights.
- `reservoir_sample`: picks k items uniformly at random from a
  stream of unknown or unbounded length, in a single pass, without
  ever needing to know the stream's total length in advance or hold
  more than k items in memory at once.
"""

from __future__ import annotations

import random
from typing import Iterable, TypeVar

__all__ = ["AliasMethod", "reservoir_sample"]

T = TypeVar("T")


class AliasMethod:
    def __init__(self, items: list, weights: list[float], rng: random.Random | None = None) -> None:
        if not items:
            raise ValueError("items must not be empty")
        if len(items) != len(weights):
            raise ValueError("items and weights must be the same length")
        if any(w < 0 for w in weights):
            raise ValueError("weights must not be negative")
        if sum(weights) <= 0:
            raise ValueError("weights must sum to a positive total")

        self.items = list(items)
        self._rng = rng or random.Random()
        n = len(items)
        total = sum(weights)
        # Scale every weight so the AVERAGE scaled weight is exactly
        # 1 - this is what makes "greater than 1" and "less than 1"
        # a meaningful split for Vose's algorithm: an item heavier
        # than average donates its excess to an item lighter than
        # average, until every one of the n table slots holds
        # exactly one unit of total probability mass.
        scaled = [w * n / total for w in weights]

        small: list[int] = []
        large: list[int] = []
        for i, w in enumerate(scaled):
            (small if w < 1 else large).append(i)

        self._prob = [0.0] * n
        self._alias = [0] * n

        while small and large:
            less = small.pop()
            more = large.pop()
            self._prob[less] = scaled[less]
            self._alias[less] = more
            # The "more than average" item gives up exactly enough
            # of its own excess weight to fully cover what the
            # "less than average" slot was still missing - whatever
            # remains of `more`'s weight after that donation is what
            # gets re-classified and re-queued below.
            scaled[more] = scaled[more] + scaled[less] - 1
            (small if scaled[more] < 1 else large).append(more)

        # Any items left in either list at this point are, within
        # floating-point rounding, exactly at the average - they
        # fill their own slot completely and never redirect to an
        # alias.
        for i in large + small:
            self._prob[i] = 1.0

    def sample(self):
        n = len(self.items)
        index = self._rng.randrange(n)
        if self._rng.random() < self._prob[index]:
            return self.items[index]
        return self.items[self._alias[index]]


def reservoir_sample(stream: Iterable[T], k: int, rng: random.Random | None = None) -> list[T]:
    """Algorithm R: every item seen so far has, at every point in
    the scan, exactly a `k / (number of items seen so far)` chance
    of being in the reservoir - which is what guarantees every item
    in the final k-element result had an equal `k / total_count`
    chance of being chosen, without ever knowing `total_count` in
    advance."""
    if k < 1:
        raise ValueError("k must be at least 1")

    rng = rng or random.Random()
    reservoir: list[T] = []

    for i, item in enumerate(stream):
        if i < k:
            reservoir.append(item)
        else:
            # The i-th item (0-indexed, so this is the (i+1)-th item
            # seen) replaces a uniformly random reservoir slot with
            # probability k / (i + 1) - exactly the probability
            # needed to keep every earlier item's inclusion
            # probability correctly shrinking as more items arrive.
            j = rng.randrange(i + 1)
            if j < k:
                reservoir[j] = item

    if len(reservoir) < k:
        raise ValueError(f"stream had fewer than k={k} items")

    return reservoir
