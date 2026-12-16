"""Seeded percentile bootstrap, generic over the unit that is resampled.

The unit is whatever the caller passes in ``items``: judge ``(truth, prediction)`` pairs, or a
task's ``(passed, decided)`` tuple, so that a task's repeats are resampled together.
"""

import math
import random
from collections.abc import Callable, Sequence
from typing import TypeVar

T = TypeVar("T")

BOOTSTRAP_RESAMPLES = 2000
BOOTSTRAP_SEED = 0


def bootstrap_ci(
    items: Sequence[T],
    stat: Callable[[Sequence[T]], float | None],
    *,
    resamples: int = BOOTSTRAP_RESAMPLES,
    seed: int = BOOTSTRAP_SEED,
) -> tuple[float, float] | None:
    """95% percentile interval; deterministic for a given input."""
    if not items:
        return None
    rng = random.Random(seed)
    n = len(items)
    values = sorted(v for v in (stat([items[rng.randrange(n)] for _ in range(n)]) for _ in range(resamples))
                    if v is not None)  # fmt: skip
    if not values:
        return None
    lo, hi = (
        values[int(0.025 * (len(values) - 1))],
        values[int(math.ceil(0.975 * (len(values) - 1)))],
    )
    return (round(lo, 4), round(hi, 4))
