"""Pass-rate statistics and the bounds rule. Pure functions, exact where it
matters (``decide`` uses ``Fraction`` with decimal thresholds)."""

from collections.abc import Sequence
from dataclasses import dataclass
from fractions import Fraction
from math import ceil, comb, sqrt
from typing import TypedDict

from ..statistics.bootstrap import bootstrap_ci

Z95 = 1.959963984540054


def pass_at_1(p: int, d: int) -> float | None:
    return None if d == 0 else p / d


def pass_hat_k(p: int, d: int, k: int) -> float | None:
    """The tau-bench estimator: probability that ``k`` repeats drawn from the ``d`` decided ones
    all pass. ``None`` when fewer than ``k`` repeats were decided (never a free 1.0)."""
    return None if d < k else comb(p, k) / comb(d, k)


def pass_at_k(p: int, d: int, k: int) -> float | None:
    """The unbiased pass@k estimator."""
    return None if d < k else 1 - comb(d - p, k) / comb(d, k)


def wilson_95(p: int, d: int) -> tuple[float, float] | None:
    """The Wilson score interval, clipped to [0, 1]; ``None`` without decided repeats."""
    if d == 0:
        return None
    phat = p / d
    denom = 1 + Z95**2 / d
    centre = (phat + Z95**2 / (2 * d)) / denom
    half = Z95 * sqrt(phat * (1 - phat) / d + Z95**2 / (4 * d**2)) / denom
    return max(0.0, centre - half), min(1.0, centre + half)


def decide(p: int, f: int, u: int, k: int, threshold: float) -> str:
    """``passed`` | ``failed`` | ``undecided``.

    ``failed`` if pass^k could not reach the threshold even if every undecided repeat passed;
    ``passed`` if it would hold even if every undecided repeat failed. Zero decided repeats can
    never pass. ``threshold`` has decimal semantics: ``0.8`` means exactly 4/5.
    """
    n = p + f + u
    if n < k or k < 1:
        return "undecided"
    t = Fraction(str(threshold))
    if Fraction(comb(p + u, k), comb(n, k)) < t:
        return "failed"
    if p + f > 0 and Fraction(comb(p, k), comb(n, k)) >= t:
        return "passed"
    return "undecided"


# ---- Percentiles and latency gates -------------------------------------

P95_MIN_N = 59  # the smallest n at which the 95th percentile has a usable [min, max] interval


def nearest_rank(values: Sequence[float], q: float) -> float | None:
    """The nearest-rank (order-statistic) quantile: the ``ceil(q * n)``-th smallest value.
    ``None`` for no values. ``n = 20`` p95 is the 19th value."""
    if not values:
        return None
    if not 0 < q <= 1:
        raise ValueError("q must be in (0, 1]")
    ordered = sorted(values)
    rank = max(1, ceil(q * len(ordered)))
    return float(ordered[rank - 1])


def p95_interval(values: Sequence[float]) -> tuple[float, float] | None:
    """The ``[min, max]`` interval that covers the 95th percentile with probability at least 0.95
    once ``n >= P95_MIN_N``. Below that it is ``None``, because the interval is too wide to use."""
    if len(values) < P95_MIN_N:
        return None
    return float(min(values)), float(max(values))


@dataclass(frozen=True, slots=True)
class LatencyGate:
    """``status``: ``pass`` | ``fail`` | ``not_gated``. ``basis``: what the gate compared."""

    status: str
    basis: str
    p95: float | None
    limit: float


def gate_latency(values: Sequence[float], limit: float) -> LatencyGate:
    """At ``n >= 59`` the p95 is gated. Below that the gate uses the per-run maximum,
    and the p95 is informational only, so a small sample cannot fail on a tail it cannot see."""
    if not values:
        return LatencyGate("not_gated", "none", None, limit)
    p95 = nearest_rank(values, 0.95)
    if len(values) >= P95_MIN_N:
        return LatencyGate(
            "pass" if p95 is not None and p95 <= limit else "fail", "p95", p95, limit
        )
    worst = max(values)
    return LatencyGate("pass" if worst <= limit else "fail", "max_per_run", p95, limit)


def latency_block(
    durations_s: Sequence[float], limit_s: float | None = None
) -> dict[str, object] | None:
    """The suite latency block over finished runs' durations (seconds). The gate
    basis is the p95 at ``n >= 59`` and the per-run maximum below that; the p95 is always reported,
    and is informational below 59. ``status`` is ``not_gated`` when no limit is given."""
    if not durations_s:
        return None
    n = len(durations_s)
    p95 = nearest_rank(durations_s, 0.95)
    interval = p95_interval(durations_s)
    block: dict[str, object] = {
        "n": n,
        "basis": "p95" if n >= P95_MIN_N else "max_per_run",
        "p95_s": None if p95 is None else round(p95, 6),
        "max_s": round(float(max(durations_s)), 6),
        "p95_interval_s": None if interval is None else [round(v, 6) for v in interval],
        "status": "not_gated",
    }
    if limit_s is not None:
        gate = gate_latency(durations_s, limit_s)
        block["status"] = gate.status
        block["limit_s"] = float(limit_s)
        block["basis"] = gate.basis
    return block


def gate_call_latency_ms(duration_ms: float | None, limit_ms: float, status: str) -> str:
    """Gates a single call only on a finished run, so a timed-out run is never
    gated as a pass. Returns ``pass`` | ``fail`` | ``not_gated``."""
    if status != "finished" or duration_ms is None:
        return "not_gated"
    return "pass" if duration_ms <= limit_ms else "fail"


# ---- Suite-level pass^k interval ---------------------------------------


class SuiteCI(TypedDict):
    """A suite-level interval. ``n_tasks`` counts every task given; ``n_tasks_used`` the tasks
    with ``d >= k``, the only ones that enter the statistic. Read them next to the interval."""

    point: float
    lo: float
    hi: float
    n_tasks: int
    n_tasks_used: int


def suite_pass_hat_k_ci(per_task: Sequence[tuple[int, int]], k: int) -> SuiteCI | None:
    """Mean of ``pass_hat_k(p, d, k)`` over tasks, with a seeded percentile bootstrap that
    resamples tasks, not repeats: each task keeps its repeats together. ``per_task`` holds one
    ``(passed, decided)`` pair per task. Tasks with ``d < k`` are dropped, and ``None`` is returned
    when no task is left (the key is then omitted from the aggregate)."""
    used = [(p, d) for p, d in per_task if d >= k]
    if not used:
        return None

    def stat(tasks: Sequence[tuple[int, int]]) -> float | None:
        vals = [v for p, d in tasks for v in [pass_hat_k(p, d, k)] if v is not None]
        return sum(vals) / len(vals) if vals else None

    point = stat(used)
    interval = bootstrap_ci(used, stat)
    if point is None or interval is None:
        return None
    return {
        "point": round(point, 4), "lo": interval[0], "hi": interval[1],
        "n_tasks": len(per_task), "n_tasks_used": len(used),
    }  # fmt: skip
