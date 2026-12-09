"""The generic bootstrap and the task-level interval."""

from collections.abc import Sequence
from typing import Any

from disseqt_agent_testing.judges.calibration import metrics as judge_metrics
from disseqt_agent_testing.judges.calibration.metrics import binary_stats, kappa
from disseqt_agent_testing.runner.stats import pass_hat_k
from disseqt_agent_testing.statistics.bootstrap import (
    BOOTSTRAP_RESAMPLES,
    BOOTSTRAP_SEED,
    bootstrap_ci,
)

# The judge-calibration fixture: (truth, prediction) pairs.
JUDGE_PAIRS = (
    [("a", "a")] * 6 + [("a", "b")] * 2 + [("b", "b")] * 4 + [("b", "a")] + [("a", "a")] * 3
)


def test_c01_the_judge_fixture_gives_the_numbers_from_before_the_move() -> None:
    # Values produced by the pre-move judges/calibration/metrics.py (git HEAD), same fixture.
    assert bootstrap_ci(JUDGE_PAIRS, kappa) == (0.0448, 1.0)
    assert bootstrap_ci(JUDGE_PAIRS, lambda p: binary_stats(p, "a")["precision"]) == (0.6667, 1.0)


def test_c01_judges_re_export_the_same_objects() -> None:
    assert judge_metrics.bootstrap_ci is bootstrap_ci
    assert judge_metrics.BOOTSTRAP_RESAMPLES == BOOTSTRAP_RESAMPLES == 2000
    assert judge_metrics.BOOTSTRAP_SEED == BOOTSTRAP_SEED == 0


def test_c02_same_items_and_seed_give_identical_output() -> None:
    first = bootstrap_ci(JUDGE_PAIRS, kappa, seed=7)
    second = bootstrap_ci(JUDGE_PAIRS, kappa, seed=7)
    assert first == second and first is not None
    assert bootstrap_ci([], kappa) is None


def test_c06_the_resampled_unit_is_a_whole_task_tuple() -> None:
    seen: list[Sequence[Any]] = []

    def stat(items: Sequence[tuple[int, int]]) -> float | None:
        seen.append(items)
        return sum(p / d for p, d in items) / len(items)

    per_task = [(3, 3), (0, 3), (1, 3)]  # each task: three repeats, kept together
    bootstrap_ci(per_task, stat, resamples=50)
    for sample in seen:
        assert all(isinstance(item, tuple) and len(item) == 2 for item in sample)
        assert all(item in per_task for item in sample)


def test_c06_a_single_task_returns_that_tasks_value() -> None:
    only = [(2, 3)]
    ci = bootstrap_ci(only, lambda items: pass_hat_k(items[0][0], items[0][1], 1))
    assert ci == (round(2 / 3, 4), round(2 / 3, 4))
