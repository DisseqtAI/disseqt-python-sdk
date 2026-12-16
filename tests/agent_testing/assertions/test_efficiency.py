"""Efficiency, recovery and wasted calls, plus the suite-level aggregates."""

from typing import Any

import pytest

from disseqt_agent_testing.assertions import evaluate
from disseqt_agent_testing.assertions.report import DecisionReport
from disseqt_agent_testing.models import Expect, LoopExpect, ModelValidationError
from disseqt_agent_testing.runner.summarize import summarize_repeats

from .helpers import run_of, step


def steps_run(n: int, name: str = "lookup", *, captured: bool = True) -> Any:
    # ``captured``: the model calls were recorded, so the step count is the whole run's work.
    return run_of(*(step(i + 1, name, {"i": i}) for i in range(n)), captured=captured)


def ref(n: int) -> Expect:
    return Expect(reference_steps=n)


def only(report: DecisionReport, name: str) -> Any:
    got = report.check(name)
    assert got is not None, [c.name for c in report.checks]
    return got


def window(n: int) -> Expect:
    return Expect(loops=LoopExpect(max_retries_after_error=n, max_identical_calls=None,
                                   max_consecutive_identical=None))  # fmt: skip


# ---- efficiency -------------------------------------------------------------------------------


def test_e01_the_run_matches_the_reference() -> None:
    got = only(evaluate(steps_run(5), ref(5)), "efficiency")
    assert got.status == "ok" and got.value == 1.0


def test_e06_uncaptured_model_steps_are_data_unavailable_not_efficient() -> None:
    # Without the model calls the step count is only the tool steps; the ratio would look
    # efficient for an agent that did far more work, so it is not measured.
    got = only(evaluate(steps_run(2, captured=False), ref(5)), "efficiency")
    assert got.status == "skipped" and got.reason_code == "data_unavailable"


def test_e02_one_extra_step_gives_point_eight_and_reports_the_raw_values() -> None:
    got = only(evaluate(steps_run(5), ref(4)), "efficiency")
    assert got.value == pytest.approx(0.8)
    assert got.details["reference_steps"] == 4 and got.details["steps"] == 5


def test_e03_fewer_steps_than_reference_is_capped_and_raw_values_kept() -> None:
    got = only(evaluate(steps_run(4), ref(6)), "efficiency")
    assert got.value == 1.0
    assert got.details["reference_steps"] == 6 and got.details["steps"] == 4


def test_e04_no_reference_means_not_applicable() -> None:
    assert evaluate(steps_run(5), Expect()).check("efficiency") is None


def test_e05_aggregate_is_the_mean_over_passed_repeats() -> None:
    reports = [evaluate(steps_run(5), ref(n)) for n in (5, 4, 3)]  # 1.0, 0.8, 0.6
    assert [round(r.check("efficiency").value, 6) for r in reports] == [1.0, 0.8, 0.6]  # type: ignore[union-attr]
    rr = summarize_repeats(reports, k=3, threshold=1.0)
    assert rr.trace_metrics == {"efficiency": {"mean": 0.8, "n": 3}}


def test_e06_a_zero_reference_is_a_validation_error_naming_the_field() -> None:
    with pytest.raises(ModelValidationError, match="Expect.reference_steps"):
        Expect(reference_steps=0)


# ---- recovery ---------------------------------------------------------------------------------


def test_r01_an_error_followed_by_a_success_at_distance_one_is_recovered() -> None:
    run = run_of(step(1, "search", error="boom"), step(2, "search", {}))
    got = only(evaluate(run, window(2)), "recovery")
    assert got.value == 1.0


def test_r02_a_success_beyond_the_window_does_not_recover() -> None:
    run = run_of(
        step(1, "search", error="boom"), step(2, "fetch"), step(3, "fetch"), step(4, "search")
    )  # distance 3, window 2
    assert only(evaluate(run, window(2)), "recovery").value == 0.0


def test_r03_a_success_with_another_name_does_not_recover() -> None:
    run = run_of(step(1, "search", error="boom"), step(2, "fetch"))
    assert only(evaluate(run, window(2)), "recovery").value == 0.0


def test_r04_no_errors_means_not_applicable() -> None:
    got = only(evaluate(steps_run(2, "search"), window(2)), "recovery")
    assert got.status == "skipped" and got.reason_code == "not_applicable"
    rr = summarize_repeats([evaluate(steps_run(2, "search"), window(2))], k=1, threshold=1.0)
    # Recovery contributes nothing; wasted calls still applied (0 wasted of 2), so it is reported.
    assert rr.trace_metrics is not None and "recovery" not in rr.trace_metrics


def test_r05_two_errors_one_recovered_gives_one_half() -> None:
    run = run_of(step(1, "search", error="boom"), step(2, "search"), step(3, "fetch", error="boom"))
    got = only(evaluate(run, window(2)), "recovery")
    assert got.value == pytest.approx(0.5)
    assert got.details["errors"] == 2 and got.details["recovered"] == 1


# ---- wasted calls -----------------------------------------------------------------------------


def test_w01_six_calls_with_one_wasted_error_is_one_sixth() -> None:
    run = run_of(
        step(1, "search", error="boom"),
        step(2, "search"),  # recovers call 1
        step(3, "fetch", error="boom"),  # never recovered
        step(4, "lookup"),
        step(5, "lookup"),
        step(6, "lookup"),
    )
    got = only(evaluate(run, window(2)), "wasted_calls")
    assert got.value == pytest.approx(1 / 6, abs=1e-6)
    assert got.details["calls"] == 6 and got.details["wasted"] == 1


def test_w02_without_loops_there_is_no_window_so_no_check() -> None:
    run = run_of(step(1, "search", error="boom"))
    report = evaluate(run, Expect(reference_steps=1))
    assert report.check("wasted_calls") is None
    assert report.check("recovery") is None


def test_aggregates_recovery_rate_and_wasted_ratio_over_repeats() -> None:
    all_recovered = run_of(step(1, "search", error="boom"), step(2, "search"))
    not_recovered = run_of(step(1, "search", error="boom"))
    reports = [evaluate(all_recovered, window(2)), evaluate(not_recovered, window(2))]
    rr = summarize_repeats(reports, k=2, threshold=1.0)
    assert rr.trace_metrics is not None
    assert rr.trace_metrics["recovery"] == {"rate": 0.5, "n": 2}
    assert rr.trace_metrics["wasted_calls"] == {"ratio": 0.5, "n": 2}  # (0 + 1) / 2
    back = type(rr).from_dict(rr.to_dict())
    assert back.trace_metrics == rr.trace_metrics
