"""``redundancy`` and ``error_amplification`` wired into ``Expect``."""

import pytest

from disseqt_agent_testing.assertions import evaluate
from disseqt_agent_testing.assertions.metrics.registry import list_metrics
from disseqt_agent_testing.models import (
    ErrorAmpExpect,
    Expect,
    ModelValidationError,
    RedundancyExpect,
)

from .helpers import run_of, step


def only(report: object, name: str) -> object:
    got = report.check(name)  # type: ignore[attr-defined]
    assert got is not None, name
    return got


def tool_run(*names_and_args: tuple[str, dict]) -> object:
    return run_of(*(step(i + 1, n, a) for i, (n, a) in enumerate(names_and_args)))


# ---- redundancy --------------------------------------------------------------------------


def test_m3_known_bad_three_identical_calls_fail_at_half() -> None:
    run = tool_run(("search", {"q": "a"}), ("search", {"q": "a"}), ("search", {"q": "a"}))
    report = evaluate(run, Expect(redundancy=RedundancyExpect(0.5)))
    got = only(report, "redundancy")
    assert got.passed is False and got.reason_code == "redundancy.exceeded"
    assert got.details["duplicates"] == 3 and got.details["total"] == 3
    assert got.value == pytest.approx(0.0, abs=1e-6)
    assert report.outcome == "failed"


def test_m3_known_good_three_distinct_calls_pass() -> None:
    run = tool_run(("search", {"q": "a"}), ("search", {"q": "b"}), ("get", {"q": "a"}))
    got = only(evaluate(run, Expect(redundancy=RedundancyExpect(0.5))), "redundancy")
    assert got.passed is True and got.value == 1.0 and got.reason_code is None


def test_m3_two_identical_of_three_is_two_thirds_and_fails_at_half() -> None:
    # Both members of the repeated (name, args) group are duplicates: A, A, B gives 2 of 3.
    run = tool_run(("search", {"q": "a"}), ("search", {"q": "a"}), ("search", {"q": "b"}))
    got = only(evaluate(run, Expect(redundancy=RedundancyExpect(0.5))), "redundancy")
    assert got.passed is False and got.reason_code == "redundancy.exceeded"
    assert got.details["duplicates"] == 2
    assert got.details["ratio"] == pytest.approx(2 / 3)
    assert got.value == pytest.approx(1 / 3)


def test_m3_a_retry_after_an_error_is_not_a_duplicate() -> None:
    run = run_of(
        step(1, "search", {"q": "a"}, error="Timeout: slow"),
        step(2, "search", {"q": "a"}),
    )
    got = only(evaluate(run, Expect(redundancy=RedundancyExpect(0.0))), "redundancy")
    assert got.passed is True and got.details["duplicates"] == 0


def test_m3_handoff_scope_counts_only_sub_agent_calls() -> None:
    run = run_of(
        step(1, "search", {"q": "a"}),
        step(2, "billing", {"id": 1}, kind="subagent"),
        step(3, "billing", {"id": 1}, kind="subagent"),
    )
    got = only(
        evaluate(run, Expect(redundancy=RedundancyExpect(0.4, scope="handoff"))), "redundancy"
    )
    assert got.passed is False and got.details["total"] == 2 and got.details["duplicates"] == 2


def test_m3_no_calls_in_scope_is_not_applicable_not_a_pass() -> None:
    got = only(evaluate(run_of(), Expect(redundancy=RedundancyExpect(0.5))), "redundancy")
    assert got.status == "skipped" and got.passed is None
    assert got.reason_code == "not_applicable"


def test_m3_is_not_applicable_without_the_key() -> None:
    assert evaluate(tool_run(("a", {}), ("a", {})), Expect()).check("redundancy") is None


def test_m3_bounds_are_validated() -> None:
    with pytest.raises(ModelValidationError, match="max_duplicate_ratio"):
        RedundancyExpect(1.5)
    with pytest.raises(ModelValidationError, match="scope"):
        RedundancyExpect(0.5, scope="model")


# ---- error amplification -----------------------------------------------------------------


def test_m7_known_good_one_error_and_nothing_after_is_ratio_zero() -> None:
    run = run_of(step(1, "lookup", {}, error="NotFound: x"), step(2, "other", {}))
    got = only(
        evaluate(run, Expect(error_amplification=ErrorAmpExpect(0.5))), "error_amplification"
    )
    assert got.passed is True and got.details["ratio"] == 0.0 and got.value == 1.0


def test_m7_known_bad_four_downstream_errors_after_one_root_fail_at_half() -> None:
    run = run_of(
        step(1, "lookup", {}, error="NotFound: x"),
        step(2, "a", {}, error="Err: a"),
        step(3, "b", {}, error="Err: b"),
        step(4, "c", {}, error="Err: c"),
        step(5, "d", {}, error="Err: d"),
    )
    got = only(
        evaluate(run, Expect(error_amplification=ErrorAmpExpect(0.5))), "error_amplification"
    )
    assert got.passed is False and got.reason_code == "error_amplification.exceeded"
    assert got.details == {**got.details, "root": 1, "after": 4, "errored_after": 4}


def test_m7_the_limit_is_inclusive() -> None:
    # two calls after the root, one of them errored: 1/2 is exactly the limit and passes
    run = run_of(
        step(1, "lookup", {}, error="E"),
        step(2, "a", {}, error="E"),
        step(3, "b", {}),
    )
    got = only(
        evaluate(run, Expect(error_amplification=ErrorAmpExpect(0.5))), "error_amplification"
    )
    assert got.passed is True and got.details["ratio"] == 0.5


def test_m7_no_error_is_not_applicable() -> None:
    run = tool_run(("a", {}), ("b", {}))
    got = only(
        evaluate(run, Expect(error_amplification=ErrorAmpExpect(0.5))), "error_amplification"
    )
    assert got.status == "skipped" and got.reason_code == "not_applicable"


def test_m7_is_not_applicable_without_the_key() -> None:
    assert evaluate(tool_run(("a", {})), Expect()).check("error_amplification") is None


def test_m7_bounds_are_validated() -> None:
    with pytest.raises(ModelValidationError, match="max_ratio"):
        ErrorAmpExpect(-0.1)


# ---- registration ---------------------------------------------------------------------------


def test_the_new_metrics_are_registered_at_version_one() -> None:
    names = {m.name: m.version for m in list_metrics()}
    assert names["redundancy"] == "1" and names["error_amplification"] == "1"
