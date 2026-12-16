"""The loop rule as shipped. "More than N" with N = 3 flags the 4th
identical call. Tests only; no production change."""

from typing import Any

from disseqt_agent_testing.assertions import evaluate
from disseqt_agent_testing.models import Expect, LoopExpect

from .helpers import run_of, step


def _loops_report(run: Any, expect: Expect) -> Any:
    report = evaluate(run, expect)
    return report.check("loops")


def _findings(run: Any, expect: Expect) -> list[dict[str, Any]]:
    got = _loops_report(run, expect)
    assert got is not None
    return list(got.details["findings"])


def _same_calls(count: int, name: str = "search", args: dict[str, Any] | None = None) -> Any:
    return run_of(*(step(i + 1, name, args or {"q": "x"}) for i in range(count)))


def _codes(findings: list[dict[str, Any]]) -> list[str]:
    return [f["code"] for f in findings]


def test_d01_three_identical_calls_are_allowed_by_the_identical_rule() -> None:
    findings = _findings(_same_calls(3), Expect(loops=LoopExpect()))
    assert "loop.identical" not in _codes(findings)


def test_d02_the_fourth_identical_call_is_flagged_with_count_and_limit() -> None:
    run = _same_calls(4)
    got = _loops_report(run, Expect(loops=LoopExpect()))
    assert got is not None and got.passed is False
    assert got.reason_code == "loop.identical"
    identical = [f for f in got.details["findings"] if f["code"] == "loop.identical"]
    assert identical == [{"code": "loop.identical", "name": "search", "count": 4, "limit": 3}]


def test_d03_same_name_different_args_is_not_a_loop_under_the_default_key() -> None:
    run = run_of(*(step(i + 1, "search", {"q": f"term-{i}"}) for i in range(4)))
    findings = _findings(run, Expect(loops=LoopExpect()))
    assert "loop.identical" not in _codes(findings)


def test_d04_no_loops_expectation_means_no_loop_finding() -> None:
    report = evaluate(_same_calls(10), Expect())
    assert report.check("loops") is None  # the metric is not applicable, so it is not planned


def test_d05_an_explicit_limit_of_five_flags_the_sixth_call_not_the_fifth() -> None:
    expect = Expect(loops=LoopExpect(max_identical_calls=5, max_consecutive_identical=None))
    assert "loop.identical" not in _codes(_findings(_same_calls(5), expect))
    flagged = _findings(_same_calls(6), expect)
    assert _codes(flagged) == ["loop.identical"]
    assert flagged[0]["count"] == 6 and flagged[0]["limit"] == 5


def test_d06_an_identical_retry_after_an_error_is_not_counted_as_a_loop() -> None:
    run = run_of(step(1, "search", {"q": "x"}, error="boom"), step(2, "search", {"q": "x"}))
    expect = Expect(loops=LoopExpect(max_identical_calls=1, max_consecutive_identical=1,
                                     max_retries_after_error=2))  # fmt: skip
    assert "loop.identical" not in _codes(_findings(run, expect))
    # The same run with the retry exemption switched off is a loop: the proof the exemption acts.
    no_exemption = Expect(loops=LoopExpect(max_identical_calls=1, max_consecutive_identical=1,
                                           max_retries_after_error=0))  # fmt: skip
    assert "loop.identical" in _codes(_findings(run, no_exemption))
