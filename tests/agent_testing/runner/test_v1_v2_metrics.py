"""Case labels, error classes, the denominator policy, percentile and latency gates, and
per-run token totals."""

import pytest

from disseqt_agent_testing.assertions.report import DecisionReport, RepeatReport
from disseqt_agent_testing.models.run import Step, Usage
from disseqt_agent_testing.runner.classify import AGENT, PROVIDER, UNKNOWN, classify_error
from disseqt_agent_testing.runner.cost import handoff_tokens, run_tokens, tokens_per_success
from disseqt_agent_testing.runner.models import RepeatRecord
from disseqt_agent_testing.runner.stats import (
    gate_call_latency_ms,
    gate_latency,
    nearest_rank,
    p95_interval,
)
from disseqt_agent_testing.runner.summarize import summarize_repeats


def report(outcome: str) -> DecisionReport:
    return DecisionReport(
        "c", outcome, harness={"status": "finished", "violations": []},
        decisions=({"turn": 0, "label": "call"},), checks=(),
    )  # fmt: skip


def rr_of(outcomes, statuses=None, kinds=None, k=2, threshold=1.0) -> RepeatReport:
    reports = [report(o) if o is not None else None for o in outcomes]
    return summarize_repeats(
        reports, k=k, threshold=threshold, run_statuses=statuses, error_kinds=kinds
    )


# R1: labels and the denominator
def test_r1_all_pass_label_and_pass_hat_k() -> None:
    rr = rr_of(["passed"] * 3, k=2)
    assert rr.case_label == "all_pass" and rr.pass_hat_k == 1.0


def test_r1_mixed_label_and_fraction() -> None:
    rr = rr_of(["passed", "passed", "failed"], k=2)
    assert rr.case_label == "mixed"
    assert rr.pass_hat_k == pytest.approx(1 / 3)


def test_r1_fewer_decided_than_k_is_none_not_one() -> None:
    rr = rr_of(["passed", None, None], k=2)
    assert rr.pass_hat_k is None and rr.case_label == "all_pass"


# R2: classification
def test_r2_sdk_rate_limit_is_provider() -> None:
    assert classify_error("RateLimitError", "429 slow down") == PROVIDER


def test_r2_agent_value_error_is_agent() -> None:
    assert classify_error("ValueError", "bad input") == AGENT


def test_r2_unknown_type_is_not_silently_provider() -> None:
    assert classify_error(None, "something") == UNKNOWN
    assert (
        classify_error("WeirdError", "rate limit exceeded") == AGENT
    )  # message alone is not enough


def test_r2_generic_http_only_counts_as_provider_with_a_provider_status() -> None:
    assert classify_error("HTTPError", "503 Service Unavailable") == PROVIDER
    assert classify_error("HTTPError", "404 Not Found") == AGENT


# D5: denominator policy
def test_d5_timed_out_repeat_lowers_pass_hat_k() -> None:
    rr = rr_of(
        ["passed", "passed", "incomplete"], statuses=["finished", "finished", "timed_out"], k=2
    )
    assert rr.n_failed == 1 and rr.pass_hat_k == pytest.approx(1 / 3)
    assert rr.case_label == "mixed"


def test_d5_crash_and_abort_count_as_failures() -> None:
    rr = rr_of(
        ["passed", "incomplete", "incomplete"],
        statuses=["finished", "crashed", "aborted"], k=2,
    )  # fmt: skip
    assert rr.n_failed == 2


def test_d5_provider_error_is_excluded_and_reported() -> None:
    rr = rr_of(
        ["passed", "passed", "incomplete"],
        statuses=["finished", "finished", "crashed"], kinds=[None, None, PROVIDER], k=2,
    )  # fmt: skip
    assert rr.n_excluded_provider == 1 and rr.n_failed == 0
    assert rr.pass_hat_k == 1.0  # decided repeats only: the excluded one is undecided


def test_d5_setup_failed_and_cancelled_are_excluded_as_harness() -> None:
    rr = rr_of(
        ["passed", "incomplete", "incomplete"],
        statuses=["finished", "setup_failed", "cancelled"], k=2,
    )  # fmt: skip
    assert rr.n_excluded_harness == 2 and rr.n_failed == 0
    assert rr.outcome == "incomplete"


def test_d5_exclusions_are_serialized_only_when_non_zero() -> None:
    plain = rr_of(["passed", "passed"], k=2).to_dict()
    assert "n_excluded_provider" not in plain
    ex = rr_of(
        ["passed", "incomplete"], statuses=["finished", "crashed"], kinds=[None, PROVIDER], k=2
    )
    data = ex.to_dict()
    assert data["n_excluded_provider"] == 1
    assert RepeatReport.from_dict(data).n_excluded_provider == 1


def test_d5_repeat_record_carries_error_kind_round_trip() -> None:
    rec = RepeatRecord(0, 1, "failed", run_status="crashed", error_kind=PROVIDER)
    assert RepeatRecord.from_dict(rec.to_dict()).error_kind == PROVIDER
    plain = RepeatRecord(0, 1, "passed", run_status="finished")
    assert "error_kind" not in plain.to_dict()


# S1: percentiles
def test_s1_n20_p95_is_the_19th_order_statistic() -> None:
    assert nearest_rank([float(v) for v in range(1, 21)], 0.95) == 19.0


def test_s1_interval_unavailable_below_59() -> None:
    assert p95_interval([1.0] * 58) is None
    assert p95_interval([1.0] * 59) == (1.0, 1.0)


def test_s1_empty_sample_has_no_percentile() -> None:
    assert nearest_rank([], 0.95) is None


# S3: gate policy
def test_s3_at_58_runs_the_p95_is_informational_and_max_is_gated() -> None:
    values = [1.0] * 57 + [9.0]  # n = 58; p95 is 1.0, max is 9.0
    gate = gate_latency(values, 5.0)
    assert gate.basis == "max_per_run" and gate.status == "fail"
    assert gate.p95 == 1.0  # shown, but never the reason for the verdict


def test_s3_at_59_the_p95_is_gated() -> None:
    values = [1.0] * 59
    assert gate_latency(values, 5.0).basis == "p95"
    assert gate_latency([1.0] * 58 + [9.0] * 1, 5.0).status == "pass"  # the tail is below p95


# S2: per-call latency, finished runs only
def test_s2_a_slow_call_fails_a_one_second_gate() -> None:
    assert gate_call_latency_ms(2000, 1000, "finished") == "fail"
    assert gate_call_latency_ms(2000, 3000, "finished") == "pass"


def test_s2_timed_out_run_is_never_gated_as_a_pass() -> None:
    assert gate_call_latency_ms(2000, 3000, "timed_out") == "not_gated"


# C1 and C3: token totals (counts only)
def _model(tokens: int | None, seq: int = 1, agent: str | None = None) -> Step:
    usage = None if tokens is None else Usage(input_tokens=tokens, output_tokens=0)
    return Step(seq, "model", "m", usage=usage, agent=agent)


def test_c1_unknown_call_makes_the_total_unknown_not_zero() -> None:
    summary = run_tokens([_model(100, 1), _model(None, 2)])
    assert summary.total is None
    assert summary.types["input"].total is None
    assert summary.types["input"].known_calls == 1 and summary.types["input"].unknown_calls == 1


def test_c1_summed_counts_per_token_type() -> None:
    steps = [
        Step(1, "model", "m", usage=Usage(input_tokens=100, output_tokens=10, cache_read_tokens=5)),
        Step(
            2, "model", "m", usage=Usage(input_tokens=200, output_tokens=20, cache_read_tokens=None)
        ),
    ]
    summary = run_tokens(steps)
    assert summary.types["input"].total == 300 and summary.types["output"].total == 30
    assert summary.total == 330
    assert summary.types["cache_read"].total is None  # one call did not report it
    assert summary.types["cache_read"].known_calls == 1
    assert (
        summary.types["reasoning"].total is None and summary.types["reasoning"].unknown_calls == 2
    )


def test_c3_tokens_per_success_counts_failed_trials() -> None:
    assert tokens_per_success([100, 300], [False, True]) == pytest.approx(400.0)


def test_c3_no_success_is_none() -> None:
    assert tokens_per_success([100, 300], [False, False]) is None


def test_c3_unknown_trial_total_is_none() -> None:
    assert tokens_per_success([None, 300], [True, True]) is None


def test_m8_per_handoff_tokens_are_attributed_by_agent_and_labelled() -> None:
    steps = (
        _model(100, 1),  # supervisor
        _model(300, 2, "planner"),
        _model(200, 3, "planner"),
        _model(50, 4, "writer"),
        _model(None, 5, "writer"),
    )
    result = handoff_tokens(steps)
    assert result["label"] == "our_attribution"
    assert result["per_agent"]["planner"]["tokens"] == 500
    assert result["per_agent"]["writer"]["tokens"] is None  # unknown call: no partial sum
    assert result["unattributed"]["tokens"] == 100
