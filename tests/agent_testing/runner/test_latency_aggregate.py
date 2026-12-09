"""The suite latency block and the p95 gate policy (below 59 runs, the maximum is gated)."""

from disseqt_agent_testing.runner import SuiteConfig, run_suite
from disseqt_agent_testing.runner.models import Aggregate
from disseqt_agent_testing.runner.stats import latency_block

from .._support.runner_agents import make_good_agent, refund_case


def test_s3_t1_at_n_58_the_gate_is_the_per_run_maximum_and_p95_is_informational() -> None:
    within = [0.5] * 58
    block = latency_block(within, 1.0)
    assert block is not None
    assert block["n"] == 58 and block["basis"] == "max_per_run"
    assert block["status"] == "pass" and block["p95_s"] == 0.5  # p95 shown, not the gate
    # One run over the limit at n = 58: the maximum gates it, so the suite fails.
    outlier = [0.5] * 57 + [1.5]
    failed = latency_block(outlier, 1.0)
    assert failed is not None and failed["basis"] == "max_per_run" and failed["status"] == "fail"


def test_s3_t1_the_same_outlier_is_tolerated_by_the_p95_gate_from_59_runs() -> None:
    # At n = 59 the 95th percentile is the 57th of 59 values, so one outlier does not move it.
    block = latency_block([0.5] * 58 + [1.5], 1.0)
    assert block is not None
    assert block["basis"] == "p95" and block["n"] == 59
    assert block["status"] == "pass" and block["p95_s"] == 0.5
    assert block["p95_interval_s"] == [0.5, 1.5]


def test_no_limit_means_informational_only() -> None:
    block = latency_block([0.2, 0.4], None)
    assert block is not None and block["status"] == "not_gated" and "limit_s" not in block
    assert latency_block([], 1.0) is None


def test_the_suite_block_is_present_for_finished_runs_and_absent_without_them() -> None:
    case = refund_case("lat", repeats=3)
    result = run_suite([case], agent_factory=make_good_agent, config=SuiteConfig())
    assert result.aggregate.latency is not None
    assert result.aggregate.latency["n"] == 3
    assert result.aggregate.latency["basis"] == "max_per_run"
    assert "latency" not in run_suite([], agent_factory=make_good_agent).to_dict()["aggregate"]


def test_the_latency_block_round_trips() -> None:
    agg = Aggregate(latency=latency_block([0.5] * 3, 1.0))
    assert Aggregate.from_dict(agg.to_dict()).latency == agg.latency
