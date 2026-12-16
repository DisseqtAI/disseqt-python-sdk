"""The suite-level pass^k interval and its aggregate key."""

from disseqt_agent_testing.runner import SuiteConfig, run_suite
from disseqt_agent_testing.runner.engine import _suite_ci
from disseqt_agent_testing.runner.models import Aggregate
from disseqt_agent_testing.runner.stats import pass_hat_k, suite_pass_hat_k_ci

from .._support.runner_agents import make_good_agent, refund_case


def test_c03_all_tasks_all_pass_gives_one_everywhere() -> None:
    ci = suite_pass_hat_k_ci([(3, 3), (2, 2)], k=2)
    assert ci is not None
    assert (ci["point"], ci["lo"], ci["hi"]) == (1.0, 1.0, 1.0)
    assert ci["n_tasks"] == 2 and ci["n_tasks_used"] == 2


def test_c04_one_task_below_k_is_excluded_and_counted_out() -> None:
    ci = suite_pass_hat_k_ci([(2, 3), (1, 1)], k=2)
    assert ci is not None
    assert ci["n_tasks"] == 2 and ci["n_tasks_used"] == 1
    assert ci["point"] == round(pass_hat_k(2, 3, 2) or 0.0, 4)


def test_c05_every_task_below_k_gives_none_and_the_key_is_omitted() -> None:
    assert suite_pass_hat_k_ci([(1, 1), (0, 1)], k=2) is None
    assert _suite_ci([]) is None
    assert "pass_hat_k_ci" not in Aggregate().to_dict()


def test_c05_the_aggregate_key_is_present_only_when_a_task_has_d_at_least_k() -> None:
    case = refund_case("ci_case", repeats=3)
    result = run_suite([case], agent_factory=make_good_agent, config=SuiteConfig())
    data = result.to_dict()["aggregate"]
    assert data["pass_hat_k_ci"]["k"] == 3
    assert data["pass_hat_k_ci"]["n_tasks"] == 1 and data["pass_hat_k_ci"]["n_tasks_used"] == 1
    assert data["pass_hat_k_ci"]["point"] == 1.0
    empty = run_suite([], agent_factory=make_good_agent)
    assert "pass_hat_k_ci" not in empty.to_dict()["aggregate"]


def test_the_aggregate_round_trips_with_the_interval() -> None:
    agg = Aggregate(1.0, 1.0, (), (), (), pass_hat_k_ci={"k": 2, "point": 1.0, "lo": 1.0,
                                                          "hi": 1.0, "n_tasks": 1, "n_tasks_used": 1})  # fmt: skip
    assert Aggregate.from_dict(agg.to_dict()) == agg
