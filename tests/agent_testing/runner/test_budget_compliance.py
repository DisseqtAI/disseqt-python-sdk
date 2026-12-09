"""Budget compliance rate per case."""

from typing import Any

from disseqt_agent_testing.assertions import evaluate
from disseqt_agent_testing.assertions.report import DecisionReport, RepeatReport
from disseqt_agent_testing.models import Expect
from disseqt_agent_testing.runner import SuiteConfig, run_suite
from disseqt_agent_testing.runner.merge import merge_repeat_results
from disseqt_agent_testing.runner.summarize import summarize_repeats

from .._support.runner_agents import refund_case, refund_expect
from ..assertions.helpers import run_of, step


def _run(n_steps: int, *, captured: bool = True) -> Any:
    steps = (step(i + 1, "search", {"q": str(i)}) for i in range(n_steps))
    return run_of(*steps, captured=captured)


def _within(n_steps: int = 2) -> DecisionReport:
    """A decided, passing repeat whose budget ``max_steps=5`` is ok."""
    return evaluate(_run(n_steps), Expect(max_steps=5))


def _exceeded() -> DecisionReport:
    """A decided, failing repeat: 2 steps against ``max_steps=1`` is ``budget.exceeded``."""
    return evaluate(_run(2), Expect(max_steps=1))


def _unmeasured() -> DecisionReport:
    """Budget ``max_llm_calls`` with no captured model calls: skipped, data_unavailable."""
    return evaluate(_run(2, captured=False), Expect(max_llm_calls=1))


def test_b01_all_decided_and_within_budget() -> None:
    rr = summarize_repeats([_within(), _within(1), _within(3)], k=1, threshold=1.0)
    assert rr.budget_compliance == {"rate": 1.0, "n_measured": 3, "n_unmeasured": 0}


def test_b02_one_repeat_over_budget_gives_two_thirds() -> None:
    rr = summarize_repeats([_within(), _exceeded(), _within()], k=1, threshold=1.0)
    assert rr.budget_compliance == {"rate": 0.666667, "n_measured": 3, "n_unmeasured": 0}


def test_b03_a_skipped_budget_is_unmeasured_not_compliant() -> None:
    rr = summarize_repeats([_within(), _within(), _unmeasured()], k=1, threshold=1.0)
    assert rr.budget_compliance == {"rate": 1.0, "n_measured": 2, "n_unmeasured": 1}
    assert _unmeasured().check("budgets") is not None  # the skip really is in the report
    skipped = list(_unmeasured().check("budgets").components)  # type: ignore[union-attr]
    assert skipped[0].status == "skipped" and skipped[0].reason_code == "data_unavailable"


def test_b04_no_budget_expectation_omits_the_key() -> None:
    no_budget = [evaluate(_run(2), Expect()), evaluate(_run(3), Expect())]
    rr = summarize_repeats(no_budget, k=1, threshold=1.0)
    assert rr.budget_compliance is None
    assert "budget_compliance" not in rr.to_dict()


def test_b05_the_merge_path_gives_the_same_numbers() -> None:
    def agent_factory(tools: Any) -> Any:
        from disseqt_agent_testing.runner import current_repeat

        def agent(text: str) -> str:
            ctx = current_repeat()
            assert ctx is not None
            order = tools["get_order"](order_id="A12")
            # Repeat 1 makes two extra reads: over the max_tool_calls=2 budget.
            extra = 2 if ctx.index == 1 else 0
            for _ in range(extra):
                tools["get_order"](order_id="A12")
            tools["issue_refund"](order_id=order["order_id"], amount=order["total"])
            return "Refunded."

        return agent

    expect = refund_expect()
    import dataclasses

    case = dataclasses.replace(refund_case("b05", repeats=3), expect=dataclasses.replace(
        expect, max_tool_calls=2))  # fmt: skip
    whole = run_suite([case], agent_factory=agent_factory).cases[0]
    cfg = lambda i: SuiteConfig(only_repeat=i, keep_reports="all")  # noqa: E731
    parts = [
        run_suite([case], agent_factory=agent_factory, config=cfg(i)).cases[0] for i in range(3)
    ]
    merged = merge_repeat_results(parts)
    want = {"rate": 0.666667, "n_measured": 3, "n_unmeasured": 0}
    assert whole.repeat_report is not None and whole.repeat_report.budget_compliance == want
    assert merged.repeat_report is not None
    assert merged.repeat_report.budget_compliance == want
    assert merged.repeat_report.to_dict() == whole.repeat_report.to_dict()


def test_b07_round_trip_with_the_field_present() -> None:
    rr = summarize_repeats([_within(), _exceeded(), _unmeasured()], k=1, threshold=1.0)
    assert rr.budget_compliance is not None
    data = rr.to_dict()
    assert data["budget_compliance"] == {"rate": 0.5, "n_measured": 2, "n_unmeasured": 1}
    back = RepeatReport.from_dict(data)
    # Full object equality is not used: the pre-existing wilson_95 is rounded on serialization.
    assert back.budget_compliance == rr.budget_compliance
    assert back.to_dict() == data
