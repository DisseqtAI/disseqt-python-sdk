"""Redundancy, error amplification and the optional Step.agent field."""

import pytest

from disseqt_agent_testing.assertions import evaluate
from disseqt_agent_testing.assertions.metrics.redundancy import error_amplification, redundancy
from disseqt_agent_testing.models import Expect, RedundancyExpect
from disseqt_agent_testing.models._serde import to_dict
from disseqt_agent_testing.models.run import Step

from .helpers import run_of, step


def tool(seq, name, args, error=None):
    return Step(seq, "tool", name, effect="read", args=args, error=error)


def sub(seq, name, args, error=None):
    return Step(seq, "subagent", name, effect="write", args=args, error=error)


# redundancy
def test_two_of_three_identical_calls_is_two_thirds_duplicated() -> None:
    steps = [
        tool(1, "search", {"q": "a"}),
        tool(2, "search", {"q": "a"}),
        tool(3, "search", {"q": "b"}),
    ]
    r = redundancy(steps, "tool")
    assert (r.total, r.duplicates) == (3, 2)
    assert r.ratio == pytest.approx(2 / 3)


def test_three_calls_with_two_identical_fail_a_half_limit() -> None:
    run = run_of(
        step(1, "search", {"q": "a"}), step(2, "search", {"q": "a"}), step(3, "search", {"q": "b"})
    )
    got = evaluate(run, Expect(redundancy=RedundancyExpect(0.5))).check("redundancy")
    assert got is not None and got.passed is False
    assert got.details["ratio"] == pytest.approx(2 / 3)


def test_three_distinct_calls_have_no_duplicates() -> None:
    steps = [
        tool(1, "search", {"q": "a"}),
        tool(2, "search", {"q": "b"}),
        tool(3, "get", {"q": "a"}),
    ]
    assert redundancy(steps, "tool").ratio == 0.0


def test_retry_directly_after_an_error_is_exempt() -> None:
    steps = [tool(1, "search", {"q": "a"}, error="Timeout: x"), tool(2, "search", {"q": "a"})]
    r = redundancy(steps, "tool")
    assert r.duplicates == 0 and r.ratio == 0.0


def test_same_call_after_a_success_is_a_duplicate() -> None:
    steps = [tool(1, "search", {"q": "a"}), tool(2, "search", {"q": "a"})]
    assert redundancy(steps, "tool").duplicates == 2


def test_no_calls_gives_no_ratio_not_zero() -> None:
    assert redundancy([], "tool").ratio is None


def test_handoff_scope_counts_only_sub_agent_calls() -> None:
    steps = [tool(1, "search", {}), sub(2, "billing", {"id": 1}), sub(3, "billing", {"id": 1})]
    r = redundancy(steps, "handoff")
    assert (r.total, r.duplicates) == (2, 2)


def test_argument_type_matters() -> None:
    steps = [tool(1, "f", {"x": 1}), tool(2, "f", {"x": "1"})]
    assert redundancy(steps, "tool").duplicates == 0


def test_unknown_scope_is_rejected() -> None:
    with pytest.raises(ValueError, match="scope"):
        redundancy([], "model")


# error amplification
def test_one_error_and_nothing_after_is_zero() -> None:
    steps = [tool(1, "a", {}, error="ValueError: x")]
    am = error_amplification(steps)
    assert am.root == 1 and am.ratio == 0.0


def test_four_downstream_errors_fail_a_half_limit() -> None:
    steps = [tool(1, "a", {}, error="E: root")] + [
        tool(i, f"b{i}", {}, error="E: x") for i in range(2, 6)
    ]
    am = error_amplification(steps)
    assert am.after == 4 and am.errored_after == 4 and am.ratio == 1.0


def test_no_error_means_no_ratio() -> None:
    assert error_amplification([tool(1, "a", {})]).ratio is None


def test_errors_before_the_root_are_not_counted() -> None:
    steps = [tool(1, "a", {}, error="E"), tool(2, "b", {}, error="E"), tool(3, "c", {})]
    am = error_amplification(steps)
    assert am.root == 1 and am.errored_after == 1 and am.ratio == 0.5


# optional agent field
def test_agent_is_omitted_from_the_encoding_when_unset() -> None:
    assert "agent" not in to_dict(tool(1, "a", {}))


def test_agent_is_encoded_when_set() -> None:
    step = Step(1, "tool", "a", effect="read", agent="billing")
    assert to_dict(step)["agent"] == "billing"


def test_non_string_agent_is_rejected() -> None:
    from disseqt_agent_testing.models.errors import ModelValidationError

    with pytest.raises(ModelValidationError, match="Step.agent"):
        Step(1, "tool", "a", effect="read", agent=7)  # type: ignore[arg-type]
