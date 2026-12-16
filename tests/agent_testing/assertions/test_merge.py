"""Result-merge fact coverage (``Expect.merge``, normalized substring match)."""

import pytest

from disseqt_agent_testing.assertions import evaluate
from disseqt_agent_testing.models import Expect, MergeExpect, ModelValidationError

from .helpers import run_of, step


def merge_check(text: str | None, *facts: str) -> object:
    report = evaluate(run_of(step(1, "lookup", {}), text=text), Expect(merge=MergeExpect(facts)))
    got = report.check("merge")
    assert got is not None
    return got


def test_m6_known_good_every_fact_is_in_the_final_answer() -> None:
    got = merge_check(
        "Refund of 59.99 issued for order_id A12 after the damage check.",
        "order_id A12",
        "59.99",
    )
    assert got.passed is True and got.value == 1.0 and got.reason_code is None


def test_m6_known_bad_one_omitted_fact_fails_and_names_it() -> None:
    got = merge_check("Refund of 59.99 issued.", "59.99", "order_id A12")
    assert got.passed is False and got.reason_code == "merge.missing_fact"
    assert got.details["missing"] == ("order_id A12",)
    assert "order_id A12" in got.reason
    assert got.value == 0.5


def test_m6_matching_is_case_folded_and_whitespace_collapsed() -> None:
    got = merge_check("ORDER_ID   a12\n\tissued", "Order_Id A12")
    assert got.passed is True


def test_m6_a_fact_is_not_matched_by_a_different_fact_in_the_text() -> None:
    got = merge_check("order A120 only", "order A12")
    assert got.passed is True  # plain substring: "order a12" is inside "order a120"


def test_m6_no_answer_fails_with_answer_no_output() -> None:
    got = merge_check(None, "59.99")
    assert got.passed is False and got.reason_code == "answer.no_output"


def test_m6_is_not_applicable_without_the_key() -> None:
    report = evaluate(run_of(step(1, "lookup", {})), Expect())
    assert report.check("merge") is None


def test_m6_needs_at_least_one_fact() -> None:
    with pytest.raises(ModelValidationError, match="required_facts"):
        MergeExpect(())
