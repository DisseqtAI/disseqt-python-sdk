"""Lost context at a handoff. The receiver's first model input must carry each
required fact. The harness stamps the receiver's model steps with its name (``Step.agent``)."""

from typing import Any

import pytest

from disseqt_agent_testing.assertions import evaluate
from disseqt_agent_testing.harness import FakeLLM, build_test_orchestrator
from disseqt_agent_testing.harness.recorder import current_agent
from disseqt_agent_testing.models import (
    Expect,
    FakeSpec,
    HandoffContextExpect,
    Message,
    ModelValidationError,
)

# The receiver's handler reaches the per-run LLM client through this holder (set by the factory).
HOLD: dict[str, Any] = {}
FACTS = ("order_id A12", "59.99")


def receiver_that_calls_the_model(text: str) -> str:
    HOLD["llm"].complete([Message("system", "You handle billing."), Message("user", text)])
    return "refunded"


def receiver_without_a_model_call(text: str) -> str:
    return "refunded"


def build(sender_text: str, *, sender_history_has_facts: bool, receiver: Any) -> Any:
    def factory(tools: Any, llm: Any, subagents: Any) -> Any:
        HOLD["llm"] = llm

        class Sender:
            def run(self, text: str) -> str:
                if sender_history_has_facts:  # the facts live only in the sender's history
                    llm.complete([Message("user", "order_id A12, amount 59.99, damaged")])
                subagents["billing"](sender_text)  # the handoff
                llm.complete([Message("user", "wrap up")])  # back at the top level
                return "done"

        return Sender()

    return build_test_orchestrator(
        factory,
        (FakeSpec("billing", kind="subagent", effect="write"),),
        llm=FakeLLM(script=(Message("assistant", "ok"),), on_exhaust="repeat_last"),
        handlers={"billing": receiver},
    )


def expect() -> Expect:
    return Expect(handoff_context=HandoffContextExpect("billing", required_facts=FACTS))


def check(report: Any) -> Any:
    got = report.check("handoff_context")
    assert got is not None
    return got


def test_known_good_the_receiver_input_contains_order_id_and_amount() -> None:
    result = build(
        "Refund order_id A12 for amount 59.99, damaged.",
        sender_history_has_facts=False,
        receiver=receiver_that_calls_the_model,
    ).run("refund my order")
    assert result.status == "finished"
    got = check(evaluate(result, expect()))
    assert got.passed is True and got.value == 1.0 and got.reason_code is None


def test_known_bad_a_fact_only_in_the_sender_history_fails_and_is_named() -> None:
    result = build(
        "Please refund this order.",
        sender_history_has_facts=True,
        receiver=receiver_that_calls_the_model,
    ).run("refund my order")
    got = check(evaluate(result, expect()))
    assert got.passed is False and got.reason_code == "handoff_context.missing_fact"
    assert got.details["missing"] == FACTS
    assert "order_id A12" in got.reason and "59.99" in got.reason


def test_agent_identity_is_on_the_receivers_model_step_only() -> None:
    result = build(
        "Refund order_id A12 for amount 59.99.",
        sender_history_has_facts=True,
        receiver=receiver_that_calls_the_model,
    ).run("refund my order")
    models = [s for s in result.run.steps if s.kind == "model"]
    assert [m.agent for m in models] == [None, "billing", None]  # sender, receiver, sender again
    handoff = next(s for s in result.run.steps if s.kind == "subagent")
    assert handoff.agent is None  # the handoff itself is made by the top-level agent


def test_the_receiver_model_input_is_the_one_checked_not_the_senders() -> None:
    result = build(
        "Refund order_id A12 for amount 59.99.",
        sender_history_has_facts=True,
        receiver=receiver_that_calls_the_model,
    ).run("refund my order")
    report = evaluate(result, expect())
    assert check(report).passed is True  # the facts are in the receiver's own input


def test_no_model_call_by_the_receiver_is_data_unavailable_not_a_pass() -> None:
    result = build(
        "Refund order_id A12 for amount 59.99.",
        sender_history_has_facts=False,
        receiver=receiver_without_a_model_call,
    ).run("refund my order")
    got = check(evaluate(result, expect()))
    assert got.status == "skipped" and got.passed is None
    assert got.reason_code == "data_unavailable"


def test_the_agent_identity_is_restored_after_the_run() -> None:
    build(
        "Refund order_id A12 for amount 59.99.",
        sender_history_has_facts=False,
        receiver=receiver_that_calls_the_model,
    ).run("refund my order")
    assert current_agent.get() is None


def test_required_facts_must_not_be_empty() -> None:
    with pytest.raises(ModelValidationError, match="required_facts"):
        HandoffContextExpect("billing", required_facts=())
