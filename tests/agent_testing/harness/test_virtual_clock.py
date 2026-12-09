"""Scripted latency on a virtual clock gates model calls."""

from typing import Any

from disseqt_agent_testing.assertions import evaluate
from disseqt_agent_testing.harness import FakeLLM, build_test_orchestrator
from disseqt_agent_testing.harness.clock import VirtualClock
from disseqt_agent_testing.harness.fake_llm import FakeReply
from disseqt_agent_testing.models import Expect, Message
from disseqt_agent_testing.runner.stats import gate_call_latency_ms

from .._support.refund_agent import FAKES
from ..assertions.helpers import result_of, run_of, step


def one_call_agent(tools: Any, llm: Any) -> Any:
    class Agent:
        def run(self, text: str) -> str:
            llm.complete([Message("user", text)])
            return "done"

    return Agent()


def slow_run(latency_s: float) -> Any:
    llm = FakeLLM(script=(FakeReply(Message("assistant", "ok"), latency_s=latency_s),))
    clock = VirtualClock()
    return build_test_orchestrator(one_call_agent, FAKES, llm=llm, clock=clock).run("hi")


def call_check(report: Any) -> Any:
    got = report.check("budgets")
    return next(c for c in got.components if c.name == "budgets.max_call_latency_s")


def test_s2_t1_a_scripted_two_second_call_fails_a_one_second_gate() -> None:
    result = slow_run(2.0)
    assert result.status == "finished"
    model = [s for s in result.run.steps if s.kind == "model"]
    assert model[0].duration_ms == 2000.0  # the virtual clock, not the scheduler
    report = evaluate(result, Expect(max_call_latency_s=1.0))
    component = call_check(report)
    assert component.passed is False and component.reason_code == "budget.exceeded"
    assert report.outcome == "failed"


def test_s2_t2_the_same_call_passes_a_three_second_gate() -> None:
    result = slow_run(2.0)
    report = evaluate(result, Expect(max_call_latency_s=3.0))
    component = call_check(report)
    assert component.status == "ok" and component.passed is True


def test_s2_t3_a_timed_out_run_is_never_gated_as_a_pass() -> None:
    slow = step(1, "llm", kind="model", duration_ms=2000.0)
    assert gate_call_latency_ms(2000.0, 3000.0, "timed_out") == "not_gated"
    report = evaluate(result_of(run_of(slow), status="timed_out"), Expect(max_call_latency_s=3.0))
    assert report.outcome != "passed"
    budgets = report.check("budgets")  # blocked by the run status: skipped, never a pass
    assert budgets is not None and budgets.status == "skipped"


def test_s2_fake_tool_latency_is_not_used_for_the_gate() -> None:
    # A slow tool (wall-clock sleep in a real fake) must not fail the model-call gate.
    tool = step(1, "get_order", kind="tool", duration_ms=5000.0)
    model = step(2, "llm", kind="model", duration_ms=10.0)
    report = evaluate(result_of(run_of(tool, model)), Expect(max_call_latency_s=1.0))
    assert call_check(report).passed is True


def test_the_latency_field_is_omitted_when_unscripted() -> None:
    assert FakeReply(Message("assistant", "x")).latency_s is None
    result = build_test_orchestrator(one_call_agent, FAKES, llm=FakeLLM(script=("x",)),
                                     clock=VirtualClock()).run("hi")  # fmt: skip
    assert [s.duration_ms for s in result.run.steps if s.kind == "model"] == [0.0]
