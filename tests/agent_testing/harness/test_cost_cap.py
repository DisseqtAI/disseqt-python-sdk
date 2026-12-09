"""The pre-call token budget. The projection is the previous call's input tokens plus its output
tokens plus this call's max_tokens. Counts only; no price is involved."""

from typing import Any

import pytest

from disseqt_agent_testing.assertions import evaluate
from disseqt_agent_testing.harness import FakeLLM, build_test_orchestrator
from disseqt_agent_testing.harness.errors import HarnessConfigError
from disseqt_agent_testing.harness.fake_llm import FakeReply
from disseqt_agent_testing.models import Expect, Message, Usage
from disseqt_agent_testing.runner.summarize import failure_codes_of

from .._support.refund_agent import FAKES


def reply(input_tokens: int = 100, output_tokens: int = 50) -> FakeReply:
    return FakeReply(
        Message("assistant", "ok"),
        usage=Usage(input_tokens=input_tokens, output_tokens=output_tokens),
    )


def two_call_agent(max_tokens: int | None) -> Any:
    """Makes two model calls, passing ``max_tokens`` when it is set."""

    def factory(tools: Any, llm: Any) -> Any:
        class Agent:
            def run(self, text: str) -> str:
                for _ in range(2):
                    kwargs = {} if max_tokens is None else {"max_tokens": max_tokens}
                    llm.complete([Message("user", text)], **kwargs)
                return "done"

        return Agent()

    return factory


def budgets_component(report: Any, name: str) -> Any:
    return next(c for c in report.check("budgets").components if c.name == name)


def test_under_the_budget_the_run_passes() -> None:
    llm = FakeLLM(script=(reply(), reply()), max_tokens_budget=1000)
    result = build_test_orchestrator(two_call_agent(100), FAKES, llm=llm).run("hello")
    assert result.status == "finished" and result.violations == ()
    component = budgets_component(evaluate(result, Expect(max_tokens=1000)), "budgets.max_tokens")
    assert component.status == "ok" and component.passed is True


def test_a_call_projected_over_the_budget_is_refused_before_it_is_made() -> None:
    made: list[int] = []

    def handler(msgs: Any, names: Any) -> FakeReply:
        made.append(len(made) + 1)
        return replies[len(made) - 1]

    replies = [reply(), reply()]
    # Call 1 spends 150 tokens. Call 2 projects 100 (previous input) + 50 (previous output)
    # + 100 (max_tokens) = 250, so 150 + 250 = 400 > 300: refused before the handler sees it.
    llm = FakeLLM(handler=handler, max_tokens_budget=300)
    result = build_test_orchestrator(two_call_agent(100), FAKES, llm=llm).run("hello")
    assert len(made) == 1, "the second call must not reach the handler"
    assert result.status == "aborted"
    assert [v.code for v in result.violations] == ["budget.exceeded"]
    assert sum(1 for s in result.run.steps if s.kind == "model") == 1  # no step for the refusal
    report = evaluate(result, Expect(max_tokens=300))
    assert report.outcome == "failed"
    assert report.harness["status"] == "aborted"
    assert "budget.exceeded" in failure_codes_of(report)


def test_previous_output_tokens_count_toward_the_next_projection() -> None:
    # Call 1 spends 150 tokens (100 in, 50 out). Call 2 projects 100 + 50 + 100 = 250, so
    # 150 + 250 = 400 > 375 and it is refused. Projecting only the previous input (the old
    # rule, 100 + 100 = 200) would give 350 <= 375 and let the call through.
    made: list[int] = []

    def handler(msgs: Any, names: Any) -> FakeReply:
        made.append(len(made) + 1)
        return reply()

    llm = FakeLLM(handler=handler, max_tokens_budget=375)
    result = build_test_orchestrator(two_call_agent(100), FAKES, llm=llm).run("hello")
    assert len(made) == 1, "the second call must not reach the handler"
    assert result.status == "aborted"
    assert [v.code for v in result.violations] == ["budget.exceeded"]


def test_an_unknown_projection_proceeds_without_a_pre_call_check() -> None:
    # No max_tokens on the calls: the projection is unknown, so the call is not refused.
    llm = FakeLLM(script=(reply(), reply()), max_tokens_budget=1)
    result = build_test_orchestrator(two_call_agent(None), FAKES, llm=llm).run("hello")
    assert result.status == "finished"
    assert "budget.exceeded" not in [v.code for v in result.violations]


def test_the_first_call_has_no_previous_usage_so_it_proceeds() -> None:
    fake = FakeLLM(script=(reply(10_000, 10_000),), max_tokens_budget=1)

    def one_call(tools: Any, llm: Any) -> Any:
        class Agent:
            def run(self, text: str) -> str:
                llm.complete([Message("user", text)], max_tokens=100)
                return "done"

        return Agent()

    result = build_test_orchestrator(one_call, FAKES, llm=fake).run("hello")
    assert result.status == "finished"


def test_an_unknown_spent_total_disables_the_pre_call_check_and_the_metric_never_passes() -> None:
    # The first call reports no usage, so the spent total is unknown and the second call proceeds.
    llm = FakeLLM(script=(FakeReply(Message("assistant", "ok")), reply()), max_tokens_budget=10)
    result = build_test_orchestrator(two_call_agent(100), FAKES, llm=llm).run("hello")
    assert result.status == "finished"
    # 150 known tokens against a limit of 1000: the lower bound is under the limit, so the metric
    # cannot pass (one call's count is unknown) and is skipped.
    report = evaluate(result, Expect(max_tokens=1000))
    component = budgets_component(report, "budgets.max_tokens")
    assert component.status == "skipped" and component.reason_code == "data_unavailable"
    assert report.outcome != "passed"


@pytest.mark.parametrize("bad", [0, -5, 1.5, True, "10"])
def test_the_budget_must_be_a_positive_integer(bad: Any) -> None:
    with pytest.raises(HarnessConfigError, match="max_tokens_budget"):
        FakeLLM(script=("ok",), max_tokens_budget=bad)


def test_the_cost_cap_is_gone_and_the_token_budget_stays_opt_in() -> None:
    from disseqt_agent_testing.models import to_dict

    assert to_dict(Expect(max_tokens=500))["max_tokens"] == 500
    with pytest.raises(TypeError):
        Expect(max_cost_usd=0.5)  # type: ignore[call-arg]
