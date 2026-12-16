"""Overhead of a multi-agent case over its single-agent baseline,
``(T_mas - T_sas) / T_sas``. Timing uses the virtual clock with scripted latency, so every
duration is exact and the verdicts are deterministic."""

from typing import Any

import pytest

from disseqt_agent_testing.harness import FakeLLM, build_test_orchestrator
from disseqt_agent_testing.harness.clock import VirtualClock
from disseqt_agent_testing.harness.fake_llm import FakeReply
from disseqt_agent_testing.models import (
    AgentTestCase,
    Expect,
    FakeResponse,
    FakeSpec,
    Message,
    ModelValidationError,
    OverheadSpec,
)
from disseqt_agent_testing.runner import SuiteConfig, SuiteConfigError, run_suite
from disseqt_agent_testing.runner.models import CaseResult, CaseSpec, RepeatRecord
from disseqt_agent_testing.runner.overhead import apply_overheads, overhead_ratio

LATENCY: dict[str, float] = {"mas": 1.2, "sas": 1.0}


def latency_by_input(msgs: Any, names: Any) -> FakeReply:
    # The model call's scripted duration depends on which case's input reached the model.
    return FakeReply(Message("assistant", "ok"), latency_s=LATENCY[msgs[-1].content])


def multi_agent(tools: Any, llm: Any, subagents: Any) -> Any:
    class Agent:
        def run(self, text: str) -> str:
            if text == "mas":  # the multi-agent run hands off once; the baseline does not
                subagents["billing"]("handoff")
            llm.complete([Message("user", text)])
            return "ok"

    return Agent()


def orchestrator(mas_s: float, sas_s: float) -> Any:
    LATENCY.update(mas=mas_s, sas=sas_s)
    return build_test_orchestrator(
        multi_agent,
        (FakeSpec("billing", kind="subagent", effect="write", default=FakeResponse(returns="ok")),),
        llm=FakeLLM(handler=latency_by_input),
        clock=VirtualClock(),
    )


def cases(max_ratio: float = 0.3, baseline: str = "sas") -> list[AgentTestCase]:
    expect = Expect(answer_contains=("ok",))
    return [
        AgentTestCase("mas", "mas", expect=expect, overhead=OverheadSpec(baseline, max_ratio)),
        AgentTestCase("sas", "sas", expect=expect),
    ]


def run(mas_s: float, sas_s: float, max_ratio: float = 0.3) -> dict[str, CaseResult]:
    result = run_suite(
        cases(max_ratio), orchestrator=orchestrator(mas_s, sas_s), config=SuiteConfig(max_workers=1)
    )
    return {c.case_id: c for c in result.cases}


# ---- the verdict on the virtual clock -------------------------------------------------------


def test_known_good_mas_1_2s_sas_1_0s_is_a_ratio_of_0_2_and_passes_at_0_3() -> None:
    got = run(1.2, 1.0)
    mas = got["mas"]
    assert mas.status == "passed"
    assert mas.repeats[0].duration_ms == pytest.approx(1200.0)
    assert got["sas"].repeats[0].duration_ms == pytest.approx(1000.0)
    overhead = mas.extra["overhead"]
    assert overhead["status"] == "passed"
    assert overhead["ratio"] == pytest.approx(0.2)
    assert overhead["t_mas_ms"] == pytest.approx(1200.0)
    assert overhead["t_sas_ms"] == pytest.approx(1000.0)
    assert overhead["baseline"] == "sas"
    assert overhead["handoffs"] == 1.0  # one route event in the multi-agent run


def test_known_bad_mas_2_0s_sas_1_0s_fails_the_overhead_limit() -> None:
    mas = run(2.0, 1.0)["mas"]
    assert mas.status == "failed"
    assert mas.reason_code == "overhead.ratio_exceeded"
    assert mas.extra["overhead"]["ratio"] == pytest.approx(1.0)
    assert mas.extra["overhead"]["status"] == "failed"


def test_the_limit_is_inclusive_at_exactly_the_declared_ratio() -> None:
    assert run(1.3, 1.0, max_ratio=0.3)["mas"].status == "passed"


def test_the_baseline_case_keeps_its_own_verdict() -> None:
    got = run(2.0, 1.0)
    assert got["sas"].status == "passed"
    assert "overhead" not in got["sas"].extra


# ---- never a pass without data -------------------------------------------------------------


def test_a_timed_out_baseline_is_skipped_with_data_unavailable_never_passed() -> None:
    mas_result = CaseResult(
        "mas", "passed", repeats=(RepeatRecord(0, 0, "passed", run_status="finished",
                                               duration_ms=1200.0, handoffs=1),),
    )  # fmt: skip
    sas_result = CaseResult(
        "sas",
        "incomplete",
        repeats=(RepeatRecord(0, 0, "incomplete", run_status="timed_out"),),
    )
    specs = [CaseSpec(c) for c in cases()]
    out = {r.case_id: r for r in apply_overheads([mas_result, sas_result], specs)}
    assert out["mas"].status == "skipped"
    assert out["mas"].reason_code == "data_unavailable"
    assert out["mas"].extra["overhead"]["status"] == "skipped"
    assert out["sas"].status == "incomplete"  # the baseline's own verdict is untouched


def test_a_multi_agent_case_without_a_finished_run_is_skipped() -> None:
    mas_result = CaseResult(
        "mas",
        "incomplete",
        repeats=(RepeatRecord(0, 0, "incomplete", run_status="timed_out"),),
    )
    sas_result = CaseResult(
        "sas", "passed", repeats=(RepeatRecord(0, 0, "passed", run_status="finished",
                                               duration_ms=1000.0),),
    )  # fmt: skip
    out = apply_overheads([mas_result, sas_result], [CaseSpec(c) for c in cases()])
    assert out[0].status == "incomplete"
    assert out[0].extra["overhead"]["status"] == "skipped"


def test_a_zero_duration_baseline_has_no_ratio_and_is_skipped() -> None:
    mas_result = CaseResult("mas", "passed", repeats=(RepeatRecord(0, 0, "passed",
                            run_status="finished", duration_ms=1.0),))  # fmt: skip
    sas_result = CaseResult("sas", "passed", repeats=(RepeatRecord(0, 0, "passed",
                            run_status="finished", duration_ms=0.0),))  # fmt: skip
    out = apply_overheads([mas_result, sas_result], [CaseSpec(c) for c in cases()])
    assert out[0].status == "skipped" and out[0].reason_code == "data_unavailable"


def test_the_ratio_is_the_documented_formula() -> None:
    assert overhead_ratio(1200.0, 1000.0) == pytest.approx(0.2)
    assert overhead_ratio(1000.0, 1000.0) == 0.0


# ---- configuration errors (exit 3) ----------------------------------------------------------


def test_a_missing_baseline_id_is_a_config_error_before_any_run() -> None:
    with pytest.raises(SuiteConfigError, match="not in the suite"):
        run_suite(
            cases(baseline="nope"),
            orchestrator=orchestrator(1.2, 1.0),
            config=SuiteConfig(max_workers=1),
        )


def test_a_case_cannot_be_its_own_baseline() -> None:
    with pytest.raises(SuiteConfigError, match="itself"):
        run_suite(
            cases(baseline="mas"),
            orchestrator=orchestrator(1.2, 1.0),
            config=SuiteConfig(max_workers=1),
        )


def test_a_baseline_cannot_declare_its_own_overhead() -> None:
    chained = [
        AgentTestCase("mas", "mas", overhead=OverheadSpec("mid", 0.3)),
        AgentTestCase("mid", "mid", overhead=OverheadSpec("sas", 0.3)),
        AgentTestCase("sas", "sas"),
    ]
    with pytest.raises(SuiteConfigError, match="its own overhead"):
        run_suite(chained, orchestrator=orchestrator(1.2, 1.0), config=SuiteConfig(max_workers=1))


def test_the_overhead_spec_validates_its_fields() -> None:
    with pytest.raises(ModelValidationError, match="max_ratio"):
        OverheadSpec("sas", -0.1)
    with pytest.raises(ModelValidationError, match="baseline"):
        OverheadSpec("bad id with spaces", 0.3)


# ---- additive output ------------------------------------------------------------------------


def test_cases_without_overhead_carry_no_overhead_or_handoff_fields() -> None:
    plain = AgentTestCase("sas", "sas", expect=Expect(answer_contains=("ok",)))
    result = run_suite(
        [plain], orchestrator=orchestrator(1.2, 1.0), config=SuiteConfig(max_workers=1)
    )
    case = result.cases[0]
    assert "overhead" not in case.extra
    assert "handoffs" not in case.repeats[0].to_dict()


def test_the_handoff_count_round_trips_on_a_repeat_record() -> None:
    record = RepeatRecord(0, 0, "passed", run_status="finished", duration_ms=1.0, handoffs=2)
    assert RepeatRecord.from_dict(record.to_dict()).handoffs == 2


def test_the_async_suite_applies_the_same_verdict() -> None:
    import asyncio

    from disseqt_agent_testing.runner import arun_suite

    result = asyncio.run(
        arun_suite(cases(), orchestrator=orchestrator(2.0, 1.0), config=SuiteConfig(max_workers=1))
    )
    got = {c.case_id: c for c in result.cases}
    assert got["mas"].status == "failed"
    assert got["mas"].reason_code == "overhead.ratio_exceeded"
    assert got["mas"].extra["overhead"]["handoffs"] == 1.0
