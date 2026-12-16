"""Regression tests for the PR #51 review findings N2-N20 (N1 is in plugin/test_review_fixes.py).

Each test pins one reviewed behaviour and fails on the code as it was before the fix."""

import argparse
import dataclasses
import threading
import xml.etree.ElementTree as ET
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from disseqt_agent_testing.assertions import evaluate
from disseqt_agent_testing.assertions.metrics.handoff_context import _input_text
from disseqt_agent_testing.assertions.metrics.redundancy import redundancy
from disseqt_agent_testing.cli import test_cmd as cli
from disseqt_agent_testing.cli.test_cmd import (
    _check_report_flags,
    _clear_stale_reports,
    _report_outputs,
    build_parser,
    run_pytest_mode,
)
from disseqt_agent_testing.harness import FakeLLM, build_test_orchestrator
from disseqt_agent_testing.harness.adapters.openai_chat import OpenAIChatAdapter
from disseqt_agent_testing.harness.clock import VirtualClock
from disseqt_agent_testing.harness.fake_llm import FakeReply
from disseqt_agent_testing.models import Expect, Message, Usage
from disseqt_agent_testing.report import BaselineError, compare, read_baseline, write_baseline
from disseqt_agent_testing.report.junit import junit_xml
from disseqt_agent_testing.report.markdown import _cell
from disseqt_agent_testing.runner.engine import _suite_latency, arm_latency
from disseqt_agent_testing.runner.models import RepeatRecord, compute_exit_code
from disseqt_agent_testing.runner.overhead import validate_overhead_pairs
from disseqt_agent_testing.tokens.normalize import anthropic_usage, openai_usage

from .._support.refund_agent import FAKES
from ..adapters._fakes import Scripted, no_sleep, openai_client, openai_response, recorder
from ..assertions.helpers import result_of, run_of, step
from ..report._helpers import case, suite


def _baseline_file(tmp_path: Path, *cases: Any) -> Path:
    path = tmp_path / "base.json"
    write_baseline(suite(*cases), path, suite_name="base")
    return path


# ---- N2: any way of ceasing to pass is a regression -------------------------------------------


def test_n2_passed_to_skipped_is_an_outcome_flip(tmp_path: Path) -> None:
    base = read_baseline(_baseline_file(tmp_path, case("ok", "passed", passed=5, digest="d1")))
    cmp = compare(suite(case("ok", "skipped", digest="d1")), base)
    assert [c.rule for c in cmp.regressions] == ["outcome_flip"]


def test_n2_passed_to_incomplete_is_an_outcome_flip(tmp_path: Path) -> None:
    base = read_baseline(_baseline_file(tmp_path, case("ok", "passed", passed=5, digest="d1")))
    cmp = compare(suite(case("ok", "incomplete", digest="d1")), base)
    assert cmp.regression


# ---- N3: XML-illegal characters are removed before the file is written -------------------------


def test_n3_control_characters_do_not_break_the_junit_file() -> None:
    xml = junit_xml(suite(case("ok", "failed", failed=1, reason="bad\x01 text\x0b here")))
    root = ET.fromstring(xml)  # raises on an unescaped control character
    assert "\x01" not in xml and root is not None


# ---- N4: a baseline that cannot be written is a coded error, not a crash -----------------------


def test_n4_an_unwritable_baseline_is_a_baseline_error(tmp_path: Path) -> None:
    blocker = tmp_path / "not_a_dir"
    blocker.write_text("x")
    with pytest.raises(BaselineError, match="DSQ-B04"):
        write_baseline(suite(case("ok", "passed", passed=5)), blocker / "b.json", suite_name="b")


# ---- N17: DSQ codes on baseline and overhead messages -------------------------------------------


def test_n17_a_missing_baseline_names_the_code_and_the_next_step(tmp_path: Path) -> None:
    with pytest.raises(BaselineError) as exc:
        read_baseline(tmp_path / "missing.json")
    assert "DSQ-B01" in str(exc.value) and "--update-baseline" in str(exc.value)


def test_n17_an_overhead_baseline_that_is_missing_has_a_code() -> None:
    spec = SimpleNamespace(
        case=SimpleNamespace(id="mas", overhead=SimpleNamespace(baseline="nope"))
    )
    with pytest.raises(Exception, match="DSQ-O02"):
        validate_overhead_pairs([spec])


# ---- N18: a non-comparable case is neither compared nor written -------------------------------


def test_n18_a_non_comparable_case_is_not_compared(tmp_path: Path) -> None:
    base = read_baseline(_baseline_file(tmp_path, case("ok", "passed", passed=5, digest="d1")))
    run_case = dataclasses.replace(case("ok", "failed", failed=5, digest="d1"), comparable=False)
    cmp = compare(suite(run_case), base)
    assert not cmp.regression and cmp.not_comparable


def test_n18_a_baseline_with_a_non_comparable_case_is_refused(tmp_path: Path) -> None:
    run_case = dataclasses.replace(case("ok", "passed", passed=5), comparable=False)
    with pytest.raises(BaselineError):
        write_baseline(suite(run_case), tmp_path / "b.json", suite_name="b")
    assert not (tmp_path / "b.json").exists()


# ---- N9: a --baseline-drop outside (0, 1] is refused with a code ------------------------------


@pytest.mark.parametrize("value", ["nan", "0", "1.5", "-0.1"])
def test_n9_a_baseline_drop_outside_zero_to_one_is_refused(value: str) -> None:
    parser = build_parser()
    ns = parser.parse_args(["--baseline", "b.json", "--baseline-drop", value])
    with pytest.raises(SystemExit) as exc:
        _check_report_flags(parser, ns)
    assert exc.value.code == 3


# ---- N10 and N4 at the CLI: an unreadable baseline still writes the reports -------------------


def test_n10_an_unreadable_baseline_still_writes_the_reports_and_exits_three(
    tmp_path: Path,
) -> None:
    bad = tmp_path / "bad.json"
    bad.write_text("{not json")
    junit = tmp_path / "out.xml"
    ns = argparse.Namespace(
        baseline=str(bad), update_baseline=False, baseline_drop=None, strict_baseline=False,
        accept_regressions=False, junit=str(junit), markdown=None,
    )  # fmt: skip
    code = _report_outputs(ns, suite(case("ok", "passed", passed=5)), 0)
    assert code == 3 and junit.exists()


# ---- N13: a run with no result removes the reports an earlier run left behind ----------------


def test_n13_a_run_without_a_result_clears_stale_reports(tmp_path: Path) -> None:
    junit, markdown = tmp_path / "j.xml", tmp_path / "m.md"
    junit.write_text("old")
    markdown.write_text("old")
    _clear_stale_reports(
        argparse.Namespace(junit=str(junit), markdown=str(markdown), baseline=None,
                           update_baseline=False)
    )  # fmt: skip
    assert not junit.exists() and not markdown.exists()


def test_n13_a_pytest_run_that_writes_no_result_clears_the_reports_at_the_call_site(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    import pytest as pytest_module

    junit = tmp_path / "j.xml"
    junit.write_text("old")
    monkeypatch.setattr(pytest_module, "main", lambda args, plugins=(): 4)  # no suite.json written
    monkeypatch.setattr(cli, "pytest_args", lambda ns, out: [])
    ns = argparse.Namespace(output=None, junit=str(junit), markdown=None,
                            baseline=str(tmp_path / "b.json"), update_baseline=True,
                            passthrough=[])  # fmt: skip
    assert run_pytest_mode(ns) == 3  # pytest exit 4 (usage error) maps to CLI 3
    assert not junit.exists()
    assert "baseline not updated" in capsys.readouterr().err


# ---- N12: latency gates are per case and fail the run ----------------------------------------


def test_n12_a_latency_failure_fails_an_otherwise_passing_run() -> None:
    passed = (case("ok", "passed", passed=5),)
    assert compute_exit_code(passed, (), interrupted=False, incomplete_policy="fail",
                             latency_status="fail") == 1  # fmt: skip
    assert compute_exit_code(passed, (), interrupted=False, incomplete_policy="fail",
                             latency_status="pass") == 0  # fmt: skip


def test_n12_each_case_is_gated_on_its_own_limit() -> None:
    def timed(cid: str, seconds: float) -> Any:
        rec = RepeatRecord(0, 1, "passed", run_status="finished", duration_ms=seconds * 1000)
        return dataclasses.replace(case(cid, "passed", passed=1), repeats=(rec,))

    cases = (timed("fast", 0.5), timed("slow_unlimited", 5.0))
    suite_state = SimpleNamespace(case_latency_limits={"fast": 1.0})
    block = _suite_latency(list(cases), suite_state)
    assert block is not None and block["status"] == "pass"  # the 5 s case has no limit
    tight = SimpleNamespace(case_latency_limits={"fast": 1.0, "slow_unlimited": 1.0})
    assert _suite_latency(list(cases), tight)["status"] == "fail"


def test_n12_the_async_runner_arms_the_per_case_limits() -> None:
    specs = [
        SimpleNamespace(case=SimpleNamespace(id="a", expect=SimpleNamespace(max_latency_s=2.0)))
    ]
    suite_state = SimpleNamespace(case_latency_limits={})
    arm_latency(suite_state, specs)  # type: ignore[arg-type]
    assert suite_state.case_latency_limits == {"a": 2.0}


# ---- N5: a failure while reading a stream still closes the step ------------------------------


def test_n5_a_stream_that_fails_while_read_closes_the_step_with_the_error() -> None:
    def broken_stream() -> Any:
        yield openai_response("partial", 1, 1)
        raise ConnectionError("stream cut")

    rec = recorder()
    adapter = OpenAIChatAdapter(
        openai_client(Scripted(broken_stream())), rec, model_ref="openai:gpt-4.1", sleep=no_sleep
    )
    with pytest.raises(ConnectionError):
        adapter.create(model="gpt-4.1", stream=True, messages=[{"role": "user", "content": "hi"}])
    rec.close("finished")
    (model,) = rec.build_run(case_id="c").steps
    assert model.error is not None and model.error.startswith("ConnectionError")


# ---- N8: the handoff check reads the recorded messages, or skips ----------------------------


def test_n8_unrecorded_messages_are_unknown_not_empty() -> None:
    assert _input_text(step(1, "m", {"model": "x"}, kind="model")) is None


def test_n8_anthropic_text_blocks_are_read() -> None:
    body = {"messages": [{"role": "user", "content": [{"type": "text", "text": "order A12"}]}]}
    assert _input_text(step(1, "m", body, kind="model")) == "order A12"


# ---- N7: an untimed model call cannot pass a latency gate -----------------------------------


def test_n7_an_untimed_call_does_not_pass_the_latency_gate() -> None:
    run = run_of(
        step(1, "m", kind="model", duration_ms=500.0),
        step(2, "m", kind="model", duration_ms=None),
        captured=True,
    )
    report = evaluate(result_of(run), Expect(max_call_latency_s=1.0))
    component = next(c for c in report.check("budgets").components
                     if c.name == "budgets.max_call_latency_s")  # fmt: skip
    assert component.status == "skipped" and component.reason_code == "data_unavailable"


# ---- N16: a retry of an errored call is exempt even when other calls came between ----------


def test_n16_a_retry_after_an_error_is_not_a_duplicate_with_calls_between() -> None:
    steps = (
        step(1, "search", {"q": 1}, error="boom"),
        step(2, "lookup", {"id": 9}),
        step(3, "search", {"q": 1}),
    )
    assert redundancy(steps, "tool").duplicates == 0


# ---- N20: inconsistent token figures are unknown, with a warning ------------------------------


def test_n20_reasoning_above_the_output_is_unknown() -> None:
    counts = openai_usage({"prompt_tokens": 10, "completion_tokens": 5,
                           "completion_tokens_details": {"reasoning_tokens": 9}})  # fmt: skip
    assert counts is not None and counts.reasoning is None and counts.warnings


def test_n20_an_inconsistent_anthropic_cache_split_is_unknown() -> None:
    raw = {"input_tokens": 1, "output_tokens": 2, "cache_creation_input_tokens": 10,
           "cache_creation": {"ephemeral_5m_input_tokens": 3, "ephemeral_1h_input_tokens": 3}}  # fmt: skip
    counts = anthropic_usage(raw)
    assert counts is not None and counts.cache_write_5m is None and counts.warnings


# ---- N19: agent text cannot break or ping inside a Markdown table -----------------------------


def test_n19_markdown_cells_escape_markup_and_drop_carriage_returns() -> None:
    out = _cell("a`b@c<d>\r[x]")
    assert "`" not in out and "\r" not in out and "@" not in out and "<" not in out
    assert "[" not in out.replace("\\[", "")


# ---- N6: concurrent calls keep their own scripted latency on the shared clock ----------------


def test_n6_overlapping_calls_each_keep_their_own_duration() -> None:
    barrier = threading.Barrier(2, timeout=10)

    def handler(msgs: Any, names: Any) -> FakeReply:
        barrier.wait()  # both calls are open before either returns, so they overlap
        return FakeReply(Message("assistant", "ok"), latency_s=1.0)

    def factory(tools: Any, llm: Any) -> Any:
        class Agent:
            def run(self, text: str) -> str:
                threads = [
                    threading.Thread(target=llm.complete, args=([Message("user", "a")],))
                    for _ in range(2)
                ]
                for t in threads:
                    t.start()
                for t in threads:
                    t.join()
                return "done"

        return Agent()

    llm = FakeLLM(handler=handler)
    result = build_test_orchestrator(factory, FAKES, llm=llm, clock=VirtualClock()).run("hi")
    durations = sorted(s.duration_ms for s in result.run.steps if s.kind == "model")
    assert durations == [1000.0, 1000.0]


# ---- N14: new input and in-flight reservations count before the call --------------------------


def test_n14_a_large_new_input_is_projected_before_the_call_is_made() -> None:
    def reply(input_tokens: int, output_tokens: int) -> FakeReply:
        return FakeReply(Message("assistant", "ok"),
                         usage=Usage(input_tokens=input_tokens, output_tokens=output_tokens))  # fmt: skip

    script_llm = FakeLLM(script=(reply(10, 10), reply(10, 10)), max_tokens_budget=100)

    def factory(tools: Any, llm: Any) -> Any:
        class Agent:
            def run(self, text: str) -> str:
                llm.complete([Message("user", "first")], max_tokens=10)
                llm.complete(
                    [Message("user", "first"), Message("assistant", "ok"),
                     Message("user", "x" * 4000)],
                    max_tokens=10,
                )  # fmt: skip
                return "done"

        return Agent()

    result = build_test_orchestrator(factory, FAKES, llm=script_llm).run("hi")
    assert [v.code for v in result.violations] == ["budget.exceeded"]
