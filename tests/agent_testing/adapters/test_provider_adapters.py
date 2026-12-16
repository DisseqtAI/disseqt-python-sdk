"""The OpenAI and Anthropic adapters, with fake clients.

These tests use SDK-shaped fakes only. They make no network call and need no provider SDK.
"""

import pytest

from disseqt_agent_testing.harness.adapters.anthropic_messages import (
    AnthropicMessagesAdapter,
    build_owned_anthropic_client,
)
from disseqt_agent_testing.harness.adapters.attempts import AttemptsFailed, run_attempts
from disseqt_agent_testing.harness.adapters.openai_chat import (
    OpenAIChatAdapter,
    build_owned_openai_client,
)
from disseqt_agent_testing.harness.errors import HarnessConfigError
from disseqt_agent_testing.runner.classify import PROVIDER, classify_error
from disseqt_agent_testing.runner.cost import run_tokens
from disseqt_agent_testing.runner.retries import agent_retry_metrics, retry_summary

from ._fakes import (
    InternalServerError,
    RateLimitError,
    Scripted,
    ValueErrorFromAgent,
    anthropic_client,
    anthropic_message,
    no_sleep,
    openai_client,
    openai_response,
    recorder,
)

PROVIDER_CALL = {"messages": [{"role": "user", "content": "hi"}], "max_tokens": 100}


def _steps(rec: object) -> tuple:
    rec.close("finished")  # type: ignore[attr-defined]
    return rec.build_run(case_id="c").steps  # type: ignore[attr-defined]


# ----------------------------------------------------------------------------- R3-T2 retries


def test_r3_t2_two_429s_then_success_is_three_attempts_and_one_logical_call() -> None:
    create = Scripted(RateLimitError("slow down"), RateLimitError("slow down"),
                      openai_response("ok", prompt=10, completion=2))  # fmt: skip
    rec = recorder()
    adapter = OpenAIChatAdapter(
        openai_client(create), rec, model_ref="openai:gpt-4.1", sleep=no_sleep
    )
    adapter.create(model="gpt-4.1", **PROVIDER_CALL)
    steps = _steps(rec)
    assert create.calls == 3
    assert len(steps) == 1  # one logical call
    summary = retry_summary(steps)
    assert summary["status"] == "measured"
    assert summary["attempts"] == 3 and summary["logical_calls"] == 1
    assert summary["retries"] == 2 and summary["retries_per_logical_call"] == 2.0
    assert summary["backoff_ms"] == 1500.0  # 500 ms then 1000 ms, deterministic
    assert summary["duration_ms_excluding_backoff"] <= summary["duration_ms"]


def test_each_attempt_is_recorded_with_its_outcome() -> None:
    create = Scripted(InternalServerError("boom"), openai_response("ok", 1, 1))
    rec = recorder()
    adapter = OpenAIChatAdapter(
        openai_client(create), rec, model_ref="openai:gpt-4.1", sleep=no_sleep
    )
    adapter.create(model="gpt-4.1")
    attempts = _steps(rec)[0].extra["provider_attempts"]
    assert [a["outcome"] for a in attempts] == ["error", "ok"]
    assert attempts[0]["error_type"] == "InternalServerError" and attempts[0]["status"] == 500


def test_a_non_provider_error_is_not_retried() -> None:
    create = Scripted(ValueErrorFromAgent("bad input"))
    rec = recorder()
    adapter = OpenAIChatAdapter(
        openai_client(create), rec, model_ref="openai:gpt-4.1", sleep=no_sleep
    )
    with pytest.raises(ValueErrorFromAgent):
        adapter.create(model="gpt-4.1")
    assert create.calls == 1
    step = _steps(rec)[0]
    assert step.error is not None and step.error.startswith("ValueErrorFromAgent")


def test_exhausted_retries_record_every_attempt_and_the_provider_error() -> None:
    create = Scripted(RateLimitError("a"), RateLimitError("b"), RateLimitError("c"))
    rec = recorder()
    adapter = OpenAIChatAdapter(
        openai_client(create), rec, model_ref="openai:gpt-4.1", sleep=no_sleep
    )
    with pytest.raises(RateLimitError):
        adapter.create(model="gpt-4.1")
    step = _steps(rec)[0]
    assert len(step.extra["provider_attempts"]) == 3
    assert step.error is not None and classify_error("RateLimitError", step.error) == PROVIDER


def test_run_attempts_reports_the_records_on_failure() -> None:
    def always_fail(_n: int) -> None:
        raise RateLimitError("no")

    with pytest.raises(AttemptsFailed) as caught:
        run_attempts(always_fail, max_retries=1, sleep=no_sleep)
    assert len(caught.value.attempts) == 2


def test_d7_rule_b_the_agent_client_is_not_reconfigured() -> None:
    client = openai_client(Scripted(openai_response("ok", 1, 1)))
    before = dict(vars(client))
    OpenAIChatAdapter(client, recorder(), model_ref="openai:gpt-4.1").create(model="gpt-4.1")
    assert client.max_retries == 2 and dict(vars(client)).keys() == before.keys()


def test_d7_t3_the_agent_under_test_retry_metric_is_not_measured_not_zero() -> None:
    assert agent_retry_metrics() == {
        "status": "not_measured",
        "reason": "agent_client_not_instrumented",
    }
    assert retry_summary(()) == {"status": "not_measured", "reason": "no_instrumented_calls"}


def test_owned_clients_refuse_a_caller_supplied_max_retries() -> None:
    with pytest.raises(HarnessConfigError):
        build_owned_openai_client(api_key="k", max_retries=2)
    with pytest.raises(HarnessConfigError):
        build_owned_anthropic_client(api_key="k", max_retries=2)


# ----------------------------------------------------------------------------- tokens on the step


def test_openai_call_carries_its_token_counts() -> None:
    create = Scripted(openai_response("ok", prompt=1000, completion=50, cached=400, reasoning=30))
    rec = recorder()
    OpenAIChatAdapter(openai_client(create), rec, model_ref="openai:gpt-4.1").create(
        model="gpt-4.1"
    )
    step = _steps(rec)[0]
    assert step.usage.input_tokens == 1000  # total input, cached tokens included
    assert step.usage.output_tokens == 50
    assert step.usage.cache_read_tokens == 400
    assert step.usage.reasoning_tokens == 30
    assert not hasattr(step.usage, "cost_micro_usd") and not hasattr(step.usage, "cost_source")
    summary = run_tokens((step,))
    assert summary.total == 1050 and summary.types["cache_read"].total == 400


def test_a_call_with_no_usage_has_unknown_tokens_not_zero() -> None:
    create = Scripted(openai_response("ok", 1, 1))
    create.items[0].usage = None
    rec = recorder()
    OpenAIChatAdapter(openai_client(create), rec, model_ref="openai:gpt-4.1").create(model="x")
    step = _steps(rec)[0]
    assert step.usage is None
    assert run_tokens((step,)).total is None  # unknown, not zero


# ----------------------------------------------------------------------------- S4 TTFT


def test_s4_non_streaming_ttft_is_null_never_an_estimate() -> None:
    rec = recorder()
    adapter = AnthropicMessagesAdapter(
        anthropic_client(Scripted(anthropic_message("hi", 5, 2))),
        rec,
        model_ref="anthropic:claude-sonnet-5-5",
    )
    adapter.create(model="claude-sonnet-5-5", max_tokens=10)
    extra = _steps(rec)[0].extra
    assert extra["ttft_ms"] is None and extra["ttft_reason"] == "not_streaming"


def test_s4_anthropic_streaming_ttft_is_first_non_empty_text_delta() -> None:
    events = [
        {"type": "message_start", "message": {"usage": {"input_tokens": 25, "output_tokens": 1,
          "cache_creation_input_tokens": 0, "cache_read_input_tokens": 0}}},
        {"type": "ping"},
        {"type": "content_block_delta", "delta": {"type": "text_delta", "text": ""}},
        {"type": "content_block_delta", "delta": {"type": "text_delta", "text": "Hel"}},
        {"type": "content_block_delta", "delta": {"type": "text_delta", "text": "lo"}},
        {"type": "message_delta", "usage": {"output_tokens": 42,
          "output_tokens_details": {"thinking_tokens": 7}}},
    ]  # fmt: skip
    times = iter([10.0, 10.25, 10.4])  # send time, then the first text delta
    rec = recorder()
    adapter = AnthropicMessagesAdapter(
        anthropic_client(Scripted(events)), rec, model_ref="anthropic:claude-sonnet-5-5",
        sleep=no_sleep, clock=lambda: next(times),
    )  # fmt: skip
    adapter.create(model="claude-sonnet-5-5", stream=True, max_tokens=10)
    step = _steps(rec)[0]
    assert step.extra["ttft_ms"] == pytest.approx(250.0)
    assert step.extra["ttft_reason"] == "measured"
    assert (
        step.usage.input_tokens == 25 and step.usage.output_tokens == 42
    )  # message_delta is cumulative
    assert step.usage.reasoning_tokens == 7


def test_s4_openai_streaming_ttft_is_null_with_the_unverified_reason() -> None:
    chunks = [
        {"choices": [{"delta": {"content": "Hi"}}], "usage": None},
        {"choices": [], "usage": {"prompt_tokens": 9, "completion_tokens": 3,
          "prompt_tokens_details": {"cached_tokens": 0}}},
    ]  # fmt: skip
    rec = recorder()
    OpenAIChatAdapter(openai_client(Scripted(chunks)), rec, model_ref="openai:gpt-4.1").create(
        model="gpt-4.1", stream=True
    )
    step = _steps(rec)[0]
    assert step.extra["ttft_ms"] is None and step.extra["ttft_reason"] == "unverified"
    assert step.usage.input_tokens == 9 and step.usage.output_tokens == 3


def test_streamed_usage_without_cached_details_keeps_cache_read_unknown() -> None:
    chunks = [{"choices": [], "usage": {"prompt_tokens": 9, "completion_tokens": 3}}]
    rec = recorder()
    OpenAIChatAdapter(openai_client(Scripted(chunks)), rec, model_ref="openai:gpt-4.1").create(
        model="gpt-4.1", stream=True
    )
    step = _steps(rec)[0]
    assert step.usage.input_tokens == 9 and step.usage.cache_read_tokens is None


def test_anthropic_text_response_with_no_usage_is_unknown() -> None:
    message = anthropic_message("hi", 1, 1)
    message.usage = None
    rec = recorder()
    AnthropicMessagesAdapter(
        anthropic_client(Scripted(message)), rec, model_ref="anthropic:claude-sonnet-5-5"
    ).create(model="claude-sonnet-5-5")
    assert _steps(rec)[0].usage is None
