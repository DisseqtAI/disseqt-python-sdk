"""Token normalization from provider usage objects. Counts only."""

from types import SimpleNamespace

from disseqt_agent_testing.tokens import TokenCounts, anthropic_usage, openai_usage


def test_anthropic_total_input_adds_cache_fields() -> None:
    raw = {
        "input_tokens": 100, "output_tokens": 10,
        "cache_creation_input_tokens": 50, "cache_read_input_tokens": 200,
        "cache_creation": {"ephemeral_5m_input_tokens": 30, "ephemeral_1h_input_tokens": 20},
    }  # fmt: skip
    counts = anthropic_usage(raw)
    assert counts == TokenCounts(
        input=350, output=10, cache_read=200, cache_write_5m=30, cache_write_1h=20, reasoning=None
    )  # 100 + 50 + 200; reasoning absent is unknown, not 0


def test_anthropic_thinking_tokens_are_recorded_inside_output() -> None:
    raw = SimpleNamespace(
        input_tokens=5, output_tokens=40, cache_creation_input_tokens=0,
        cache_read_input_tokens=0, cache_creation=None,
        output_tokens_details=SimpleNamespace(thinking_tokens=7),
    )  # fmt: skip
    counts = anthropic_usage(raw)
    assert counts is not None and counts.reasoning == 7 and counts.output == 40


def test_anthropic_zero_writes_are_known_without_a_breakdown() -> None:
    counts = anthropic_usage(
        {"input_tokens": 1, "output_tokens": 1, "cache_creation_input_tokens": 0,
         "cache_read_input_tokens": 0}
    )  # fmt: skip
    assert counts is not None and counts.cache_write_5m == 0 and counts.cache_write_1h == 0


def test_anthropic_write_total_known_without_split_leaves_split_unknown() -> None:
    counts = anthropic_usage(
        {"input_tokens": 1, "output_tokens": 1, "cache_creation_input_tokens": 9,
         "cache_read_input_tokens": 0}
    )  # fmt: skip
    assert counts is not None
    assert counts.input == 10 and counts.cache_write_5m is None and counts.cache_write_1h is None


def test_anthropic_missing_count_makes_the_total_unknown_not_zero() -> None:
    counts = anthropic_usage({"output_tokens": 3})
    assert counts is not None and counts.input is None and counts.output == 3


def test_openai_prompt_tokens_already_include_cached_tokens() -> None:
    raw = {
        "prompt_tokens": 1000, "completion_tokens": 50,
        "prompt_tokens_details": {"cached_tokens": 400},
        "completion_tokens_details": {"reasoning_tokens": 30},
    }  # fmt: skip
    counts = openai_usage(raw)
    assert counts == TokenCounts(
        input=1000,
        output=50,
        cache_read=400,
        cache_write_5m=None,
        cache_write_1h=None,
        reasoning=30,
    )  # not 1400: cached tokens are not added again; no cache write count is reported


def test_openai_missing_details_are_unknown_not_zero() -> None:
    counts = openai_usage({"prompt_tokens": 10, "completion_tokens": 2})
    assert counts is not None
    assert counts.input == 10  # the prompt total is still known
    assert counts.cache_read is None and counts.reasoning is None


def test_openai_cached_above_prompt_is_rejected_as_unknown_total() -> None:
    counts = openai_usage(
        {"prompt_tokens": 10, "completion_tokens": 2, "prompt_tokens_details": {"cached_tokens": 11}}
    )  # fmt: skip
    assert counts is not None and counts.input is None


def test_no_usage_is_none() -> None:
    assert anthropic_usage(None) is None and openai_usage(None) is None
