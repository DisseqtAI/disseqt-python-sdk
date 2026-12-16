"""With the real SDK clients built with max_retries=0, one HTTP attempt is
one attempt record. The 500 responses come from an in-process httpx.MockTransport, so nothing
touches the network. Skipped when the provider SDK is not installed."""

import pytest

from disseqt_agent_testing.harness.adapters.anthropic_messages import (
    AnthropicMessagesAdapter,
    build_owned_anthropic_client,
)
from disseqt_agent_testing.harness.adapters.openai_chat import (
    OpenAIChatAdapter,
    build_owned_openai_client,
)
from disseqt_agent_testing.harness.clock import VirtualClock
from disseqt_agent_testing.harness.recorder import Recorder

from ._fakes import no_sleep


def _counting_transport(httpx: object, status: int) -> tuple[object, list[int]]:
    seen: list[int] = []

    def handler(request: object) -> object:
        seen.append(1)
        return httpx.Response(status, json={"error": {"message": "boom", "type": "server_error"}})  # type: ignore[attr-defined]

    return httpx.MockTransport(handler), seen  # type: ignore[attr-defined]


def test_openai_owned_client_with_max_retries_zero_makes_one_http_request_per_attempt() -> None:
    openai = pytest.importorskip("openai")
    httpx = pytest.importorskip("httpx")
    transport, seen = _counting_transport(httpx, 500)
    client = build_owned_openai_client(
        api_key="test-key", http_client=httpx.Client(transport=transport)
    )
    rec = Recorder(clock=VirtualClock(), trace_id="sdk")
    adapter = OpenAIChatAdapter(
        client, rec, model_ref="openai:gpt-4.1", max_retries=2, sleep=no_sleep
    )
    with pytest.raises(openai.InternalServerError):
        adapter.create(model="gpt-4.1", messages=[{"role": "user", "content": "hi"}])
    rec.close("finished")
    step = rec.build_run(case_id="c").steps[0]
    # The SDK did not retry by itself: 3 harness attempts = 3 HTTP requests (not 9).
    assert len(seen) == 3
    assert len(step.extra["provider_attempts"]) == 3


def test_anthropic_owned_client_with_max_retries_zero_makes_one_http_request_per_attempt() -> None:
    anthropic = pytest.importorskip("anthropic")
    httpx = pytest.importorskip("httpx")
    transport, seen = _counting_transport(httpx, 500)
    client = build_owned_anthropic_client(
        api_key="test-key", http_client=httpx.Client(transport=transport)
    )
    rec = Recorder(clock=VirtualClock(), trace_id="sdk")
    adapter = AnthropicMessagesAdapter(
        client, rec, model_ref="anthropic:claude-sonnet-5-5", max_retries=2, sleep=no_sleep
    )
    with pytest.raises(anthropic.InternalServerError):
        adapter.create(
            model="claude-sonnet-5-5", max_tokens=10, messages=[{"role": "user", "content": "hi"}]
        )
    assert len(seen) == 3
