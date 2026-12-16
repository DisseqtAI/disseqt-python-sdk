"""Fake SDK-shaped clients and a recorder for the adapter tests. No SDK and no network."""

from types import SimpleNamespace
from typing import Any

from disseqt_agent_testing.harness.clock import VirtualClock
from disseqt_agent_testing.harness.recorder import Recorder


class RateLimitError(Exception):
    """Named like the SDK error, so the provider classifier files it as provider."""

    status_code = 429


class InternalServerError(Exception):
    status_code = 500


class ValueErrorFromAgent(Exception):
    """Not a provider error: must not be retried or classified as provider."""


def openai_response(
    text: str, prompt: int, completion: int, cached: int = 0, reasoning: int | None = None
) -> Any:
    details = SimpleNamespace(cached_tokens=cached)
    completion_details = (
        SimpleNamespace(reasoning_tokens=reasoning) if reasoning is not None else None
    )
    usage = SimpleNamespace(
        prompt_tokens=prompt, completion_tokens=completion,
        prompt_tokens_details=details, completion_tokens_details=completion_details,
    )  # fmt: skip
    message = SimpleNamespace(role="assistant", content=text)
    return SimpleNamespace(choices=[SimpleNamespace(message=message)], usage=usage)


def anthropic_message(text: str, input_tokens: int, output_tokens: int) -> Any:
    usage = SimpleNamespace(
        input_tokens=input_tokens, output_tokens=output_tokens,
        cache_creation_input_tokens=0, cache_read_input_tokens=0, cache_creation=None,
        output_tokens_details=None,
    )  # fmt: skip
    return SimpleNamespace(content=[SimpleNamespace(type="text", text=text)], usage=usage)


class Scripted:
    """Returns or raises the scripted items in order, and counts the calls."""

    def __init__(self, *items: Any):
        self.items = list(items)
        self.calls = 0

    def __call__(self, **kwargs: Any) -> Any:
        self.calls += 1
        item = self.items.pop(0)
        if isinstance(item, BaseException):
            raise item
        return item


def openai_client(create: Any) -> Any:
    completions = SimpleNamespace(create=create)
    return SimpleNamespace(chat=SimpleNamespace(completions=completions), max_retries=2)


def anthropic_client(create: Any) -> Any:
    return SimpleNamespace(messages=SimpleNamespace(create=create), max_retries=2)


def recorder() -> Recorder:
    return Recorder(clock=VirtualClock(), trace_id="adapter-test")


def no_sleep(_seconds: float) -> None:
    return None
