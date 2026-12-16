"""Anthropic Messages through the harness.

The adapter drives a ``client.messages.create`` callable. It never changes the agent's own client. A client the harness builds is made with ``max_retries=0``
(``build_owned_anthropic_client``), so each HTTP attempt is one attempt record in the logical call's
``extra``. Wrapping an existing client needs no SDK installed; only the owned-client builder imports
``anthropic``.

Streaming TTFT (verified): the time from the request send to the first
``content_block_delta`` whose delta is a ``text_delta`` with non-empty text. ``ping`` and thinking
deltas do not count. Non-streaming calls record ``ttft_ms = None``, never an estimate.

Streamed usage (verified): ``message_start`` carries the input and cache counts, and
``message_delta`` carries cumulative ``output_tokens`` and, on the final event only,
``output_tokens_details``. The adapter overlays the ``message_delta`` values on the start values.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Mapping
from typing import Any

from ...tokens import anthropic_usage
from ..errors import HarnessConfigError
from ._usage_map import get, usage_from_counts
from .attempts import AttemptsFailed, attempts_extra, run_attempts

PROVIDER = "anthropic"
TTFT_REASON_NOT_STREAMING = "not_streaming"
_USAGE_KEYS = (
    "input_tokens", "output_tokens", "cache_read_input_tokens", "cache_creation_input_tokens",
    "cache_creation", "output_tokens_details",
)  # fmt: skip


def build_owned_anthropic_client(**kwargs: Any) -> Any:
    """An ``anthropic.Anthropic`` client the harness owns, with ``max_retries=0`` forced (0 disables
    retries). Imports the optional ``anthropic`` package only when called."""
    if "max_retries" in kwargs:
        raise HarnessConfigError(
            "an owned Anthropic client is built with max_retries=0; do not pass it"
        )
    import anthropic  # the optional SDK

    return anthropic.Anthropic(max_retries=0, **kwargs)


def _usage_dict(raw: Any) -> dict[str, Any]:
    """A plain dict of the usage keys, from a mapping or an SDK object (nested objects too)."""
    out: dict[str, Any] = {}
    for key in _USAGE_KEYS:
        value = get(raw, key)
        if value is None:
            continue
        if key in ("cache_creation", "output_tokens_details"):
            out[key] = {k: get(value, k) for k in _nested_keys(key) if get(value, k) is not None}
        else:
            out[key] = value
    return out


def _nested_keys(key: str) -> tuple[str, ...]:
    if key == "cache_creation":
        return ("ephemeral_5m_input_tokens", "ephemeral_1h_input_tokens")
    return ("thinking_tokens",)


def _merge_usage(start: Mapping[str, Any], delta: Mapping[str, Any]) -> dict[str, Any]:
    merged = dict(start)
    for key, value in delta.items():
        merged[key] = value  # message_delta is cumulative: the later value wins
    return merged


def _text_of(event: Any) -> str:
    delta = get(event, "delta")
    if get(delta, "type") != "text_delta":
        return ""
    text = get(delta, "text")
    return text if isinstance(text, str) else ""


class AnthropicMessagesAdapter:
    name = "anthropic_messages"

    def __init__(
        self,
        client: Any,
        recorder: Any,
        *,
        model_ref: str,
        max_retries: int = 2,
        owned: bool = False,
        sleep: Callable[[float], None] = time.sleep,
        clock: Callable[[], float] = time.monotonic,
    ):
        provider, sep, model = model_ref.partition(":")
        if provider != PROVIDER or not sep or not model:
            raise HarnessConfigError(
                f"AnthropicMessagesAdapter needs 'anthropic:<model>', got {model_ref!r}"
            )
        self._client = client
        self._rec = recorder
        self._model = model
        self._max_retries = max_retries
        self._sleep = sleep
        self._clock = clock
        self.owned = owned

    def create(self, **kwargs: Any) -> Any:
        """One logical call. Returns the SDK message, or for ``stream=True`` the list of events.
        The step's ``extra`` holds one record per HTTP attempt and the streaming TTFT."""
        stream = bool(kwargs.get("stream"))
        args = {
            "model": self._model,
            "stream": stream,
            "messages": kwargs.get("messages", []),
        }
        pending = self._rec.start("model", self._model, args, None)
        sent: list[float] = []

        def attempt(_n: int) -> Any:
            sent.append(self._clock())
            return self._client.messages.create(**kwargs)

        try:
            value, records = run_attempts(attempt, max_retries=self._max_retries, sleep=self._sleep)
        except AttemptsFailed as failed:
            self._rec.finish(
                pending,
                error=f"{type(failed.last).__name__}: {failed.last}",
                extra=attempts_extra(failed.attempts, PROVIDER),
            )
            raise failed.last from failed
        extra = attempts_extra(records, PROVIDER)
        try:
            # Consuming the stream can fail after the call succeeded; the step closes with that
            # error rather than staying open.
            if stream:
                events, ttft_ms, usage_dict = self._consume(value, sent[-1])
                extra["ttft_ms"] = ttft_ms  # None when no text delta arrived
                extra["ttft_reason"] = "measured" if ttft_ms is not None else "no_text_delta"
                counts = anthropic_usage(usage_dict) if usage_dict else None
                result: Any = {"events": len(events)}
                returned: Any = events
            else:
                extra["ttft_ms"] = None  # non-streaming: never an estimate
                extra["ttft_reason"] = TTFT_REASON_NOT_STREAMING
                counts = anthropic_usage(get(value, "usage"))
                result = _message_json(value)
                returned = value
        except Exception as exc:
            self._rec.finish(
                pending,
                error=f"{type(exc).__name__}: {exc}",
                extra=attempts_extra(records, PROVIDER),
            )
            raise
        if counts is not None and counts.reasoning is not None:
            extra["reasoning_tokens"] = counts.reasoning
        self._rec.finish(pending, result=result, usage=usage_from_counts(counts), extra=extra)
        return returned

    def _consume(
        self, stream: Any, sent_at: float
    ) -> tuple[list[Any], float | None, dict[str, Any]]:
        """Read the events, timing the first text delta and merging the usage across events."""
        events: list[Any] = []
        first_text_at: float | None = None
        usage: dict[str, Any] = {}
        for event in stream:
            events.append(event)
            kind = get(event, "type")
            if kind == "message_start":
                usage = _usage_dict(get(get(event, "message"), "usage"))
            elif kind == "message_delta":
                usage = _merge_usage(usage, _usage_dict(get(event, "usage")))
            elif kind == "content_block_delta" and first_text_at is None and _text_of(event):
                first_text_at = self._clock()
        ttft_ms = None if first_text_at is None else (first_text_at - sent_at) * 1000.0
        return events, ttft_ms, usage


def _message_json(message: Any) -> Any:
    blocks = get(message, "content") or []
    text = "".join(get(b, "text") or "" for b in blocks if get(b, "type") == "text")
    return {"role": "assistant", "content": text}
