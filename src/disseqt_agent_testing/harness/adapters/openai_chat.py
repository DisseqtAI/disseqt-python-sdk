"""OpenAI Chat Completions through the harness.

The adapter drives a ``client.chat.completions.create`` callable. It never changes the agent's own
client. A client the harness builds is made with ``max_retries=0``
(``build_owned_openai_client``), so every HTTP attempt is one attempt record in the logical call's
``extra``. Wrapping an existing client needs no SDK installed; only the owned-client builder
imports ``openai``.

Streaming: time to first token is ``None`` with reason ``unverified``. The first-token event for
Chat Completions is UNVERIFIED. Streamed usage is taken from a chunk that carries it.
The adapter never sets ``stream_options``, whose parameter name is also UNVERIFIED.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from typing import Any

from ...tokens import TokenCounts, openai_usage
from ..errors import HarnessConfigError
from ._usage_map import get, usage_from_counts
from .attempts import AttemptsFailed, attempts_extra, run_attempts

PROVIDER = "openai"
TTFT_REASON_UNVERIFIED = "unverified"
TTFT_REASON_NOT_STREAMING = "not_streaming"


def build_owned_openai_client(**kwargs: Any) -> Any:
    """An ``openai.OpenAI`` client the harness owns, with ``max_retries=0`` forced. The SDK then
    never retries behind the harness. Imports the optional ``openai`` package only when called."""
    if "max_retries" in kwargs:
        raise HarnessConfigError(
            "an owned OpenAI client is built with max_retries=0; do not pass it"
        )
    import openai  # the optional SDK

    return openai.OpenAI(max_retries=0, **kwargs)


class OpenAIChatAdapter:
    name = "openai_chat"

    def __init__(
        self,
        client: Any,
        recorder: Any,
        *,
        model_ref: str,
        max_retries: int = 2,
        owned: bool = False,
        sleep: Callable[[float], None] = time.sleep,
    ):
        provider, sep, model = model_ref.partition(":")
        if provider != PROVIDER or not sep or not model:
            raise HarnessConfigError(f"OpenAIChatAdapter needs 'openai:<model>', got {model_ref!r}")
        self._client = client
        self._rec = recorder
        self._model = model
        self._max_retries = max_retries
        self._sleep = sleep
        self.owned = owned

    def create(self, **kwargs: Any) -> Any:
        """One logical call. Returns the SDK response, or the list of stream chunks when
        ``stream=True``. One step is recorded; its ``extra`` holds one record per HTTP attempt."""
        stream = bool(kwargs.get("stream"))
        args = {"model": self._model, "stream": stream, "messages": kwargs.get("messages", [])}
        pending = self._rec.start("model", self._model, args, None)
        try:
            value, records = run_attempts(
                lambda _n: self._client.chat.completions.create(**kwargs),
                max_retries=self._max_retries,
                sleep=self._sleep,
            )
        except AttemptsFailed as failed:
            self._rec.finish(
                pending,
                error=f"{type(failed.last).__name__}: {failed.last}",
                extra=attempts_extra(failed.attempts, PROVIDER),
            )
            raise failed.last from failed
        try:
            # Reading the stream and the usage can fail after the call succeeded. The step must
            # still close with that error, not stay open and be reported as abandoned.
            result: Any = value
            usage_raw: Any = get(value, "usage")
            if stream:
                result = list(value)
                usage_raw = None
                for chunk in result:  # usage arrives on a chunk only when the server sends it
                    if get(chunk, "usage") is not None:
                        usage_raw = get(chunk, "usage")
                ttft_reason = TTFT_REASON_UNVERIFIED
            else:
                ttft_reason = TTFT_REASON_NOT_STREAMING
            extra = attempts_extra(records, PROVIDER)
            extra["ttft_ms"] = None  # never an estimate
            extra["ttft_reason"] = ttft_reason
            counts: TokenCounts | None = openai_usage(usage_raw)
            if counts is not None:
                extra["reasoning_tokens"] = counts.reasoning
            body = _result_json(result, stream)
        except Exception as exc:
            self._rec.finish(
                pending,
                error=f"{type(exc).__name__}: {exc}",
                extra=attempts_extra(records, PROVIDER),
            )
            raise
        self._rec.finish(pending, result=body, usage=usage_from_counts(counts), extra=extra)
        return result


def _result_json(result: Any, stream: bool) -> Any:
    if stream:
        return {"chunks": len(result)}
    choices = get(result, "choices") or []
    message = get(choices[0], "message") if choices else None
    return {"role": "assistant", "content": get(message, "content")}
