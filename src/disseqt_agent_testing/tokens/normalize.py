"""Token counts per model call, normalized from each vendor's usage object.

Pure normalization: each function maps one raw usage object (a dict, or an SDK object with the same
attribute names) to ``TokenCounts``. A field that is absent is ``None`` (unknown), never 0. ``input``
is the total input in both shapes: uncached input plus cache reads and cache writes.

- Anthropic: ``input_tokens`` excludes cache tokens. Total input is ``input_tokens`` plus
  ``cache_read_input_tokens`` plus ``cache_creation_input_tokens``. Cache writes are split by
  ``cache_creation.ephemeral_5m_input_tokens`` and ``ephemeral_1h_input_tokens``. Thinking tokens
  come from ``output_tokens_details.thinking_tokens``.
- OpenAI: ``prompt_tokens`` already includes ``cached_tokens``, so it is the total input. Reasoning
  comes from ``completion_tokens_details.reasoning_tokens``. Chat Completions reports no cache write
  count, so both cache write fields stay unknown.

Reasoning tokens are billed inside the output count, so they are recorded but never added again.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True, slots=True)
class TokenCounts:
    """Token counts of one model call. ``None`` means the vendor did not report the figure."""

    input: int | None
    output: int | None
    cache_read: int | None = None
    cache_write_5m: int | None = None
    cache_write_1h: int | None = None
    reasoning: int | None = None
    # Inconsistent figures the vendor sent (a split that does not add up, reasoning above the
    # output it is billed inside). The affected fields are then unknown, and the reason is kept.
    warnings: tuple[str, ...] = ()


def _field(raw: Any, name: str) -> Any:
    if raw is None:
        return None
    if isinstance(raw, Mapping):
        return raw.get(name)
    return getattr(raw, name, None)


def _int(value: Any) -> int | None:
    """A non-negative int, or ``None``. Booleans and garbage are unknown, never 0."""
    if value is None or isinstance(value, bool) or not isinstance(value, int):
        return None
    return value if value >= 0 else None


def anthropic_usage(raw: Any) -> TokenCounts | None:
    """Normalize an Anthropic ``usage`` object. ``None`` if the usage is missing entirely."""
    if raw is None:
        return None
    uncached = _int(_field(raw, "input_tokens"))
    output = _int(_field(raw, "output_tokens"))
    cache_read = _int(_field(raw, "cache_read_input_tokens"))
    creation = _int(_field(raw, "cache_creation_input_tokens"))
    breakdown = _field(raw, "cache_creation")
    w5 = _int(_field(breakdown, "ephemeral_5m_input_tokens"))
    w1h = _int(_field(breakdown, "ephemeral_1h_input_tokens"))
    warnings: list[str] = []
    if creation == 0:  # no writes at all: the split is known exactly
        w5 = w1h = 0
    elif creation is None and w5 is not None and w1h is not None:
        creation = w5 + w1h
    elif creation is not None and w5 is not None and w1h is not None and w5 + w1h != creation:
        warnings.append(
            f"cache write split ({w5} + {w1h}) does not add up to cache_creation_input_tokens "
            f"({creation}); the split is unknown"
        )
        w5 = w1h = None
    parts = (uncached, cache_read, creation)
    total = None if any(part is None for part in parts) else sum(part or 0 for part in parts)
    thinking = _int(_field(_field(raw, "output_tokens_details"), "thinking_tokens"))
    return TokenCounts(
        input=total,
        output=output,
        cache_read=cache_read,
        cache_write_5m=w5,
        cache_write_1h=w1h,
        reasoning=thinking,
        warnings=tuple(warnings),
    )


def openai_usage(raw: Any) -> TokenCounts | None:
    """Normalize an OpenAI Chat Completions ``usage`` object. ``None`` if missing entirely."""
    if raw is None:
        return None
    prompt = _int(_field(raw, "prompt_tokens"))
    completion = _int(_field(raw, "completion_tokens"))
    cached = _int(_field(_field(raw, "prompt_tokens_details"), "cached_tokens"))
    reasoning = _int(_field(_field(raw, "completion_tokens_details"), "reasoning_tokens"))
    total = prompt
    warnings: list[str] = []
    if prompt is not None and cached is not None and cached > prompt:
        total = None  # inconsistent counts: the total is unknown, not guessed
        warnings.append(
            f"cached_tokens ({cached}) is above prompt_tokens ({prompt}); input is unknown"
        )
    if reasoning is not None and completion is not None and reasoning > completion:
        reasoning = None  # billed inside the output count: a larger figure is not believable
        warnings.append(
            f"reasoning_tokens is above completion_tokens ({completion}); reasoning is unknown"
        )
    return TokenCounts(
        input=total, output=completion, cache_read=cached, reasoning=reasoning,
        warnings=tuple(warnings),
    )  # fmt: skip
