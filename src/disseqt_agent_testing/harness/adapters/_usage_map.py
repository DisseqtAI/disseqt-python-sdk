"""Shared mapping from normalized token counts to the recorder's ``Usage``.

Token counts are recorded as reported. A count the vendor did not report stays ``None`` (unknown),
never 0.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from ...models import Usage
from ...tokens import TokenCounts


def usage_from_counts(counts: TokenCounts | None) -> Usage | None:
    if counts is None:
        return None
    return Usage(
        input_tokens=counts.input,
        output_tokens=counts.output,
        cache_read_tokens=counts.cache_read,
        cache_write_5m_tokens=counts.cache_write_5m,
        cache_write_1h_tokens=counts.cache_write_1h,
        reasoning_tokens=counts.reasoning,
    )


def get(obj: Any, name: str) -> Any:
    """A field of a mapping or an SDK object; ``None`` when absent."""
    if obj is None:
        return None
    if isinstance(obj, Mapping):
        return obj.get(name)
    return getattr(obj, name, None)
