"""Classify a run's error as the provider's fault, the agent's, or unknown.

The class decides the denominator: a provider error is not the agent's fault and is
excluded from pass^k, while an agent error counts as a failure. Only the exception's type name is
trusted. Message text is read only for generic HTTP error types, so an agent's own message cannot
move a failure into the provider bucket.
"""

from __future__ import annotations

import re

PROVIDER = "provider"
AGENT = "agent"
UNKNOWN = "unknown"

# Exception type names raised by LLM SDKs for rate limits, overload, outages and transport faults.
PROVIDER_ERROR_TYPES: frozenset[str] = frozenset(
    {
        "RateLimitError",
        "APIConnectionError",
        "APITimeoutError",
        "InternalServerError",
        "ServiceUnavailableError",
        "OverloadedError",
        "ProviderUnavailableError",
    }
)
# Generic HTTP error types: provider-side only when the status code says so.
GENERIC_HTTP_TYPES: frozenset[str] = frozenset({"HTTPError", "APIStatusError"})
_PROVIDER_STATUS = re.compile(r"\b(429|5\d\d)\b")


def classify_error(type_name: str | None, message: str = "") -> str:
    """``provider`` | ``agent`` | ``unknown``. ``unknown`` is returned only when there is no type,
    and callers treat it as an agent failure, never as a provider fault."""
    if not type_name:
        return UNKNOWN
    if type_name in PROVIDER_ERROR_TYPES:
        return PROVIDER
    if type_name in GENERIC_HTTP_TYPES and _PROVIDER_STATUS.search(message or ""):
        return PROVIDER
    return AGENT
