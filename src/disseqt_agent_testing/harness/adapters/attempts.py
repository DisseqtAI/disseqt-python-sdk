"""Harness-owned retries with one record per HTTP attempt.

Only a client that the harness builds (``max_retries=0``) is retried here, so every attempt is
visible and counted. The retry decision uses ``runner/classify.py``: a provider error (429, 5xx,
transport) is retried, and anything else is not. Backoff is deterministic (no jitter) and the sleep
is injected, so tests never wait. Nothing in this module imports a provider SDK.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, TypeVar

from ...runner.classify import PROVIDER, classify_error

T = TypeVar("T")

ATTEMPTS_KEY = "provider_attempts"
DEFAULT_MAX_RETRIES = 2
DEFAULT_BASE_BACKOFF_S = 0.5
DEFAULT_CAP_BACKOFF_S = 8.0


@dataclass(frozen=True, slots=True)
class AttemptRecord:
    """One HTTP attempt. ``backoff_ms`` is the wait before this attempt (0 for the first)."""

    number: int
    outcome: str  # "ok" | "error"
    error_type: str | None
    status: int | None
    backoff_ms: float

    def as_json(self) -> dict[str, Any]:
        return {
            "n": self.number, "outcome": self.outcome, "error_type": self.error_type,
            "status": self.status, "backoff_ms": self.backoff_ms,
        }  # fmt: skip


class AttemptsFailed(Exception):
    """Every attempt failed. ``last`` is the final exception, ``attempts`` the records."""

    def __init__(self, last: BaseException, attempts: tuple[AttemptRecord, ...]):
        super().__init__(f"{type(last).__name__}: {last}")
        self.last = last
        self.attempts = attempts


def is_provider_error(exc: BaseException) -> bool:
    """The exception's type name decides (generic HTTP types also need a 429/5xx)."""
    message = str(exc)
    return classify_error(type(exc).__name__, message) == PROVIDER


def backoff_s(retry_index: int, base_s: float, cap_s: float) -> float:
    """Wait before retry ``retry_index`` (1 for the first retry): base doubled each time, capped."""
    return float(min(base_s * (2 ** (retry_index - 1)), cap_s))


def run_attempts(
    call: Callable[[int], T],
    *,
    max_retries: int = DEFAULT_MAX_RETRIES,
    base_backoff_s: float = DEFAULT_BASE_BACKOFF_S,
    cap_backoff_s: float = DEFAULT_CAP_BACKOFF_S,
    sleep: Callable[[float], None] = time.sleep,
    retryable: Callable[[BaseException], bool] = is_provider_error,
) -> tuple[T, tuple[AttemptRecord, ...]]:
    """Run ``call(attempt_number)`` until it succeeds or the retries are spent.

    Returns ``(value, records)``. On failure raises ``AttemptsFailed`` with every record. A
    non-retryable exception is recorded as the only failed attempt and re-raised as-is, wrapped
    in ``AttemptsFailed`` so the caller always gets the records.
    """
    if max_retries < 0:
        raise ValueError("max_retries must be 0 or more")
    records: list[AttemptRecord] = []
    for number in range(1, max_retries + 2):
        backoff_ms = 0.0
        if number > 1:
            wait = backoff_s(number - 1, base_backoff_s, cap_backoff_s)
            backoff_ms = wait * 1000.0
            sleep(wait)
        try:
            value = call(number)
        except BaseException as exc:  # noqa: BLE001 - every failure is recorded, then re-decided
            status = getattr(exc, "status_code", None)
            records.append(
                AttemptRecord(
                    number, "error", type(exc).__name__,
                    status if isinstance(status, int) else None, backoff_ms,
                )  # fmt: skip
            )
            if number > max_retries or not retryable(exc):
                raise AttemptsFailed(exc, tuple(records)) from exc
            continue
        records.append(AttemptRecord(number, "ok", None, None, backoff_ms))
        return value, tuple(records)
    raise AssertionError("unreachable: the loop returns or raises")  # pragma: no cover


def attempts_extra(records: tuple[AttemptRecord, ...], provider: str) -> dict[str, Any]:
    """The step ``extra`` for one logical call: the per-attempt records and their totals."""
    return {
        "provider": provider,
        ATTEMPTS_KEY: [r.as_json() for r in records],
        "logical_call": True,
        "retries": max(len(records) - 1, 0),
        "backoff_ms": sum(r.backoff_ms for r in records),
    }
