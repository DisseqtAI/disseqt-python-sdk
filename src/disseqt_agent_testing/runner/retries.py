"""Retry accounting.

Two rules. A harness-owned provider call is counted per HTTP attempt, from the step's ``extra``
(``harness/adapters/attempts.py``). The agent under test is never reconfigured, so its own retries
are invisible to us: its retry metrics are ``not_measured``, with the reason stated, never ``0``.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from ..harness.adapters.attempts import ATTEMPTS_KEY

AGENT_NOT_INSTRUMENTED = "agent_client_not_instrumented"
NO_INSTRUMENTED_CALLS = "no_instrumented_calls"


def agent_retry_metrics() -> dict[str, Any]:
    """The agent under test's retry metrics. Always ``not_measured`` never zero."""
    return {"status": "not_measured", "reason": AGENT_NOT_INSTRUMENTED}


def retry_summary(steps: Sequence[Any]) -> dict[str, Any]:
    """Retries over the harness-owned logical calls of one run.

    ``retries_per_logical_call`` is ``retries / logical calls``. ``backoff_ms`` is the total wait
    the harness added, so latency can be reported with and without it. A run with no
    instrumented call is ``not_measured``, not zero.
    """
    logical = 0
    attempts = 0
    backoff = 0.0
    duration = 0.0
    for step in steps:
        extra = getattr(step, "extra", None) or {}
        records = extra.get(ATTEMPTS_KEY)
        if not records:
            continue
        logical += 1
        attempts += len(records)
        backoff += float(extra.get("backoff_ms", 0.0))
        duration += float(getattr(step, "duration_ms", None) or 0.0)
    if logical == 0:
        return {"status": "not_measured", "reason": NO_INSTRUMENTED_CALLS}
    retries = attempts - logical
    return {
        "status": "measured",
        "logical_calls": logical,
        "attempts": attempts,
        "retries": retries,
        "retries_per_logical_call": retries / logical,
        "backoff_ms": backoff,
        "duration_ms": duration,
        "duration_ms_excluding_backoff": max(duration - backoff, 0.0),
    }
