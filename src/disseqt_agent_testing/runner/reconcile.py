"""Compare the harness's token totals per UTC day with a provider report.

Pure functions over fixture data. No network and no scheduled job: ``RECONCILIATION_SCHEDULED`` is
``False`` and stays so until billing-export access is confirmed. A day is flagged when
``|harness - provider| > max(1 percent of provider, 1000 tokens)``. For integer token counts the
integer floor of the 1 percent value gives the same flag decision as the exact comparison.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from datetime import datetime, timezone

RECONCILIATION_SCHEDULED = False  # No job until billing-export access is confirmed
RELATIVE_TOLERANCE_PERCENT = 1  # 1 percent of the provider count
ABSOLUTE_FLOOR_TOKENS = 1000

OK = "ok"
FLAGGED = "flagged"
MISSING_PROVIDER = "missing_provider"  # harness has tokens, provider report does not: reported
MISSING_HARNESS = "missing_harness"  # provider has tokens, harness has no run that day: reported
UNKNOWN_HARNESS_TOKENS = "unknown_harness_tokens"  # a run that day has unknown tokens: not compared


@dataclass(frozen=True, slots=True)
class DayResult:
    day: str
    status: str
    harness_tokens: int | None
    provider_tokens: int | None
    delta_tokens: int | None
    tolerance_tokens: int | None


def utc_day(started_at: str) -> str:
    """The UTC calendar day of an ISO-8601 timestamp (``Z`` or an offset). Naive values are
    rejected, since they have no zone to convert from."""
    text = started_at.strip().replace("Z", "+00:00")
    moment = datetime.fromisoformat(text)
    if moment.tzinfo is None:
        raise ValueError(f"timestamp needs a timezone: {started_at!r}")
    return moment.astimezone(timezone.utc).date().isoformat()


def harness_daily_tokens(runs: Iterable[tuple[str, int | None]]) -> dict[str, int | None]:
    """Sum ``(started_at, tokens)`` by UTC day. A day with any unknown count is ``None`` (unknown),
    never a partial sum."""
    totals: dict[str, int | None] = {}
    for started_at, tokens in runs:
        day = utc_day(started_at)
        if day not in totals:
            totals[day] = 0
        if tokens is None or totals[day] is None:
            totals[day] = None
        else:
            totals[day] = totals[day] + tokens  # type: ignore[operator]
    return totals


def tolerance_tokens(provider_tokens: int) -> int:
    """``max(1 percent of the provider count, 1000 tokens)``, as an integer."""
    return max(provider_tokens // 100, ABSOLUTE_FLOOR_TOKENS)


def reconcile(harness: Mapping[str, int | None], provider: Mapping[str, int]) -> list[DayResult]:
    """One result per day in either input, sorted by day."""
    results: list[DayResult] = []
    for day in sorted(set(harness) | set(provider)):
        p = provider.get(day)
        if day not in harness:
            results.append(DayResult(day, MISSING_HARNESS, None, p, None, None))
            continue
        h = harness[day]
        if p is None:
            results.append(DayResult(day, MISSING_PROVIDER, h, None, None, None))
            continue
        if h is None:
            results.append(
                DayResult(day, UNKNOWN_HARNESS_TOKENS, None, p, None, tolerance_tokens(p))
            )
            continue
        delta = h - p
        limit = tolerance_tokens(p)
        status = FLAGGED if abs(delta) > limit else OK
        results.append(DayResult(day, status, h, p, delta, limit))
    return results


def flagged_days(results: Iterable[DayResult]) -> list[str]:
    """Days that need attention: a difference beyond tolerance, or a missing record on either side."""
    return [r.day for r in results if r.status != OK]
