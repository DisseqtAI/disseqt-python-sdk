"""Redundancy ratios and error amplification.

Both are pure functions over a run's recorded steps. Neither judges meaning: redundancy counts
exact repeats only (same name and same arguments), so a paraphrased repeat is not caught. A
retry directly after the same call failed is exempt, matching the loop metric.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from ...models import Expect, Step
from ..canonical import args_hash
from ..config import EvalConfig
from .base import BaseMetric, EvalContext, MetricResult
from .registry import register_metric

SCOPES: tuple[str, ...] = ("tool", "handoff")
_SCOPE_KIND = {"tool": "tool", "handoff": "subagent"}


@dataclass(frozen=True, slots=True)
class Redundancy:
    scope: str
    total: int
    duplicates: int
    ratio: float | None  # None when there are no calls in the scope


def _calls(steps: Sequence[Step], kind: str) -> list[Step]:
    return sorted((s for s in steps if s.kind == kind), key=lambda s: s.seq)


def redundancy(steps: Sequence[Step], scope: str) -> Redundancy:
    """Duplicate calls in one scope over all calls in that scope.

    A call is a duplicate when its (name, arguments) signature occurs more than once among the
    calls in the scope, so every member of a repeated group counts, not only the later ones. A
    retry is exempt: a call that repeats the signature of the call immediately before it, when
    that call errored. Exempt retries are left out of the occurrence counts, so they neither
    count as duplicates nor make the call they repeat count as one.
    """
    if scope not in SCOPES:
        raise ValueError(f"scope must be one of {list(SCOPES)}")
    calls = _calls(steps, _SCOPE_KIND[scope])
    keys = [(step.name, args_hash(step.args)) for step in calls]
    retry = [False] * len(calls)
    for i in range(1, len(calls)):
        retry[i] = keys[i] == keys[i - 1] and calls[i - 1].error is not None
    occurrences = Counter(key for key, is_retry in zip(keys, retry, strict=True) if not is_retry)
    duplicates = sum(
        1
        for key, is_retry in zip(keys, retry, strict=True)
        if not is_retry and occurrences[key] > 1
    )
    total = len(calls)
    return Redundancy(scope, total, duplicates, None if total == 0 else duplicates / total)


@dataclass(frozen=True, slots=True)
class ErrorAmplification:
    root: int | None  # seq of the first errored call, or None
    after: int  # calls after the root
    errored_after: int
    ratio: float | None  # None when there is no root error


def error_amplification(steps: Sequence[Step]) -> ErrorAmplification:
    """Our definition, not a sourced standard: the calls after the first errored call that also
    errored, divided by the calls after it. With no root error the ratio is
    ``None``; with a root error and nothing after it the ratio is ``0.0``."""
    calls = [s for s in sorted(steps, key=lambda s: s.seq) if s.kind in ("tool", "subagent")]
    root_at = next((i for i, s in enumerate(calls) if s.error is not None), None)
    if root_at is None:
        return ErrorAmplification(None, 0, 0, None)
    after = calls[root_at + 1 :]
    errored = sum(1 for s in after if s.error is not None)
    ratio = 0.0 if not after else errored / len(after)
    return ErrorAmplification(calls[root_at].seq, len(after), errored, ratio)


@register_metric("redundancy", "1")
class RedundancyMetric(BaseMetric):
    """Wired to ``Expect.redundancy``. The value is ``1 - duplicate ratio`` (higher is less
    redundant); the check passes when the ratio is at most ``max_duplicate_ratio``."""

    rank = 94

    def params(self, expect: Expect, config: EvalConfig) -> dict[str, Any]:
        spec = expect.redundancy
        return {} if spec is None else {
            "max_duplicate_ratio": spec.max_duplicate_ratio, "scope": spec.scope,
        }  # fmt: skip

    def applicable(self, expect: Expect, config: EvalConfig) -> bool:
        return expect.redundancy is not None

    def evaluate(self, ctx: EvalContext) -> MetricResult:
        spec = ctx.expect.redundancy
        assert spec is not None
        found = redundancy(ctx.run.steps, spec.scope)
        if found.ratio is None:
            return self.skip(ctx, "not_applicable", f"no {spec.scope} calls in this run")
        passed = found.ratio <= spec.max_duplicate_ratio + 1e-9
        return self.ok(
            ctx, 1.0 - found.ratio, passed,
            reason_code=None if passed else "redundancy.exceeded",
            reason="" if passed else (
                f"{found.duplicates} of {found.total} {spec.scope} calls repeat an identical call "
                f"(ratio {found.ratio:.2f} > {spec.max_duplicate_ratio:g})"
            ),
            details={"scope": spec.scope, "total": found.total, "duplicates": found.duplicates,
                     "ratio": found.ratio, "max_duplicate_ratio": spec.max_duplicate_ratio},
        )  # fmt: skip
