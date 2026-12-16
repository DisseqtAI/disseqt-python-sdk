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
    counted calls in the scope. A call is exempt, and left out of the counts, when it is a retry:
    the latest earlier call with the same signature errored, however many other calls came in
    between (a parallel batch can interleave them). A call that errored is exempt too: a failed
    call produced nothing, so it is not a redundant repeat of the call that later succeeded.
    """
    if scope not in SCOPES:
        raise ValueError(f"scope must be one of {list(SCOPES)}")
    calls = _calls(steps, _SCOPE_KIND[scope])
    keys = [(step.name, args_hash(step.args)) for step in calls]
    exempt = [calls[i].error is not None for i in range(len(calls))]
    last_by_key: dict[tuple[str, str], int] = {}
    for i, key in enumerate(keys):
        earlier = last_by_key.get(key)
        if earlier is not None and calls[earlier].error is not None:
            exempt[i] = True  # a retry of a call that errored
        last_by_key[key] = i
    occurrences = Counter(key for key, skip in zip(keys, exempt, strict=True) if not skip)
    duplicates = sum(
        1 for key, skip in zip(keys, exempt, strict=True) if not skip and occurrences[key] > 1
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
