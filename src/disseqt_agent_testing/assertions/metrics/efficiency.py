"""``efficiency``, ``recovery`` and ``wasted_calls``.

Efficiency compares the run's step count with a hand-written ``Expect.reference_steps``. Recovery
and wasted calls use the loop window ``LoopExpect.max_retries_after_error``: an errored call is
recovered when a later call with the same name succeeds within that many calls. All three are
informational: ``passed`` is ``None``, so they never fail a case by themselves. ``min_scores`` may
gate ``efficiency`` and ``recovery``.
"""

from collections.abc import Sequence
from typing import Any

from ...models import Expect, Step
from ..config import EvalConfig
from .base import BaseMetric, EvalContext, MetricResult
from .registry import register_metric


def recovered_calls(calls: Sequence[Step], window: int) -> set[int]:
    """Indices of errored calls that a later successful call of the same name fills within
    ``window`` calls (distance 1 to ``window``). A window of 0 recovers nothing."""
    out: set[int] = set()
    for i, step in enumerate(calls):
        if step.error is None:
            continue
        for j in range(i + 1, min(len(calls), i + window + 1)):
            later = calls[j]
            if later.name == step.name and later.error is None:
                out.add(i)
                break
    return out


def _info(metric: BaseMetric, ctx: EvalContext, value: float, **fields: Any) -> MetricResult:
    """An ok result with ``passed=None``: a measurement that never fails a case by itself."""
    return metric.make(ctx, status="ok", value=value, passed=None, **fields)


def _window(expect: Expect) -> int:
    return expect.loops.max_retries_after_error if expect.loops is not None else 0


@register_metric("efficiency", "1")
class Efficiency(BaseMetric):
    rank = 91
    thresholdable = True

    def params(self, expect: Expect, config: EvalConfig) -> dict[str, Any]:
        return {"reference_steps": expect.reference_steps}

    def applicable(self, expect: Expect, config: EvalConfig) -> bool:
        return expect.reference_steps is not None

    def evaluate(self, ctx: EvalContext) -> MetricResult:
        reference = ctx.expect.reference_steps or 0
        if not ctx.run.model_steps_captured:
            # Without the model calls the step count is only the tool steps: it would look
            # efficient for an agent that did far more work.
            return self.skip(ctx, "data_unavailable", "model calls not captured")
        actual = len(ctx.run.steps)
        if actual == 0:
            return self.skip(ctx, "data_unavailable", "the run recorded no steps")
        value = min(1.0, reference / actual)
        return _info(
            self, ctx, value,
            details={"reference_steps": reference, "steps": actual, "raw_ratio": reference / actual},
        )  # fmt: skip


@register_metric("recovery", "1")
class Recovery(BaseMetric):
    rank = 92
    thresholdable = True

    def params(self, expect: Expect, config: EvalConfig) -> dict[str, Any]:
        return {"window": _window(expect)} if expect.loops is not None else {}

    def applicable(self, expect: Expect, config: EvalConfig) -> bool:
        return expect.loops is not None

    def evaluate(self, ctx: EvalContext) -> MetricResult:
        window = _window(ctx.expect)
        calls = list(ctx.calls())
        errored = [s for s in calls if s.error is not None]
        if not errored:
            return self.skip(ctx, "not_applicable", "no call errored in this run")
        recovered = len(recovered_calls(calls, window))
        return _info(
            self, ctx, recovered / len(errored),
            details={"errors": len(errored), "recovered": recovered, "window": window},
        )  # fmt: skip


@register_metric("wasted_calls", "1")
class WastedCalls(BaseMetric):
    rank = 93

    def params(self, expect: Expect, config: EvalConfig) -> dict[str, Any]:
        return {"window": _window(expect)} if expect.loops is not None else {}

    def applicable(self, expect: Expect, config: EvalConfig) -> bool:
        return expect.loops is not None

    def evaluate(self, ctx: EvalContext) -> MetricResult:
        window = _window(ctx.expect)
        calls = list(ctx.calls())
        if not calls:
            return self.skip(ctx, "not_applicable", "the run made no calls")
        recovered = recovered_calls(calls, window)
        wasted = sum(1 for i, s in enumerate(calls) if s.error is not None and i not in recovered)
        return _info(
            self, ctx, wasted / len(calls),
            details={"calls": len(calls), "wasted": wasted, "window": window},
        )  # fmt: skip
