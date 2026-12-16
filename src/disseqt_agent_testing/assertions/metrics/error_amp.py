"""``error_amplification``, wired to ``Expect.error_amplification``.

The ratio is defined in ``redundancy.error_amplification`` (our definition, not a sourced
standard): calls after the first errored call that also errored, over the calls after it. A run
with no errored call is not applicable (nothing to amplify). The value is ``1 - ratio``.
"""

from typing import Any

from ...models import Expect
from ..config import EvalConfig
from .base import BaseMetric, EvalContext, MetricResult
from .redundancy import error_amplification
from .registry import register_metric


@register_metric("error_amplification", "1")
class ErrorAmplificationMetric(BaseMetric):
    rank = 95

    def params(self, expect: Expect, config: EvalConfig) -> dict[str, Any]:
        spec = expect.error_amplification
        return {} if spec is None else {"max_ratio": spec.max_ratio}

    def applicable(self, expect: Expect, config: EvalConfig) -> bool:
        return expect.error_amplification is not None

    def evaluate(self, ctx: EvalContext) -> MetricResult:
        spec = ctx.expect.error_amplification
        assert spec is not None
        amp = error_amplification(ctx.run.steps)
        if amp.ratio is None:
            return self.skip(ctx, "not_applicable", "no call errored in this run")
        passed = amp.ratio <= spec.max_ratio + 1e-9
        return self.ok(
            ctx, 1.0 - amp.ratio, passed,
            reason_code=None if passed else "error_amplification.exceeded",
            reason="" if passed else (
                f"{amp.errored_after} of {amp.after} calls after the root error (step "
                f"{amp.root}) also errored (ratio {amp.ratio:.2f} > {spec.max_ratio:g})"
            ),
            details={"root": amp.root, "after": amp.after, "errored_after": amp.errored_after,
                     "ratio": amp.ratio, "max_ratio": spec.max_ratio},
        )  # fmt: skip
