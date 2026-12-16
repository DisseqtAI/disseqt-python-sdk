"""``merge``: result-merge fact coverage, wired to ``Expect.merge``.

Every required fact must appear in the final answer. Both sides are normalized the same way
(case-folded, whitespace collapsed), then a plain substring test decides. Judge-based detection of
conflicting facts is not part of this check. A missing answer fails with
``answer.no_output``, the code the ``answer`` metric uses.
"""

import re
from typing import Any

from ...models import Expect
from ..config import EvalConfig
from .base import BaseMetric, EvalContext, MetricResult
from .registry import register_metric

_SPACES = re.compile(r"\s+")


def normalize_fact(text: str) -> str:
    """Lowercase and single-spaced (the only normalization applied)."""
    return _SPACES.sub(" ", text.lower()).strip()


@register_metric("merge", "1")
class Merge(BaseMetric):
    rank = 97

    def params(self, expect: Expect, config: EvalConfig) -> dict[str, Any]:
        spec = expect.merge
        return (
            {}
            if spec is None
            else {"required_facts": [normalize_fact(f) for f in spec.required_facts]}
        )

    def applicable(self, expect: Expect, config: EvalConfig) -> bool:
        return expect.merge is not None

    def evaluate(self, ctx: EvalContext) -> MetricResult:
        spec = ctx.expect.merge
        assert spec is not None
        facts = list(spec.required_facts)
        text = ctx.run.final_text
        if text is None:
            return self.ok(
                ctx, 0.0, False, reason_code="answer.no_output",
                reason="the agent produced no answer",
                details={"missing": facts, "present": 0},
            )  # fmt: skip
        answer = normalize_fact(text)
        missing = [fact for fact in facts if normalize_fact(fact) not in answer]
        present = len(facts) - len(missing)
        passed = not missing
        return self.ok(
            ctx, present / len(facts), passed,
            reason_code=None if passed else "merge.missing_fact",
            reason="" if passed else f"the final answer lacks required fact(s): {', '.join(missing)}",
            details={"missing": missing, "present": present, "required": len(facts)},
        )  # fmt: skip
