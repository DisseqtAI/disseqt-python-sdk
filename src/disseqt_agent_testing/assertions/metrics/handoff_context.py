"""``handoff_context``: lost context at a handoff, wired to
``Expect.handoff_context``.

The receiver's first model input is the request of the first model call whose step carries the
receiver's name in ``Step.agent``. That name comes from the harness: while a fake of kind
``subagent`` runs its handler, ``harness.recorder.agent_scope`` sets a context variable to the
sub-agent's name, and the recorder stamps every step started in that context with it. The model
input is the recorded ``args["messages"]`` of that step. Each required fact must appear in the
text of those messages (plain substring, case-sensitive). A fact that is only in
the sender's history is therefore missing. With no model call by the receiver the check is
skipped as ``data_unavailable``, never passed.
"""

from collections.abc import Mapping
from typing import Any

from ...models import Expect, Step
from ..config import EvalConfig
from .base import BaseMetric, EvalContext, MetricResult
from .registry import register_metric


def _input_text(step: Step) -> str:
    """The text of every message in one recorded model request, joined by newlines."""
    messages = step.args.get("messages")
    if not isinstance(messages, (list, tuple)):
        return ""
    parts = [
        m["content"] for m in messages
        if isinstance(m, Mapping) and isinstance(m.get("content"), str)
    ]  # fmt: skip
    return "\n".join(parts)


@register_metric("handoff_context", "1")
class HandoffContext(BaseMetric):
    rank = 96

    def params(self, expect: Expect, config: EvalConfig) -> dict[str, Any]:
        spec = expect.handoff_context
        return {} if spec is None else {
            "receiver": spec.receiver, "required_facts": list(spec.required_facts),
        }  # fmt: skip

    def applicable(self, expect: Expect, config: EvalConfig) -> bool:
        return expect.handoff_context is not None

    def evaluate(self, ctx: EvalContext) -> MetricResult:
        spec = ctx.expect.handoff_context
        assert spec is not None
        first = next(
            (s for s in sorted(ctx.run.steps, key=lambda s: s.seq)
             if s.kind == "model" and s.agent == spec.receiver),
            None,
        )  # fmt: skip
        if first is None:
            return self.skip(
                ctx,
                "data_unavailable",
                f"no model call was recorded for sub-agent {spec.receiver!r}",
            )
        text = _input_text(first)
        missing = [fact for fact in spec.required_facts if fact not in text]
        present = len(spec.required_facts) - len(missing)
        passed = not missing
        return self.ok(
            ctx, present / len(spec.required_facts), passed,
            reason_code=None if passed else "handoff_context.missing_fact",
            reason="" if passed else (
                f"the first model input of {spec.receiver!r} lacks: {', '.join(missing)}"
            ),
            details={"receiver": spec.receiver, "seq": first.seq, "missing": missing},
        )  # fmt: skip
