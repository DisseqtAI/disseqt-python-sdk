"""Agent-side token totals. Counts only: no price is computed anywhere.

A model call with no usage is unknown for every token type. A token type the vendor did not report
for a call is unknown for that call. An unknown count is ``None``, never 0, and a total that
includes any unknown count is ``None``, never a partial sum.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

# Token type to the ``Usage`` field that holds its count. ``input`` is the total input (uncached
# plus cache reads and writes). ``reasoning`` is billed inside ``output``, so it is not added again.
TOKEN_FIELDS: Mapping[str, str] = {
    "input": "input_tokens",
    "output": "output_tokens",
    "cache_read": "cache_read_tokens",
    "cache_write_5m": "cache_write_5m_tokens",
    "cache_write_1h": "cache_write_1h_tokens",
    "reasoning": "reasoning_tokens",
}


@dataclass(frozen=True, slots=True)
class TypeTotal:
    total: int | None
    known_calls: int
    unknown_calls: int


@dataclass(frozen=True, slots=True)
class RunTokens:
    """Token totals of one run. ``total`` is input plus output tokens, ``None`` when unknown."""

    types: Mapping[str, TypeTotal]
    total: int | None

    def to_dict(self) -> dict[str, Any]:
        return {
            "total": self.total,
            "types": {
                name: {"total": t.total, "known_calls": t.known_calls, "unknown_calls": t.unknown_calls}
                for name, t in self.types.items()
            },
        }  # fmt: skip


def _model_steps(steps: Sequence[Any]) -> list[Any]:
    return [s for s in steps if getattr(s, "kind", None) == "model"]


def _count(step: Any, field: str) -> int | None:
    usage = getattr(step, "usage", None)
    if usage is None:
        return None
    value = getattr(usage, field, None)
    return value if isinstance(value, int) and not isinstance(value, bool) else None


def run_tokens(steps: Sequence[Any]) -> RunTokens:
    """Per token type, the summed count and the number of known and unknown model calls."""
    model = _model_steps(steps)
    types: dict[str, TypeTotal] = {}
    for name, field in TOKEN_FIELDS.items():
        counts = [_count(step, field) for step in model]
        known = [c for c in counts if c is not None]
        unknown = len(counts) - len(known)
        types[name] = TypeTotal(None if unknown else sum(known), len(known), unknown)
    input_total, output_total = types["input"].total, types["output"].total
    total = None if input_total is None or output_total is None else input_total + output_total
    return RunTokens(types, total)


def tokens_per_success(totals: Sequence[int | None], passed: Sequence[bool]) -> float | None:
    """Total tokens of every trial divided by the number of passed trials. ``None``
    if no trial passed, or if any trial's token total is unknown."""
    if len(totals) != len(passed):
        raise ValueError("totals and passed must have one entry per trial")
    if any(t is None for t in totals):
        return None
    wins = sum(1 for p in passed if p)
    if wins == 0:
        return None
    return sum(int(t) for t in totals if t is not None) / wins


ATTRIBUTION_LABEL = "our_attribution"  # our extension, not a sourced standard


def _call_total(step: Any) -> int | None:
    inp, out = _count(step, "input_tokens"), _count(step, "output_tokens")
    return None if inp is None or out is None else inp + out


def handoff_tokens(steps: Sequence[Any]) -> dict[str, Any]:
    """The tokens of the model calls each sub-agent made, attributed by ``step.agent``.

    Labelled ``our_attribution`` in every report. A call with no ``agent`` is the supervisor's and
    is reported as ``unattributed``. An agent whose calls include an unknown count gets ``None``,
    never a partial sum.
    """
    per_agent: dict[str, dict[str, Any]] = {}
    unattributed: dict[str, Any] = {"calls": 0, "tokens": 0}
    for step in _model_steps(steps):
        agent = getattr(step, "agent", None)
        tokens = _call_total(step)
        bucket = unattributed if agent is None else per_agent.setdefault(
            agent, {"calls": 0, "tokens": 0}
        )  # fmt: skip
        bucket["calls"] += 1
        if tokens is None or bucket["tokens"] is None:
            bucket["tokens"] = None
        else:
            bucket["tokens"] += tokens
    return {"label": ATTRIBUTION_LABEL, "per_agent": per_agent, "unattributed": unattributed}
