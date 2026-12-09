"""The overhead of a multi-agent case over its single-agent baseline.

A case may declare ``overhead: {baseline: <case id>, max_ratio: X}``. The baseline is a second
case in the same suite, run by the normal engine under its own declared fakes and seed (the author
keeps them the same). With ``T`` the mean duration of the case's finished runs on the run clock:

    ratio = (T_mas - T_sas) / T_sas        passes when ratio <= max_ratio

Only finished runs count. A case with no finished run, or a baseline with no finished run or a
zero duration, is ``skipped`` with ``data_unavailable``, never a pass. A missing baseline id (or
one that points at itself or at another overhead case) is a configuration error, raised before any
work by ``validate_overhead_pairs`` (exit 3). Handoffs are the route events of the multi-agent
runs, reported as ``handoffs`` (mean over finished runs).

The verdict is applied to the case result after both cases finish (``apply_overheads``), and its
details sit in ``CaseResult.extra["overhead"]``, which is omitted when no case declares overhead.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Sequence
from typing import Any

from .config import SuiteConfigError
from .models import CaseResult, CaseSpec, RepeatRecord

OVERHEAD_KEY = "overhead"


def validate_overhead_pairs(specs: Sequence[CaseSpec]) -> None:
    """Raise ``SuiteConfigError`` when an overhead baseline is missing, points at the case
    itself, or is itself an overhead case. Runs before any case starts."""
    by_id = {spec.case.id: spec for spec in specs}
    for spec in specs:
        spec_overhead = spec.case.overhead
        if spec_overhead is None:
            continue
        baseline = spec_overhead.baseline
        if baseline == spec.case.id:
            raise SuiteConfigError(f"case {spec.case.id!r}: overhead baseline is the case itself")
        other = by_id.get(baseline)
        if other is None:
            raise SuiteConfigError(
                f"case {spec.case.id!r}: overhead baseline {baseline!r} is not in the suite"
            )
        if other.case.overhead is not None:
            raise SuiteConfigError(
                f"case {spec.case.id!r}: overhead baseline {baseline!r} declares its own overhead"
            )


def overhead_ratio(t_mas: float, t_sas: float) -> float:
    """``(T_mas - T_sas) / T_sas``. The caller guarantees ``t_sas > 0``."""
    return (t_mas - t_sas) / t_sas


def _finished(result: CaseResult) -> list[RepeatRecord]:
    return [r for r in result.repeats if r.run_status == "finished"]


def mean_duration_ms(result: CaseResult) -> float | None:
    """Mean run duration over the finished repeats, or None when there is none."""
    durations = [r.duration_ms for r in _finished(result) if r.duration_ms is not None]
    return sum(durations) / len(durations) if durations else None


def mean_handoffs(result: CaseResult) -> float | None:
    counts = [r.handoffs for r in _finished(result) if r.handoffs is not None]
    return sum(counts) / len(counts) if counts else None


def _skipped(reason: str, detail: dict[str, Any]) -> dict[str, Any]:
    return {**detail, "status": "skipped", "reason_code": "data_unavailable", "reason": reason}


def _verdict(mas: CaseResult, sas: CaseResult | None, max_ratio: float) -> dict[str, Any]:
    """The overhead detail for one multi-agent case (see the module docstring)."""
    detail: dict[str, Any] = {"max_ratio": max_ratio, "baseline": None}
    if sas is None:
        return _skipped("the overhead baseline has no result", detail)
    detail["baseline"] = sas.case_id
    t_mas = mean_duration_ms(mas)
    t_sas = mean_duration_ms(sas)
    detail["handoffs"] = mean_handoffs(mas)
    if t_mas is None:
        return _skipped("the multi-agent case has no finished run", detail)
    if t_sas is None or t_sas <= 0:
        return _skipped("the baseline has no finished run with a positive duration", detail)
    ratio = overhead_ratio(t_mas, t_sas)
    passed = ratio <= max_ratio + 1e-9
    detail.update(
        t_mas_ms=round(t_mas, 6), t_sas_ms=round(t_sas, 6), ratio=round(ratio, 6),
        status="passed" if passed else "failed",
    )  # fmt: skip
    if not passed:
        detail.update(
            reason_code="overhead.ratio_exceeded",
            reason=f"overhead ratio {ratio:.3f} is above max_ratio {max_ratio:g}",
        )
    return detail


def apply_overheads(results: list[CaseResult], specs: Sequence[CaseSpec]) -> list[CaseResult]:
    """Return ``results`` with each overhead case's verdict applied. A failed overhead turns a
    passed case into ``failed``; an unmeasurable one turns it into ``skipped``. A case that
    already failed or was skipped keeps its status and only carries the details."""
    wanted = {spec.case.id: spec.case.overhead for spec in specs if spec.case.overhead is not None}
    if not wanted:
        return results
    by_id = {result.case_id: result for result in results}
    out: list[CaseResult] = []
    for result in results:
        spec_overhead = wanted.get(result.case_id)
        if spec_overhead is None:
            out.append(result)
            continue
        detail = _verdict(result, by_id.get(spec_overhead.baseline), spec_overhead.max_ratio)
        extra = {**dict(result.extra), OVERHEAD_KEY: detail}
        changes: dict[str, Any] = {"extra": extra}
        if result.status == "passed" and detail["status"] == "failed":
            changes.update(
                status="failed", reason_code=detail["reason_code"], reason=detail["reason"]
            )
        elif result.status == "passed" and detail["status"] == "skipped":
            changes.update(
                status="skipped", reason_code="data_unavailable", reason=detail["reason"]
            )
        out.append(dataclasses.replace(result, **changes))
    return out
