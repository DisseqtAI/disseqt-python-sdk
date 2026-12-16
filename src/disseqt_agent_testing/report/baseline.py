"""Baseline storage and regression rules.

A baseline is a committed JSON file, ``.disseqt/baselines/<name>.json``. It holds only what a
comparison needs. Cases are matched by ``case_id`` and compared only when their ``case_digest``
matches; otherwise the case is reported as not comparable. The rules are ours.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ..runner.errors import coded
from ..runner.models import CASE_STATUSES, CaseResult, SuiteResult
from ._atomic import write_text_atomic

BASELINE_SCHEMA = "baseline_v1"
DEFAULT_DROP = 0.2  # ours: a pass^k fall of this size or more is a regression


class BaselineError(ValueError):
    """The baseline file is missing, unreadable or not a ``baseline_v1`` document."""


@dataclass(frozen=True, slots=True)
class Change:
    case_id: str
    rule: str
    detail: str


@dataclass(frozen=True, slots=True)
class Comparison:
    regressions: tuple[Change, ...] = ()
    fixed: tuple[Change, ...] = ()
    new: tuple[Change, ...] = ()
    missing: tuple[Change, ...] = ()
    not_comparable: tuple[Change, ...] = ()
    strict_missing: bool = False
    extra: dict[str, Any] = field(default_factory=dict)

    @property
    def regression(self) -> bool:
        """True when the gate must fail: a regression, or a missing case under strict mode."""
        return bool(self.regressions) or (self.strict_missing and bool(self.missing))


def _decided(rr: Any) -> int:
    return 0 if rr is None else int(rr.n_passed) + int(rr.n_failed)


def _entry(case: CaseResult) -> dict[str, Any]:
    rr = case.repeat_report
    return {
        "case_id": case.case_id,
        "case_digest": case.case_digest,
        "status": case.status,
        "decided": _decided(rr),
        "k": case.k,
        "pass_hat_k": None if rr is None else rr.pass_hat_k,
    }


def snapshot(result: SuiteResult, suite_name: str) -> dict[str, Any]:
    """The baseline document for a run. No timestamps, so re-writing the same run is a no-op."""
    return {
        "schema_version": BASELINE_SCHEMA,
        "suite_name": suite_name,
        "suite_digest": result.suite_digest,
        "cases": [_entry(c) for c in result.cases],
    }


def write_baseline(result: SuiteResult, path: str | Path, suite_name: str) -> None:
    """Atomic write: a temp file in the same directory, then ``os.replace``.

    A run with a case that is not comparable (early stop, ``--only-repeat``, a suite timeout) is
    refused: such a run would become the reference for later comparisons."""
    not_comparable = [c.case_id for c in result.cases if not c.comparable]
    if not_comparable:
        raise BaselineError(
            coded(
                "DSQ-B05",
                detail=f"this run has {len(not_comparable)} case(s) that are not "
                f"comparable ({', '.join(sorted(not_comparable)[:5])}); rerun the full suite",
            )
        )
    target = Path(path)
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        _write_atomic(target, snapshot(result, suite_name))
    except OSError as exc:
        raise BaselineError(coded("DSQ-B04", path=target, detail=exc.strerror or str(exc))) from exc


def _write_atomic(target: Path, document: dict[str, Any]) -> None:
    text = json.dumps(document, indent=2, sort_keys=True, allow_nan=False)
    write_text_atomic(target, text + "\n")


def _require(cond: object, message: str) -> None:
    if not cond:
        raise BaselineError(message)


def _validate_document(data: Any) -> dict[str, Any]:
    """Check the document's shape; raises ``BaselineError`` with the plain reason."""
    _require(isinstance(data, dict), "the top level is not an object")
    _require(
        data.get("schema_version") == BASELINE_SCHEMA,
        f"unsupported baseline schema {data.get('schema_version')!r} (expected {BASELINE_SCHEMA})",
    )
    cases = data.get("cases")
    _require(isinstance(cases, list), "'cases' must be a list")
    seen: set[str] = set()
    for entry in cases:
        _require(isinstance(entry, Mapping), "a case entry must be an object")
        cid = entry.get("case_id")
        _require(isinstance(cid, str) and cid, "a case entry needs a case_id")
        _require(cid not in seen, f"duplicate case_id {cid!r}")
        seen.add(cid)
        _require(isinstance(entry.get("case_digest"), str), f"{cid}: case_digest must be a string")
        _require(
            entry.get("status") in CASE_STATUSES, f"{cid}: unknown status {entry.get('status')!r}"
        )
        pk = entry.get("pass_hat_k")
        _require(pk is None or isinstance(pk, (int, float)), f"{cid}: pass_hat_k must be a number")
        _require(isinstance(entry.get("decided"), int), f"{cid}: decided must be an integer")
        _require(isinstance(entry.get("k"), int), f"{cid}: k must be an integer")
    return dict(data)


def read_baseline(path: str | Path) -> dict[str, Any]:
    """Load and validate a baseline. Each failure is a coded ``BaselineError`` that names the file
    and what to do (DSQ-B01 missing, DSQ-B02 unreadable or not JSON, DSQ-B03 wrong document)."""
    target = Path(path)
    try:
        raw = target.read_text(encoding="utf-8")
    except FileNotFoundError as exc:
        raise BaselineError(coded("DSQ-B01", path=target)) from exc
    except (OSError, UnicodeDecodeError) as exc:
        raise BaselineError(coded("DSQ-B02", path=target, detail=str(exc))) from exc
    try:
        data = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise BaselineError(coded("DSQ-B02", path=target, detail=exc.msg)) from exc
    try:
        return _validate_document(data)
    except BaselineError as exc:
        raise BaselineError(coded("DSQ-B03", path=target, detail=str(exc))) from exc


def _change(case_id: str, rule: str, detail: str) -> Change:
    return Change(case_id, rule, detail)


def compare(
    result: SuiteResult,
    baseline: Mapping[str, Any],
    *,
    drop_threshold: float = DEFAULT_DROP,
    strict_missing: bool = False,
) -> Comparison:
    """Compare a run with a baseline document (already validated by ``read_baseline``)."""
    base = {e["case_id"]: e for e in baseline["cases"]}
    run = {c.case_id: c for c in result.cases}
    regressions: list[Change] = []
    fixed: list[Change] = []
    not_comparable: list[Change] = []
    missing: list[Change] = []
    for cid in sorted(base):
        if cid not in run:
            missing.append(_change(cid, "missing", "in the baseline, not in this run"))
            continue
        old, case = base[cid], run[cid]
        if old["case_digest"] != case.case_digest:
            not_comparable.append(
                _change(cid, "not_comparable", "the case changed since the baseline was written")
            )
            continue
        if not case.comparable:
            # Early-stopped, --only-repeat or timed-out runs are not evidence either way.
            not_comparable.append(
                _change(
                    cid,
                    "not_comparable",
                    "this run's case is not comparable (stopped early, "
                    "a single repeat, or cut off by a timeout)",
                )
            )
            continue
        if old["status"] == "passed" and case.status != "passed":
            # Any way of ceasing to pass is a regression: a skip or an xfail caused by a missing
            # dependency must not let the run exit 0.
            regressions.append(
                _change(cid, "outcome_flip", f"passed in the baseline, now {case.status}")
            )
            continue
        rr = case.repeat_report
        new_pk = None if rr is None else rr.pass_hat_k
        old_pk = old["pass_hat_k"]
        enough = (
            old_pk is not None and new_pk is not None
            and old["decided"] >= old["k"] and _decided(rr) >= case.k
        )  # fmt: skip
        if enough and old_pk - new_pk >= drop_threshold - 1e-9:
            regressions.append(
                _change(
                    cid,
                    "pass_rate_drop",
                    f"pass^k fell from {old_pk:.2f} to {new_pk:.2f} (threshold {drop_threshold:.2f})",
                )
            )
            continue
        if case.status == "passed" and old["status"] != "passed":
            fixed.append(_change(cid, "fixed", f"{old['status']} in the baseline, passed now"))
    new = [_change(cid, "new", "not in the baseline") for cid in sorted(run) if cid not in base]
    return Comparison(
        regressions=tuple(regressions),
        fixed=tuple(fixed),
        new=tuple(new),
        missing=tuple(missing),
        not_comparable=tuple(not_comparable),
        strict_missing=strict_missing,
    )
