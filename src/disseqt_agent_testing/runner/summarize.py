"""``summarize_repeats``: the per-case statistics and verdict from the repeats' reports."""

from collections import Counter
from collections.abc import Sequence
from typing import Any

from ..assertions.canonical import round6
from ..assertions.codes import UNVERIFIABLE, code_class
from ..assertions.metrics.budgets import FIELDS as BUDGET_FIELDS
from ..assertions.report import DecisionReport, RepeatReport
from .classify import PROVIDER
from .stats import decide, pass_at_1, pass_at_k, pass_hat_k, wilson_95


def failure_codes_of(report: DecisionReport) -> list[str]:
    """Codes a repeat is accountable for, each once: harness problems, failing checks' reason
    codes, ``error:<code>`` for errored checks and ``unavailable:<code>`` for unmeasurable ones
    (so a flaky judge can be told apart from a flaky agent)."""
    codes: list[str] = []
    harness = report.harness
    if harness.get("status") != "finished":
        codes.append("harness.not_finished")
    if harness.get("violations"):
        codes.append("harness.violation")
    for violation in harness.get("violations") or ():
        if isinstance(violation, dict) and violation.get("code") == "budget.exceeded":
            codes.append("budget.exceeded")  # a token-budget refusal, named in the report
    for check in report.checks:
        if check.status == "ok" and check.passed is False and check.reason_code:
            codes.append(check.reason_code)
        elif check.status == "error" and check.reason_code:
            codes.append(f"error:{check.reason_code}")
        elif (
            check.status == "skipped"
            and check.reason_code
            and code_class(check.reason_code) == UNVERIFIABLE
        ):
            codes.append(f"unavailable:{check.reason_code}")
    return sorted(set(codes))


BUDGET_CHECK = "budgets"
BUDGET_EXCEEDED = "budget.exceeded"


def budget_compliance_of(reports: Sequence[DecisionReport | None]) -> dict[str, Any] | None:
    """Over the repeats that ran and were not excluded by the denominator policy (``None`` marks the
    others): ``measured`` when a budget check is ``ok``, ``within`` when measured and no budget
    check reports ``budget.exceeded``. A repeat whose budget checks are all skipped is unmeasured
    and stays out of the rate, so a skipped budget is never compliant. A repeat with no budget
    check is not applicable. ``None`` when no repeat had a budget check, so the key is omitted."""
    names = {f"budgets.{name}" for name in BUDGET_FIELDS}
    applicable = measured = within = unmeasured = 0
    for report in reports:
        if report is None:
            continue
        comps = [
            c
            for check in report.checks
            if check.name == BUDGET_CHECK
            for c in check.components
            if c.name in names
        ]
        if not comps:
            continue
        applicable += 1
        if not any(c.status == "ok" for c in comps):
            unmeasured += 1
            continue
        measured += 1
        if not any(c.reason_code == BUDGET_EXCEEDED for c in comps):
            within += 1
    if applicable == 0:
        return None
    rate = round6(within / measured) if measured else None
    return {"rate": rate, "n_measured": measured, "n_unmeasured": unmeasured}


def trace_metrics_of(reports: Sequence[DecisionReport | None]) -> dict[str, Any] | None:
    """Aggregates over the repeats that ran and were not excluded (``None`` marks the
    others). Efficiency: mean over passed repeats where it applied. Recovery: share of runs with at
    least one error where every error was recovered. Wasted calls: mean wasted ratio. A key is
    omitted when its metric applied to no repeat."""
    eff: list[float] = []
    rec_runs = rec_all = 0
    wasted: list[float] = []
    for report in reports:
        if report is None:
            continue
        for check in report.checks:
            if check.status != "ok" or check.value is None:
                continue
            if check.name == "efficiency" and report.outcome == "passed":
                eff.append(check.value)
            elif check.name == "recovery":
                rec_runs += 1
                rec_all += check.value == 1.0
            elif check.name == "wasted_calls":
                wasted.append(check.value)
    out: dict[str, Any] = {}
    if eff:
        out["efficiency"] = {"mean": round6(sum(eff) / len(eff)), "n": len(eff)}
    if rec_runs:
        out["recovery"] = {"rate": round6(rec_all / rec_runs), "n": rec_runs}
    if wasted:
        out["wasted_calls"] = {"ratio": round6(sum(wasted) / len(wasted)), "n": len(wasted)}
    return out or None


# Run statuses that count as failures of the agent: it hung, was stopped, or crashed.
AGENT_FAILURE_STATUSES: frozenset[str] = frozenset({"timed_out", "aborted", "crashed"})
# Harness problems, not agent behaviour: excluded from the denominator and reported separately.
HARNESS_EXCLUDED_STATUSES: frozenset[str] = frozenset({"setup_failed", "cancelled"})


def summarize_repeats(
    reports: Sequence[DecisionReport | None],
    *,
    k: int,
    threshold: float,
    n_planned: int | None = None,
    case_id: str | None = None,
    run_statuses: Sequence[str | None] | None = None,
    error_kinds: Sequence[str | None] | None = None,
) -> RepeatReport:
    """``reports[i]`` is repeat ``i``'s report, or ``None`` if it did not run (undecided).

    Denominator policy: a repeat whose run timed out, was aborted or crashed is a
    failure. A provider error is excluded and counted in ``n_excluded_provider``. A harness problem
    (setup failed, cancelled) is excluded and counted in ``n_excluded_harness``. Excluded repeats
    are undecided, so the bounds rule can still decide the case. Without ``run_statuses`` and
    ``error_kinds`` the policy reduces to the report's own outcome.
    """
    planned = len(reports) if n_planned is None else n_planned
    ran = [(i, r) for i, r in enumerate(reports) if r is not None]
    effective: list[tuple[int, str]] = []
    excluded_provider = excluded_harness = 0
    budget_reports: list[DecisionReport | None] = list(reports)
    for i, r in ran:
        status = run_statuses[i] if run_statuses is not None else None
        kind = error_kinds[i] if error_kinds is not None else None
        if status in HARNESS_EXCLUDED_STATUSES:
            excluded_harness += 1
            budget_reports[i] = None
            effective.append((i, "incomplete"))
        elif kind == PROVIDER:
            excluded_provider += 1
            budget_reports[i] = None
            effective.append((i, "incomplete"))
        elif status in AGENT_FAILURE_STATUSES:
            effective.append((i, "failed"))
        else:
            effective.append((i, r.outcome if r.outcome in ("passed", "failed") else "incomplete"))
    passed = sum(1 for _, o in effective if o == "passed")
    failed = sum(1 for _, o in effective if o == "failed")
    incomplete = sum(1 for _, o in effective if o not in ("passed", "failed"))
    d = passed + failed
    verdict = decide(passed, failed, planned - passed - failed, k, threshold)
    worst: str | None = None
    for wanted in ("failed", "incomplete"):
        hit = next(
            (
                i
                for i, o in effective
                if o == wanted or (wanted == "incomplete" and o not in ("passed", "failed"))
            ),
            None,
        )
        if hit is not None:
            worst = str(hit)
            break
    if worst is None and effective:
        worst = str(effective[0][0])
    histogram: Counter[str] = Counter()
    codes: Counter[str] = Counter()
    for _, r in ran:
        if r.decisions:
            histogram[str(r.decisions[0].get("label"))] += 1
        codes.update(failure_codes_of(r))
    wilson = wilson_95(passed, d)
    return RepeatReport(
        len(ran), n_passed=passed, n_failed=failed, n_incomplete=incomplete, k=k, threshold=threshold,
        pass_at_1=pass_at_1(passed, d), pass_hat_k=pass_hat_k(passed, d, k), pass_at_k=pass_at_k(passed, d, k),
        wilson_95=wilson, decision_histogram=dict(sorted(histogram.items())),
        failure_codes=dict(sorted(codes.items())), outcome="incomplete" if verdict == "undecided" else verdict,
        worst=worst, n_excluded_provider=excluded_provider, n_excluded_harness=excluded_harness,
        budget_compliance=budget_compliance_of(budget_reports),
        trace_metrics=trace_metrics_of(budget_reports),
    )  # fmt: skip


def _unused(*_: Any) -> None:  # keeps ``Any`` import honest for type readers
    return None
