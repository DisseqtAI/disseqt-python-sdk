"""Markdown summary for a pull request comment or the GitHub step summary.

Sections split passed cases, assertion failures, and execution errors and incomplete cases,
so a reviewer can tell an agent behaviour change from a broken run at a glance.
"""

from __future__ import annotations

from pathlib import Path

from ..runner.models import CaseResult, SuiteResult
from .baseline import Comparison


def _cell(text: object) -> str:
    return str(text).replace("|", "\\|").replace("\n", " ").strip()


def _pass_k(case: CaseResult) -> str:
    rr = case.repeat_report
    if rr is None or rr.pass_hat_k is None:
        return "-"
    return f"{rr.pass_hat_k:.2f}"


def _decided(case: CaseResult) -> str:
    rr = case.repeat_report
    return "-" if rr is None else f"{rr.n_passed + rr.n_failed}/{case.n_planned}"


def _reason(case: CaseResult) -> str:
    return case.reason or case.reason_code or ""


def build_markdown(result: SuiteResult, comparison: Comparison | None = None) -> str:
    t = result.totals
    lines = [
        "# disseqt agent tests",
        "",
        f"Run `{_cell(result.run_label or '-')}` · seed `{result.seed}` · "
        f"suite digest `{_cell(result.suite_digest or '-')}`",
        "",
        "| cases | passed | failed | error | incomplete | skipped |",
        "|---:|---:|---:|---:|---:|---:|",
        f"| {t.cases} | {t.passed} | {t.failed} | {t.error} | {t.incomplete} | {t.skipped} |",
        "",
        "## Cases",
        "",
        "| case | status | pass^k | decided | reason |",
        "|---|---|---:|---:|---|",
    ]
    for case in result.cases:
        lines.append(
            f"| `{_cell(case.case_id)}` | {case.status} | {_pass_k(case)} | "
            f"{_decided(case)} | {_cell(_reason(case))} |"
        )
    sections = (
        ("Passed", ("passed",)),
        ("Assertion failures", ("failed",)),
        ("Execution errors and incomplete cases", ("error", "incomplete")),
    )
    for title, statuses in sections:
        chosen = [c for c in result.cases if c.status in statuses]
        if not chosen:
            continue
        lines += ["", f"## {title}", ""]
        for case in chosen:
            codes = case.repeat_report.failure_codes if case.repeat_report is not None else {}
            detail = ", ".join(sorted(codes)) or _reason(case)
            lines.append(f"- `{_cell(case.case_id)}`: {_cell(detail)}")
    if comparison is not None:
        lines += ["", "## Baseline", ""]
        if comparison.regression:
            lines.append(f"**Regressions: {len(comparison.regressions)}**")
        else:
            lines.append("No regressions against the baseline.")
        for label, changes in (
            ("Regressions", comparison.regressions),
            ("Fixed", comparison.fixed),
            ("New cases", comparison.new),
            ("Missing from this run", comparison.missing),
            ("Not comparable (case changed since the baseline)", comparison.not_comparable),
        ):
            if changes:
                lines += ["", f"### {label}", ""]
                lines += [
                    f"- `{_cell(c.case_id)}` ({_cell(c.rule)}): {_cell(c.detail)}" for c in changes
                ]
    return "\n".join(lines) + "\n"


def write_markdown(
    result: SuiteResult, path: str | Path, comparison: Comparison | None = None
) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(build_markdown(result, comparison), encoding="utf-8")
