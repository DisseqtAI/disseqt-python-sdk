"""Small builders for SuiteResult and CaseResult values used by the report tests."""

from disseqt_agent_testing.assertions.report import RepeatReport
from disseqt_agent_testing.runner.models import CaseResult, CaseSource, SuiteResult, Totals
from disseqt_agent_testing.runner.stats import pass_at_k, pass_hat_k


def case(
    cid: str,
    status: str,
    *,
    path: str = "cases/a.yaml",
    passed: int = 0,
    failed: int = 0,
    k: int = 1,
    n: int = 5,
    digest: str = "d1",
    reason: str = "",
    reason_code: str | None = None,
    codes: dict[str, int] | None = None,
) -> CaseResult:
    decided = passed + failed
    rr = RepeatReport(
        n, n_passed=passed, n_failed=failed, k=k, threshold=1.0,
        pass_at_1=None if decided == 0 else passed / decided,
        pass_hat_k=pass_hat_k(passed, decided, k), pass_at_k=pass_at_k(passed, decided, k),
        failure_codes=codes or {}, outcome=status,
    )  # fmt: skip
    return CaseResult(
        cid, status, source=CaseSource(path=path, index=0), reason_code=reason_code,
        reason=reason, repeat_report=rr, n_planned=n, k=k, threshold=1.0,
        case_digest=digest, duration_ms=12.5,
    )  # fmt: skip


def suite(*cases: CaseResult) -> SuiteResult:
    totals = Totals(
        cases=len(cases),
        passed=sum(c.status == "passed" for c in cases),
        failed=sum(c.status == "failed" for c in cases),
        error=sum(c.status == "error" for c in cases),
        incomplete=sum(c.status == "incomplete" for c in cases),
        skipped=sum(c.status == "skipped" for c in cases),
    )
    return SuiteResult(
        cases, run_label="ci", suite_digest="sd1", seed=7, duration_ms=100.0, totals=totals
    )
