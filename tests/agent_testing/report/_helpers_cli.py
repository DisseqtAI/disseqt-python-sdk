"""A passing SuiteResult with a chosen pass^k, for in-process CLI output tests."""

from ._helpers import case, suite


def passing_result(*, passed: int, failed: int, k: int):
    return suite(
        case("ok", "passed", passed=passed, failed=failed, k=k, n=passed + failed, digest="d1")
    )
