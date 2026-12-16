"""The baseline gate: merges a regression into the run's exit code.

Code 6 ranks after 1 (a failing case is more specific than a regression) and before 2.
"""

from ..cli.exit import PRIORITY, REGRESSION_EXIT
from .baseline import Comparison


def gate_code(code: int, comparison: Comparison | None) -> int:
    """The worse of ``code`` and the regression code when the comparison regresses."""
    if comparison is None or not comparison.regression:
        return code
    if code not in PRIORITY:
        return code
    return min(code, REGRESSION_EXIT, key=PRIORITY.index)
