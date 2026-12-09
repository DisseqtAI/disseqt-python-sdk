"""Report writers and the baseline gate. Writers take a ``SuiteResult``; none reads
runner internals, so JSON, JUnit and Markdown cannot disagree."""

from .baseline import (
    BASELINE_SCHEMA,
    DEFAULT_DROP,
    BaselineError,
    Change,
    Comparison,
    compare,
    read_baseline,
    snapshot,
    write_baseline,
)
from .gate import gate_code
from .junit import build_junit, junit_xml, write_junit
from .markdown import build_markdown, write_markdown

__all__ = [
    "BASELINE_SCHEMA",
    "DEFAULT_DROP",
    "BaselineError",
    "Change",
    "Comparison",
    "build_junit",
    "build_markdown",
    "compare",
    "gate_code",
    "junit_xml",
    "read_baseline",
    "snapshot",
    "write_baseline",
    "write_junit",
    "write_markdown",
]
