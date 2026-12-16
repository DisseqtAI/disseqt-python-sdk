"""JUnit XML for CI viewers.

One ``testsuite`` per case file. A ``passed`` case has no child element; ``failed`` (an
assertion or judge decided against the agent) is a ``failure``; ``error`` (harness, agent,
provider or internal problem) is an ``error``; ``incomplete`` and ``skipped`` and ``xfailed``
are ``skipped``. Our choice: an undecidable case is not an assertion failure and not an error
in the agent, so it is reported as skipped with its reason code.
"""

from __future__ import annotations

import json
import re
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

from ..runner.models import CaseResult, SuiteResult
from ._atomic import write_text_atomic

NO_FILE = "(no file)"

# XML 1.0 forbids these; ElementTree writes them unescaped, so the file is not well-formed and CI
# parsers drop the failure. Replace each with U+FFFD in every attribute and text value.
_XML_ILLEGAL = re.compile("[\x00-\x08\x0b\x0c\x0e-\x1f\ufffe\uffff]")


def _xml_safe(text: str) -> str:
    return _XML_ILLEGAL.sub("\ufffd", text)


def _seconds(ms: float | None) -> str:
    return "0.000" if ms is None else f"{ms / 1000:.3f}"


def _properties(parent: ET.Element, pairs: list[tuple[str, Any]]) -> None:
    holder = ET.SubElement(parent, "properties")
    for name, value in pairs:
        text = value if isinstance(value, str) else json.dumps(value, sort_keys=True)
        ET.SubElement(holder, "property", name=name, value=text)


def _case_properties(case: CaseResult) -> list[tuple[str, Any]]:
    rr = case.repeat_report
    pairs: list[tuple[str, Any]] = [
        ("case_digest", case.case_digest), ("n_planned", case.n_planned),
        ("k", case.k), ("threshold", case.threshold), ("comparable", case.comparable),
    ]  # fmt: skip
    if rr is not None:
        pairs += [
            ("pass_at_1", rr.pass_at_1), ("pass_hat_k", rr.pass_hat_k), ("pass_at_k", rr.pass_at_k),
            ("wilson_95", None if rr.wilson_95 is None else list(rr.wilson_95)),
            ("decision_histogram", rr.decision_histogram), ("failure_codes", rr.failure_codes),
        ]  # fmt: skip
    return pairs


def _add_outcome(tc: ET.Element, case: CaseResult) -> None:
    reason = case.reason or case.reason_code or case.status
    codes = case.repeat_report.failure_codes if case.repeat_report is not None else {}
    message = f"{reason} ({', '.join(sorted(codes))})" if codes else reason
    if case.status == "failed":
        ET.SubElement(tc, "failure", type="assertion", message=message).text = reason
    elif case.status == "error":
        ET.SubElement(tc, "error", type=case.reason_code or "error", message=message).text = reason
    elif case.status == "incomplete":
        ET.SubElement(tc, "skipped", type="incomplete", message=message)
    elif case.status in ("skipped", "xfailed"):
        ET.SubElement(tc, "skipped", type=case.status, message=message)
    # "passed": no child element


def _count(cases: tuple[CaseResult, ...], *statuses: str) -> int:
    return sum(1 for c in cases if c.status in statuses)


def build_junit(result: SuiteResult) -> ET.Element:
    """The XML tree for one run. Groups cases by file, in the suite's own order."""
    root = ET.Element(
        "testsuites", name=result.run_label or "disseqt-agent-tests",
        tests=str(len(result.cases)), failures=str(_count(result.cases, "failed")),
        errors=str(_count(result.cases, "error")),
        skipped=str(_count(result.cases, "incomplete", "skipped", "xfailed")),
        time=_seconds(result.duration_ms),
    )  # fmt: skip
    _properties(root, [("suite_digest", result.suite_digest), ("seed", result.seed)])
    groups: dict[str, list[CaseResult]] = {}
    for case in result.cases:
        groups.setdefault(case.source.path or NO_FILE, []).append(case)
    for path, cases in groups.items():
        suite = ET.SubElement(
            root, "testsuite", name=path, tests=str(len(cases)),
            failures=str(_count(tuple(cases), "failed")), errors=str(_count(tuple(cases), "error")),
            skipped=str(_count(tuple(cases), "incomplete", "skipped", "xfailed")),
            time=_seconds(sum(c.duration_ms or 0.0 for c in cases)),
        )  # fmt: skip
        for case in cases:
            tc = ET.SubElement(
                suite, "testcase", name=case.case_id, classname=path,
                time=_seconds(case.duration_ms),
            )  # fmt: skip
            _properties(tc, _case_properties(case))
            _add_outcome(tc, case)
    return root


def junit_xml(result: SuiteResult) -> str:
    root = build_junit(result)
    for element in root.iter():
        element.attrib = {k: _xml_safe(v) for k, v in element.attrib.items()}
        if element.text is not None:
            element.text = _xml_safe(element.text)
    ET.indent(root, space="  ")
    body = ET.tostring(root, encoding="unicode")
    return '<?xml version="1.0" encoding="UTF-8"?>\n' + body + "\n"


def write_junit(result: SuiteResult, path: str | Path) -> None:
    write_text_atomic(path, junit_xml(result))
