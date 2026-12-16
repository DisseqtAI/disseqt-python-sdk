"""JUnit and Markdown writers."""

import xml.etree.ElementTree as ET

from disseqt_agent_testing.report import Change, Comparison, build_markdown, junit_xml

from ._helpers import case, suite


def _testcase(root: ET.Element, cid: str) -> ET.Element:
    for tc in root.iter("testcase"):
        if tc.get("name") == cid:
            return tc
    raise AssertionError(f"no testcase {cid}")


def test_j01_statuses_map_to_junit_children() -> None:
    result = suite(
        case("ok", "passed", passed=5),
        case("bad", "failed", failed=5, reason="judge said no", codes={"ungrounded": 5}),
        case("broken", "error", reason="agent crashed", reason_code="agent_setup_failed"),
        case("unsure", "incomplete", passed=2, failed=0, reason_code="undecided"),
    )
    root = ET.fromstring(junit_xml(result))
    assert _testcase(root, "ok").find("failure") is None
    assert _testcase(root, "ok").find("error") is None
    assert _testcase(root, "bad").find("failure").get("type") == "assertion"
    assert _testcase(root, "broken").find("error").get("type") == "agent_setup_failed"
    assert _testcase(root, "unsure").find("skipped").get("type") == "incomplete"
    assert root.get("failures") == "1" and root.get("errors") == "1" and root.get("skipped") == "1"


def test_j02_one_testsuite_per_case_file() -> None:
    result = suite(case("a1", "passed", path="x/a.yaml"), case("b1", "passed", path="x/b.yaml"))
    root = ET.fromstring(junit_xml(result))
    names = sorted(s.get("name") for s in root.iter("testsuite"))
    assert names == ["x/a.yaml", "x/b.yaml"]


def test_j03_empty_run_is_valid_xml() -> None:
    root = ET.fromstring(junit_xml(suite()))
    assert root.get("tests") == "0"


def test_j04_case_properties_carry_the_identity_fields() -> None:
    root = ET.fromstring(junit_xml(suite(case("ok", "passed", passed=5, digest="abc"))))
    props = {p.get("name"): p.get("value") for p in _testcase(root, "ok").iter("property")}
    assert props["case_digest"] == "abc"
    assert props["pass_hat_k"] == "1.0"
    assert props["n_planned"] == "5"


def test_m01_summary_counts_and_sections_match_the_run() -> None:
    result = suite(
        case("ok", "passed", passed=5),
        case("bad", "failed", failed=5, codes={"ungrounded": 5}),
        case("broken", "error", reason="agent crashed", reason_code="agent_setup_failed"),
    )
    text = build_markdown(result)
    assert "| 3 | 1 | 1 | 1 | 0 | 0 |" in text
    assert "## Passed" in text and "## Assertion failures" in text
    assert "## Execution errors and incomplete cases" in text
    assert "## Baseline" not in text


def test_m02_pipes_and_newlines_do_not_break_the_table() -> None:
    result = suite(case("odd", "failed", failed=1, reason="a | b\nc"))
    text = build_markdown(result)
    assert "a \\| b c" in text


def test_m03_baseline_section_lists_regressions() -> None:
    result = suite(case("ok", "passed", passed=5))
    cmp = Comparison(regressions=(Change("ok", "outcome_flip", "passed before, failed now"),))
    text = build_markdown(result, cmp)
    assert "## Baseline" in text and "Regressions: 1" in text
    assert "outcome_flip" in text
