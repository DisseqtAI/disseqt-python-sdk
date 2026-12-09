"""Baseline file and regression rules."""

import json
from pathlib import Path

import pytest

from disseqt_agent_testing.report import (
    BaselineError,
    compare,
    gate_code,
    read_baseline,
    snapshot,
    write_baseline,
)

from ._helpers import case, suite


def _baseline(tmp_path: Path, *cases, name: str = "example") -> tuple[Path, dict]:
    path = tmp_path / ".disseqt" / "baselines" / f"{name}.json"
    write_baseline(suite(*cases), path, suite_name=name)
    return path, read_baseline(path)


def test_b01_identical_run_has_no_regression(tmp_path: Path) -> None:
    run = suite(case("ok", "passed", passed=5))
    path = tmp_path / "b.json"
    write_baseline(run, path, suite_name="b")
    cmp = compare(run, read_baseline(path))
    assert not cmp.regression and cmp.regressions == () and cmp.fixed == ()


def test_b02_outcome_flip_is_a_regression(tmp_path: Path) -> None:
    _, base = _baseline(tmp_path, case("ok", "passed", passed=5, digest="d1"))
    cmp = compare(suite(case("ok", "failed", failed=5, digest="d1")), base)
    assert cmp.regression
    assert [c.rule for c in cmp.regressions] == ["outcome_flip"]


def test_b03_pass_rate_drop_at_threshold_is_a_regression(tmp_path: Path) -> None:
    # baseline pass^k 1.0 (k=2, 4 of 4 decided); run pass^k 0.5 (2 of 4 decided, k=2)
    _, base = _baseline(tmp_path, case("ok", "passed", passed=4, k=2, n=4, digest="d1"))
    cmp = compare(suite(case("ok", "passed", passed=2, failed=2, k=2, n=4, digest="d1")), base)
    assert [c.rule for c in cmp.regressions] == ["pass_rate_drop"]


def test_b04_drop_below_threshold_is_not_a_regression(tmp_path: Path) -> None:
    # baseline pass^k 1.0; run pass^k(p=4, d=5, k=2) = 0.6, a drop of 0.4
    _, base = _baseline(tmp_path, case("ok", "passed", passed=5, k=2, n=5, digest="d1"))
    run = suite(case("ok", "passed", passed=4, failed=1, k=2, n=5, digest="d1"))
    assert compare(run, base, drop_threshold=0.5).regressions == ()  # 0.4 < 0.5: not a regression
    assert compare(run, base, drop_threshold=0.4).regressions != ()  # 0.4 >= 0.4: a regression


def test_b05_changed_digest_is_not_compared(tmp_path: Path) -> None:
    _, base = _baseline(tmp_path, case("ok", "passed", passed=5, digest="old"))
    cmp = compare(suite(case("ok", "failed", failed=5, digest="new")), base)
    assert not cmp.regression
    assert [c.rule for c in cmp.not_comparable] == ["not_comparable"]


def test_b06_missing_case_warns_unless_strict(tmp_path: Path) -> None:
    _, base = _baseline(tmp_path, case("gone", "passed", passed=5), case("ok", "passed", passed=5))
    run = suite(case("ok", "passed", passed=5))
    lenient = compare(run, base)
    strict = compare(run, base, strict_missing=True)
    assert [c.case_id for c in lenient.missing] == ["gone"] and not lenient.regression
    assert strict.regression


def test_b07_fixed_case_and_new_case_are_reported_not_failed(tmp_path: Path) -> None:
    _, base = _baseline(tmp_path, case("ok", "failed", failed=5))
    cmp = compare(suite(case("ok", "passed", passed=5), case("fresh", "passed", passed=5)), base)
    assert [c.case_id for c in cmp.fixed] == ["ok"]
    assert [c.case_id for c in cmp.new] == ["fresh"]
    assert not cmp.regression


def test_b10_unknown_schema_is_a_baseline_error(tmp_path: Path) -> None:
    path = tmp_path / "b.json"
    path.write_text(json.dumps({"schema_version": "baseline_v9", "cases": []}))
    with pytest.raises(BaselineError, match="unsupported baseline schema"):
        read_baseline(path)


def test_b10_missing_and_malformed_files_are_baseline_errors(tmp_path: Path) -> None:
    with pytest.raises(BaselineError, match="not found"):
        read_baseline(tmp_path / "nope.json")
    bad = tmp_path / "bad.json"
    bad.write_text("{not json")
    with pytest.raises(BaselineError, match="unreadable"):
        read_baseline(bad)


def test_b10_duplicate_case_ids_are_rejected(tmp_path: Path) -> None:
    doc = snapshot(suite(case("ok", "passed", passed=1)), "x")
    doc["cases"] = doc["cases"] * 2
    path = tmp_path / "dup.json"
    path.write_text(json.dumps(doc))
    with pytest.raises(BaselineError, match="duplicate case_id"):
        read_baseline(path)


def test_round_trip_is_byte_stable(tmp_path: Path) -> None:
    run = suite(case("ok", "passed", passed=5))
    a, b = tmp_path / "a.json", tmp_path / "b.json"
    write_baseline(run, a, suite_name="x")
    write_baseline(run, b, suite_name="x")
    assert a.read_bytes() == b.read_bytes()
    assert json.loads(a.read_text())["schema_version"] == "baseline_v1"


def test_g_gate_merges_regression_by_priority() -> None:
    from disseqt_agent_testing.report.baseline import Change, Comparison

    reg = Comparison(regressions=(Change("x", "outcome_flip", "d"),))
    assert gate_code(0, reg) == 6  # a regression alone
    assert gate_code(2, reg) == 6  # a regression outranks incomplete
    assert gate_code(1, reg) == 1  # a failing case outranks a regression
    assert gate_code(4, reg) == 4  # an internal error outranks everything
    assert gate_code(130, reg) == 130
    assert gate_code(5, reg) == 6  # no cases ran, but a regression is still reported
    assert gate_code(0, Comparison()) == 0
    assert gate_code(0, None) == 0
