"""End-to-end CLI checks for the report flags and the baseline gate, including usage errors. Runs the real demo suite in a subprocess."""

import json
import os
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

from ..cli.demo import write_demo

SRC = str(Path(__file__).resolve().parents[3] / "src")
ROOT = str(Path(__file__).resolve().parents[3])
BOOT = "import sys\nfrom disseqt_agent_testing.cli.main import main\nsys.exit(main(sys.argv[1:]))\n"


def run_cli(cwd: Path, *args: str) -> subprocess.CompletedProcess[str]:
    env = {
        **os.environ,
        "PYTHONPATH": f"{SRC}{os.pathsep}{ROOT}",
        "PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1",
    }
    return subprocess.run(
        [sys.executable, "-c", BOOT, "test", *args],
        cwd=cwd, env=env, capture_output=True, text=True, timeout=300,
    )  # fmt: skip


def test_b08_failing_run_refuses_to_write_a_baseline(tmp_path: Path) -> None:
    cases = write_demo(tmp_path)  # the demo has a failing case, so the run fails the gate
    base = tmp_path / ".disseqt" / "baselines" / "demo.json"
    proc = run_cli(
        tmp_path, str(cases), "--no-pytest", "--baseline", str(base), "--update-baseline"
    )
    assert proc.returncode == 1
    assert "baseline not updated" in proc.stderr
    assert not base.exists()


def test_b09_accepted_run_writes_the_baseline_and_reports_outputs(tmp_path: Path) -> None:
    cases = write_demo(tmp_path)
    base = tmp_path / ".disseqt" / "baselines" / "demo.json"
    accepted = run_cli(
        tmp_path, str(cases), "--no-pytest", "--baseline", str(base),
        "--update-baseline", "--accept-regressions",
    )  # fmt: skip
    assert accepted.returncode == 1  # the failing case still fails; the gate is not the cause
    doc = json.loads(base.read_text())
    assert doc["schema_version"] == "baseline_v1"
    assert {c["case_id"] for c in doc["cases"]} >= {"refund_happy", "refund_wrong_order"}

    junit, md = tmp_path / "out" / "r.xml", tmp_path / "out" / "r.md"
    again = run_cli(
        tmp_path, str(cases), "--no-pytest", "--baseline", str(base),
        "--junit", str(junit), "--markdown", str(md),
    )  # fmt: skip
    assert again.returncode == 1  # same run, no new regression
    root = ET.parse(junit).getroot()
    assert root.get("tests") == "3"
    assert "## Cases" in md.read_text()
    assert "No regressions against the baseline." in md.read_text()


def test_g01_failing_case_outranks_a_regression(tmp_path: Path) -> None:
    cases = write_demo(tmp_path)
    base = tmp_path / ".disseqt" / "baselines" / "demo.json"
    run_cli(
        tmp_path, str(cases), "--no-pytest", "--baseline", str(base),
        "--update-baseline", "--accept-regressions",
    )  # fmt: skip
    doc = json.loads(base.read_text())
    for entry in doc["cases"]:
        if entry["case_id"] == "refund_wrong_order":
            entry["status"] = "passed"  # now it fails: an outcome flip
    base.write_text(json.dumps(doc))
    md = tmp_path / "r.md"
    proc = run_cli(
        tmp_path, str(cases), "--no-pytest", "--baseline", str(base), "--markdown", str(md)
    )  # fmt: skip
    assert proc.returncode == 1  # 1 (failed) outranks 6 (regression)
    assert "Regressions: 1" in md.read_text()
    assert "outcome_flip" in md.read_text()


def test_usage_errors_exit_three(tmp_path: Path) -> None:
    cases = write_demo(tmp_path)
    no_base = run_cli(tmp_path, str(cases), "--no-pytest", "--update-baseline")
    assert no_base.returncode == 3 and "needs --baseline" in no_base.stderr
    stray = run_cli(tmp_path, str(cases), "--no-pytest", "--accept-regressions")
    assert stray.returncode == 3 and "needs --update-baseline" in stray.stderr


def test_b10_bad_baseline_file_exits_three(tmp_path: Path) -> None:
    cases = write_demo(tmp_path)
    base = tmp_path / "b.json"
    base.write_text(json.dumps({"schema_version": "baseline_v9", "cases": []}))
    proc = run_cli(tmp_path, str(cases), "--no-pytest", "--baseline", str(base))
    assert proc.returncode == 3
    assert "unsupported baseline schema" in proc.stderr


def test_g02_a_regression_alone_exits_six(tmp_path: Path) -> None:
    """The demo cannot produce a regression without a failing case, so this runs the CLI output
    step on a passing run whose baseline had a higher pass^k (a drop of 0.4)."""
    import argparse

    from disseqt_agent_testing.cli.test_cmd import _report_outputs
    from disseqt_agent_testing.report import write_baseline

    from ._helpers_cli import passing_result

    result = passing_result(passed=4, failed=1, k=2)  # pass^k = 0.6, status "passed"
    base = tmp_path / "b.json"
    write_baseline(passing_result(passed=5, failed=0, k=2), base, suite_name="b")
    ns = argparse.Namespace(
        baseline=str(base), update_baseline=False, accept_regressions=False,
        strict_baseline=False, baseline_drop=None, junit=None, markdown=None,
    )  # fmt: skip
    assert _report_outputs(ns, result, 0) == 6
    assert _report_outputs(ns, result, 2) == 6  # a regression outranks incomplete
    assert _report_outputs(ns, result, 1) == 1  # a failed case outranks a regression
