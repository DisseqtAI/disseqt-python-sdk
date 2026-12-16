"""Gating state: a judge may fail a case only when its exact identity has a calibration report
that cleared the thresholds. No report, a failing report or a disallowed source is ``advisory``.
The first report found for the identity decides: a later directory never overrides it."""

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ..config import JudgeConfig
from ..kinds.base import JudgeKindSpec
from .report import CALIBRATION_FAMILIES, gate_failures

BUILTIN_DIR = Path(__file__).with_name("builtin")


@dataclass(slots=True, frozen=True)
class CalibrationStatus:
    gating: str  # "gate" | "advisory"
    status: str  # "calibrated" | "none" | "failing" | "off" | "never_gates"
    source: str = ""
    report_id: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {"status": self.status, "report_id": self.report_id, "source": self.source}


def _read(path: Path) -> dict[str, Any] | None:
    """The report at ``path``; ``None`` when there is no such file. A file that cannot be read
    as a report is an empty one, so it fails closed instead of deferring to a later directory."""
    try:
        text = path.read_text(encoding="utf-8")
    except FileNotFoundError:
        return None
    except (OSError, ValueError):
        return {}
    try:
        data = json.loads(text)
    except ValueError:
        return {}
    return data if isinstance(data, dict) else {}


def _licenses(report: dict[str, Any], spec: JudgeKindSpec, identity_hash: str) -> bool:
    """True only when the report still clears the thresholds. The stored flags are not trusted
    alone: the thresholds are re-checked against the stored statistics and counts, and a report
    written under other thresholds (an older rule) is refused."""
    if not (
        report.get("gating_allowed") is True
        and report.get("kind") == spec.name
        and report.get("identity_hash") == identity_hash
        and report.get("failures") == []
    ):
        return False
    family = report.get("family")
    if (
        family not in CALIBRATION_FAMILIES
        or report.get("thresholds") != CALIBRATION_FAMILIES[family]
    ):
        return False
    counts = report.get("counts")
    human_test = counts.get("human_test") if isinstance(counts, dict) else None
    if not isinstance(human_test, dict):
        return False
    try:
        recomputed = gate_failures(
            family,
            report.get("stats") or {},
            abstain_rate=report.get("abstain_rate"),
            human_counts={str(k): int(v) for k, v in human_test.items()},
            positive=report.get("positive"),
            order_consistency=report.get("order_consistency"),
            needs_order_consistency=spec.orders > 1,
        )
    except (TypeError, ValueError, KeyError, AttributeError):
        return False  # malformed stored data fails closed
    return recomputed == []


def lookup_calibration(
    spec: JudgeKindSpec, identity_hash: str, config: JudgeConfig
) -> CalibrationStatus:
    if spec.never_gates:
        return CalibrationStatus("advisory", "never_gates")
    mode = config.require_calibration
    if mode == "off":
        return CalibrationStatus("gate", "off")
    sources: list[tuple[str, Path]] = [("project", Path(d)) for d in config.calibration_dirs]
    if mode == "builtin_or_project" and spec.builtin_calibratable:
        sources.append(("builtin", BUILTIN_DIR))
    for source, root in sources:
        report = _read(root / spec.name / f"{identity_hash}.json")
        if report is None:
            continue
        if _licenses(report, spec, identity_hash):
            return CalibrationStatus("gate", "calibrated", source, identity_hash)
        return CalibrationStatus("advisory", "failing", source, identity_hash)
    return CalibrationStatus("advisory", "none")
