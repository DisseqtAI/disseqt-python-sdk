"""Token reconciliation per UTC day over fixture data. No network, no job."""

from pathlib import Path

import pytest

from disseqt_agent_testing.runner import reconcile as rc

DAY = "2026-12-01"


def test_n1_t1_a_planted_difference_beyond_tolerance_is_flagged() -> None:
    # Provider 100,000 tokens; harness 102,000: difference 2,000 > max(1 percent, 1000) = 1,000
    results = rc.reconcile({DAY: 102_000}, {DAY: 100_000})
    assert results[0].status == rc.FLAGGED and results[0].delta_tokens == 2_000


def test_n1_t2_a_difference_within_tolerance_passes() -> None:
    # Provider 100,000 tokens; harness 100,800: difference 800 is within 1,000
    assert rc.reconcile({DAY: 100_800}, {DAY: 100_000})[0].status == rc.OK


def test_n1_t3_a_missing_provider_record_is_reported_not_ignored() -> None:
    results = rc.reconcile({DAY: 5_000}, {})
    assert results[0].status == rc.MISSING_PROVIDER
    assert rc.flagged_days(results) == [DAY]
    assert rc.reconcile({}, {DAY: 5_000})[0].status == rc.MISSING_HARNESS


def test_d8_t1_the_one_percent_and_thousand_token_floor_both_sides() -> None:
    # Small day: 10,000 provider tokens; 1 percent is 100, so the floor of 1,000 applies.
    assert rc.tolerance_tokens(10_000) == 1_000
    assert rc.reconcile({DAY: 11_000}, {DAY: 10_000})[0].status == rc.OK  # exactly at limit
    assert rc.reconcile({DAY: 11_001}, {DAY: 10_000})[0].status == rc.FLAGGED
    # Large day: 1,000,000 provider tokens; 1 percent is 10,000, which beats the floor.
    assert rc.tolerance_tokens(1_000_000) == 10_000
    assert rc.reconcile({DAY: 1_010_000}, {DAY: 1_000_000})[0].status == rc.OK
    assert rc.reconcile({DAY: 1_010_001}, {DAY: 1_000_000})[0].status == rc.FLAGGED


def test_d8_t2_no_scheduled_job_is_registered() -> None:
    assert rc.RECONCILIATION_SCHEDULED is False
    root = Path(__file__).resolve().parents[3]
    workflows = (
        (root / ".github" / "workflows").glob("*.y*ml") if (root / ".github").exists() else []
    )
    for workflow in workflows:
        assert "reconcile" not in workflow.read_text().lower(), workflow


def test_utc_day_buckets_and_unknown_tokens_never_sum_to_a_partial_total() -> None:
    totals = rc.harness_daily_tokens(
        [
            ("2026-12-01T23:30:00-02:00", 1_000),  # 2026-12-02 UTC
            ("2026-12-02T01:00:00Z", 2_000),
            ("2026-12-02T03:00:00Z", None),
            ("2026-12-03T00:00:00+00:00", 5),
        ]
    )
    assert totals == {"2026-12-02": None, "2026-12-03": 5}
    assert rc.utc_day("2026-12-01T23:30:00-02:00") == "2026-12-02"
    with pytest.raises(ValueError):
        rc.utc_day("2026-12-01T23:30:00")  # no zone: refused
