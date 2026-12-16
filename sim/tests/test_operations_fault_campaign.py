"""Regression tests for the bounded OD operations fault campaign."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

from examples.tracking_od.operations_fault_campaign import CASES, run_campaign


def test_operations_fault_campaign_covers_all_declared_cases(tmp_path):
    report = run_campaign(tmp_path / "campaign")
    assert report["schema"] == "oel.operations_fault_campaign.v1"
    assert len(report["cases"]) == 12
    assert {case["name"] for case in report["cases"]} == {case.name for case in CASES}
    assert all(item["expected"] == item["disposition"] for item in report["results"])
    assert report["summary"] == {"accepted": 5, "count": 12, "quality_gated": 3, "rejected": 4}


def test_operations_fault_campaign_records_safe_fault_responses(tmp_path):
    results = {item["name"]: item for item in run_campaign(tmp_path / "campaign")["results"]}
    assert results["duplicate_observations"]["duplicate_rows_ignored"] == 1
    assert results["corrupt_observation_file"]["error_type"] == "JSONDecodeError"
    assert results["interrupted_processing"]["verification"]["status"] == "verified"
    assert results["interrupted_processing"]["replay"]["status"] == "verified"
    assert results["drag_model_error"]["disposition"] == "review_required"
    assert results["poor_initial_estimate"]["disposition"] == "rejected"
    assert results["gnss_outage"]["gnss"]["event_reasons"] == ["gap"]
    assert results["gnss_outage"]["gnss"]["gap_to_control_covariance_ratio"] > 1.0
    assert results["clock_reset"]["gnss"]["event_reasons"] == ["clock_reset"]
    assert results["phase_cycle_slip"]["gnss"]["event_reasons"] == ["cycle_slip", "loss_of_lock"]
    assert results["drag_model_error"]["force_model"] == {
        "truth": "OEL ONP drag plugin",
        "truth_density_kg_m3": 1.0e-10,
        "truth_area_m2": 20.0,
        "truth_cd": 2.2,
        "estimate": "OEL ONP with drag disabled",
        "matched_observation_kind": "pv",
    }
    assert results["late_tracking_delivery"]["late_delivery"]["comparison"] == {
        "chronological_status": "accepted",
        "revision_status": "accepted",
        "revision_parent_bound": True,
    }
    assert results["unexpected_maneuver"]["maneuver"]["detected"] is True


def test_installed_campaign_script_uses_bundled_siblings(tmp_path):
    root = Path(__file__).resolve().parents[2]
    scripts = tmp_path / "share" / "oel" / "examples" / "tracking_od"
    scripts.mkdir(parents=True)
    for name in ("operations_fault_campaign.py", "maneuver_tracking.py", "spaceborne_gnss.py"):
        shutil.copyfile(root / "examples" / "tracking_od" / name, scripts / name)
    # A wheel ships the examples as data files. Prevent the source checkout
    # from accidentally satisfying an import of a top-level examples package.
    (scripts / "examples.py").write_text("raise ImportError('examples is not installed')", encoding="utf-8")
    result = subprocess.run(
        [sys.executable, str(scripts / "operations_fault_campaign.py"), "--help"],
        cwd=tmp_path,
        env={**os.environ, "PYTHONPATH": str(root)},
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    assert "--output" in result.stdout
