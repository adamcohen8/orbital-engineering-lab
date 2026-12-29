"""Synthetic v1.6 filtered-estimate to EO decision continuity controls."""

from __future__ import annotations

import json

import numpy as np
import pytest

from sim.execution.confidence_continuity import (
    EstimateHandoffError,
    consume_filtered_estimate_bundle,
)
from sim.execution.imaging_handoff import (
    run_imaging_handoff_study,
    verify_imaging_handoff_report,
)


def test_imaging_handoff_closes_knowledge_gap_and_replays(tmp_path):
    report = run_imaging_handoff_study(tmp_path)
    assert report["numeric"]["backend"]["omitted"] is True
    assert report["numeric"]["backend"]["requested"] is None
    decisions = {row["case_id"]: row for row in report["decisions"]}

    assert decisions["perfect_knowledge"]["passed"]
    assert not decisions["estimated_knowledge"]["passed"]
    assert decisions["estimated_knowledge"]["failure_class"] == "orbit_knowledge"
    assert decisions["estimated_knowledge_extra_pass"]["passed"]
    assert not decisions["physical_visibility_control"]["passed"]
    assert decisions["physical_visibility_control"]["failure_class"] == "physical_constraint"
    assert report["verification"]["knowledge_failure_separate_from_physical"]
    assert report["verification"]["continuous_vs_split_status"] == "passed"
    assert report["verification"]["future_observation_causality"]["status"] == "passed"
    assert report["verification"]["future_smoothed_state_used"] is False
    assert report["handoff"]["bundle"]["metadata"]["estimate_kind"] == "filtered"
    assert report["fit"]["smoothed_state_excluded"] is True

    replayed = verify_imaging_handoff_report(tmp_path / "imaging_handoff_report.json")
    assert replayed["handoff"]["bundle"]["bundle_sha256"] == report["handoff"]["bundle"]["bundle_sha256"]


def test_filtered_estimate_rejects_exact_claim_after_state_reduction(tmp_path):
    report = run_imaging_handoff_study(tmp_path)
    bundle = report["handoff"]["bundle"]

    reduced = consume_filtered_estimate_bundle(
        bundle,
        object_id="eo_spacecraft",
        target_state_order=("x", "y", "z"),
        continuation_mode="new_estimator",
    )
    assert reduced["information_loss"] == ["vx", "vy", "vz"]
    assert np.asarray(reduced["covariance"]).shape == (3, 3)
    with pytest.raises(EstimateHandoffError, match="reduced state"):
        consume_filtered_estimate_bundle(
            bundle,
            object_id="eo_spacecraft",
            target_state_order=("x", "y", "z"),
            continuation_mode="exact_continuation",
        )


def test_future_observation_changes_do_not_rewrite_earlier_commands(tmp_path):
    baseline = run_imaging_handoff_study(tmp_path / "baseline")
    changed = run_imaging_handoff_study(tmp_path / "changed", future_observation_bias_km=0.25)
    assert baseline["verification"]["future_observation_causality"]["pre_extra_max_delta"] == 0.0
    assert changed["verification"]["future_observation_causality"]["pre_extra_max_delta"] == 0.0
    a, b = [r["verification"]["future_observation_causality"] for r in (baseline, changed)]
    assert a["pre_command_sha256"] == b["pre_command_sha256"]
    assert a["post_command_max_delta"] > 0
    assert a["command_count"] == 42
    assert baseline["decisions"][2]["pointing_error_rad"] != changed["decisions"][2]["pointing_error_rad"]
    assert baseline["handoff"]["bundle"]["fields"]["parameter_correlations"]["status"] == "unavailable"
    # The future observation changes only the post-outage consumer case; the
    # prior fit and physical truth remain content-identical.
    assert changed["fit"]["filtered_state"] == baseline["fit"]["filtered_state"]
    assert changed["truth"]["truth_not_used_as_navigation"] is True


def test_report_digest_detects_tampering(tmp_path):
    run_imaging_handoff_study(tmp_path)
    path = tmp_path / "imaging_handoff_report.json"
    raw = json.loads(path.read_text(encoding="utf-8"))
    raw["handoff"]["bundle"]["fields"]["state"]["value"][0] += 1.0
    path.write_text(json.dumps(raw), encoding="utf-8")
    with pytest.raises(EstimateHandoffError, match="digest mismatch"):
        verify_imaging_handoff_report(path)
