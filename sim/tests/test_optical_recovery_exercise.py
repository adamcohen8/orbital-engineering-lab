"""Regression controls for the X4 held-out optical recovery exercise."""

from __future__ import annotations

import copy
import json

import pytest

from sim.estimation.optical_recovery_exercise import (
    assess_optical_recovery,
    run_public_exercise,
    synthetic_public_packet,
)


def test_public_exercise_retains_ambiguous_pair_and_lower_bound(tmp_path):
    result = run_public_exercise(tmp_path)
    encounter = result["cases"][0]
    assert encounter["historical_case"] is False
    assert encounter["observation_partition"]["holdout_used_in_fit"] is False
    assert encounter["iod_status"] == "ambiguous"
    assert encounter["admissible_prediction_count"] >= 2
    pair = encounter["pairwise_sky_separation"][0]
    assert pair["maximum_separation_deg"] > 1.0
    assert encounter["field_radius_lower_bound_deg"] == pytest.approx(
        pair["maximum_separation_deg"] / 2.0,
    )
    assert encounter["field_requirement"]["sufficient_enclosure"] is False
    assert all(
        region["enclosure_status"] == "not_validated"
        for candidate in encounter["candidates"]
        for region in candidate["uncertainty_regions"]
    )
    json.dumps(result, allow_nan=False)


def test_holdout_mutation_cannot_change_fit_candidates(tmp_path):
    packet = synthetic_public_packet(geometry="encounter_like")
    baseline = assess_optical_recovery(
        packet,
        output_dir=tmp_path / "baseline",
        fit_observation_count=3,
        ambiguity_score_delta=1.0e9,
        case_label="baseline",
    )
    changed = copy.deepcopy(packet)
    for row in changed["observations"][3:]:
        row["ra_deg"] = (float(row["ra_deg"]) + 37.0) % 360.0
        row["dec_deg"] = float(row["dec_deg"]) - 4.0
    replay = assess_optical_recovery(
        changed,
        output_dir=tmp_path / "changed",
        fit_observation_count=3,
        ambiguity_score_delta=1.0e9,
        case_label="changed_holdout",
    )
    assert [item["hypothesis_id"] for item in baseline["candidates"]] == [
        item["hypothesis_id"] for item in replay["candidates"]
    ]
    for first, second in zip(baseline["candidates"], replay["candidates"], strict=True):
        assert first["state_eci_km_s"] == pytest.approx(second["state_eci_km_s"], abs=1.0e-9)
        assert first["fit_score"] == pytest.approx(second["fit_score"], abs=1.0e-12)
    assert baseline["candidates"][0]["holdout_metrics"] != replay["candidates"][0]["holdout_metrics"]


def test_historical_label_does_not_claim_real_observations(tmp_path):
    result = assess_optical_recovery(
        synthetic_public_packet(geometry="alternate_network"),
        output_dir=tmp_path,
        fit_observation_count=4,
        historical_case=True,
        case_label="Juice_historical_regression",
    )
    assert result["historical_case"] is True
    assert "historical regression label only" in result["historical_boundary"]
    assert result["observation_source"].startswith("public synthetic")
    assert "real mission" not in result["claim_boundary"]


def test_fit_only_selection_receives_no_future_rows(tmp_path, monkeypatch):
    from sim.estimation import optical_recovery_exercise as exercise

    packet = synthetic_public_packet(geometry="encounter_like")
    original = exercise.run_angles_only_iod
    with pytest.raises(ValueError, match="no other rows"):
        original(packet, output_dir=tmp_path, fit_observation_count=3, fit_only=True)

    def audited(selection, **kwargs):
        assert len(selection["observations"]) == 3
        assert kwargs["fit_only"] is True
        report = original(selection, **kwargs)
        assert report["observation_partition"]["holdout_count"] == 0
        assert all(h["holdout_metrics"]["count"] == 0 for h in report["hypotheses"])
        return report

    monkeypatch.setattr(exercise, "run_angles_only_iod", audited)
    result = assess_optical_recovery(packet, output_dir=tmp_path, fit_observation_count=3)
    assert result["candidates"][0]["holdout_metrics"]["count"] == 3
