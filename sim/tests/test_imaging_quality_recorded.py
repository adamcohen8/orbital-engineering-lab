from __future__ import annotations

import numpy as np
import pytest

from sim.analysis.history_adapters import AnalysisHistory
from sim.imaging.quality_recorded import QualityGate, recorded_quality_intervals


def _source(times=(0.0, 1.0, 2.0, 3.0, 4.0)) -> AnalysisHistory:
    n = len(times)
    return AnalysisHistory(
        object_id="test", product_kind="fixture", state_provider_id="fixture", frame="eci",
        initial_jd_utc=2451545.0, times_s=np.asarray(times, dtype=float),
        position_eci_km=np.repeat([[7000.0, 0.0, 0.0]], n, axis=0),
        velocity_eci_km_s=np.repeat([[0.0, 7.5, 0.0]], n, axis=0),
    )


def _row(start, end, *, observation_id="obs", resolution=0.8, snr=12.0, **extra):
    return {
        "observation_id": observation_id,
        "acquisition_id": extra.pop("acquisition_id", "take"),
        "start_s": start,
        "end_s": end,
        "coarser_axis_m": resolution,
        "snr_db": snr,
        "disposition": extra.pop("disposition", "qualifying"),
        "aperture_pass": extra.pop("aperture_pass", True),
        "resolution_criterion": extra.pop("resolution_criterion", "ideal"),
        "ground_resolution_convention": extra.pop("ground_resolution_convention", "range_projection"),
        **extra,
    }


def test_quality_gate_requires_same_row_and_uses_metric_directions():
    gate = QualityGate(
        {"coarser_axis_m": 1.0, "snr_db": 10.0},
        resolution_criterion="ideal",
        ground_resolution_convention="range_projection",
    )
    assert gate(_row(0, 1))[0] == "qualifying"
    assert gate(_row(0, 1, resolution=1.1))[0] == "nonqualifying"
    assert gate(_row(0, 1, snr=9.9))[0] == "nonqualifying"
    assert gate(_row(0, 1, snr=None))[0] == "unknown"
    assert gate(_row(0, 1, resolution_criterion="fwhm"))[0] == "unknown"
    assert gate(_row(0, 1, ground_resolution_convention="directional_half_power"))[0] == "unknown"


def test_gate_accepts_quality_and_provenance_json_columns():
    gate = QualityGate({"coarser_axis_m": 1.0, "snr_db": 10.0})
    row = {
        "observation_id": "json",
        "disposition": "qualifying",
        "aperture_pass": True,
        "quality_json": '{"coarser_axis_m": 0.9, "snr_db": 11.0}',
        "provenance_json": '{"resolution_criterion": "ideal"}',
    }
    assert gate(row)[0] == "qualifying"


def test_recorded_intervals_keep_missing_evidence_unknown_and_geometry_failure_known():
    request = {"acquisitions": [{"acquisition_id": "take", "start_s": 0.0, "end_s": 4.0}], "maximum_sample_gap_s": 1.1}
    rows = [
        _row(0.0, 1.0, observation_id="good"),
        _row(1.0, 2.0, observation_id="bad", disposition="outside_fov"),
        _row(3.0, 4.0, observation_id="good2"),
    ]
    good, unknown, metadata = recorded_quality_intervals(_source(), request, {"latitude_deg": 0.0}, rows, QualityGate({"coarser_axis_m": 1.0, "snr_db": 10.0}), 0.0, 4.0)
    assert [(item["start_s"], item["end_s"]) for item in good] == [(0.0, 1.0), (3.0, 4.0)]
    assert any(item["reason"] == "missing_recorded_evidence" and item["start_s"] == pytest.approx(2.0) for item in unknown)
    assert metadata["status"] == "partial"
    assert metadata["nonqualifying_row_count"] == 1


def test_clipped_record_retains_the_complete_aperture_in_its_witness():
    request = {"acquisitions": [{"acquisition_id": "take", "start_s": 0.0, "end_s": 3.0}]}
    good, unknown, _ = recorded_quality_intervals(
        _source(), request, None, [_row(0.0, 3.0)], QualityGate({"snr_db": 10}), 1.0, 2.0,
    )
    assert not unknown
    assert len(good) == 1
    assert good[0]["start_censored"] and good[0]["end_censored"]
    assert (good[0]["start_s"], good[0]["end_s"]) == (1.0, 2.0)
    assert (good[0]["evidence"]["start_s"], good[0]["evidence"]["end_s"]) == (0.0, 3.0)


def test_recorded_intervals_do_not_bridge_history_gap_or_unrelated_acquisition():
    request = {
        "acquisitions": [
            {"acquisition_id": "take", "start_s": 0.0, "end_s": 4.0},
            {"acquisition_id": "other", "start_s": 0.0, "end_s": 4.0},
        ],
        "maximum_sample_gap_s": 1.1,
    }
    rows = [_row(0.0, 4.0, acquisition_id="take")]
    good, unknown, metadata = recorded_quality_intervals(_source((0.0, 1.0, 3.0, 4.0)), request, None, rows, QualityGate({"coarser_axis_m": 1.0}), 0.0, 4.0)
    assert good == []
    assert any(item["reason"] == "history_gap" for item in unknown)
    assert any(item["reason"] == "no_recorded_observation" and item["acquisition_id"] == "other" for item in unknown)
    assert metadata["history_gaps"] == [{"start_s": 1.0, "end_s": 3.0}]


def test_segments_limit_evidence_domain_and_empty_declared_acquisition_is_unknown():
    request = {
        "acquisitions": [{"acquisition_id": "take", "start_s": 0.0, "end_s": 5.0, "segments": [[1.0, 2.0], [4.0, 5.0]]}],
    }
    rows = [_row(1.0, 2.0), _row(0.0, 5.0, observation_id="outside")]
    good, unknown, metadata = recorded_quality_intervals(_source((0, 1, 2, 3, 4, 5)), request, None, rows, QualityGate({"coarser_axis_m": 1.0}), 0, 5)
    assert [(row["start_s"], row["end_s"]) for row in good] == [(1.0, 2.0)]
    assert any(row["reason"] == "no_recorded_observation" and row["segment_index"] == 1 for row in unknown)
    assert metadata["declared_acquisition_count"] == 2


def test_unknown_aperture_is_not_a_quality_failure():
    status, evidence = QualityGate({"snr_db": 10.0})(_row(0, 1, aperture_pass=False, snr=99.0))
    assert status == "unknown"
    assert evidence["reason"] == "incomplete_aperture"


def test_known_failed_metric_dominates_missing_metric_independent_of_threshold_order():
    gate = QualityGate({"snr_db": 10.0, "coarser_axis_m": 1.0})
    status, evidence = gate(_row(0, 1, snr=None, resolution=1.2))
    assert status == "nonqualifying"
    assert evidence["reason"] == "quality_threshold_failed"
    assert evidence["missing"][0]["metric"] == "snr_db"


def test_unknown_disposition_cannot_qualify():
    status, evidence = QualityGate({"snr_db": 10.0})(_row(0, 1, disposition="future_status"))
    assert status == "unknown"
    assert evidence["reason"] == "unknown_disposition"


def test_quality_aliases_are_case_insensitive_but_duplicate_canonical_keys_are_rejected():
    assert QualityGate({"SNR_DB": 10.0})(_row(0, 1, snr=10.0))[0] == "qualifying"
    with pytest.raises(ValueError, match="Duplicate quality threshold aliases"):
        QualityGate({"snr": 10.0, "SNR_DB": 11.0})
    with pytest.raises(ValueError, match="Duplicate quality direction aliases"):
        QualityGate({"snr_db": 10.0}, threshold_directions={"snr": "min", "SNR_DB": "min"})


@pytest.mark.parametrize("disposition", ["legacy_geometry_unknown", "legacy_geometry_unavailable", "unknown_geometry_failed"])
def test_obsolete_unknown_geometry_disposition_stays_unknown(disposition):
    status, evidence = QualityGate({"snr_db": 10.0})(_row(0, 1, disposition=disposition))
    assert status == "unknown"
    assert evidence["reason"] == disposition


def test_no_observation_reason_distinguishes_known_geometry_miss_from_unknown_source():
    gate = QualityGate({"snr_db": 10.0})
    known, known_evidence = gate(_row(0, 1, disposition="no_observation", reason_code="outside_fov"))
    unknown, unknown_evidence = gate(_row(0, 1, disposition="no_observation", reason_code="invalid_source_geometry"))
    assert known == "nonqualifying"
    assert known_evidence["reason"] == "outside_fov"
    assert unknown == "unknown"
    assert unknown_evidence["reason"] == "invalid_source_geometry"


def test_reporting_window_clips_a_complete_recorded_acquisition():
    request = {"acquisitions": [{"acquisition_id": "take", "start_s": 0.0, "end_s": 4.0}]}
    good, unknown, metadata = recorded_quality_intervals(
        _source(), request, None, [_row(0.0, 4.0)], QualityGate({"snr_db": 10.0}), 1.0, 3.0,
    )
    assert [(item["start_s"], item["end_s"]) for item in good] == [(1.0, 3.0)]
    assert unknown == []
    assert metadata["status"] == "complete"
