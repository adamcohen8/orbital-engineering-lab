from __future__ import annotations

import subprocess
import sys

import numpy as np
import pytest

from sim.analysis.history_adapters import AnalysisHistory
from sim.dynamics.orbit.frames import FrameContext
from sim.imaging.evaluator import evaluate_point
from sim.imaging.geometry import EarthPoint
from sim.imaging.opportunities import search_opportunities


def test_imaging_package_keeps_sensor_evaluator_lazy_for_review_only_imports() -> None:
    completed = subprocess.run(
        [sys.executable, "-c", "import sys, sim.imaging; assert 'sim.imaging.evaluator' not in sys.modules"],
        check=True,
        capture_output=True,
        text=True,
    )
    assert completed.returncode == 0


def _history(times: tuple[float, ...]) -> AnalysisHistory:
    count = len(times)
    return AnalysisHistory(
        object_id="satellite",
        product_kind="test",
        state_provider_id="fixture",
        frame="eci",
        initial_jd_utc=2451545.0,
        times_s=np.asarray(times, dtype=float),
        position_eci_km=np.repeat([[6878.137, 0.0, 0.0]], count, axis=0),
        velocity_eci_km_s=np.repeat([[0.0, 7.612608, 0.0]], count, axis=0),
        attitude_quat_bn=np.repeat([[1.0, 0.0, 0.0, 0.0]], count, axis=0),
        attitude_source_kind="achieved",
        attitude_provider_id="fixture-attitude",
    )


def test_framing_opportunity_returns_sliding_exposure_windows_and_provenance() -> None:
    result = search_opportunities(
        _history((0.0, 1.0, 2.0, 3.0, 4.0, 5.0)),
        FrameContext(),
        EarthPoint(0.0, 0.0, point_id="coast"),
        {
            "payload": {
                "mode": "framing", "wavelength_nm": 550.0,
                "aperture_m": 0.2, "focal_length_m": 2.0,
                "detector_pitch_um": 5.0, "nominal_exposure_s": 2.0,
                "fov": {"kind": "rectangular_hard_fov", "half_angle_rad": 0.2},
            },
            "pointing": {"mode": "nadir"},
            "opportunity_window_s": (0.0, 5.0),
            "opportunity_cadence_s": 1.0,
        },
    )
    assert result.status == "complete"
    assert result.required_duration_s == pytest.approx(2.0)
    assert len(result.candidates) >= 2
    assert result.candidates[0].start_s >= result.searched_start_s
    assert result.candidates[-1].end_s == pytest.approx(5.0)
    assert result.candidates[0].support_end_censored is True
    assert result.provenance["source"] == "completed_trajectory"


def test_sar_opportunity_fails_closed_at_untrusted_history_gap() -> None:
    result = search_opportunities(
        _history((0.0, 1.0, 10.0, 11.0)),
        FrameContext(),
        EarthPoint(0.0, 0.0),
        {
            "payload": {
                "mode": "stripmap", "wavelength_m": 0.031,
                "range_bandwidth_hz": 200e6,
                "minimum_aperture_duration_s": 2.0,
                "minimum_off_nadir_rad": 0.0,
                "maximum_off_nadir_rad": 1.2,
            },
            "pointing": {"mode": "nadir"},
            "opportunity_window_s": (0.0, 11.0),
        },
    )
    assert result.status == "no_opportunity"
    assert result.maximum_sample_gap_s == pytest.approx(1.0)
    assert result.intervals
    assert all(item["duration_s"] < result.required_duration_s for item in result.intervals)


def test_bounded_window_inside_retained_history_gap_is_not_interpolated() -> None:
    history = _history((0.0, 1.0, 10.0, 11.0))
    point = EarthPoint(0.0, 0.0)
    payload = {
        "mode": "framing", "sensor_id": "camera", "wavelength_nm": 550.0,
        "aperture_m": 0.2, "focal_length_m": 0.5, "detector_pitch_um": 5.0,
        "nominal_exposure_s": 0.1,
        "fov": {"kind": "axisymmetric_hard_cone", "half_angle_rad": 0.5},
    }
    request = {
        "analysis_id": "bounded-gap", "object_id": "satellite", "payload_id": "camera",
        "payload": payload, "pointing": {"mode": "nadir"},
        "acquisitions": [{"acquisition_id": "gap", "start_s": 4.0, "end_s": 5.0, "exposure_start_s": 4.2}],
    }
    rows = evaluate_point(history, FrameContext(), point, request)
    assert len(rows) == 1
    assert rows[0]["disposition"] == "incomplete_history"
    assert rows[0]["reason_code"] == "history_gap"

    # A window between trusted samples has full support, even if the point is
    # below the horizon for the entire observation.
    miss, = evaluate_point(_history((0., 4., 6., 8.)), FrameContext(), EarthPoint(0., 180.), request)
    assert miss["disposition"] == "no_observation"
    assert miss["reason_code"] == "no_continuous_support"

    result = search_opportunities(
        history,
        FrameContext(),
        point,
        {
            "view_kind": "collection_opportunities", "payload": payload,
            "pointing": {"mode": "nadir"}, "opportunity_window_s": (4.0, 5.0),
        },
    )
    assert result.status == "no_opportunity"
    assert not result.candidates
    assert result.provenance["maximum_sample_gap_method"] == "retained_minimum_cadence"


def test_opportunity_budget_reports_partial_search() -> None:
    result = search_opportunities(
        _history((0.0, 1.0, 2.0, 3.0, 4.0)),
        FrameContext(),
        EarthPoint(0.0, 0.0),
        {
            "payload": {
                "mode": "framing", "wavelength_nm": 550.0,
                "aperture_m": 0.2, "focal_length_m": 2.0,
                "detector_pitch_um": 5.0, "nominal_exposure_s": 0.5,
                "fov": {"kind": "rectangular_hard_fov", "half_angle_rad": 0.2},
            },
            "pointing": {"mode": "nadir"},
            "opportunity_cadence_s": 0.1,
        },
        max_candidates=2,
    )
    assert result.status == "partial"
    assert result.partial is True
    assert len(result.candidates) == 2


def test_request_ground_convention_reaches_sar_quality_and_interval_defaults() -> None:
    from sim.imaging.quality_api import _payload_definitions

    history = _history((0., 1., 2., 3., 4., 5.))
    point = EarthPoint(0., 5., point_id="scene")
    request = {
        "view_kind": "collection_opportunities",
        "payload": {
            "mode": "spotlight", "wavelength_m": 0.031, "range_bandwidth_hz": 200e6,
            "maximum_squint_rad": 0.9, "azimuth_beamwidth_rad": 0.1,
            "fov": {"kind": "axisymmetric_hard_cone", "half_angle_rad": 1.2},
        },
        "pointing": {"mode": "spotlight_center"},
        "acquisitions": [{"start_s": 0., "end_s": 5.}],
    }
    request["ground_resolution_convention"] = "directional_half_power"
    request["payload"]["resolution_criterion"] = "three_db_width"
    row = evaluate_point(history, FrameContext(), point, request)[0]
    assert row["quality"]["ground_resolution_convention"] == "directional_half_power"
    assert _payload_definitions(request)[0] == {("three_db_width", "directional_half_power")}
    request["ground_resolution_convention"] = "invalid"
    with pytest.raises(ValueError, match="ground_resolution_convention"):
        evaluate_point(history, FrameContext(), point, request)


def test_steered_spotlight_keeps_track_squint_separate_from_beam_angle() -> None:
    point = EarthPoint(0.0, 5.0, point_id="scene")
    result = search_opportunities(
        _history((0.0, 1.0, 2.0, 3.0, 4.0, 5.0)),
        FrameContext(), point,
        {
            "view_kind": "collection_opportunities",
            "payload": {
                "mode": "spotlight", "wavelength_m": 0.031,
                "range_bandwidth_hz": 200e6, "minimum_aperture_duration_s": 0.0,
                "minimum_off_nadir_rad": 0.3, "maximum_off_nadir_rad": 1.2,
                "maximum_squint_rad": 0.9, "azimuth_beamwidth_rad": 0.1,
                "fov": {"kind": "axisymmetric_hard_cone", "half_angle_rad": 1.2},
            },
            "pointing": {"mode": "spotlight_center"},
            "opportunity_window_s": (0.0, 5.0),
        },
    )
    assert result.candidates
    assert result.provenance["search"].startswith("evaluator_predicate")


def test_opportunity_budget_between_acquisitions_cannot_report_complete() -> None:
    result = search_opportunities(
        _history((0., 1., 2., 3., 4.)), FrameContext(), EarthPoint(0., 0.),
        {
            "payload": {
                "mode": "framing", "wavelength_nm": 550.0, "aperture_m": 0.2,
                "focal_length_m": 2.0, "detector_pitch_um": 5.0, "nominal_exposure_s": 1.0,
                "fov": {"kind": "rectangular_hard_fov", "half_angle_rad": 0.2},
            },
            "acquisitions": [
                {"acquisition_id": "first", "start_s": 0., "end_s": 1.},
                {"acquisition_id": "later", "start_s": 2., "end_s": 3.},
            ],
        },
        max_candidates=1,
    )
    assert len(result.candidates) == 1
    assert result.status == "partial"
    assert result.provenance["per_interval_limit_applied"] is False


def test_sliding_windows_bound_range_before_materialization(monkeypatch) -> None:
    from sim.imaging import opportunities
    from sim.imaging.geometry import CollectionInterval

    def bounded_range(count):
        assert count <= 4, "constructed an unbounded sequence before applying the window limit"
        return range(count)

    monkeypatch.setattr(opportunities, "range", bounded_range, raising=False)
    support = CollectionInterval(0., 10., 10., False, False, 11, 1e-3)
    windows, partial = opportunities._candidate_windows(support, 1., 1e-6, 3)
    assert [item[0] for item in windows] == [0., 1e-6, 2e-6]
    assert partial


def test_per_interval_window_cap_is_reported_partial_and_spacing_is_bounded() -> None:
    result = search_opportunities(
        _history((0.0, 1.0, 2.0, 3.0, 4.0, 5.0)),
        FrameContext(), EarthPoint(0.0, 0.0),
        {
            "payload": {
                "mode": "framing", "wavelength_nm": 550.0,
                "aperture_m": 0.2, "focal_length_m": 2.0,
                "detector_pitch_um": 5.0, "nominal_exposure_s": 0.5,
                "fov": {"kind": "rectangular_hard_fov", "half_angle_rad": 0.2},
            },
            "pointing": {"mode": "nadir"},
            "opportunity_window_s": (0.0, 5.0),
            "opportunity_cadence_s": 0.25,
        },
        max_windows_per_interval=2,
    )
    assert result.status == "partial"
    assert result.provenance["per_interval_limit_applied"] is True
    for interval_index in {candidate.source_interval_index for candidate in result.candidates}:
        starts = [candidate.start_s for candidate in result.candidates if candidate.source_interval_index == interval_index]
        assert all(right - left <= 0.25 + 1.0e-9 for left, right in zip(starts, starts[1:]))


def test_declared_segments_never_generate_a_window_across_a_segment_gap() -> None:
    result = search_opportunities(
        _history((0.0, 1.0, 2.0, 3.0, 4.0, 5.0)),
        FrameContext(), EarthPoint(0.0, 0.0),
        {
            "payload": {
                "mode": "framing", "wavelength_nm": 550.0,
                "aperture_m": 0.2, "focal_length_m": 2.0,
                "detector_pitch_um": 5.0, "nominal_exposure_s": 0.5,
                "fov": {"kind": "rectangular_hard_fov", "half_angle_rad": 0.2},
            },
            "pointing": {"mode": "nadir"},
            "opportunity_window_s": (0.0, 5.0),
            "opportunity_cadence_s": 0.5,
            "segments": [{"start_s": 0.0, "end_s": 2.0}, {"start_s": 3.0, "end_s": 5.0}],
        },
    )
    assert result.provenance["declared_segments"] is True
    assert all(candidate.end_s <= 2.0 + 1.0e-9 or candidate.start_s >= 3.0 - 1.0e-9 for candidate in result.candidates)


def test_declared_acquisition_bounds_preserve_alternative_opportunity_ledgers() -> None:
    result = search_opportunities(
        _history((0.0, 1.0, 2.0, 3.0, 4.0, 5.0)),
        FrameContext(), EarthPoint(0.0, 0.0),
        {
            "payload": {
                "mode": "framing", "wavelength_nm": 550.0,
                "aperture_m": 0.2, "focal_length_m": 2.0,
                "detector_pitch_um": 5.0, "nominal_exposure_s": 0.5,
                "fov": {"kind": "rectangular_hard_fov", "half_angle_rad": 0.2},
            },
            "acquisitions": [
                {"acquisition_id": "early", "start_s": 0.0, "end_s": 2.0},
                {"acquisition_id": "late", "start_s": 3.0, "end_s": 5.0},
            ],
            "opportunity_cadence_s": 0.5,
        },
    )
    assert result.status == "complete"
    assert {candidate.acquisition_id for candidate in result.candidates} == {"early", "late"}
    for candidate in result.candidates:
        if candidate.acquisition_id == "early":
            assert candidate.start_s >= 0.0 and candidate.end_s <= 2.0
        else:
            assert candidate.start_s >= 3.0 and candidate.end_s <= 5.0


@pytest.mark.parametrize("backend", ["python", "rust"])
@pytest.mark.parametrize("field", ["two_way_gain_history", "two_way_gain_history_linear"])
def test_sar_request_gain_history_replaces_scalar_gain_until_overridden(field, backend) -> None:
    history = _history((0., 1., 2., 3., 4., 5.))
    point = EarthPoint(0., 5., point_id="scene")
    request = {
        "view_kind": "collection_opportunities",
        "payload": {
            "mode": "spotlight", "wavelength_m": 0.031, "range_bandwidth_hz": 200e6,
            "maximum_squint_rad": 0.9, "azimuth_beamwidth_rad": 0.1,
            "fov": {"kind": "axisymmetric_hard_cone", "half_angle_rad": 1.2},
        },
        "pointing": {"mode": "spotlight_center"},
        "acquisitions": [{"start_s": 0., "end_s": 5.}],
    }
    request["sensitivity"] = {
        "kind": "physics", "transmit_power_w": 1000., "tx_gain_linear": 100.,
        "rx_gain_linear": 100., "wavelength_m": 0.031, "slant_range_m": 700000.,
        "system_noise_temperature_k": 400., "noise_bandwidth_hz": 1e6,
        "resolution_cell_area_m2": 100.,
    }

    def evaluate():
        return evaluate_point(history, FrameContext(), point, request)[0]

    request["numeric_backend"] = backend
    original = evaluate()["quality"]
    baseline = original["nesz_db"]
    # The triangular gain excursion falls entirely between retained epochs.
    request[field] = {"times_s": [0., 2., 2.5, 3., 5.], "gain_linear": [1e4, 1e4, 1e8, 1e4, 1e4]}
    pulsed = evaluate()["quality"]
    assert pulsed["integration_sample_count"] == original["integration_sample_count"] + 1
    assert pulsed["nesz_db"] < baseline - 30.
    assert pulsed["resolution_cell_area_m2"] == original["resolution_cell_area_m2"]

    request[field] = {"times_s": [0., 5.], "gain_linear": [1e6, 1e6]}
    assert evaluate()["quality"]["nesz_db"] == pytest.approx(baseline - 20.)
    request["acquisitions"][0]["two_way_gain_history_linear"] = {
        "times_s": [0., 5.], "gain_linear": [1e5, 1e5],
    }
    assert evaluate()["quality"]["nesz_db"] == pytest.approx(baseline - 10.)
    request["acquisitions"][0]["two_way_gain_history_linear"] = {}
    assert evaluate()["disposition"] == "geometry_unsupported"
