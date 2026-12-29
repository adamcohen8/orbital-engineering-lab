"""Pushbroom line-to-ground and review-time regression checks."""

from __future__ import annotations

import numpy as np
import pytest

from sim.analysis.history_adapters import AnalysisHistory
from sim.dynamics.orbit.frames import FrameContext
from sim.imaging.api import _derive, query_imaging
from sim.imaging.electro_optical import evaluate_eo_quality
from sim.imaging.evaluator import evaluate_point
from sim.imaging.geometry import EarthPoint, ImagingPointing, evaluate_point_geometry
from sim.imaging.source import ImagingSource


def _history() -> AnalysisHistory:
    times = np.arange(0.0, 5.0, 0.1)
    return AnalysisHistory(
        object_id="pushbroom_sat",
        product_kind="test",
        state_provider_id="fixture:trajectory",
        frame="eci",
        initial_jd_utc=2451545.0,
        times_s=times,
        position_eci_km=np.repeat([[6878.137, 0.0, 0.0]], times.size, axis=0),
        velocity_eci_km_s=np.repeat([[0.0, 7.612608, 0.0]], times.size, axis=0),
        attitude_quat_bn=np.repeat([[1.0, 0.0, 0.0, 0.0]], times.size, axis=0),
        attitude_source_kind="achieved",
        attitude_provider_id="fixture:attitude",
    )


def _request(*, line_index: int | None = None) -> dict:
    acquisition = {
        "acquisition_id": "line_pass",
        "start_s": 1.5,
        "end_s": 2.0,
        "line_start_s": 1.5,
    }
    if line_index is not None:
        acquisition["line_index"] = line_index
    return {
        "analysis_id": "pushbroom_lines",
        "object_id": "pushbroom_sat",
        "payload_id": "pushbroom_camera",
        "payload": {
            "sensor_id": "pushbroom_camera",
            "mode": "pushbroom",
            "wavelength_nm": 550.0,
            "aperture_m": 0.2,
            "focal_length_m": 0.5,
            "detector_pitch_um": 5.0,
            "line_period_s": 0.1,
            "line_exposure_s": 0.05,
            # The large declared line bin is intentional: it makes every
            # line's instantaneous ground strip cover the fixture point, so
            # the test exercises line retention rather than only rejection.
            "line_bin_count": 500,
            "line_count": 5,
            "fov": {
                "kind": "pushbroom_hard_fov",
                "horizontal_half_angle_rad": 0.2,
                "vertical_half_angle_rad": 0.2,
            },
        },
        "pointing": {"mode": "nadir"},
        "acquisitions": [acquisition],
        "points": [{"latitude_deg": 0.0, "longitude_deg": 0.0}],
    }


def test_evaluate_point_retains_each_line_and_rejects_off_line_target() -> None:
    history = _history()
    point = EarthPoint.from_lat_lon(0.0, 0.0)

    rows = evaluate_point(history, FrameContext(), point, _request())
    assert len(rows) == 5
    assert [row["quality"]["line_index"] for row in rows] == [0, 1, 2, 3, 4]
    np.testing.assert_allclose(
        [(row["start_s"], row["end_s"]) for row in rows],
        [(1.5 + 0.1 * i, 1.55 + 0.1 * i) for i in range(5)],
        atol=1.0e-12,
    )
    assert all(row["disposition"] == "qualifying" for row in rows)
    assert all(row["metadata"]["line_index"] == i for i, row in enumerate(rows))
    assert all(row["quality"]["aperture_duration_s"] == pytest.approx(0.05) for row in rows)

    # A one-line detector with its default 5 m thickness does not turn the
    # nearby target into a false positive merely because it lies in the broad
    # optical support interval.
    narrow = _request()
    narrow["payload"]["line_bin_count"] = 1
    rejected = evaluate_point(history, FrameContext(), point, narrow)
    assert len(rejected) == 5
    assert all(row["disposition"] == "outside_detector_line" for row in rejected)


@pytest.mark.parametrize("measured_cross_m", [2.0, 30.0])
def test_explicit_first_order_gate_uses_sampling_even_with_measured_response(measured_cross_m) -> None:
    request = _request(line_index=0)
    request["payload"]["resolution_criterion"] = "first_order_diffraction_sampling"
    request["payload"]["measured_response"] = {
        "cross_track_width_m": measured_cross_m,
        "along_track_width_m": 7.0,
    }
    request["acquisitions"][0].update(ground_velocity_cross_m_s=0.0, ground_velocity_along_m_s=100.0)
    request["maximum_resolution_m"] = 12.0

    row, = evaluate_point(_history(), FrameContext(), EarthPoint.from_lat_lon(0.0, 0.0), request)
    quality = row["quality"]
    assert row["disposition"] == "below_resolution_requirement"
    assert quality["resolution_criterion"] == "first_order_diffraction_sampling"
    assert quality["cross_track_measured_m"] == measured_cross_m
    assert quality["cross_track_resolution_m"] == pytest.approx(quality["cross_track_sampling_m"])
    # 100 m/s gives 20 m sampling resolution and 5 m integration smear.
    assert quality["along_track_resolution_m"] == pytest.approx(np.hypot(20.0, 5.0))
    assert quality["limiting_cross_track"] == quality["limiting_along_track"] == "sampling"


def test_derived_pushbroom_product_queries_line_times_and_explicit_last_line(tmp_path) -> None:
    history = _history()
    source = ImagingSource(
        history,
        FrameContext(),
        {
            "run_id": "pushbroom-run",
            "source_sha256": "a" * 64,
            "config_sha256": "b" * 64,
            "object_id": history.object_id,
            "initial_jd_utc": history.initial_jd_utc,
            "state_provider_id": history.state_provider_id,
            "attitude_source_kind": history.attitude_source_kind,
        },
    )
    product = _derive(source, ".", _request(), tmp_path / "all-lines")

    # The line exposure is 50 ms inside a 100 ms period.  The exact line
    # bounds, rather than the broad acquisition bounds, drive review-time
    # selection.
    at_line = query_imaging(
        product["product_dir"],
        {"latitude_deg": 0.0, "longitude_deg": 0.0, "time_selector": "at_time", "time_s": 1.625},
    )
    assert at_line["status"] == "available"
    assert at_line["winner"]["start_s"] == 1.6
    assert at_line["winner"]["end_s"] == pytest.approx(1.65)
    between_lines = query_imaging(
        product["product_dir"],
        {"latitude_deg": 0.0, "longitude_deg": 0.0, "time_selector": "at_time", "time_s": 1.575},
    )
    assert between_lines["status"] == "no_qualifying_observation"
    last_line = query_imaging(
        product["product_dir"],
        {"latitude_deg": 0.0, "longitude_deg": 0.0, "time_selector": "at_time", "time_s": 1.925},
    )
    assert last_line["status"] == "available"
    assert last_line["winner"]["end_s"] == pytest.approx(1.95)
    at_end = query_imaging(
        product["product_dir"],
        {"latitude_deg": 0.0, "longitude_deg": 0.0, "time_selector": "at_time", "time_s": 1.95},
    )
    assert at_end["status"] == "no_qualifying_observation"

    explicit = evaluate_point(
        history,
        FrameContext(),
        EarthPoint.from_lat_lon(0.0, 0.0),
        _request(line_index=4),
    )
    assert len(explicit) == 1
    assert explicit[0]["quality"]["line_index"] == 4
    assert explicit[0]["start_s"] == 1.9
    assert explicit[0]["end_s"] == pytest.approx(1.95)


def test_line_geometry_and_spacing_follow_actual_acquisition_timing() -> None:
    history = _history()
    point = EarthPoint(0.0, 0.0)
    request = _request()
    request["acquisitions"][0].update(line_period_s=0.08, ground_velocity_along_m_s=100.0)
    rows = evaluate_point(history, FrameContext(), point, request)
    assert len(rows) == 5
    for row in rows:
        quality = row["quality"]
        geometry = evaluate_point_geometry(history, FrameContext(), point, quality["quality_time_s"], ImagingPointing.nadir())
        assert quality["along_track_gsd_m"] == pytest.approx(8.0)
        assert quality["range_km"] == pytest.approx(geometry.range_km, abs=1e-10)
        assert quality["sensor_vertical_rad"] == pytest.approx(geometry.sensor_vertical_rad)


def test_pushbroom_rejects_only_lines_before_settling() -> None:
    request = _request()
    request["acquisitions"][0]["constraints"] = {"settling_time_s": 0.2}
    rows = evaluate_point(_history(), FrameContext(), EarthPoint(0.0, 0.0), request)
    assert [row["disposition"] for row in rows] == ["settling_not_complete"] * 2 + ["qualifying"] * 3
    assert all(row["aperture_pass"] == row["metadata"]["aperture_pass"] for row in rows)


def test_direct_quality_uses_exposure_midpoint_of_middle_line() -> None:
    request = _request()
    quality = evaluate_eo_quality(
        history=_history(), frame_context=FrameContext(), point=EarthPoint(0., 0.),
        pointing=ImagingPointing.nadir(), start_s=1.5, end_s=2., payload=request["payload"],
    )
    assert quality.evaluation_time_s == pytest.approx(1.725)


@pytest.mark.parametrize("backend", [None, "python", "rust"])
def test_pushbroom_uses_selected_backend_for_boresight_and_detector_rays(monkeypatch, backend):
    import oel_rust_orbit as native

    calls = []
    original = native.coverage_intersect_rays_wgs84_bytes

    def tracked(*args, **kwargs):
        calls.append(True)
        return original(*args, **kwargs)

    monkeypatch.setattr(native, "coverage_intersect_rays_wgs84_bytes", tracked)
    request = _request(line_index=1)
    if backend is not None:
        request["numeric_backend"] = backend
    rows = evaluate_point(_history(), FrameContext(), EarthPoint(0., 0.), request)
    assert rows[0]["disposition"] == "qualifying"
    assert bool(calls) == (backend != "python")
