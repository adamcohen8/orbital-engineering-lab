"""Integration contracts for the generalized Earth-imaging capability.

The coverage and point-review routes are projections of the same completed-
trajectory capability.  These tests deliberately use a small deterministic
history so they exercise EO, stripmap SAR, and spotlight SAR using synthetic inputs.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from sim.analysis.history_adapters import AnalysisHistory
from sim.dynamics.orbit.frames import FrameContext
from sim.imaging.api import _derive, evaluate_imaging_point, query_imaging
from sim.imaging.evaluator import evaluate_point, validate_model_request
from sim.imaging.geometry import EarthPoint, ImagingPointing, evaluate_point_geometry
from sim.imaging.opportunities import search_opportunities
from sim.imaging.source import ImagingSource
from sim.review import query_imaging_map


def _history(
    times: np.ndarray | None = None,
    *,
    initial_jd_utc: float = 2451545.0,
    moving: bool = False,
) -> AnalysisHistory:
    """A retained equatorial pass with a stable target-track look."""

    values = np.asarray(times if times is not None else np.arange(-2.0, 3.0), dtype=float)
    count = values.size
    if moving:
        radius_km = 6878.137
        angular_rate = 7.612608 / radius_km
        position = np.column_stack(
            (
                radius_km * np.cos(angular_rate * values),
                radius_km * np.sin(angular_rate * values),
                np.zeros_like(values),
            )
        )
        velocity = np.column_stack(
            (
                -7.612608 * np.sin(angular_rate * values),
                7.612608 * np.cos(angular_rate * values),
                np.zeros_like(values),
            )
        )
    else:
        position = np.repeat([[6878.137, 0.0, 0.0]], count, axis=0)
        velocity = np.repeat([[0.0, 7.612608, 0.0]], count, axis=0)
    return AnalysisHistory(
        object_id="coverage-fixture",
        product_kind="test",
        state_provider_id="fixture",
        frame="eci",
        initial_jd_utc=initial_jd_utc,
        times_s=values,
        position_eci_km=position,
        velocity_eci_km_s=velocity,
        attitude_quat_bn=np.repeat([[1.0, 0.0, 0.0, 0.0]], count, axis=0),
        attitude_source_kind="achieved",
        attitude_provider_id="fixture-attitude",
    )


def _source(history: AnalysisHistory) -> ImagingSource:
    return ImagingSource(
        history,
        FrameContext(),
        {
            "run_id": "generalized-coverage-fixture",
            "source_sha256": "a" * 64,
            "config_sha256": "b" * 64,
            "object_id": history.object_id,
            "initial_jd_utc": history.initial_jd_utc,
            "state_provider_id": history.state_provider_id,
            "attitude_source_kind": history.attitude_source_kind,
        },
    )


def _common(mode: str) -> dict:
    payload: dict = {
        "mode": mode,
        "wavelength_m": 0.031,
        "range_bandwidth_hz": 299.0e6,
        "minimum_off_nadir_rad": 0.0,
        "maximum_off_nadir_rad": 1.2,
        "maximum_squint_rad": 0.25,
        "look_side": "either",
        "minimum_aperture_duration_s": 0.2,
        "minimum_aperture_angle_rad": 0.001,
        "antenna_azimuth_length_m": 5.0,
        "fov": {"kind": "axisymmetric_hard_cone", "horizontal_half_angle_rad": 1.2, "vertical_half_angle_rad": 1.2},
    }
    if mode == "framing":
        payload = {
            "mode": mode,
            "sensor_id": "eo-fixture",
            "wavelength_nm": 550.0,
            "aperture_m": 0.2,
            "focal_length_m": 0.5,
            "detector_pitch_um": 5.0,
            "nominal_exposure_s": 0.2,
            "fov": {"kind": "axisymmetric_hard_cone", "half_angle_rad": 1.2},
        }
    elif mode == "pushbroom":
        payload = {
            "mode": mode,
            "sensor_id": "pushbroom-fixture",
            "wavelength_nm": 550.0,
            "aperture_m": 0.2,
            "focal_length_m": 0.5,
            "detector_pitch_um": 5.0,
            "line_period_s": 0.2,
            "line_exposure_s": 0.1,
            "line_count": 1,
            "line_bin_count": 500,
            "fov": {
                "kind": "pushbroom_hard_fov",
                "horizontal_half_angle_rad": 1.2,
                "vertical_half_angle_rad": 1.2,
            },
        }
    request = {
        "analysis_id": f"generalized-{mode}",
        "object_id": "coverage-fixture",
        "payload_id": f"{mode}-fixture",
        "payload": payload,
        "pointing": {"mode": "independent_target"},
        "view_kind": "collection_opportunities",
        "opportunity_window_s": [-2.0, 2.0],
        "opportunity_cadence_s": 0.5,
        "maximum_sample_gap_s": 1.1,
        "transition_tolerance_s": 1.0e-3,
        "scene": {
            "kind": "calibrated_surface",
            "sigma0_db": -10.0,
            "clutter_sigma0_db": -15.0,
        } if mode in {"stripmap", "spotlight"} else None,
        "sensitivity": {
            "kind": "physics",
            "tx_gain_linear": 1.0e4,
            "rx_gain_linear": 1.0e4,
            "wavelength_m": 0.031,
            "pulse_energy_j": 0.09,
            "pulse_repetition_frequency_hz": 4000.0,
            "system_noise_temperature_k": 600.0,
            "loss_linear": 2.51188643150958,
            "noise_bandwidth_hz": 299.0e6,
            "resolution_cell_area_m2": 2.325,
            "slant_range_m": 590000.0,
        } if mode in {"stripmap", "spotlight"} else None,
    }
    if mode == "framing":
        # Keep the requested point-opportunity dwell explicit at the request
        # boundary while retaining the payload's nominal shutter value.
        request["exposure_s"] = payload["nominal_exposure_s"]
    return request


@pytest.mark.parametrize("mode", ["framing", "pushbroom", "stripmap", "spotlight"])
def test_one_independent_target_capability_covers_eo_and_both_sar_modes(mode: str) -> None:
    history = _history(moving=True)
    point = EarthPoint(3.0, 0.0, point_id="target")
    request = _common(mode)

    validation = validate_model_request(request)
    assert validation["valid"] is True
    result = search_opportunities(history, FrameContext(), point, request)

    assert result.status == "complete"
    assert result.candidates
    assert result.candidates[0].pointing["mode"] in {
        "target_track",
        "spotlight_center",
        "fixed_off_nadir",
    }
    assert result.candidates[0].mode == mode
    assert result.candidates[0].start_s < result.candidates[0].end_s

    rows = evaluate_point(history, FrameContext(), point, request)
    qualifying = [row for row in rows if row["disposition"] == "qualifying"]
    assert qualifying
    expected_pointing = {"framing": "target_track", "pushbroom": "fixed_off_nadir",
                         "stripmap": "fixed_off_nadir", "spotlight": "spotlight_center"}
    assert qualifying[0]["metadata"]["resolved_pointing"]["mode"] == expected_pointing[mode]
    assert qualifying[0]["quality"]["resolution_axis_1_m"] > 0.0
    assert qualifying[0]["quality"]["resolution_axis_2_m"] > 0.0
    if mode == "pushbroom":
        assert qualifying[0]["quality"]["line_index"] == 0
    if mode in {"stripmap", "spotlight"}:
        assert qualifying[0]["quality"]["snr_db"] is not None
        assert qualifying[0]["quality"]["cnr_db"] is not None
        assert qualifying[0]["quality"]["scr_db"] is not None


def test_literal_and_whole_run_queries_use_the_same_independent_target_product(tmp_path) -> None:
    history = _history()
    point = EarthPoint(3.0, 0.0, point_id="target")
    request = _common("spotlight")
    request["points"] = [{"latitude_deg": point.latitude_deg, "longitude_deg": point.longitude_deg, "point_id": point.point_id}]
    product = _derive(_source(history), ".", request, tmp_path / "product")

    whole = query_imaging(
        product["product_dir"],
        {
            "latitude_deg": point.latitude_deg,
            "longitude_deg": point.longitude_deg,
            "view_kind": "collection_opportunities",
            "time_selector": "whole_run",
        },
    )
    assert whole["status"] == "available"
    assert whole["winner"]["view_kind"] == "collection_opportunities"

    winner = whole["winner"]
    at_time = query_imaging(
        product["product_dir"],
        {
            "latitude_deg": point.latitude_deg,
            "longitude_deg": point.longitude_deg,
            "view_kind": "collection_opportunities",
            "time_selector": "at_time",
            "time_s": (winner["start_s"] + winner["end_s"]) / 2.0,
        },
    )
    assert at_time["status"] == "available"
    assert at_time["winner"]["observation_id"] == winner["observation_id"]
    assert at_time["winner"]["coarser_axis_m"] == pytest.approx(winner["coarser_axis_m"])


@pytest.mark.parametrize("mode", ["framing", "pushbroom", "stripmap", "spotlight"])
def test_independent_target_full_grid_is_the_same_capability_as_literal_points(
    mode: str, tmp_path
) -> None:
    request = _common(mode)
    request["grid"] = {
        "order": 0,
        "allow_full": True,
        "max_cells": 12,
        "chunk_size": 12,
    }
    # Put the equatorial grid center to the side of the track. At nadir
    # SAR ground-range resolution is degenerate.
    track = _history(moving=True)
    angle = np.deg2rad(3.0)
    rotation = np.array([[np.cos(angle), 0.0, np.sin(angle)], [0.0, 1.0, 0.0],
                         [-np.sin(angle), 0.0, np.cos(angle)]])
    source = _source(replace(track, position_eci_km=track.position_eci_km @ rotation.T,
                             velocity_eci_km_s=track.velocity_eci_km_s @ rotation.T))
    product = _derive(source, ".", request, tmp_path / f"grid-{mode}")
    manifest = product["manifest"]

    # Order zero is the complete twelve-cell Earth grid.  The product must
    # account for every cell even when the physical look has no qualifying
    # aperture at that cell.
    assert manifest["counts"]["evaluated_points"] == 12
    assert manifest["metadata"]["grid"]["order"] == 0
    assert manifest["metadata"]["opportunity_search"]["point_count"] == 12
    assert manifest["counts"]["point_observations"] == manifest["counts"]["cell_observations"]
    world = query_imaging_map(product["product_dir"], {"metric": "coarser_axis_m"})["grid"]
    index = next(i for i, value in enumerate(world["best_metric"]) if value is not None)
    lat, lon = world["latitude_deg"][index], world["longitude_deg"][index]
    literal_request = {k: v for k, v in request.items() if k != "grid"}
    literal_request["points"] = [{"latitude_deg": lat, "longitude_deg": lon}]
    literal = _derive(source, ".", literal_request, tmp_path / f"point-{mode}")
    best = query_imaging(literal["product_dir"], {"latitude_deg": lat, "longitude_deg": lon})
    assert best["winner"]["coarser_axis_m"] == pytest.approx(world["best_metric"][index])
    assert best["winner"]["observation_id"] == world["winner_observation_id"][index]


@pytest.mark.parametrize(
    ("selector", "initial_jd_utc", "expected_epoch"),
    [
        ({"time_selector": "at_time", "time_s": 0.2}, 2451545.0, 0.2),
        (
            {"time_selector": "at_time", "time_utc": "2024-01-01T00:00:00.200000Z"},
            2460310.5,
            0.2,
        ),
    ],
)
@pytest.mark.parametrize("mode", ["framing", "pushbroom", "stripmap", "spotlight"])
def test_point_convenience_binds_exact_elapsed_or_utc_epoch(
    mode: str, selector: dict, initial_jd_utc: float, expected_epoch: float, tmp_path, monkeypatch
) -> None:
    source = _source(_history(initial_jd_utc=initial_jd_utc, moving=True))
    monkeypatch.setattr(
        "sim.imaging.source.load_source",
        lambda _run_dir, _object_id: source,
    )
    request = _common(mode)
    result = evaluate_imaging_point(
        "patched-source",
        None,
        3.0,
        0.0,
        output_dir=tmp_path / f"point-{mode}-{expected_epoch}",
        selection=selector,
        **request,
    )

    assert result["manifest"]["metadata"]["opportunity_epoch_s"] == pytest.approx(expected_epoch)
    assert result["answer"]["status"] == "available"
    assert result["answer"]["winner"]["start_s"] <= expected_epoch < result["answer"]["winner"]["end_s"]


def test_pushbroom_opportunity_period_and_detector_exposure_are_distinct() -> None:
    history = _history(moving=True)
    request = _common("pushbroom")
    request["payload"]["line_period_s"] = 0.5
    request["payload"]["line_exposure_s"] = 0.1
    request["opportunity_epoch_s"] = 0.25

    opportunity = search_opportunities(history, FrameContext(), EarthPoint(3.0, 0.0), request)
    assert opportunity.status == "complete"
    candidate = opportunity.candidates[0]
    assert candidate.duration_s == pytest.approx(0.5)
    assert (candidate.start_s + candidate.end_s) / 2.0 == pytest.approx(0.25)

    rows = evaluate_point(history, FrameContext(), EarthPoint(3.0, 0.0), request)
    qualifying = [row for row in rows if row["disposition"] == "qualifying"]
    assert qualifying
    assert qualifying[0]["quality"]["timing"]["line_period_s"] == pytest.approx(0.5)
    assert qualifying[0]["quality"]["timing"]["exposure_s"] == pytest.approx(0.1)
    assert qualifying[0]["end_s"] - qualifying[0]["start_s"] == pytest.approx(0.1)
    assert candidate.start_s <= qualifying[0]["start_s"]
    assert qualifying[0]["end_s"] <= candidate.end_s
    assert qualifying[0]["quality"]["quality_time_s"] == pytest.approx(
        0.5 * (qualifying[0]["start_s"] + qualifying[0]["end_s"])
    )


def test_each_pushbroom_window_centers_its_own_fixed_command() -> None:
    history = _history(moving=True)
    point = EarthPoint(3, 0)
    frames = FrameContext()
    result = search_opportunities(history, frames, point, _common("pushbroom"))
    assert len(result.candidates) > 1
    for candidate in result.candidates:
        command = candidate.pointing
        pointing = ImagingPointing.fixed_off_nadir(command["off_nadir_rad"], command["azimuth_rad"])
        geometry = evaluate_point_geometry(history, frames, point, candidate.center_s, pointing)
        assert geometry.sensor_horizontal_rad == pytest.approx(0.0, abs=1e-12)
        assert geometry.sensor_vertical_rad == pytest.approx(0.0, abs=1e-12)


def test_exact_exposure_cannot_slide_away_from_a_history_boundary() -> None:
    request = {**_common("framing"), "opportunity_epoch_s": -1.99}
    result = search_opportunities(_history(moving=True), FrameContext(), EarthPoint(3, 0), request)
    assert not result.candidates


def test_ideal_target_track_keeps_the_tracked_point_on_the_same_pixel() -> None:
    history = _history(moving=True)
    request = {**_common("framing"), "opportunity_epoch_s": 0.0}
    row, = evaluate_point(history, FrameContext(), EarthPoint(3, 0), request)
    assert row["disposition"] == "qualifying"
    assert row["quality"]["along_track_smear_m"] == 0.0
    assert row["quality"]["cross_track_smear_m"] == 0.0
    # An explicit scene motion remains authoritative.
    request["acquisitions"] = [
        {"acquisition_id": "a", "start_s": -1.0, "end_s": 1.0, "ground_velocity_along_m_s": 10.0}
    ]
    row, = evaluate_point(history, FrameContext(), EarthPoint(3, 0), request)
    assert row["quality"]["along_track_smear_m"] == pytest.approx(2.0)


def test_independent_target_exact_epoch_can_be_between_discovery_samples() -> None:
    history = _history(np.arange(-2.0, 3.0, 1.0))
    request = _common("framing")
    request["opportunity_epoch_s"] = 0.25
    request["opportunity_cadence_s"] = 2.0
    result = search_opportunities(history, FrameContext(), EarthPoint(3.0, 0.0), request)

    assert result.status == "complete"
    assert result.provenance["opportunity_epoch_s"] == pytest.approx(0.25)
    assert any(candidate.start_s <= 0.25 < candidate.end_s for candidate in result.candidates)


def test_epoch_uses_framing_payload_exposure_and_requires_independent_opportunities() -> None:
    request = _common("framing")
    request.pop("exposure_s")
    request["opportunity_epoch_s"] = 0.25
    assert validate_model_request(request)["valid"]
    with pytest.raises(ValueError, match="independent_target"):
        validate_model_request({**request, "pointing": {"mode": "nadir"}})


def test_stripmap_epoch_preserves_the_entire_broadside_aperture() -> None:
    track = _history(moving=True)
    point = EarthPoint(3, 0)
    request = _common("stripmap")
    baseline, = evaluate_point(track, FrameContext(), point, request)
    epoch = baseline["end_s"] - 1e-4
    result, = evaluate_point(track, FrameContext(), point, {**request, "opportunity_epoch_s": epoch})
    for name in ("start_s", "end_s", "quality"):
        assert result[name] == baseline[name]


def test_independent_target_utc_epoch_uses_the_source_epoch() -> None:
    history = _history(initial_jd_utc=2460310.5)
    request = _common("framing")
    request["opportunity_epoch_utc"] = "2024-01-01T00:00:00.250000Z"
    request["opportunity_cadence_s"] = 2.0
    result = search_opportunities(history, FrameContext(), EarthPoint(3.0, 0.0), request)

    assert result.status == "complete"
    assert result.provenance["opportunity_epoch_s"] == pytest.approx(0.25, abs=1.0e-6)
    assert any(candidate.start_s <= 0.25 < candidate.end_s for candidate in result.candidates)


def test_independent_target_does_not_bridge_a_retained_history_gap() -> None:
    history = _history(np.array([-2.0, -1.0, 0.0, 5.0, 6.0]))
    request = _common("framing")
    request["opportunity_window_s"] = [1.0, 4.0]
    request["opportunity_epoch_s"] = 2.0
    result = search_opportunities(history, FrameContext(), EarthPoint(3.0, 0.0), request)

    assert result.status in {"partial", "unknown"}
    assert result.candidates == ()
    assert result.maximum_sample_gap_s == pytest.approx(1.1)
    assert result.provenance["maximum_sample_gap_method"] == "declared"
