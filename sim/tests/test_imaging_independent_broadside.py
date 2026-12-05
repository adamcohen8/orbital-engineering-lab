"""Regression tests for OEL's native independent-broadside SAR coverage."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from sim.analysis.history_adapters import AnalysisHistory
from sim.dynamics.orbit.frames import FrameContext
from sim.imaging.api import _derive, query_imaging
from sim.imaging.evaluator import evaluate_point
from sim.imaging.geometry import EarthPoint, ImagingPointing, evaluate_point_geometry
from sim.imaging.opportunities import search_opportunities
from sim.imaging.source import ImagingSource


def _history(start: float = -10.0, stop: float = 10.0) -> AnalysisHistory:
    """A deterministic equatorial pass with a broadside crossing at t=0."""

    times = np.arange(start, stop + 1.0, 1.0)
    count = times.size
    return AnalysisHistory(
        object_id="satellite",
        product_kind="test",
        state_provider_id="fixture",
        frame="eci",
        initial_jd_utc=2451545.0,
        times_s=times,
        position_eci_km=np.repeat([[6878.137, 0.0, 0.0]], count, axis=0),
        velocity_eci_km_s=np.repeat([[0.0, 7.612608, 0.0]], count, axis=0),
        attitude_quat_bn=np.repeat([[1.0, 0.0, 0.0, 0.0]], count, axis=0),
        attitude_source_kind="achieved",
        attitude_provider_id="fixture-attitude",
    )


def _request(*, look_side: str = "either", points: list[dict] | None = None) -> dict:
    return {
        "analysis_id": "native-broadside",
        "object_id": "satellite",
        "payload_id": "sar",
        "view_kind": "collection_opportunities",
        "payload": {
            "mode": "stripmap",
            "wavelength_m": 0.031,
            "range_bandwidth_hz": 299.0e6,
            "antenna_azimuth_length_m": 5.0,
            "minimum_aperture_duration_s": 0.12,
            "minimum_aperture_angle_rad": 0.001,
            "maximum_squint_rad": 0.015,
            "minimum_off_nadir_rad": 0.0,
            "maximum_off_nadir_rad": 1.2,
            "look_side": look_side,
            "fov": {
                "kind": "axisymmetric_hard_cone",
                "horizontal_half_angle_rad": 0.0031,
                "vertical_half_angle_rad": 0.0031,
            },
        },
        "pointing": {
            "mode": "independent_broadside",
            "minimum_incidence_rad": math.radians(30.0),
            "maximum_incidence_rad": math.radians(50.0),
        },
        "scene": {
            "kind": "calibrated_surface",
            "sigma0_db": -10.0,
            "clutter_sigma0_db": -15.0,
        },
        "opportunity_window_s": [-10.0, 10.0],
        "maximum_sample_gap_s": 1.1,
        "opportunity_cadence_s": 1.0,
        "points": points or [
            {"latitude_deg": 3.0, "longitude_deg": 0.0, "point_id": "left-target"},
            {"latitude_deg": -3.0, "longitude_deg": 0.0, "point_id": "right-target"},
            {"latitude_deg": 0.0, "longitude_deg": 0.0, "point_id": "nadir-rejected"},
        ],
    }


def _source(history: AnalysisHistory) -> ImagingSource:
    return ImagingSource(
        history,
        FrameContext(),
        {
            "run_id": "fixture-run",
            "source_sha256": "a" * 64,
            "config_sha256": "b" * 64,
            "object_id": "satellite",
            "initial_jd_utc": history.initial_jd_utc,
            "state_provider_id": history.state_provider_id,
            "attitude_source_kind": history.attitude_source_kind,
        },
    )


def test_independent_broadside_search_returns_native_side_and_fixed_roll() -> None:
    history = _history()
    point = EarthPoint(3.0, 0.0)
    request = _request(points=[{"latitude_deg": 3.0, "longitude_deg": 0.0}])

    result = search_opportunities(history, FrameContext(), point, request)

    assert result.status == "complete"
    assert result.provenance["search"] == "independent_broadside_fixed_roll"
    assert len(result.candidates) == 1
    candidate = result.candidates[0]
    assert candidate.center_s == 0.0
    assert candidate.pointing["mode"] == "fixed_off_nadir"
    assert candidate.pointing["azimuth_rad"] == 0.0
    geometry = evaluate_point_geometry(
        history,
        FrameContext(),
        point,
        candidate.center_s,
        ImagingPointing.fixed_off_nadir(
            candidate.pointing["off_nadir_rad"], candidate.pointing["azimuth_rad"]
        ),
    )
    assert math.degrees(geometry.incidence_rad) == pytest.approx(36.1, abs=0.2)
    assert geometry.look_side == "left"
    assert abs(geometry.signed_squint_rad) < 1.0e-6


def test_independent_broadside_side_and_trusted_segment_constraints() -> None:
    history = _history()
    point = EarthPoint(3.0, 0.0)
    left_only = search_opportunities(history, FrameContext(), point, _request(look_side="left"))
    right_only = search_opportunities(history, FrameContext(), point, _request(look_side="right"))
    assert len(left_only.candidates) == 1
    assert right_only.status == "no_opportunity"

    # A trusted segment beginning after the crossing cannot fabricate a new
    # broadside command by interpolating across the omitted interval.
    segmented = _request(points=[{"latitude_deg": 3.0, "longitude_deg": 0.0}])
    segmented["segments"] = [{"start_s": 1.0, "end_s": 10.0}]
    result = search_opportunities(history, FrameContext(), point, segmented)
    assert result.status == "no_opportunity"
    assert not result.candidates


def test_independent_broadside_evaluator_and_review_product_preserve_resolved_pointing(tmp_path: Path) -> None:
    history = _history()
    request = _request(points=[{"latitude_deg": 3.0, "longitude_deg": 0.0}])
    rows = evaluate_point(history, FrameContext(), EarthPoint(3.0, 0.0), request)
    qualifying = [row for row in rows if row["disposition"] == "qualifying"]
    assert len(qualifying) == 1
    row = qualifying[0]
    assert row["metadata"]["broadside_center_s"] == 0.0
    assert row["metadata"]["resolved_pointing"]["mode"] == "fixed_off_nadir"
    assert row["quality"]["resolution_axis_1_m"] > 0.0
    assert row["quality"]["resolution_axis_2_m"] > 0.0

    product = _derive(_source(history), ".", request, tmp_path / "product")
    answer = query_imaging(
        product["product_dir"],
        {
            "latitude_deg": 3.0,
            "longitude_deg": 0.0,
            "view_kind": "collection_opportunities",
            "time_selector": "whole_run",
        },
    )
    assert answer["status"] == "available"
    assert answer["winner"]["view_kind"] == "collection_opportunities"
    assert answer["winner"]["resolution_axis_1_m"] > 0.0
    assert answer["winner"]["resolution_axis_2_m"] > 0.0
    assert answer["search"]["opportunity_search"]["provenance"]["search"] == "independent_broadside_fixed_roll"
