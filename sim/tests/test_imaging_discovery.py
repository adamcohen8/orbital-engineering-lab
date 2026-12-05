from __future__ import annotations

import math

import numpy as np

from sim.analysis.history_adapters import AnalysisHistory, AnalysisState
from sim.dynamics.orbit.frames import FrameContext
from sim.imaging.discovery import collection_index
from sim.imaging.geometry import EarthPoint, ImagingPointing, evaluate_point_geometry
from sim.utils.geodesy import geodetic_to_ecef_km


def _history(points: list[tuple[float, float]], times: tuple[float, ...]) -> AnalysisHistory:
    positions = np.asarray([geodetic_to_ecef_km(lat, lon, 500.0) for lat, lon in points], dtype=float)
    velocities = np.zeros_like(positions)
    return AnalysisHistory(
        object_id="satellite", product_kind="test", state_provider_id="fixture", frame="eci",
        initial_jd_utc=2451545.0, times_s=np.asarray(times), position_eci_km=positions,
        velocity_eci_km_s=velocities,
    )


def _acquisition(identifier: str = "pass") -> dict[str, object]:
    return {
        "acquisition_id": identifier,
        "start_s": 0.0,
        "end_s": 1.0,
        "maximum_off_nadir_rad": math.radians(30.0),
    }


def test_collection_bounds_retain_date_line_candidates_and_time_filter() -> None:
    history = _history([(0.0, 179.2), (0.0, -179.2)], (0.0, 1.0))
    index = collection_index(history, FrameContext(), [_acquisition()])
    bound = index.bounds[0]
    assert bound.world_fallback is False
    assert "pass" in index.pick_ids(0.0, 179.8, at_time_s=0.25)
    assert "pass" in index.pick_ids(0.0, -179.8, at_time_s=0.75)
    assert index.pick_ids(0.0, 179.8, at_time_s=1.0) == ()


def test_collection_bounds_retain_polar_candidates_without_longitude_artifact() -> None:
    history = _history([(88.2, 0.0), (88.2, 179.0)], (0.0, 1.0))
    index = collection_index(history, FrameContext(), [_acquisition()])
    assert index.bounds[0].world_fallback is False
    assert "pass" in index.pick_ids(89.5, 179.0, at_time_s=0.5)
    assert "pass" in index.pick_ids(89.5, -179.0, at_time_s=0.5)


def test_bound_is_a_superset_of_exhaustive_sampled_candidates() -> None:
    history = _history([(20.0, -80.0), (20.0, -79.0), (20.0, -78.0)], (0.0, 0.5, 1.0))
    acq = _acquisition()
    index = collection_index(history, FrameContext(), [acq])
    points = [(20.0, -80.0), (20.0, -79.0), (20.0, -78.0), (20.5, -79.0), (0.0, 0.0)]
    candidate_ids = {index.bounds[0].collection_id for lat, lon in points if index.pick_ids(lat, lon, at_time_s=0.5)}
    # The exhaustive list is intentionally built from the same declared outer
    # look gate. The candidate bound may include extra points, but cannot omit
    # a point admitted by this source-level screen.
    assert candidate_ids == {"pass"}


def test_sparse_endpoints_retain_literal_midpoint_figure_of_merit_candidate() -> None:
    """A point qualified only between sparse trajectory endpoints is retained."""

    history = _history([(0.0, -2.0), (0.0, 2.0)], (0.0, 10.0))
    acquisition = {
        "acquisition_id": "midpoint",
        "start_s": 0.0,
        "end_s": 10.0,
        "maximum_off_nadir_rad": math.radians(5.0),
    }
    index = collection_index(history, FrameContext(), [acquisition])
    assert index.bounds[0].world_fallback is False

    point = EarthPoint.from_lat_lon(0.0, 0.0, point_id="literal-midpoint")
    pointing = ImagingPointing.nadir()
    endpoint_geometries = [
        evaluate_point_geometry(history, FrameContext(), point, time, pointing)
        for time in (0.0, 10.0)
    ]
    midpoint_geometry = evaluate_point_geometry(history, FrameContext(), point, 5.0, pointing)
    assert all(item.visible for item in endpoint_geometries + [midpoint_geometry])
    assert all(item.target_off_nadir_rad > acquisition["maximum_off_nadir_rad"] for item in endpoint_geometries)
    assert midpoint_geometry.target_off_nadir_rad <= acquisition["maximum_off_nadir_rad"]
    assert index.pick_ids(0.0, 0.0, at_time_s=5.0) == ("midpoint",)


def test_unsupported_pointing_uses_world_fallback_and_preserves_recall() -> None:
    history = _history([(0.0, 0.0), (0.0, 1.0)], (0.0, 1.0))
    index = collection_index(
        history,
        FrameContext(),
        [_acquisition("attitude")],
        pointing={"mode": "attitude"},
    )
    assert index.bounds[0].world_fallback is True
    assert index.bounds[0].fallback_reason == "pointing_source_not_proven_for_bound"
    assert index.pick_ids(-89.0, 120.0, at_time_s=0.5) == ("attitude",)


def test_missing_outer_look_bound_falls_back_to_world() -> None:
    history = _history([(0.0, 0.0), (0.0, 1.0)], (0.0, 1.0))
    acquisition = {"acquisition_id": "unknown", "start_s": 0.0, "end_s": 1.0}
    index = collection_index(history, FrameContext(), [acquisition])
    assert index.world_fallback is True
    assert index.pick_ids(80.0, 120.0, at_time_s=0.5) == ("unknown",)


def test_history_gap_or_sample_limit_falls_back_instead_of_dropping_candidates() -> None:
    history = _history([(0.0, 0.0), (0.0, 1.0), (0.0, 2.0)], (0.0, 0.5, 1.0))
    index = collection_index(history, FrameContext(), [_acquisition("large")], max_samples_per_acquisition=2)
    assert index.bounds[0].world_fallback is True
    assert index.provenance["fallback_count"] == 1


def test_custom_history_refinement_uses_whole_earth_fallback() -> None:
    base = _history([(0.0, 0.0), (0.0, 1.0)], (0.0, 1.0))

    def provider(time_s: float) -> AnalysisState:
        return AnalysisState(
            float(time_s), base.position_eci_km[0].copy(), base.velocity_eci_km_s[0].copy(), None,
        )

    history = AnalysisHistory(
        object_id=base.object_id, product_kind=base.product_kind, state_provider_id=base.state_provider_id,
        frame=base.frame, initial_jd_utc=base.initial_jd_utc, times_s=base.times_s,
        position_eci_km=base.position_eci_km, velocity_eci_km_s=base.velocity_eci_km_s,
        evaluator_at_time=provider,
    )
    index = collection_index(history, FrameContext(), [_acquisition("provider")])
    assert index.bounds[0].world_fallback is True
    assert index.bounds[0].fallback_reason == "trajectory_motion_bound_unsupported"
    assert index.pick_ids(-80.0, 120.0, at_time_s=0.5) == ("provider",)
