from __future__ import annotations

import math
from dataclasses import replace

import numpy as np
import pytest

from sim.analysis.history_adapters import AnalysisHistory
from sim.dynamics.orbit.frames import FrameContext
from sim.imaging.geometry import (
    EarthPoint,
    ImagingPointing,
    _normal_ecef,
    evaluate_point_geometry,
    find_continuous_intervals,
)
from sim.utils.geodesy import geodetic_to_ecef_km


def _history(times: np.ndarray | None = None) -> AnalysisHistory:
    samples = np.arange(5, dtype=float) if times is None else np.asarray(times, dtype=float)
    positions = np.repeat([[6878.137, 0.0, 0.0]], samples.size, axis=0)
    velocities = np.repeat([[0.0, 7.612608, 0.0]], samples.size, axis=0)
    attitudes = np.repeat([[1.0, 0.0, 0.0, 0.0]], samples.size, axis=0)
    return AnalysisHistory(
        object_id="satellite",
        product_kind="test",
        state_provider_id="fixture",
        frame="eci",
        initial_jd_utc=2451545.0,
        times_s=samples,
        position_eci_km=positions,
        velocity_eci_km_s=velocities,
        attitude_quat_bn=attitudes,
        attitude_source_kind="achieved",
        attitude_provider_id="fixture-attitude",
    )


def test_literal_nadir_geometry_uses_wgs84_normal_and_surface_visibility() -> None:
    history = _history()
    frame = FrameContext()
    point = EarthPoint.from_lat_lon(0.0, 0.0, point_id="equator")
    geometry = evaluate_point_geometry(history, frame, point, 0.0, ImagingPointing.nadir())

    assert geometry.visible is True
    assert geometry.range_km == pytest.approx(500.0, abs=1.0e-3)
    assert geometry.target_off_nadir_rad == pytest.approx(0.0, abs=1.0e-12)
    assert geometry.incidence_rad == pytest.approx(0.0, abs=1.0e-12)
    assert geometry.look_side == "nadir"
    assert geometry.signed_squint_rad == pytest.approx(0.0, abs=1.0e-12)


def test_target_track_centers_target_and_fixed_off_nadir_reports_declared_angle() -> None:
    history = _history()
    frame = FrameContext()
    point = EarthPoint.from_lat_lon(0.0, 2.0, point_id="track")
    tracked = evaluate_point_geometry(history, frame, point, 0.0, ImagingPointing.target_track(point))
    assert tracked.sensor_off_axis_rad == pytest.approx(0.0, abs=1.0e-12)
    assert tracked.pointing.source_kind == "analytic_ideal"

    fixed = ImagingPointing.fixed_off_nadir(0.25, 0.4)
    fixed_geometry = evaluate_point_geometry(history, frame, point, 0.0, fixed)
    assert fixed_geometry.pointing.gimbal_off_nadir_rad == pytest.approx(0.25)
    assert fixed_geometry.pointing.mode == "fixed_off_nadir"


def test_signed_squint_is_zero_doppler_los_departure_not_bearing() -> None:
    history = _history()
    frame = FrameContext()
    # At t=0 the retained Earth-relative velocity is +Y.  A target displaced
    # in longitude therefore has a positive along-track LOS component.  The
    # SAR squint is asin(LOS dot along-track), not atan2(along, cross).
    point = EarthPoint.from_lat_lon(0.0, 2.0)
    geometry = evaluate_point_geometry(history, frame, point, 0.0, ImagingPointing.nadir())
    local = geometry.pointing.local_nadir_sensor_from_ecef @ geometry.line_of_sight_ecef
    expected = math.asin(float(local[1]))
    assert geometry.signed_squint_rad == pytest.approx(expected, abs=1.0e-12)
    assert abs(geometry.signed_squint_rad) < 0.5
    assert geometry.broadside_bearing_rad == pytest.approx(math.copysign(math.pi / 2.0, local[1]))


@pytest.mark.parametrize("radial_km_s", [-0.5, 0.5])
@pytest.mark.parametrize("backend", ["python", "rust"])
def test_cross_track_bearing_and_squint_differ_with_radial_velocity(radial_km_s, backend):
    history = _history()
    velocity = history.velocity_eci_km_s.copy()
    velocity[:, 0] = radial_km_s
    # At the first epoch the satellite is on +X. The target is in the XZ
    # plane, so only radial motion contributes to its line-of-sight speed.
    geometry = evaluate_point_geometry(
        replace(history, velocity_eci_km_s=velocity), FrameContext(), EarthPoint(3.0, 0.0),
        0.0, ImagingPointing.nadir(), numeric_backend=backend,
    )
    speed = np.linalg.norm(geometry.pointing.earth_relative_velocity_ecef_km_s)
    assert geometry.broadside_bearing_rad == pytest.approx(0.0, abs=1e-12)
    expected = radial_km_s * geometry.line_of_sight_ecef[0]
    assert speed * math.sin(geometry.signed_squint_rad) == pytest.approx(expected, abs=1e-12)


def test_attitude_pointing_requires_recorded_attitude_and_uses_mounting() -> None:
    history = _history()
    frame = FrameContext()
    point = EarthPoint.from_lat_lon(0.0, 0.0)
    geometry = evaluate_point_geometry(history, frame, point, 0.0, ImagingPointing.achieved())
    assert geometry.pointing.source_kind == "achieved"
    assert np.isfinite(geometry.sensor_off_axis_rad)

    no_attitude = AnalysisHistory(
        object_id="satellite",
        product_kind="test",
        state_provider_id="fixture",
        frame="eci",
        initial_jd_utc=2451545.0,
        times_s=np.array([0.0, 1.0]),
        position_eci_km=np.repeat([[6878.137, 0.0, 0.0]], 2, axis=0),
        velocity_eci_km_s=np.repeat([[0.0, 7.612608, 0.0]], 2, axis=0),
    )
    with pytest.raises(ValueError, match="attitude"):
        evaluate_point_geometry(no_attitude, frame, point, 0.0, ImagingPointing.achieved())


def test_continuous_intervals_refine_point_specific_transitions() -> None:
    history = _history()
    point = EarthPoint.from_lat_lon(0.0, 0.0)
    intervals = find_continuous_intervals(
        history,
        FrameContext(),
        point,
        ImagingPointing.nadir(),
        predicate=lambda geometry: 1.0 <= geometry.time_s < 3.0,
        transition_tolerance_s=1.0e-6,
    )
    assert len(intervals) == 1
    interval = intervals[0]
    assert interval.start_s == pytest.approx(1.0, abs=1.0e-5)
    assert interval.end_s == pytest.approx(3.0, abs=1.0e-5)
    assert interval.duration_s == pytest.approx(2.0, abs=1.0e-5)
    assert interval.start_censored is False
    assert interval.end_censored is False


def test_continuous_intervals_split_untrusted_history_gaps() -> None:
    history = _history(np.array([0.0, 1.0, 10.0, 11.0]))
    point = EarthPoint.from_lat_lon(0.0, 0.0)
    intervals = find_continuous_intervals(
        history,
        FrameContext(),
        point,
        ImagingPointing.nadir(),
        maximum_sample_gap_s=2.0,
    )
    assert len(intervals) == 2
    assert intervals[0].start_censored is True
    assert intervals[0].end_censored is True
    assert intervals[1].start_censored is True
    assert intervals[1].end_censored is True


@pytest.mark.parametrize("sample_times", [None, [4., 4.5, 5.]])
def test_bounded_interval_cannot_insert_discovery_samples_in_history_gap(sample_times) -> None:
    history = _history(np.array([0., 1., 10., 11.]))
    assert find_continuous_intervals(
        history, FrameContext(), EarthPoint(0., 0.), ImagingPointing.nadir(),
        maximum_sample_gap_s=2., time_bounds_s=(4., 5.), sample_times_s=sample_times,
        discovery_cadence_s=0.25,
    ) == ()


def test_refined_interval_returns_qualifying_side_of_both_transitions() -> None:
    history = _history(np.array([0., 1., 2.]))
    interval, = find_continuous_intervals(
        history, FrameContext(), EarthPoint(0., 0.), ImagingPointing.nadir(),
        predicate=lambda geometry: 0.2 <= geometry.time_s < 1.6,
        transition_tolerance_s=0.01,
    )
    assert 0.2 <= interval.start_s <= 0.21
    assert 1.59 <= interval.end_s < 1.6


def test_transition_tolerance_smaller_than_time_resolution_still_terminates() -> None:
    history = _history(np.array([1., 2.]))
    calls = 0

    def predicate(geometry):
        nonlocal calls
        calls += 1
        assert calls < 64
        return geometry.time_s >= 1.1

    interval, = find_continuous_intervals(
        history, FrameContext(), EarthPoint(0., 0.), ImagingPointing.nadir(),
        predicate=predicate, transition_tolerance_s=1e-20,
    )
    assert interval.start_s == 1.1


def test_earth_point_supports_surveyed_elevation() -> None:
    elevated = EarthPoint(45.0, 20.0, 0.25, point_id="reflector")
    assert elevated.point_id == "reflector"
    assert elevated.ecef_km[2] > 0.0
    assert np.linalg.norm(elevated.outward_normal_ecef) == pytest.approx(1.0)


@pytest.mark.parametrize(
    ("latitude_deg", "longitude_deg", "height_km"),
    [
        (-70.0, 15.0, 0.0),
        (34.5, -118.1, 0.25),
        (89.9, 20.0, 1.2),
    ],
)
def test_wgs84_geodetic_normal_uses_declared_lat_lon_at_multiple_heights(
    latitude_deg: float, longitude_deg: float, height_km: float,
) -> None:
    point = EarthPoint(latitude_deg, longitude_deg, height_km)
    latitude = math.radians(latitude_deg)
    longitude = math.radians(longitude_deg)
    expected = np.array(
        [
            math.cos(latitude) * math.cos(longitude),
            math.cos(latitude) * math.sin(longitude),
            math.sin(latitude),
        ],
        dtype=float,
    )
    assert np.allclose(point.outward_normal_ecef, expected, rtol=0.0, atol=1.0e-14)


def test_observer_normal_matches_independent_geodetic_height_derivative() -> None:
    latitude_deg, longitude_deg, height_km = 34.5, -118.1, 0.25
    latitude = math.radians(latitude_deg)
    longitude = math.radians(longitude_deg)
    expected = np.array(
        [
            math.cos(latitude) * math.cos(longitude),
            math.cos(latitude) * math.sin(longitude),
            math.sin(latitude),
        ],
        dtype=float,
    )
    epsilon_km = 1.0e-5
    height_plus = geodetic_to_ecef_km(latitude_deg, longitude_deg, height_km + epsilon_km)
    height_minus = geodetic_to_ecef_km(latitude_deg, longitude_deg, height_km - epsilon_km)
    height_derivative = height_plus - height_minus
    height_derivative /= np.linalg.norm(height_derivative)

    observer = geodetic_to_ecef_km(latitude_deg, longitude_deg, height_km)
    assert np.allclose(_normal_ecef(observer), expected, rtol=0.0, atol=1.0e-12)
    # The lightweight inverse-geodesy helper converges the recovered
    # latitude to its documented iteration tolerance; this is still many
    # orders tighter than the geometry products' angular tolerances.
    assert np.allclose(_normal_ecef(observer), height_derivative, rtol=0.0, atol=2.0e-8)


@pytest.mark.parametrize("height_km", [0.0, 0.25, 500.0, 2000.0])
def test_observer_normal_keeps_geodetic_direction_at_nonzero_altitude(height_km: float) -> None:
    latitude_deg, longitude_deg = 63.25, 42.75
    observer = geodetic_to_ecef_km(latitude_deg, longitude_deg, height_km)
    latitude = math.radians(latitude_deg)
    longitude = math.radians(longitude_deg)
    expected = np.array(
        [
            math.cos(latitude) * math.cos(longitude),
            math.cos(latitude) * math.sin(longitude),
            math.sin(latitude),
        ],
        dtype=float,
    )
    assert np.allclose(_normal_ecef(observer), expected, rtol=0.0, atol=1.0e-12)
