"""Retained imaging angles near nadir and the cross-track roll singularity."""

import math

import erfa
import numpy as np
import pytest

from sim.dynamics.orbit.frames import FrameContext
from sim.imaging.geometry import EarthPoint, ImagingPointing, compute_pointing, evaluate_point_geometry
from sim.tests.test_imaging_geometry import _history


@pytest.mark.parametrize("backend", ["rust", "python"])
def test_equatorial_target_incidence_and_gimbal_against_erfa(backend):
    point = EarthPoint(0.0, 2e-8)
    row = evaluate_point_geometry(
        _history(), FrameContext(), point, 0.0, ImagingPointing.target_track(point), numeric_backend=backend
    )
    # At the initial epoch, observer and target are both on the equator.
    # Their outward geodetic normals therefore follow their position vectors.
    los = row.target_ecef_km - row.observer_ecef_km
    nadir_angle = erfa.sepp(-row.observer_ecef_km, los)
    incidence = erfa.sepp(row.target_ecef_km, -los)
    assert 0 < nadir_angle < incidence < 1e-8
    assert row.incidence_rad == pytest.approx(incidence, abs=1e-15)
    assert row.target_off_nadir_rad == pytest.approx(nadir_angle, abs=1e-15)
    assert row.pointing.gimbal_off_nadir_rad == pytest.approx(nadir_angle, abs=1e-15)


def test_recorded_mounting_retains_small_angle_to_nadir():
    offset = 4e-9
    half = (math.pi / 2 - offset) / 2
    # Identity attitude, with sensor +Z rotated about body Y toward -X.
    mounting = (math.cos(half), 0.0, math.sin(half), 0.0)
    policy = ImagingPointing.achieved(quat_body_from_sensor=mounting)
    result = compute_pointing(_history(), FrameContext(), 0.0, policy)
    assert result.gimbal_off_nadir_rad == pytest.approx(offset, abs=1e-15)


def test_nearly_cross_track_fixed_pointing_preserves_roll_axis():
    angle = math.pi / 2 - 5e-9
    policy = ImagingPointing.fixed_off_nadir(angle)
    result = compute_pointing(_history(), FrameContext(), 0.0, policy)
    # From +X in ECEF, along-track is +Y, cross-track is +Z and nadir is -X.
    # The declared offset rotates about the unchanged along-track axis.
    c, s = math.cos(angle), math.sin(angle)
    expected = [[s, 0.0, c], [0.0, 1.0, 0.0], [-c, 0.0, s]]
    np.testing.assert_allclose(result.sensor_from_ecef, expected, rtol=0, atol=1e-14)
