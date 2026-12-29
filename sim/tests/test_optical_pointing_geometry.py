"""Independent pointing, cone and focal-plane checks, with no external kernels."""

import math

import erfa
import numpy as np
import pytest

from sim.analysis.optical_collection import sensor_frame_and_gimbal_vector
from sim.analysis.sensor_footprint_geometry import HardFOVPattern, fov_boundary_rays_sensor
from sim.rendering.blender import camera_geometry
from sim.review.scene.geometry import camera_basis
from sim.sensors.access import AccessConfig, AccessModel


@pytest.mark.parametrize("backend", ["rust", "python"])
@pytest.mark.parametrize(
    "offset",
    [
        [-622.0, 5e-6, 0.0],  # A 5 mm displacement at 622 km.
        [622.0, 5e-6, 0.0],
        [-5e-6, 0.0, 622.0],  # Almost parallel to the cross-track axis.
        [-622.0, 12.0, -48.0],
    ],
)
def test_gimbal_angle_and_tracking_frame(backend, offset):
    state = np.array([7000.0, 0.0, 0.0, 0.0, 7.5, 0.0])
    target = state[:3] + offset
    los = target - state[:3]
    frame, gimbal, angle = sensor_frame_and_gimbal_vector(
        state, target, pointing_mode="target_track_gimbal", numeric_backend=backend
    )
    assert angle == pytest.approx(erfa.sepp(-state[:3], los), abs=1e-15)
    np.testing.assert_allclose(frame @ frame.T, np.eye(3), rtol=0, atol=1e-14)
    np.testing.assert_allclose(frame @ erfa.pn(los)[1], [0, 0, 1], rtol=0, atol=1e-14)
    # +X cross-track, +Y along-track, +Z nadir.
    np.testing.assert_allclose(gimbal, erfa.pn([los[2], los[1], -los[0]])[1], rtol=0, atol=1e-14)


@pytest.mark.parametrize("backend", ["rust", "python"])
def test_tracking_axes_and_roll_against_naif(backend):
    spice = pytest.importorskip("spiceypy")
    state = np.array([4400.0, -4300.0, 3200.0, 3.9, 6.0, 2.8])
    local = spice.twovec(-state[:3], 3, state[3:], 2)
    for target in ([4120.0, -4020.0, 2700.0], [0.0, 0.0, 0.0], state[:3] + 100 * local[0]):
        los = target - state[:3]
        frame, gimbal, angle = sensor_frame_and_gimbal_vector(
            state, target, pointing_mode="target_track_gimbal", numeric_backend=backend
        )
        # The mount uses +Y to resolve roll when the LOS is parallel to +X.
        roll_axis = local[1] if abs(spice.vsep(los, local[0])) < 1e-12 else local[0]
        np.testing.assert_allclose(frame, spice.twovec(los, 3, roll_axis, 1), rtol=0, atol=1e-14)
        np.testing.assert_allclose(gimbal, spice.mxv(local, spice.vhat(los)), rtol=0, atol=1e-14)
        assert angle == pytest.approx(spice.vsep(-state[:3], los), abs=1e-15)


@pytest.mark.parametrize("backend", ["rust", "python"])
@pytest.mark.parametrize("axis_scale", [None, 1.0, 1e200, 1e-200])
@pytest.mark.parametrize("limit", [0.0, 4e-9, math.pi - 4e-9])
def test_sensor_cone_against_erfa(backend, axis_scale, limit):
    observer = np.tile([7000.0, 0.0, 0.0], (5, 1))
    offsets = np.array([[622, 0, 0], [622, 1e-6, 0], [622, 5e-6, 0], [-622, 5e-6, 0], [-622, 0, 0]])
    targets = observer + offsets
    axis = None if axis_scale is None else np.array([axis_scale, 0.0, 0.0])
    expected = erfa.sepp(observer, offsets) <= limit
    cones = [dict(fov_half_angle_rad=limit)]
    if limit < math.pi / 2:
        cones.append(dict(solid_angle_sr=4 * math.pi * math.sin(limit / 2) ** 2))
    for cone in cones:
        model = AccessModel(AccessConfig(numeric_backend=backend, **cone))
        allowed, reasons = model.evaluate_batch(observer, targets, np.arange(len(targets)), boresight_eci=axis)
        np.testing.assert_array_equal(allowed, expected)
        assert reasons == tuple("ok" if inside else "solid_angle" for inside in expected)


@pytest.mark.parametrize("backend", ["rust", "python"])
def test_zero_width_cone_retains_exact_oblique_alignment(backend):
    axis = np.array([3.0, 4.0, 5.0])
    observer = np.zeros((2, 3))
    model = AccessModel(AccessConfig(numeric_backend=backend, fov_half_angle_rad=0.0))
    _, reasons = model.evaluate_batch(observer, [axis, -axis], [0.0, 1.0], boresight_eci=axis)
    assert reasons == ("ok", "solid_angle")


def test_asymmetric_fov_and_camera_projection_against_erfa():
    # Orient the sensor's +Z toward the tangent point. Convert the +X,+Y
    # components to east and north, then compare with the tangent-plane map.
    hx, hy = np.radians([15.0, 6.0])
    rays = fov_boundary_rays_sensor(HardFOVPattern.rectangular(hx, hy), samples_per_edge=7)
    x, y = erfa.tpxev(rays[:, [2, 0, 1]], [1, 0, 0])
    np.testing.assert_allclose(np.maximum(abs(x) / np.tan(hx), abs(y) / np.tan(hy)), 1, rtol=0, atol=1e-14)
    np.testing.assert_allclose([x[0], y[0]], [-np.tan(hx), np.tan(hy)], rtol=0, atol=1e-14)

    sight = erfa.s2c(0.55, 0.31)
    basis = camera_basis(-sight, (0, 0, 1))
    optics = dict(type="PERSP", width=800, height=600, fx=1200, fy=900, cx=386, cy=320, near_m=0.1, far_m=200)
    eye = np.array([1.0, -2.0, 3.0])
    for direction in (sight, erfa.s2c(0.47, 0.51), erfa.s2c(0.74, 0.14), erfa.s2c(1.0, 0.31)):
        xi, eta = erfa.tpxev(direction, sight)
        # North is up. For a camera looking along -Z, east is left.
        u, v = 386 - 1200 * xi, 320 - 900 * eta
        result = camera_geometry.project(eye + 50 * direction, eye, basis, optics)
        assert result["pixel"] == pytest.approx((u, v), abs=1e-11)
        assert result["status"] == ("in_frame" if 0 <= u < 800 and 0 <= v < 600 else "outside")
