"""Uncertainty transport in the ideal Earth-Moon system."""

import itertools

import numpy as np
import pytest
from scipy.linalg import block_diag

from sim.dynamics.orbit import EARTH_MOON_CR3BP, cr3bp_halo_seed_state_km_s, transform_cr3bp_state
from sim.dynamics.orbit.cr3bp import propagate_cr3bp_reference_stm
from sim.estimation import CR3BPFrameTransform

N = EARTH_MOON_CR3BP.mean_motion_rad_s
AXES = ("rotating", "inertial")
ORIGINS = ("barycenter", "p1", "p2")


def rotation_jacobian(time):
    angle = 0.37 + N * (time - 120)
    c, s = np.cos(angle), np.sin(angle)
    rotation = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
    rate = N * np.array([[-s, -c, 0], [c, -s, 0], [0, 0, 0]])
    return np.block([[rotation, np.zeros((3, 3))], [rate, rotation]])


@pytest.mark.parametrize("a,b,p,q", list(itertools.product(AXES, AXES, ORIGINS, ORIGINS)))
def test_joint_estimate_and_parameter_cross_terms(a, b, p, q):
    rng = np.random.default_rng(129)
    x = rng.normal(size=14)
    factor = rng.normal(size=(14, 14))
    covariance = factor @ factor.T
    before = x.copy(), covariance.copy()
    time = 190046.0
    kw = dict(reference_angle_rad=0.37, reference_time_s=120.0)
    frames = dict(source_axes=a, target_axes=b, source_origin=p, target_origin=q, **kw)
    forward = CR3BPFrameTransform(**frames)
    inverse = CR3BPFrameTransform(source_axes=b, target_axes=a, source_origin=q, target_origin=p, **kw)
    rotation = rotation_jacobian(time)
    expected = np.eye(6) if a == b else rotation if a == "rotating" else np.linalg.inv(rotation)
    np.testing.assert_allclose(forward.jacobian(time), expected, atol=1e-15)
    joint = block_diag(expected, 1.0, expected, 1.0)
    y, out = forward.transform_estimate(x, covariance, time, cartesian_starts=(7, 0))
    np.testing.assert_allclose(out, joint @ covariance @ joint.T, atol=1e-13)
    for start in (0, 7):
        block = slice(start, start + 6)
        np.testing.assert_allclose(y[block], transform_cr3bp_state(x[block], time, **frames), atol=1e-10)
    np.testing.assert_array_equal(y[[6, 13]], x[[6, 13]])
    recovered, restored = inverse.transform_estimate(y, out, time, cartesian_starts=(0, 7))
    np.testing.assert_allclose(recovered, x, atol=3e-10)
    np.testing.assert_allclose(restored, covariance, atol=1e-13)
    np.testing.assert_array_equal(before[0], x)
    np.testing.assert_array_equal(before[1], covariance)


def test_position_uncertainty_generates_velocity_uncertainty_and_correlation():
    covariance = np.diag([4.0, 0, 0, 0, 0, 0])
    _, out = CR3BPFrameTransform(target_origin="p2").transform_estimate(np.zeros(6), covariance, 0)
    direction = np.array([1, 0, 0, 0, N, 0])
    np.testing.assert_allclose(out, 4 * np.outer(direction, direction), atol=1e-24)


def test_sample_covariance_tracks_moving_origin_at_nonzero_epoch():
    rng = np.random.default_rng(417)
    samples = cr3bp_halo_seed_state_km_s(family="nrho") + rng.normal(size=(1024, 6)) * [1, 3, 5, 1e-5, 2e-5, 3e-5]
    options = dict(source_origin="barycenter", target_origin="p2", reference_angle_rad=0.4)
    time = 70000.0
    mean, covariance = CR3BPFrameTransform(**options).transform_estimate(samples.mean(axis=0), np.cov(samples.T), time)
    mapped = transform_cr3bp_state(samples, time, **options)
    np.testing.assert_allclose(mean, mapped.mean(axis=0), rtol=2e-12, atol=1e-9)
    scales = np.sqrt(np.diag(covariance))
    error = (covariance - np.cov(mapped.T)) / np.outer(scales, scales)
    np.testing.assert_allclose(error, 0, atol=1e-10)


@pytest.mark.parametrize("family", ["nrho", "l1_large"])
def test_forecast_covariance_commutes_with_frame_change(family):
    x = cr3bp_halo_seed_state_km_s(family=family)
    p = np.diag([4, 1, 9, 1e-10, 2e-10, 3e-10])
    t0, dt = 32000.0, 1800.0
    _, phi = propagate_cr3bp_reference_stm(x, np.eye(6), dt, t0, integrator="dopri5", numeric_backend="python")
    frame = CR3BPFrameTransform(target_origin="p2", reference_angle_rad=0.37, reference_time_s=120)
    transformed = frame.transform_stm(phi, t0, t0 + dt)
    _, start = frame.transform_estimate(x, p, t0)
    expected = rotation_jacobian(t0 + dt) @ phi
    np.testing.assert_allclose(transformed @ start @ transformed.T, expected @ p @ expected.T, atol=1e-14)
    inverse = CR3BPFrameTransform(
        source_axes="inertial",
        target_axes="rotating",
        source_origin="p2",
        reference_angle_rad=0.37,
        reference_time_s=120,
    )
    np.testing.assert_allclose(inverse.transform_stm(transformed, t0, t0 + dt), phi, atol=1e-12)


@pytest.mark.parametrize("blocks", [None, (), (0, 5), (0, 0), (-1,), (8,), (True,), (1.5,)])
def test_bad_or_implicit_layout_rejected(blocks):
    with pytest.raises(ValueError):
        CR3BPFrameTransform().transform_estimate(np.zeros(13), np.eye(13), 0, cartesian_starts=blocks)


def test_reject_inconsistent_inputs_and_alignment_claims():
    for kwargs in (dict(source_axes="J2000"), dict(target_origin="Earth"), dict(reference_angle_rad=np.nan)):
        with pytest.raises(ValueError):
            CR3BPFrameTransform(**kwargs)
    frame = CR3BPFrameTransform()
    with pytest.raises(ValueError):
        frame.transform_stm(np.eye(5), 0, 1)
    for time in ([0], np.inf, None):
        with pytest.raises(ValueError):
            frame.transform_estimate(np.zeros(6), np.eye(6), time)
    for matrix in (np.eye(7), -np.eye(6), np.ones((6, 6)) - np.eye(6), np.tril(np.ones((6, 6)))):
        with pytest.raises(ValueError):
            frame.transform_estimate(np.zeros(6), matrix, 0)
