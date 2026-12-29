"""Input and RK-stage boundaries for ONP point-mass gravity."""

import numpy as np
import pytest

from sim.acceleration.kernels.orbit import two_body_accel_eci
from sim.dynamics.orbit.accelerations import OrbitContext, accel_two_body
from sim.dynamics.orbit.propagator import OrbitPropagator
from sim.dynamics.orbit.two_body import propagate_two_body_rk4


@pytest.mark.parametrize("dtype", [np.int16, np.float32])
def test_narrow_coordinates_use_double_precision_through_the_final_product(dtype):
    position = np.array([8192, -2001, 750], dtype=dtype)
    radius = np.linalg.norm(position.astype(float))
    expected = -409600.0 * position.astype(float) / radius**3
    for evaluate in (accel_two_body, two_body_accel_eci, getattr(two_body_accel_eci, "py_func", two_body_accel_eci)):
        np.testing.assert_allclose(evaluate(position, 409600.0), expected, rtol=1e-15, atol=0)


@pytest.mark.parametrize("backend", ["rust", "python"])
@pytest.mark.parametrize("method", ["rk4", "rkf78", "dopri5"])
@pytest.mark.parametrize("mu,radius", [(409600.0, 0.0), (-1.0, 8192.0), (np.nan, 8192.0), (np.inf, 8192.0)])
def test_invalid_two_body_inputs_are_rejected_even_for_zero_time(backend, method, mu, radius):
    if backend == "rust":
        pytest.importorskip("oel_rust_orbit")
    prop = OrbitPropagator(numeric_backend=backend, integrator=method)
    x = np.array([radius, 0.0, 0.0, 0.0, 6.0, 8.0])
    for duration in (0.0, 10.0):
        with pytest.raises(ValueError, match="position|radius|mu|scalars"):
            prop.propagate(x, duration, 0.0, np.zeros(3), {}, OrbitContext(mu, 1.0))


@pytest.mark.parametrize("mode", ["off", "auto"])
def test_rk4_does_not_coast_through_a_singular_midpoint(mode):
    # First trial midpoint r + h*v/2 is exactly the origin.
    prop = OrbitPropagator(numeric_backend="python", acceleration_mode=mode)
    x = np.array([8192.0, 0.0, 0.0, -8.0, 0.0, 0.0])
    with pytest.raises(ValueError, match="zero radius"):
        prop.propagate(x, 2048.0, 0.0, np.zeros(3), {}, OrbitContext(409600.0, 1.0))
    # The zero-mu reference path is free drift through the same midpoint.
    result = prop.propagate(x, 2048.0, 0.0, np.zeros(3), {}, OrbitContext(0.0, 1.0))
    np.testing.assert_array_equal(result, [-8192.0, 0.0, 0.0, -8.0, 0.0, 0.0])


def test_scalar_rk4_rejects_a_singular_midpoint_and_preserves_ekf_placeholder():
    initial = np.array([8192.0, 0.0, 0.0, -8.0, 0.0, 0.0])
    with pytest.raises(ValueError, match="zero radius"):
        propagate_two_body_rk4(initial, 2048.0, 409600.0, np.zeros(3))
    np.testing.assert_array_equal(propagate_two_body_rk4(np.zeros(6), 0.0, 409600.0, np.zeros(3)), np.zeros(6))


@pytest.mark.parametrize("history", ["fixed", "sampled"])
def test_native_rk4_histories_reject_singular_midpoint(history):
    native = pytest.importorskip("oel_rust_orbit")
    if not hasattr(getattr(native, "ONPForceContext", object), history + "_history"):
        pytest.skip("requires native force-plan histories")
    initial = np.array([8192.0, 0.0, 0.0, -8.0, 0.0, 0.0])
    ctx = OrbitContext(409600.0, 1.0)
    prop = OrbitPropagator(numeric_backend="rust")
    with pytest.raises(ValueError, match="zero radius"):
        if history == "fixed":
            prop.try_propagate_fixed_steps(initial, 2048.0, 1, 0.0, np.zeros(3), {}, ctx)
        else:
            prop.try_propagate_sampled_steps(initial, [2048.0], [1], 0.0, np.zeros(3), {}, ctx)
