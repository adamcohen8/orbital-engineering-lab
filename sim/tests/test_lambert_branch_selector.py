"""The scalar and batch zero-turn APIs must agree on branch and iteration inputs."""

import math

import numpy as np
import pytest

from sim.dynamics.orbit.lambert import solve_lambert_universal_variable, solve_lambert_universal_variable_batch


@pytest.mark.parametrize("backend", ["python", "rust"])
@pytest.mark.parametrize(
    "options, message",
    [
        ({"short_way": "false"}, "short_way must be a boolean"),
        ({"short_way": None}, "short_way must be a boolean"),
        ({"short_way": 1}, "short_way must be a boolean"),
        ({"max_iterations": True}, "max_iterations must be a positive integer"),
        ({"max_iterations": 2.5}, "max_iterations must be a positive integer"),
    ],
)
def test_invalid_shared_lambert_controls_rejected_before_solving(backend, options, message):
    start, end = [7000, 0, 0], [0, 7000, 0]
    with pytest.raises(ValueError, match=message):
        solve_lambert_universal_variable(start, end, 4000, backend=backend, **options)
    with pytest.raises(ValueError, match=message):
        solve_lambert_universal_variable_batch([start], [end], [4000], backend=backend, **options)


@pytest.mark.parametrize("backend", ["python", "rust"])
@pytest.mark.parametrize("short", [np.bool_(False), np.bool_(True)])
def test_numpy_selectors_recover_signed_circular_velocities(backend, short):
    # The same endpoints admit a quarter turn or a reverse three-quarter turn.
    radius = 7000.0
    mu = 398600.4418
    velocity = math.sqrt(mu / radius)
    signed = velocity if short else -velocity
    time = (0.25 if short else 0.75) * math.tau * radius / velocity
    start, end = [radius, 0, 0], [0, radius, 0]
    options = dict(mu_km3_s2=mu, short_way=short, backend=backend, max_iterations=np.int64(100), tolerance_s=1e-10)
    scalar = solve_lambert_universal_variable(start, end, time, **options)
    (batch,), errors = solve_lambert_universal_variable_batch([start], [end], [time], **options)
    assert not errors
    for result in (scalar, batch):
        assert result.short_way is bool(short) and result.converged
        np.testing.assert_allclose(result.v1_km_s, [0, signed, 0], atol=1e-11, rtol=0)
        np.testing.assert_allclose(result.v2_km_s, [-signed, 0, 0], atol=1e-11, rtol=0)
