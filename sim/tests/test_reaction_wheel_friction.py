"""Analytical checks of reaction-wheel impulse and friction through zero.

The dry friction sign and viscous speed dependence follow NASA NTRS
20180004285, section 5.1, and NASA/CP-2018-219887, p. 80 (PDF).
These are idealized constant motor torque cases, not hardware calibration.
"""

from __future__ import annotations

from math import exp, log
from unittest.mock import patch

import numpy as np
import pytest

from sim.actuators.attitude import AttitudeActuator, ReactionWheelLimits
from sim.core.models import Command


@pytest.fixture(params=["python", "rust"])
def backend(request):
    if request.param == "python":
        yield "python"
        return
    native = pytest.importorskip("oel_rust_orbit")
    step = native.control_reaction_wheel_step_packed
    with patch.object(native, "control_reaction_wheel_step_packed", wraps=step) as traced:
        yield "rust"
        assert traced.called, "native regression must exercise the packed wheel kernel"


def _triad(backend, speed, viscous, coulomb):
    omega = np.asarray(speed, dtype=float)
    momentum = 0.001 * omega
    return AttitudeActuator(
        reaction_wheels=ReactionWheelLimits(
            max_torque_nm=np.full(3, 0.01),
            max_momentum_nms=np.full(3, 0.1),
            max_speed_rad_s=100.0,
            wheel_inertia_kg_m2=0.001,
            viscous_friction_nms=viscous,
            coulomb_friction_nm=coulomb,
            numeric_backend=backend,
        ),
        wheel_speed_rad_s=omega.copy(),
        wheel_momentum_wheels_nms=momentum.copy(),
        wheel_momentum_nms=momentum.copy(),
    )


def test_passive_wheel_stops_without_reversal_or_excess_body_impulse(backend):
    # Dry drag stops either sign in 0.1 s. The third rotor has a 1 s
    # viscous time constant and must coast exponentially even on a long step.
    initial = np.array([0.01, -0.01, 1.0])
    actuator = _triad(backend, initial, [0, 0, 0.001], [0.0001, 0.0001, 0])
    impulse = np.zeros(3)
    for t in (3.0, 6.0):
        applied = actuator.apply(Command.zero(), {}, 3.0)
        impulse += 3.0 * applied.torque_body_nm
        expected = np.array([0.0, 0.0, exp(-t)])
        np.testing.assert_allclose(actuator.wheel_speed_rad_s, expected, rtol=0, atol=1e-15)
        np.testing.assert_allclose(impulse, 0.001 * (initial - expected), rtol=0, atol=1e-18)


@pytest.mark.parametrize("viscous, initial, dt", [(0.0, 2.0, 1.0), (0.001, 4.0, log(4))])
def test_motor_reverses_wheel_with_opposing_friction_on_both_sides(backend, viscous, initial, dt):
    # Pure dry drag: stop after 0.5 s at -4 rad/s², then -2 rad/s² for 0.5 s.
    # Mixed: before stopping, w+4 halves in ln(2) s. After stopping, w+2
    # halves in another ln(2) s. Both yield -1 rad/s, mirrored on Y.
    actuator = _triad(backend, [initial, -initial, 0.0], viscous, 0.001)
    demand = Command(mode_flags={"wheel_torque_cmd_nm": [-0.003, 0.003, 0.0005]})
    result = actuator.apply(demand, {}, dt)
    np.testing.assert_allclose(actuator.wheel_speed_rad_s, [-1.0, 1.0, 0.0], rtol=0, atol=1e-15)
    impulse = (initial + 1.0) * 0.001
    np.testing.assert_allclose(result.torque_body_nm * dt, [impulse, -impulse, 0], rtol=0, atol=2e-18)


def test_drive_from_rest_must_overcome_dry_friction(backend):
    actuator = _triad(backend, np.zeros(3), 0.0, 0.001)
    demand = Command(mode_flags={"wheel_torque_cmd_nm": [-0.001, 0.001, 0.003]})
    result = actuator.apply(demand, {}, 0.25)
    np.testing.assert_allclose(actuator.wheel_speed_rad_s, [0, 0, 0.5], rtol=0, atol=1e-15)
    np.testing.assert_allclose(result.torque_body_nm, [0, 0, -0.002], rtol=0, atol=1e-18)
