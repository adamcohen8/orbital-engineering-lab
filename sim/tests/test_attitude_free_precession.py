"""Torque-free symmetric top with a nondiagonal body-frame inertia tensor."""

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from sim.core.models import Command, StateTruth
from sim.dynamics.model import OrbitalAttitudeDynamics
from sim.dynamics.orbit.propagator import OrbitPropagator


def _precession_errors(backend: str, coupled: bool, axial: float, step: float) -> np.ndarray:
    transverse = 8.0
    axis = np.array([1.0, 2.0, -2.0]) / 3.0
    inertia = transverse * np.eye(3) + (axial - transverse) * np.outer(axis, axis)
    rate0 = np.array([0.2, -0.3, 0.4])
    quat0 = np.array([0.5, -0.5, 0.5, 0.5])
    initial = Rotation.from_quat(quat0, scalar_first=True)

    # Exact decomposition: in inertial axes the angular velocity is H/A
    # minus beta times the moving symmetry axis, where A is the transverse
    # inertia. H is fixed and the axial spin projection is constant. Hence
    # the two finite rotations act on opposite sides of the initial attitude.
    momentum = initial.apply(inertia @ rate0)
    beta = (axial / transverse - 1.0) * (axis @ rate0)
    state = StateTruth(np.array([7000.0, 0.0, 0.0]), np.array([0.0, 7.5, 0.0]), quat0, rate0, 20.0, 0.0)
    dynamics = OrbitalAttitudeDynamics(
        mu_km3_s2=398600.4418,
        inertia_kg_m2=inertia,
        orbit_substep_s=0.5,
        attitude_substep_s=step,
        attitude_numeric_backend=backend,
        orbit_propagator=OrbitPropagator(numeric_backend=backend),
    )
    # A force through the center of mass engages coupled RK4 with no torque.
    command = Command(mode_flags={"physical_force_eci_n": (0.1, 0.0, 0.0)} if coupled else {})
    errors = []
    for index in range(1, 17):
        t = index * 0.5
        state = dynamics.step(state, command, {}, 0.5)
        assert state.t_s == t
        if backend == "rust":
            path = "rust_native_coupled_mechanical" if coupled else "rust_native_mechanical"
            assert dynamics.orbit_propagator.last_numeric_path == path

        body_spin = Rotation.from_rotvec(beta * t * axis)
        expected = Rotation.from_rotvec(t * momentum / transverse) * initial * body_spin.inv()
        actual = Rotation.from_quat(state.attitude_quat_bn, scalar_first=True)
        assert abs(np.linalg.norm(state.attitude_quat_bn) - 1.0) < 1e-14
        errors.append([
            (expected.inv() * actual).magnitude(),
            np.linalg.norm(state.angular_rate_body_rad_s - body_spin.apply(rate0)),
            np.linalg.norm(actual.apply(inertia @ state.angular_rate_body_rad_s) - momentum),
        ])
    return np.max(errors, axis=0)


@pytest.mark.parametrize("backend", ["rust", "python"])
@pytest.mark.parametrize("axial", [4.0, 12.0], ids=["prolate", "oblate"])
@pytest.mark.parametrize("coupled", [False, True], ids=["sequential", "coupled"])
def test_nonprincipal_free_precession(backend, axial, coupled):
    # For |beta|=0.2 rad/s and duration 8 s, leading transverse rate error
    # scales as |w_perp| |beta| T (|beta| h)^p / (p+1)! with p=1 or p=4.
    # Bound the rotation (rad), body rate (rad/s), and inertial angular
    # momentum vector (N m s), then check convergence under step halving.
    step = 1 / 16 if coupled else 1 / 64
    coarse = _precession_errors(backend, coupled, axial, step)
    fine = _precession_errors(backend, coupled, axial, step / 2)
    limits = [1e-8, 2e-11, 1e-7] if coupled else [2e-3, 5e-4, 2e-2]
    assert np.all(fine < limits), fine
    assert np.all(coarse > (12 if coupled else 1.9) * fine), (coarse, fine)
