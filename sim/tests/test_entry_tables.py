from __future__ import annotations

import math

import numpy as np
import pytest

from sim import SimulationConfig
from sim.aero.tables import CoefficientTable
from sim.core.models import Command, StateTruth
from sim.dynamics.model import OrbitalAttitudeDynamics
from sim.dynamics.orbit.propagator import OrbitPropagator
from sim.utils.quaternion import dcm_to_quaternion_bn, quaternion_to_dcm_bn


def _spec(*, value=(0.0, 0.5, 0.0, 0.0, 0.0, 0.0), axes=None):
    axes = axes or {
        "alpha_deg": [0.0, 10.0],
        "beta_deg": [-5.0, 5.0],
        "mach": [0.0, 50.0],
        "log10_kn": [-12.0, 1.0],
    }
    leaf = list(value)
    values = [[[[leaf, leaf], [leaf, leaf]], [[leaf, leaf], [leaf, leaf]]],
              [[[leaf, leaf], [leaf, leaf]], [[leaf, leaf], [leaf, leaf]]]]
    return {
        "version": 1,
        "source": "unit-test coefficient table",
        "uncertainty": "synthetic fixture",
        "area_m2": 2.0,
        "span_m": 2.0,
        "chord_m": 1.0,
        "reference_body_m": [0.0, 0.0, 0.0],
        "axes": axes,
        "coefficients": values,
    }


def _state(*, quaternion=None, velocity=(7.5, 0.0, 0.0), mass=100.0):
    return StateTruth(
        position_eci_km=np.array([0.0, 7000.0, 0.0]),
        velocity_eci_km_s=np.array(velocity, dtype=float),
        attitude_quat_bn=np.array(quaternion if quaternion is not None else [1.0, 0.0, 0.0, 0.0]),
        angular_rate_body_rad_s=np.zeros(3),
        mass_kg=mass,
        t_s=0.0,
    )


def test_lookup_is_multilinear_and_rejects_out_of_domain():
    axes = {
        "alpha_deg": [0.0, 10.0],
        "beta_deg": [0.0, 10.0],
        "mach": [0.0, 10.0],
        "log10_kn": [-2.0, 2.0],
    }
    grid = np.empty((2, 2, 2, 2, 6))
    for i, a in enumerate(axes["alpha_deg"]):
        for j, b in enumerate(axes["beta_deg"]):
            for k, m in enumerate(axes["mach"]):
                for n, kn in enumerate(axes["log10_kn"]):
                    grid[i, j, k, n] = [a + 2*b + 3*m + 4*kn, 0, 0, 0, 0, 0]
    spec = _spec(axes=axes)
    spec["coefficients"] = grid.tolist()
    table = CoefficientTable.from_spec(spec)
    assert table.lookup(2.5, 4.0, 1.5, -0.5)[0] == pytest.approx(2.5 + 8 + 4.5 - 2)
    with pytest.raises(ValueError, match="Out of coefficient domain"):
        table.lookup(10.1, 4.0, 1.5, -0.5)


@pytest.mark.parametrize(
    "mutator",
    [
        lambda s: s.pop("source"),
        lambda s: s["axes"].__setitem__("mach", [1.0, 1.0]),
        lambda s: s.__setitem__("area_m2", 0.0),
        lambda s: s["coefficients"][0][0][0][0].__setitem__(1, -1.0),
    ],
)
def test_table_rejects_malformed_or_nonphysical_data(mutator):
    spec = _spec()
    mutator(spec)
    with pytest.raises(ValueError):
        CoefficientTable.from_spec(spec)


def test_evaluate_reports_air_angles_and_force_signs():
    table = CoefficientTable.from_spec(_spec(value=(1.0, 0.5, 0.0, 0.0, 0.0, 0.0)))
    state = _state()
    loads = table.evaluate(state, {"density_kg_m3": 1.0e-5, "sound_speed_m_s": 300.0})
    q_a = loads.pressure_pa * 2.0
    assert loads.alpha_deg == pytest.approx(0.0)
    assert loads.beta_deg == pytest.approx(0.0)
    assert loads.mach > 20.0
    assert loads.pressure_pa > 0.0
    assert np.allclose(loads.drag_eci_n, [-0.5 * q_a, 0.0, 0.0])
    assert np.allclose(loads.lift_eci_n, [0.0, 0.0, q_a])
    assert np.allclose(loads.force_eci_n, loads.drag_eci_n + loads.lift_eci_n)


def test_angle_of_attack_changes_coefficients_and_moment_has_declared_sign():
    table = CoefficientTable.from_spec(
        _spec(
            value=(1.0, 0.5, 0.0, 0.0, 0.1, 0.0),
            axes={
                "alpha_deg": [-180.0, 180.0],
                "beta_deg": [-90.0, 90.0],
                "mach": [0.0, 50.0],
                "log10_kn": [-12.0, 1.0],
            },
        )
    )
    alpha = math.radians(40.0)
    c_bn = np.array([[math.cos(alpha), 0.0, math.sin(alpha)],
                     [0.0, 1.0, 0.0],
                     [-math.sin(alpha), 0.0, math.cos(alpha)]])
    state = _state(quaternion=dcm_to_quaternion_bn(c_bn))
    loads = table.evaluate(state, {"density_kg_m3": 1.0e-5, "sound_speed_m_s": 300.0})
    assert loads.alpha_deg == pytest.approx(40.0)
    assert loads.beta_deg == pytest.approx(0.0)
    assert loads.torque_body_nm[1] > 0.0
    assert np.allclose(quaternion_to_dcm_bn(state.attitude_quat_bn), c_bn)


def test_table_path_integrates_force_once_without_legacy_drag_plugin():
    table = CoefficientTable.from_spec(_spec(value=(0.0, 0.5, 0.0, 0.0, 0.0, 0.0)))
    dynamics = OrbitalAttitudeDynamics(
        mu_km3_s2=398600.4418,
        inertia_kg_m2=np.diag([12.0, 10.0, 8.0]),
        propagate_attitude=True,
        orbit_substep_s=0.25,
        attitude_substep_s=0.25,
        attitude_numeric_backend="python",
        orbit_propagator=OrbitPropagator(
            model="two_body", integrator="rk4", plugins=[], numeric_backend="python"
        ),
        coefficient_table=table,
    )
    state = _state()
    out = dynamics.step(
        state,
        Command.zero(),
        {"density_kg_m3": 1.0e-5, "sound_speed_m_s": 300.0},
        0.5,
    )
    assert out.t_s == pytest.approx(0.5)
    assert out.velocity_eci_km_s[0] < state.velocity_eci_km_s[0]
    assert np.all(np.isfinite(out.attitude_quat_bn))


def test_direct_dynamics_rejects_duplicate_table_and_drag_torque():
    from sim.dynamics.attitude.disturbances import DisturbanceTorqueConfig, DisturbanceTorqueModel

    def build(use_drag):
        disturbance = DisturbanceTorqueModel(
            mu_km3_s2=398600.4418,
            inertia_kg_m2=np.eye(3),
            config=DisturbanceTorqueConfig(use_drag=use_drag),
        )
        return OrbitalAttitudeDynamics(
            mu_km3_s2=398600.4418,
            inertia_kg_m2=np.eye(3),
            disturbance_model=disturbance,
            orbit_propagator=OrbitPropagator(integrator="rk4", plugins=[]),
            coefficient_table=CoefficientTable.from_spec(_spec()),
        )

    assert build(False).disturbance_model.config.use_srp
    with pytest.raises(ValueError, match="exclusive aerodynamic ownership"):
        build(True)


def test_scenario_rejects_duplicate_legacy_aero_fields():
    raw = {
        "objects": {
            "orbiter": {
                "enabled": True,
                "kind": "satellite",
                "specs": {
                    "mass_kg": 100.0,
                    "aero": {"coefficient_table": _spec(), "cd": 0.5},
                },
                "initial_state": {
                    "position_eci_km": [0.0, 7000.0, 0.0],
                    "velocity_eci_km_s": [7.5, 0.0, 0.0],
                },
                "flight_software": {
                    "stack": "fsw.passive",
                    "hardware_profile": "hardware.passive.v1",
                    "params": {},
                },
            }
        },
        "simulator": {
            "initial_jd_utc": 2460310.5,
            "duration_s": 0.5,
            "dt_s": 0.5,
            "environment": {"density_kg_m3": 1.0e-5},
            "dynamics": {
                "orbit": {
                    "model": "two_body",
                    "integrator": "rk4",
                    "numeric_backend": "python",
                    "drag": True,
                },
                "attitude": {"enabled": True, "numeric_backend": "python"},
            },
        },
    }
    with pytest.raises(ValueError, match="no duplicate aero loads"):
        SimulationConfig.from_dict(raw).to_scenario_config()
