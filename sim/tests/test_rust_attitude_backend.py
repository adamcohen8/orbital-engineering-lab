from __future__ import annotations

import numpy as np
import pytest

from sim.core.models import StateTruth
from sim.dynamics.attitude.disturbances import DisturbanceTorqueConfig, DisturbanceTorqueModel
from sim.dynamics.attitude.rigid_body import propagate_attitude_exponential_map


def _rust_extension():
    extension = pytest.importorskip("oel_rust_orbit")
    required = {
        "attitude_propagate_exponential_map",
        "attitude_rigid_body_derivatives",
        "attitude_propagate_builtin_disturbances",
    }
    if not required.issubset(set(dir(extension))):
        pytest.skip("installed wheel predates the Rust attitude kernels")
    return extension


def test_rust_exponential_map_matches_python_reference() -> None:
    _rust_extension()
    inertia = np.diag([120.0, 100.0, 80.0])
    q0 = np.array([0.91, 0.12, -0.27, 0.22], dtype=float)
    q0 /= np.linalg.norm(q0)
    omega = np.array([0.03, -0.02, 0.11])
    torque = np.array([0.02, -0.01, 0.004])
    expected = propagate_attitude_exponential_map(
        q0,
        omega,
        inertia,
        torque,
        0.75,
        acceleration_mode="off",
        numeric_backend="python",
    )
    actual = propagate_attitude_exponential_map(
        q0,
        omega,
        inertia,
        torque,
        0.75,
        numeric_backend="rust",
    )
    if np.dot(expected[0], actual[0]) < 0.0:
        actual = (-actual[0], actual[1])
    np.testing.assert_allclose(actual[0], expected[0], rtol=0.0, atol=2.0e-12)
    np.testing.assert_allclose(actual[1], expected[1], rtol=0.0, atol=2.0e-12)


def _scalar_disturbance_substeps(python_model: DisturbanceTorqueModel, kwargs: dict) -> StateTruth:
    # Both compiled routes share input staging. Check the scalar torque
    # evaluation at each evolving attitude independently of that staging.
    state = StateTruth(
        position_eci_km=kwargs["position_eci_km"],
        velocity_eci_km_s=np.zeros(3),  # Relative flow is supplied in env.
        attitude_quat_bn=kwargs["quat_bn"],
        angular_rate_body_rad_s=kwargs["omega_body_rad_s"],
        mass_kg=120.0,
        t_s=kwargs["t_s"],
    )
    for dt_s in kwargs["substeps_s"]:
        disturbance = python_model.total_torque_body_nm(state, kwargs["env"])
        state.attitude_quat_bn, state.angular_rate_body_rad_s = propagate_attitude_exponential_map(
            state.attitude_quat_bn,
            state.angular_rate_body_rad_s,
            python_model.inertia_kg_m2,
            kwargs["command_torque_body_nm"] + disturbance,
            dt_s,
            acceleration_mode="off",
            numeric_backend="python",
        )
    return state


def test_rust_builtin_disturbance_substeps_match_python_reference() -> None:
    _rust_extension()
    inertia = np.diag([120.0, 100.0, 80.0])
    config_kwargs = dict(
        use_gravity_gradient=True,
        use_magnetic=True,
        use_drag=True,
        use_srp=True,
        magnetic_dipole_body_a_m2=np.array([0.04, -0.01, 0.02]),
        drag_area_m2=1.5,
        drag_cd=2.2,
        drag_cp_offset_body_m=np.array([0.05, 0.02, -0.01]),
        srp_area_m2=1.0,
        srp_cr=1.3,
        srp_cp_offset_body_m=np.array([-0.02, 0.03, 0.01]),
    )
    python_model = DisturbanceTorqueModel(
        398600.4418,
        inertia,
        DisturbanceTorqueConfig(**config_kwargs, numeric_backend="python"),
    )
    rust_model = DisturbanceTorqueModel(
        398600.4418,
        inertia,
        DisturbanceTorqueConfig(**config_kwargs, numeric_backend="rust"),
    )
    kwargs = {
        "quat_bn": np.array([0.98, 0.04, -0.08, 0.17]),
        "omega_body_rad_s": np.array([0.02, -0.01, 0.04]),
        "command_torque_body_nm": np.array([0.003, -0.002, 0.001]),
        "position_eci_km": np.array([6800.0, -120.0, 250.0]),
        "t_s": 12.0,
        "env": {
            "density_kg_m3": 1.2e-12,
            "drag_v_rel_eci_m_s": np.array([1200.0, -300.0, 80.0]),
            "drag_v_rel_norm_m_s": float(np.linalg.norm([1200.0, -300.0, 80.0])),
            "magnetic_field_eci_t": np.array([1.5e-5, -2.0e-5, 3.0e-5]),
            "sun_dir_eci_unit": np.array([0.8, 0.2, 0.56]),
            "srp_shadow_factor": 0.82,
            "srp_pressure_n_m2": 4.56e-6,
            "srp_distance_scale": 0.97,
        },
        "substeps_s": np.array([0.2, 0.2, 0.2, 0.2]),
        "acceleration_mode": "auto",
        "acceleration_enabled": True,
    }
    state = _scalar_disturbance_substeps(python_model, kwargs)
    expected = python_model.try_propagate_compiled(**kwargs)
    actual = rust_model.try_propagate_compiled(**kwargs)
    assert expected is not None and actual is not None
    np.testing.assert_allclose(actual[0], expected[0], rtol=0.0, atol=2.0e-11)
    np.testing.assert_allclose(actual[1], expected[1], rtol=0.0, atol=2.0e-12)
    np.testing.assert_allclose(actual[0], state.attitude_quat_bn, rtol=0.0, atol=2.0e-11)
    np.testing.assert_allclose(actual[1], state.angular_rate_body_rad_s, rtol=0.0, atol=2.0e-12)


@pytest.mark.parametrize("method", ["propagate_attitude_exponential_map", "rigid_body_derivatives"])
@pytest.mark.parametrize("layout", ["plain", "strided", "transposed", "readonly", "list", "float32", "big_endian"])
def test_attitude_kernel_receives_little_endian_row_major_values(monkeypatch, method, layout):
    import struct
    from types import SimpleNamespace

    from sim import rust_attitude_backend as backend

    inputs = [np.array([1., 0., -0., 0.]), np.array([0.1, -0.2, 0.3]),
              np.arange(9, dtype=float).reshape(3, 3), np.array([1., 2., 3.])]
    if layout == "strided":
        inputs = [x[::-1] for x in inputs]
    elif layout == "transposed":
        inputs[2] = inputs[2].T
    elif layout == "readonly":
        for x in inputs:
            x.setflags(write=False)
    elif layout == "list":
        inputs = [x.tolist() for x in inputs]
    elif layout in ("float32", "big_endian"):
        inputs = [x.astype(">f8" if layout == "big_endian" else "f4") for x in inputs]
    flat = [float(x) for part in inputs for x in np.asarray(part).flat]
    captured = []

    def packed(data, dt):
        captured.append((data, dt))
        return struct.pack("<7d", *range(7)), [0] * 6

    monkeypatch.setattr(backend, "_extension", lambda: SimpleNamespace(attitude_step_packed=packed))
    step = method == "propagate_attitude_exponential_map"
    invoke = getattr(backend, method)
    args = [0.125] if step else []
    result = invoke(*inputs, *args)
    assert captured == [(struct.pack("<19d", *flat), 0.125 if step else None)]
    np.testing.assert_array_equal(result[0], np.arange(4))
    np.testing.assert_array_equal(result[1], np.arange(4, 7))
    with pytest.raises(ValueError, match="inertia must have shape"):
        invoke(inputs[0], inputs[1], np.zeros(9), inputs[3], *args)
    assert len(captured) == 1
