import numpy as np
import pytest

from sim.aero.core import AeroState
from sim.aero.rocket import compute_aero_loads, compute_aero_state
from sim.aero.tables import CoefficientTable, research_table
from sim.dynamics.orbit.environment import EARTH_RADIUS_KM
from sim.presets.rockets import RocketStackPreset, RocketStagePreset
from sim.rocket import (
    GuidanceCommand,
    HoldAttitudeGuidance,
    RocketAeroConfig,
    RocketAscentSimulator,
    RocketSimConfig,
    RocketState,
    RocketVehicleConfig,
)
from sim.rocket.navigation import rocket_air_relative_state_eci_m_s, rocket_atmosphere_at


def _table() -> CoefficientTable:
    return CoefficientTable.from_spec(research_table())


def _vehicle() -> RocketVehicleConfig:
    stage = RocketStagePreset(
        name="table-test",
        dry_mass_kg=100.0,
        propellant_mass_kg=100.0,
        max_thrust_n=1.0e5,
        isp_s=280.0,
        burn_time_s=20.0,
        diameter_m=1.5,
        length_m=8.0,
    )
    return RocketVehicleConfig(stack=RocketStackPreset(name="table-test", stages=(stage,)), payload_mass_kg=0.0)


def _state() -> RocketState:
    return RocketState(
        t_s=0.0,
        position_eci_km=np.array([EARTH_RADIUS_KM + 50.0, 0.0, 0.0]),
        velocity_eci_km_s=np.array([5.0, 5.0, 1.0]),
        attitude_quat_bn=np.array([1.0, 0.0, 0.0, 0.0]),
        angular_rate_body_rad_s=np.array([0.01, -0.02, 0.03]),
        mass_kg=200.0,
        active_stage_index=0,
        stage_prop_remaining_kg=np.array([100.0]),
    )


def _sim(backend: str, attitude_mode: str) -> RocketAscentSimulator:
    sim_cfg = RocketSimConfig(
        dt_s=1.0,
        max_time_s=1.0,
        atmosphere_model="ussa1976",
        atmosphere_env={"drag_frame_model": "simple"},
        enable_drag=False,
        enable_j2=False,
        enable_j3=False,
        enable_j4=False,
        use_stagewise_aero_geometry=False,
        wind_enu_m_s=np.array([23.0, -7.0, 4.0]),
        numeric_backend=backend,
        attitude_mode=attitude_mode,
        aero=RocketAeroConfig(coefficient_table=_table()),
    )
    return RocketAscentSimulator(
        sim_cfg=sim_cfg,
        vehicle_cfg=_vehicle(),
        guidance=HoldAttitudeGuidance(throttle=0.0),
    )


@pytest.mark.parametrize("backend", ["python", "rust"])
@pytest.mark.parametrize("attitude_mode", ["dynamic", "cheater"])
def test_table_runtime_uses_shared_flow_for_force_moment_and_telemetry(backend, attitude_mode):
    sim = _sim(backend, attitude_mode)
    state = _state()
    table = sim.sim_cfg.aero.coefficient_table
    _, atmos = rocket_atmosphere_at(state.position_eci_km, state.t_s, sim.sim_cfg)
    v_rel_eci_m_s, wind_eci_m_s = rocket_air_relative_state_eci_m_s(
        position_eci_km=state.position_eci_km,
        velocity_eci_km_s=state.velocity_eci_km_s,
        t_s=state.t_s,
        sim_cfg=sim.sim_cfg,
        state=state,
    )
    flow = AeroState.from_air_velocity(float(atmos["density_kg_m3"]), v_rel_eci_m_s)
    expected = table.evaluate_flow(
        state,
        flow,
        float(atmos["sound_speed_m_s"]),
        center_body_m=(0.0, 0.0, 0.0),
    )

    out = sim.step(state, GuidanceCommand(throttle=0.0), dt_s=1.0)

    np.testing.assert_allclose(out._last_step_wind_body_m_s, wind_eci_m_s, atol=1e-11, rtol=0.0)
    assert out._last_step_q_dyn_pa == pytest.approx(expected.pressure_pa, rel=1e-12)
    assert out._last_step_mach == pytest.approx(expected.mach, rel=1e-12)
    assert out._last_step_alpha_deg == pytest.approx(expected.alpha_deg, rel=1e-12)
    assert out._last_step_beta_deg == pytest.approx(expected.beta_deg, rel=1e-12)
    assert out._last_step_cd == pytest.approx(float(expected.coefficients[1]), rel=1e-12)
    assert out._last_step_aero_force_n == pytest.approx(np.linalg.norm(expected.force_eci_n), rel=1e-12)
    assert out._last_step_aero_moment_nm == pytest.approx(np.linalg.norm(expected.torque_body_nm), rel=1e-12)


def test_rust_table_loads_match_explicit_python_reference():
    state = _state()
    table = _table()
    flow = AeroState.from_air_velocity(1.0e-5, np.array([5200.0, 1300.0, -700.0]), 300.0)
    python = table.evaluate_flow(state, flow, 300.0, numeric_backend="python")
    rust = table.evaluate_flow(state, flow, 300.0, numeric_backend="rust")
    for native, reference in (
        (rust.force_eci_n, python.force_eci_n),
        (rust.torque_body_nm, python.torque_body_nm),
        (rust.control_jacobian_nm, python.control_jacobian_nm),
        (rust.coefficients, python.coefficients),
        (rust.lift_eci_n, python.lift_eci_n),
        (rust.drag_eci_n, python.drag_eci_n),
        (rust.wind_eci, python.wind_eci),
    ):
        np.testing.assert_allclose(native, reference, rtol=2.0e-14, atol=2.0e-12)
    for native, reference in (
        (rust.alpha_deg, python.alpha_deg),
        (rust.beta_deg, python.beta_deg),
        (rust.mach, python.mach),
        (rust.log10_kn, python.log10_kn),
        (rust.pressure_pa, python.pressure_pa),
    ):
        assert native == pytest.approx(reference, rel=2.0e-14, abs=2.0e-12)


def test_table_keeps_shared_reference_geometry_and_rejects_stagewise_direct_config():
    table = _table()
    sim = _sim("python", "cheater")
    assert sim._resolve_aero_config_for_stage(0) is sim.sim_cfg.aero
    assert sim.sim_cfg.aero.coefficient_table.area == table.area

    with pytest.raises(ValueError, match="use_stagewise_aero_geometry=False"):
        RocketAscentSimulator(
            sim_cfg=RocketSimConfig(aero=RocketAeroConfig(coefficient_table=table)),
            vehicle_cfg=_vehicle(),
            guidance=HoldAttitudeGuidance(throttle=0.0),
        )


def test_table_configs_cannot_disable_aero_or_fall_back_to_legacy_loads():
    table = _table()
    with pytest.raises(ValueError, match="coefficient_table requires aero enabled"):
        RocketAeroConfig(enabled=False, coefficient_table=table)

    with pytest.raises(TypeError, match="CoefficientTable"):
        RocketAeroConfig(coefficient_table=research_table())

    atmos = compute_aero_state(
        rho_kg_m3=1.0e-3,
        pressure_pa=100.0,
        temperature_k=250.0,
        sound_speed_m_s=300.0,
        v_rel_body_m_s=np.array([5000.0, 1000.0, 100.0]),
        alpha_limit_deg=20.0,
        beta_limit_deg=20.0,
        numeric_backend="python",
    )
    with pytest.raises(ValueError, match="evaluate_flow"):
        compute_aero_loads(
            np.array([5000.0, 1000.0, 100.0]),
            atmos,
            RocketAeroConfig(coefficient_table=table),
            numeric_backend="python",
        )


@pytest.mark.parametrize("backend", ["python", "rust"])
def test_rocket_table_drag_through_declared_mass_center_has_no_moment(backend):
    from sim.config import scenario_config_from_dict
    from sim.runtime.rocket_factory import _create_rocket_runtime

    table = research_table()
    table["coefficients"] = np.broadcast_to([0, 0.5, 0, 0, 0, 0], np.shape(table["coefficients"])).tolist()
    table["reference_body_m"] = [0.0, 1.0, 0.0]
    cfg = scenario_config_from_dict({
        "objects": {"launcher": {
            "kind": "rocket",
            "specs": {
                "preset_stack": "BASIC_TWO_STAGE_STACK",
                "payload_mass_kg": 150.0,
                "mass_properties": {"center_of_mass_body_m": [0.0, 1.0, 0.0]},
                "aero": {"coefficient_table": table},
            },
            "initial_state": {"launch_lat_deg": 0.0, "launch_lon_deg": 0.0, "launch_alt_km": 1.0},
        }},
        "simulator": {
            "duration_s": 1.0,
            "dt_s": 1.0,
            "dynamics": {"rocket": {"numeric_backend": backend, "attitude_mode": "dynamic"}},
        },
    })
    sim = _create_rocket_runtime(cfg, "launcher", cfg.objects["launcher"]).rocket_sim
    state = sim.initial_state()
    state.velocity_eci_km_s[0] += 0.5
    out = sim.step(state, GuidanceCommand(throttle=0.0), dt_s=0.02)
    assert out._last_step_aero_force_n > 0.0
    assert out._last_step_aero_moment_nm == pytest.approx(0.0, abs=1e-12)
    np.testing.assert_allclose(out.angular_rate_body_rad_s, np.zeros(3), atol=1e-12)
