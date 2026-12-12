from __future__ import annotations

from dataclasses import dataclass
from math import isnan

import numpy as np

from sim.aero.core import AeroState, atmosphere_relative_velocity_eci_km_s
from sim.dynamics.orbit.atmosphere import atmosphere_state_from_model
from sim.dynamics.orbit.environment import EARTH_MU_KM3_S2, EARTH_RADIUS_KM
from sim.dynamics.orbit.frames import frame_context_from_environment, rotation_between, transform_position
from sim.dynamics.reentry import atmospheric_flow_for_state
from sim.rocket.models import RocketSimConfig, RocketState, RocketVehicleConfig
from sim.utils.geodesy import ecef_to_geodetic_deg_km, enu_to_ecef_rotation
from sim.utils.quaternion import quaternion_to_dcm_bn


def _norm3(vector: np.ndarray) -> float:
    """Norm of the rocket vectors with NumPy's same dot/sqrt arithmetic."""
    values = np.asarray(vector)
    if values.dtype.kind != "f":
        return float(np.linalg.norm(values))
    flat = values.ravel(order="K")
    return float(np.sqrt(flat.dot(flat)))


def _cross3(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    """Cross product for the three-component rocket vectors."""
    return np.array([
        left[1] * right[2] - left[2] * right[1],
        left[2] * right[0] - left[0] * right[2],
        left[0] * right[1] - left[1] * right[0],
    ], dtype=float)


def _clip_scalar(value: float, lower: float, upper: float) -> float:
    """NumPy scalar clip semantics without the array dispatch path."""
    if isnan(value) or isnan(lower) or isnan(upper):
        return float("nan")
    if lower > upper or value > upper:
        return upper
    return lower if value < lower else value


def _unit(v: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    n = float(_norm3(v))
    if n <= eps:
        return np.zeros_like(v)
    return v / n


def _orbital_elements_basic(
    r_km: np.ndarray, v_km_s: np.ndarray, mu_km3_s2: float = EARTH_MU_KM3_S2
) -> tuple[float, float]:
    r = float(_norm3(r_km))
    v2 = float(np.dot(v_km_s, v_km_s))
    if r <= 0.0:
        return np.inf, np.inf
    eps = 0.5 * v2 - mu_km3_s2 / r
    a_km = np.inf if abs(eps) < 1e-14 else float(-mu_km3_s2 / (2.0 * eps))
    h = _cross3(r_km, v_km_s)
    e_vec = _cross3(v_km_s, h) / mu_km3_s2 - r_km / r
    return a_km, float(_norm3(e_vec))


def _apo_peri_alt_km(
    r_km: np.ndarray, v_km_s: np.ndarray, mu_km3_s2: float = EARTH_MU_KM3_S2
) -> tuple[float, float, float, float]:
    a_km, e = _orbital_elements_basic(r_km, v_km_s, mu_km3_s2)
    if not np.isfinite(a_km) or a_km <= 0.0:
        return np.inf, -np.inf, a_km, e
    ra_km = float(a_km * (1.0 + e))
    rp_km = float(a_km * (1.0 - e))
    return ra_km - EARTH_RADIUS_KM, rp_km - EARTH_RADIUS_KM, a_km, e


def _geodetic_state_from_eci(
    r_eci_km: np.ndarray,
    t_s: float,
    jd_utc_start: float | None = None,
    frame_context=None,
) -> tuple[float, float, float]:
    frame_context = frame_context or frame_context_from_environment({"jd_utc_start": jd_utc_start})
    r_ecef = transform_position(
        np.asarray(r_eci_km, dtype=float).reshape(3),
        "eci",
        "ecef",
        t_s=float(t_s),
        context=frame_context,
    )
    return ecef_to_geodetic_deg_km(r_ecef)


def _resolve_wind_eci_m_s(
    *,
    position_eci_km: np.ndarray,
    t_s: float,
    sim_cfg: RocketSimConfig,
    state: RocketState | None = None,
) -> np.ndarray:
    env = dict(getattr(sim_cfg, "atmosphere_env", {}) or {})
    jd_utc_start = env.get("jd_utc_start")
    frame_context = frame_context_from_environment(env)
    lat_deg, lon_deg, alt_km = _geodetic_state_from_eci(
        position_eci_km,
        t_s,
        jd_utc_start=jd_utc_start,
        frame_context=frame_context,
    )
    wind_enu = np.array(sim_cfg.wind_enu_m_s, dtype=float).reshape(3)
    wind_cb = sim_cfg.wind_enu_callable
    if callable(wind_cb):
        wind_enu = wind_enu + np.array(wind_cb(alt_km, lat_deg, lon_deg, t_s, state, sim_cfg), dtype=float).reshape(3)
    wind_ecef = enu_to_ecef_rotation(lat_deg, lon_deg) @ wind_enu
    wind_eci = rotation_between("ecef", "eci", t_s=float(t_s), context=frame_context) @ (wind_ecef / 1e3)
    return wind_eci * 1e3


def rocket_atmosphere_environment(sim_cfg: RocketSimConfig) -> dict:
    env = {"atmosphere_model": sim_cfg.atmosphere_model, **dict(sim_cfg.atmosphere_env)}
    if sim_cfg.use_wgs84_geodesy:
        env["geodetic_model"] = "wgs84"
    return env


def rocket_atmosphere_at(
    position_eci_km: np.ndarray, t_s: float, sim_cfg: RocketSimConfig,
) -> tuple[dict, dict[str, float]]:
    """Sample the force model's atmosphere, including its geodesy and environment."""
    env = rocket_atmosphere_environment(sim_cfg)
    atmosphere = atmosphere_state_from_model(
        model=str(sim_cfg.atmosphere_model).lower(), r_eci_km=position_eci_km, t_s=t_s, env=env,
    )
    # Density overrides govern aerodynamic loads and heating. The selected
    # model still supplies ambient pressure for engine performance.
    if env.get("density_kg_m3") is not None:
        density = float(env["density_kg_m3"])
        if not np.isfinite(density) or density < 0.0:
            raise ValueError("Rocket density_kg_m3 must be finite and nonnegative")
        atmosphere["density_kg_m3"] = density
    return env, atmosphere


def atmosphere_relative_velocity_rocket_eci_m_s(
    *,
    position_eci_km: np.ndarray,
    velocity_eci_km_s: np.ndarray,
    t_s: float,
    sim_cfg: RocketSimConfig,
    state: RocketState | None = None,
) -> np.ndarray:
    """Return the one canonical air-relative velocity used by rocket force, GNC, and telemetry."""
    relative_velocity, _ = rocket_air_relative_state_eci_m_s(
        position_eci_km=position_eci_km,
        velocity_eci_km_s=velocity_eci_km_s,
        t_s=t_s,
        sim_cfg=sim_cfg,
        state=state,
    )
    return relative_velocity


def rocket_heating_flow(position, velocity, t_s, cfg, *, sim_cfg, state) -> AeroState:
    """Match the active rocket force owner, including any declared wind."""
    if not sim_cfg.aero.enabled:
        env = rocket_atmosphere_environment(sim_cfg)
        return atmospheric_flow_for_state(position, velocity, t_s, cfg, env, model=env.get("atmosphere_model"))
    _, atmosphere = rocket_atmosphere_at(position, t_s, sim_cfg)
    relative = atmosphere_relative_velocity_rocket_eci_m_s(
        position_eci_km=position, velocity_eci_km_s=velocity, t_s=t_s, sim_cfg=sim_cfg, state=state,
    )
    return AeroState.from_air_velocity(
        atmosphere["density_kg_m3"], relative, sound_speed_m_s=atmosphere["sound_speed_m_s"],
    )


def rocket_air_relative_state_eci_m_s(
    *,
    position_eci_km: np.ndarray,
    velocity_eci_km_s: np.ndarray,
    t_s: float,
    sim_cfg: RocketSimConfig,
    state: RocketState | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Return canonical air-relative velocity and wind from one atmosphere evaluation."""
    env = dict(getattr(sim_cfg, "atmosphere_env", {}) or {})
    omega_raw = env.get("drag_earth_rotation_rad_s", 7.2921159e-5)
    v_rel_km_s = atmosphere_relative_velocity_eci_km_s(
        position_eci_km,
        velocity_eci_km_s,
        t_s=float(t_s),
        earth_rotation_rad_s=float(7.2921159e-5 if omega_raw is None else omega_raw),
        frame_model=str(env.get("drag_frame_model", "simple")),
        jd_utc_start=env.get("jd_utc_start"),
        eop_path=env.get("drag_eop_path"),
        dut1_s=env.get("dut1_s"),
        xp_arcsec=env.get("xp_arcsec"),
        yp_arcsec=env.get("yp_arcsec"),
        dat_s=env.get("dat_s"),
        tt_minus_utc_s=env.get("tt_minus_utc_s"),
        ddpsi_rad=float(env.get("ddpsi_rad", 0.0) or 0.0),
        ddeps_rad=float(env.get("ddeps_rad", 0.0) or 0.0),
        eop_extrapolation=str(env.get("eop_extrapolation", "error") or "error"),
        _numeric_backend=sim_cfg.numeric_backend,
    )
    if not sim_cfg.aero.enabled:
        # Orbital drag and its heating diagnostics use atmospheric rotation
        # alone. The detailed rocket force model owns local wind.
        return v_rel_km_s * 1e3, np.zeros(3)
    wind_eci_m_s = _resolve_wind_eci_m_s(
        position_eci_km=position_eci_km,
        t_s=t_s,
        sim_cfg=sim_cfg,
        state=state,
    )
    return v_rel_km_s * 1e3 - wind_eci_m_s, wind_eci_m_s


@dataclass(frozen=True)
class RocketNavState:
    t_s: float
    latitude_deg: float
    longitude_deg: float
    altitude_km: float
    radius_km: float
    speed_km_s: float
    vertical_speed_km_s: float
    horizontal_speed_km_s: float
    flight_path_angle_deg: float
    apoapsis_alt_km: float
    periapsis_alt_km: float
    sma_km: float
    eccentricity: float
    dynamic_pressure_pa: float
    mach: float
    alpha_deg: float
    beta_deg: float
    qbar_times_alpha_pa_deg: float
    thrust_to_weight: float
    propellant_remaining_kg: float
    propellant_remaining_fraction: float
    active_stage_index: int
    stages_complete: bool
    thrust_axis_eci: np.ndarray
    thrust_axis_body: np.ndarray
    relative_wind_body_m_s: np.ndarray


def build_rocket_nav_state(
    state: RocketState,
    sim_cfg: RocketSimConfig,
    vehicle_cfg: RocketVehicleConfig,
    *,
    throttle_cmd: float = 0.0,
    thrust_n: float | None = None,
) -> RocketNavState:
    r = np.array(state.position_eci_km, dtype=float).reshape(3)
    v = np.array(state.velocity_eci_km_s, dtype=float).reshape(3)
    r_norm = float(_norm3(r))
    speed = float(_norm3(v))
    r_hat = _unit(r)
    vertical_speed = float(np.dot(v, r_hat)) if r_norm > 0.0 else 0.0
    horizontal_speed = float(max(speed * speed - vertical_speed * vertical_speed, 0.0) ** 0.5)
    fpa = float(np.rad2deg(np.arctan2(vertical_speed, max(horizontal_speed, 1e-12))))
    lat_deg, lon_deg, alt_geo_km = _geodetic_state_from_eci(
        r, state.t_s, frame_context=frame_context_from_environment(sim_cfg.atmosphere_env),
    )
    alt_km = float(alt_geo_km if sim_cfg.use_wgs84_geodesy else r_norm - EARTH_RADIUS_KM)
    apo_alt, peri_alt, sma_km, ecc = _apo_peri_alt_km(r, v, EARTH_MU_KM3_S2)

    _, atmos = rocket_atmosphere_at(r, state.t_s, sim_cfg)
    c_bn = quaternion_to_dcm_bn(state.attitude_quat_bn)
    v_rel_eci_m_s = atmosphere_relative_velocity_rocket_eci_m_s(
        position_eci_km=r,
        velocity_eci_km_s=v,
        t_s=state.t_s,
        sim_cfg=sim_cfg,
        state=state,
    )
    v_rel_body_m_s = c_bn @ v_rel_eci_m_s
    rel_speed_m_s = float(_norm3(v_rel_body_m_s))
    q_dyn = 0.5 * float(max(atmos["density_kg_m3"], 0.0)) * rel_speed_m_s * rel_speed_m_s
    sound_speed = float(max(atmos["sound_speed_m_s"], 1e-6))
    mach = rel_speed_m_s / sound_speed
    u, v_lat, w = float(v_rel_body_m_s[0]), float(v_rel_body_m_s[1]), float(v_rel_body_m_s[2])
    if rel_speed_m_s <= 1e-12:
        alpha_deg = 0.0
        beta_deg = 0.0
    elif sim_cfg.aero.coefficient_table is not None:
        # Table axes use +Z up, including the rear hemisphere. Keep the
        # navigation observation consistent with the loads at the same state.
        alpha, beta = sim_cfg.aero.coefficient_table.flow_angles_rad(v_rel_body_m_s / rel_speed_m_s)
        alpha_deg = float(np.rad2deg(alpha))
        beta_deg = float(np.rad2deg(beta))
    else:
        alpha_deg = float(np.rad2deg(np.arctan2(w, max(u, 1e-12))))
        beta_deg = float(np.rad2deg(np.arcsin(_clip_scalar(v_lat / rel_speed_m_s, -1.0, 1.0))))

    stage_prop = np.asarray(state.stage_prop_remaining_kg, dtype=float).reshape(-1)
    prop_remaining = float(np.sum(stage_prop))
    prop0 = sum(float(stage.propellant_mass_kg) for stage in vehicle_cfg.stack.stages)
    active_stage_index = int(state.active_stage_index)
    stages_complete = active_stage_index >= len(vehicle_cfg.stack.stages)
    thrust_axis_body = _unit(np.asarray(state.thrust_vector_body, dtype=float).reshape(3))
    thrust_axis_eci = c_bn.T @ thrust_axis_body
    if thrust_n is None:
        thrust_n = 0.0
        if active_stage_index < len(vehicle_cfg.stack.stages):
            stage = vehicle_cfg.stack.stages[active_stage_index]
            thrust_n = float(_clip_scalar(throttle_cmd, 0.0, 1.0)) * float(stage.max_thrust_n)
    weight_n = float(max(state.mass_kg, 0.0)) * 9.80665

    return RocketNavState(
        t_s=float(state.t_s),
        latitude_deg=float(lat_deg),
        longitude_deg=float(lon_deg),
        altitude_km=alt_km,
        radius_km=r_norm,
        speed_km_s=speed,
        vertical_speed_km_s=vertical_speed,
        horizontal_speed_km_s=horizontal_speed,
        flight_path_angle_deg=fpa,
        apoapsis_alt_km=float(apo_alt),
        periapsis_alt_km=float(peri_alt),
        sma_km=float(sma_km),
        eccentricity=float(ecc),
        dynamic_pressure_pa=float(max(q_dyn, 0.0)),
        mach=float(max(mach, 0.0)),
        alpha_deg=alpha_deg,
        beta_deg=beta_deg,
        qbar_times_alpha_pa_deg=float(max(q_dyn, 0.0) * abs(alpha_deg)),
        thrust_to_weight=float(0.0 if weight_n <= 0.0 else max(float(thrust_n), 0.0) / weight_n),
        propellant_remaining_kg=prop_remaining,
        propellant_remaining_fraction=float(0.0 if prop0 <= 0.0 else _clip_scalar(prop_remaining / prop0, 0.0, 1.0)),
        active_stage_index=active_stage_index,
        stages_complete=stages_complete,
        thrust_axis_eci=thrust_axis_eci,
        thrust_axis_body=thrust_axis_body,
        relative_wind_body_m_s=v_rel_body_m_s,
    )
