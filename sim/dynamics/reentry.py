from __future__ import annotations

from collections.abc import Collection
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from sim.aero import (
    AeroLoads,
    AeroState,
    atmosphere_relative_velocity_eci_km_s,
    compute_aero_load_scalars,
    sutton_graves_heat_rate_w_m2,
)
from sim.dynamics.orbit.atmosphere import altitude_km_from_eci, atmosphere_state_from_model
from sim.dynamics.orbit.environment import EARTH_RADIUS_KM, EARTH_ROT_RATE_RAD_S
from sim.numeric_backend import normalize_numeric_backend

HEATING_METRIC_KEYS = ("density_kg_m3", "relative_speed_m_s", "dynamic_pressure_pa", "heat_rate_w_m2", "heat_load_j_m2")

REENTRY_METRIC_KEYS = (
    "active",
    "altitude_km",
    "density_kg_m3",
    "relative_speed_m_s",
    "dynamic_pressure_pa",
    "drag_decel_m_s2",
    "lift_accel_m_s2",
    "lift_to_drag",
    "g_load",
    "heat_rate_w_m2",
    "heat_load_j_m2",
)

G0_M_S2 = 9.80665
SUTTON_GRAVES_COEFFICIENT_SI = 1.83e-4


@dataclass(frozen=True)
class ReentryTerminationConfig:
    enabled: bool = False
    terminate_on_entry: bool = False
    min_altitude_km: float | None = None
    max_dynamic_pressure_pa: float | None = None
    max_drag_decel_m_s2: float | None = None
    max_g_load: float | None = None
    max_heat_rate_w_m2: float | None = None
    max_heat_load_j_m2: float | None = None


@dataclass(frozen=True)
class ReentryConfig:
    enabled: bool = False
    begin_altitude_km: float = 300.0
    object_ids: tuple[str, ...] = ()
    atmosphere_model: str | None = None
    default_nose_radius_m: float = 0.5
    heat_rate_coefficient: float = SUTTON_GRAVES_COEFFICIENT_SI
    termination: ReentryTerminationConfig = field(default_factory=ReentryTerminationConfig)
    termination_by_object: dict[str, ReentryTerminationConfig] = field(default_factory=dict)
    numeric_backend: str = "rust"

    def __post_init__(self) -> None:
        backend = normalize_numeric_backend(self.numeric_backend, error_message="numeric_backend must be python or rust")
        object.__setattr__(self, "numeric_backend", backend)


@dataclass(frozen=True)
class ReentryObjectProperties:
    mass_kg: float
    drag_area_m2: float
    cd: float
    nose_radius_m: float
    lift_area_m2: float | None = None
    cl: float = 0.0


def heating_object_ids(dynamics: dict, available_ids: Collection[str]) -> tuple[str, ...]:
    config = dynamics.get("aerodynamic_heating", {})
    if not config.get("enabled", False):
        return ()
    selected = config.get("object_ids") or available_ids
    # Validated selections are lists of strings. Index them once, keeping
    # available-object order and the original membership rules for other inputs.
    if type(selected) is list and all(type(oid) is str for oid in selected):
        selected_ids = set(selected)
        return tuple(oid for oid in available_ids if oid in (selected_ids if type(oid) is str else selected))
    return tuple(oid for oid in available_ids if oid in selected)


def reentry_config_from_dynamics(dynamics: dict[str, Any]) -> ReentryConfig:
    raw = dict(dict(dynamics or {}).get("reentry", {}) or {})
    termination_raw = dict(raw.get("termination", {}) or {})
    termination = _reentry_termination_from_raw(termination_raw)
    termination_by_object_raw = termination_raw.get("by_object", {})
    termination_by_object: dict[str, ReentryTerminationConfig] = {}
    if isinstance(termination_by_object_raw, dict):
        termination_by_object = {
            str(object_id): _reentry_termination_from_raw(raw_override, base=termination)
            for object_id, raw_override in termination_by_object_raw.items()
            if isinstance(raw_override, dict)
        }
    object_ids_raw = raw.get("object_ids", ())
    if isinstance(object_ids_raw, str):
        object_ids = (object_ids_raw,)
    else:
        object_ids = tuple(str(item) for item in list(object_ids_raw or ()))
    atmosphere_model_raw = raw.get("atmosphere_model")
    numeric_backend = normalize_numeric_backend(raw.get("numeric_backend", "rust"), error_message="simulator.dynamics.reentry.numeric_backend must be python or rust.")
    return ReentryConfig(
        enabled=bool(raw.get("enabled", False)),
        begin_altitude_km=float(raw.get("begin_altitude_km", 300.0)),
        object_ids=object_ids,
        atmosphere_model=None if atmosphere_model_raw in (None, "") else str(atmosphere_model_raw),
        default_nose_radius_m=float(raw.get("nose_radius_m", 0.5)),
        heat_rate_coefficient=float(raw.get("heat_rate_coefficient", SUTTON_GRAVES_COEFFICIENT_SI)),
        numeric_backend=numeric_backend,
        termination=termination,
        termination_by_object=termination_by_object,
    )


def _optional_float(value: Any) -> float | None:
    return None if value is None else float(value)


def _reentry_termination_from_raw(
    raw: dict[str, Any],
    *,
    base: ReentryTerminationConfig | None = None,
) -> ReentryTerminationConfig:
    base_cfg = base or ReentryTerminationConfig()
    return ReentryTerminationConfig(
        enabled=bool(raw.get("enabled", base_cfg.enabled)),
        terminate_on_entry=bool(raw.get("terminate_on_entry", base_cfg.terminate_on_entry)),
        min_altitude_km=_optional_float(raw.get("min_altitude_km", base_cfg.min_altitude_km)),
        max_dynamic_pressure_pa=_optional_float(raw.get("max_dynamic_pressure_pa", base_cfg.max_dynamic_pressure_pa)),
        max_drag_decel_m_s2=_optional_float(raw.get("max_drag_decel_m_s2", base_cfg.max_drag_decel_m_s2)),
        max_g_load=_optional_float(raw.get("max_g_load", base_cfg.max_g_load)),
        max_heat_rate_w_m2=_optional_float(raw.get("max_heat_rate_w_m2", base_cfg.max_heat_rate_w_m2)),
        max_heat_load_j_m2=_optional_float(raw.get("max_heat_load_j_m2", base_cfg.max_heat_load_j_m2)),
    )


def reentry_termination_for_object(cfg: ReentryConfig, object_id: str | None) -> ReentryTerminationConfig:
    if object_id is None:
        return cfg.termination
    return cfg.termination_by_object.get(str(object_id), cfg.termination)


def evaluate_reentry_termination(
    metrics: dict[str, float],
    cfg: ReentryConfig,
    object_id: str | None = None,
) -> str | None:
    term = reentry_termination_for_object(cfg, object_id)
    if not bool(term.enabled):
        return None
    active = float(metrics.get("active", 0.0)) > 0.5
    if not active:
        return None
    if bool(term.terminate_on_entry):
        return "reentry_entry"

    threshold_checks = (
        ("altitude_km", term.min_altitude_km, "reentry_min_altitude", "le"),
        ("dynamic_pressure_pa", term.max_dynamic_pressure_pa, "reentry_dynamic_pressure", "ge"),
        ("drag_decel_m_s2", term.max_drag_decel_m_s2, "reentry_drag_decel", "ge"),
        ("g_load", term.max_g_load, "reentry_g_load", "ge"),
        ("heat_rate_w_m2", term.max_heat_rate_w_m2, "reentry_heat_rate", "ge"),
        ("heat_load_j_m2", term.max_heat_load_j_m2, "reentry_heat_load", "ge"),
    )
    for metric_key, threshold, reason, comparison in threshold_checks:
        if threshold is None:
            continue
        value = float(metrics.get(metric_key, float("nan")))
        if not np.isfinite(value):
            continue
        if comparison == "le" and value <= float(threshold):
            return reason
        if comparison == "ge" and value >= float(threshold):
            return reason
    return None


def locate_reentry_termination_crossing(
    previous: dict[str, float],
    current: dict[str, float],
    cfg: ReentryConfig,
    object_id: str | None = None,
) -> tuple[str, float] | None:
    """Locate the first active crossing, integrating a linear rate for cumulative heat."""
    term = reentry_termination_for_object(cfg, object_id)
    if not bool(term.enabled):
        return None
    active = float(current.get("active", 0.0)) > 0.5
    if not active:
        return None
    candidates: list[tuple[float, str]] = []
    active_from = 0.0
    previous_active = float(previous.get("active", 0.0))
    if not np.isfinite(previous_active):
        # A newly deployed object has no preceding trajectory to interpolate.
        active_from = 1.0
    elif previous_active <= 0.5:
        previous_altitude = float(previous.get("altitude_km", float("nan")))
        current_altitude = float(current.get("altitude_km", float("nan")))
        if np.isfinite(previous_altitude) and np.isfinite(current_altitude) and current_altitude != previous_altitude:
            active_from = float(np.clip(
                (float(cfg.begin_altitude_km) - previous_altitude) / (current_altitude - previous_altitude),
                0.0, 1.0,
            ))
        elif bool(term.terminate_on_entry):
            active_from = 0.5
    if bool(term.terminate_on_entry):
        return "reentry_entry", active_from
    checks = (
        ("altitude_km", term.min_altitude_km, "reentry_min_altitude", "le"),
        ("dynamic_pressure_pa", term.max_dynamic_pressure_pa, "reentry_dynamic_pressure", "ge"),
        ("drag_decel_m_s2", term.max_drag_decel_m_s2, "reentry_drag_decel", "ge"),
        ("g_load", term.max_g_load, "reentry_g_load", "ge"),
        ("heat_rate_w_m2", term.max_heat_rate_w_m2, "reentry_heat_rate", "ge"),
        ("heat_load_j_m2", term.max_heat_load_j_m2, "reentry_heat_load", "ge"),
    )
    for key, threshold, reason, comparison in checks:
        if threshold is None:
            continue
        v0 = float(previous.get(key, float("nan")))
        v1 = float(current.get(key, float("nan")))
        if not np.isfinite(v0) or not np.isfinite(v1):
            continue
        threshold_f = float(threshold)
        already = v0 <= threshold_f if comparison == "le" else v0 >= threshold_f
        crossed = v1 <= threshold_f if comparison == "le" else v1 >= threshold_f
        if already:
            candidates.append((0.0, reason))
        elif crossed and v1 != v0:
            fraction = float(np.clip((threshold_f - v0) / (v1 - v0), 0.0, 1.0))
            if key == "heat_load_j_m2" and 0.0 < fraction < 1.0 and previous_active > 0.5:
                start = float(previous.get("heat_rate_w_m2", float("nan")))
                end = float(current.get("heat_rate_w_m2", float("nan")))
                if np.isfinite(start) and np.isfinite(end) and min(start, end) >= 0.0 and start != end:
                    # Invert the trapezoidal integral. The accumulated energy
                    # fraction differs from elapsed time unless the rate is flat.
                    scale = max(start, end)
                    a, b = start / scale, end / scale
                    rate = np.sqrt((1.0 - fraction) * a * a + fraction * b * b)
                    fraction = float(fraction * (a + b) / (a + rate))
            candidates.append((fraction, reason))
    if not candidates:
        return None
    fraction, reason = min(candidates, key=lambda item: item[0])
    return reason, max(active_from, fraction)


def radial_altitude_km(r_eci_km: np.ndarray) -> float:
    r = float(np.linalg.norm(np.array(r_eci_km, dtype=float).reshape(3)))
    return float(r - EARTH_RADIUS_KM)


def atmospheric_flow_for_state(
    r_eci_km: np.ndarray, v_eci_km_s: np.ndarray, t_s: float, cfg: ReentryConfig, env: dict[str, Any],
    *, model: str | None = None,
) -> AeroState:
    density_override = env.get("density_kg_m3")
    if density_override is None:
        model = str(model or cfg.atmosphere_model or env.get("atmosphere_model", "ussa1976")).lower()
        atmosphere = atmosphere_state_from_model(model, np.array(r_eci_km, dtype=float), float(t_s), env=env)
        rho = float(max(atmosphere.get("density_kg_m3", 0.0), 0.0))
        sound = atmosphere.get("sound_speed_m_s")
    else:
        rho = float(max(float(density_override), 0.0))
        sound = env.get("sound_speed_m_s")
    # The mission adapter perturbs each resolved density, including RK stages
    # and thermal midpoints, without freezing density across a full interval.
    if "_aero_density_scale" in env:
        rho *= env["_aero_density_scale"]
    omega_raw = env.get("drag_earth_rotation_rad_s", EARTH_ROT_RATE_RAD_S)
    v_rel = atmosphere_relative_velocity_eci_km_s(
        r_eci_km,
        v_eci_km_s,
        t_s=float(t_s),
        earth_rotation_rad_s=float(EARTH_ROT_RATE_RAD_S if omega_raw is None else omega_raw),
        frame_model=str(env.get("drag_frame_model", "inertial_z")),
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
        _numeric_backend=cfg.numeric_backend,
    )
    v_rel_m_s = v_rel * 1000.0
    return AeroState.from_air_velocity(rho, v_rel_m_s, sound_speed_m_s=sound)


def reentry_metrics_for_state(
    *,
    r_eci_km: np.ndarray,
    v_eci_km_s: np.ndarray,
    t_s: float,
    dt_s: float,
    cfg: ReentryConfig,
    props: ReentryObjectProperties,
    env: dict[str, Any],
    active: bool,
    previous_heat_load_j_m2: float = 0.0,
    previous_heat_rate_w_m2: float | None = None,
) -> dict[str, float]:
    altitude_km = altitude_km_from_eci(r_eci_km, t_s, env=env)
    out = {key: float("nan") for key in REENTRY_METRIC_KEYS}
    out["active"] = 1.0 if active else 0.0
    out["altitude_km"] = float(altitude_km)
    prev_heat = 0.0 if not np.isfinite(previous_heat_load_j_m2) else float(previous_heat_load_j_m2)
    out["heat_load_j_m2"] = prev_heat
    if not active:
        return out

    flow = atmospheric_flow_for_state(r_eci_km, v_eci_km_s, t_s, cfg, env)
    out.update(atmospheric_metrics_for_flow(
        flow, props, cfg, dt_s=dt_s, previous_heat_load_j_m2=prev_heat,
        previous_heat_rate_w_m2=previous_heat_rate_w_m2,
    ))
    return out


def integrated_heat_load(previous_load: float, previous_rate: float | None, rate: float, dt_s: float) -> float:
    load = float(previous_load) if np.isfinite(previous_load) else 0.0
    start_rate = rate if previous_rate is None or not np.isfinite(previous_rate) else max(previous_rate, 0.0)
    return load + max(dt_s, 0.0) * 0.5 * (start_rate + max(rate, 0.0))


def atmospheric_metrics_for_flow(
    flow: AeroState, props: ReentryObjectProperties, cfg: ReentryConfig, *,
    dt_s: float, previous_heat_load_j_m2: float, previous_heat_rate_w_m2: float | None,
) -> dict[str, float]:
    """Evaluate atmospheric loads independently of flight phase or termination policy."""
    prev_heat = float(previous_heat_load_j_m2) if np.isfinite(previous_heat_load_j_m2) else 0.0
    rho, speed_m_s = flow.density_kg_m3, flow.relative_speed_m_s
    mass_kg = float(max(props.mass_kg, 1e-12))
    drag_area_m2 = float(max(props.drag_area_m2, 0.0))
    cd = float(max(props.cd, 0.0))
    lift_area_m2 = drag_area_m2 if props.lift_area_m2 is None else float(max(props.lift_area_m2, 0.0))
    nose_radius_m = float(max(props.nose_radius_m, 1e-9))
    previous_rate = (
        None
        if previous_heat_rate_w_m2 is None or not np.isfinite(float(previous_heat_rate_w_m2))
        else float(previous_heat_rate_w_m2)
    )
    if normalize_numeric_backend(cfg.numeric_backend) == "rust":
        from sim.rust_vehicle_backend import reentry_metrics

        scalar = reentry_metrics(
            density_kg_m3=rho,
            speed_m_s=speed_m_s,
            mass_kg=mass_kg,
            drag_area_m2=drag_area_m2,
            cd=cd,
            lift_area_m2=lift_area_m2,
            cl=float(props.cl),
            nose_radius_m=nose_radius_m,
            coefficient=float(cfg.heat_rate_coefficient),
            dt_s=float(dt_s),
            previous_heat_load_j_m2=prev_heat,
            previous_heat_rate_w_m2=previous_rate,
        )
        q_dyn_pa = float(scalar[0])
        drag_decel_m_s2 = float(scalar[1])
        lift_accel_m_s2 = float(scalar[2])
        lift_to_drag = float(scalar[3])
        g_load = float(scalar[4])
        heat_rate_w_m2 = float(scalar[5])
        heat_load_j_m2 = float(scalar[6])
    else:
        q_dyn_pa = flow.dynamic_pressure_pa
        loads = compute_aero_load_scalars(
            density_kg_m3=rho,
            speed_m_s=speed_m_s,
            mass_kg=mass_kg,
            drag_area_m2=drag_area_m2,
            cd=cd,
            lift_area_m2=lift_area_m2,
            cl=float(props.cl),
        )
        drag_decel_m_s2 = loads.drag_accel_m_s2
        lift_accel_m_s2 = loads.lift_accel_m_s2
        lift_to_drag = loads.lift_to_drag
        heat_rate_w_m2 = sutton_graves_heat_rate_w_m2(
            density_kg_m3=rho,
            speed_m_s=speed_m_s,
            nose_radius_m=nose_radius_m,
            coefficient=float(cfg.heat_rate_coefficient),
            numeric_backend=cfg.numeric_backend,
        )
        heat_load_j_m2 = integrated_heat_load(prev_heat, previous_rate, heat_rate_w_m2, dt_s)
        g_load = float(np.hypot(drag_decel_m_s2, lift_accel_m_s2)) / G0_M_S2

    return {
        "density_kg_m3": rho,
        "relative_speed_m_s": speed_m_s,
        "dynamic_pressure_pa": q_dyn_pa,
        "drag_decel_m_s2": drag_decel_m_s2,
        "lift_accel_m_s2": lift_accel_m_s2,
        "lift_to_drag": lift_to_drag,
        "g_load": g_load,
        "heat_rate_w_m2": heat_rate_w_m2,
        "heat_load_j_m2": heat_load_j_m2,
    }


def record_atmospheric_sample(
    *, altitude_km: float, entry_active: bool, flow: AeroState | None,
    props: ReentryObjectProperties, cfg: ReentryConfig, dt_s: float, index: int,
    entry: dict[str, np.ndarray] | None, heating: dict[str, np.ndarray] | None,
    table_loads: AeroLoads | None = None,
) -> None:
    """Write sample-aligned values; each history accumulates over its own window."""
    if entry is not None:
        entry["altitude_km"][index] = altitude_km
        entry["active"][index] = float(entry_active)
        if not entry_active:
            previous = entry["heat_load_j_m2"][index - 1] if index else 0.0
            entry["heat_load_j_m2"][index] = previous if np.isfinite(previous) else 0.0
    if flow is None:
        return
    # Preserve the selected backend's entry integration and event thresholds
    # when both observers are active at the same sample.
    primary = entry if entry_active else heating
    previous_rate = primary["heat_rate_w_m2"][index - 1] if index else None
    # Preserve the entry-window convention for an existing inactive vehicle.
    # A missing sample has no interval to integrate before deployment.
    if entry_active:
        first_sample = not index or not np.isfinite(entry["active"][index - 1])
    else:
        first_sample = previous_rate is None or not np.isfinite(previous_rate)
    metrics = atmospheric_metrics_for_flow(
        flow, props, cfg, dt_s=0.0 if first_sample else dt_s,
        previous_heat_load_j_m2=primary["heat_load_j_m2"][index - 1] if index else 0.0,
        previous_heat_rate_w_m2=previous_rate,
    )
    if entry_active:
        if table_loads is not None:
            # The table owns the applied aerodynamic force, including side force.
            # Keep the selected backend's heat integral and pressure diagnostics.
            drag = float(np.linalg.norm(table_loads.drag_eci_n)) / props.mass_kg
            lift = float(np.linalg.norm(table_loads.lift_eci_n)) / props.mass_kg
            metrics.update(
                drag_decel_m_s2=drag,
                lift_accel_m_s2=lift,
                lift_to_drag=lift / drag if drag > 0.0 else float("nan"),
                g_load=float(np.linalg.norm(table_loads.force_eci_n)) / (props.mass_kg * G0_M_S2),
            )
        for key, value in metrics.items():
            entry[key][index] = value
    if heating is not None:
        if entry_active:
            previous_rate = heating["heat_rate_w_m2"][index - 1] if index else None
            metrics["heat_load_j_m2"] = integrated_heat_load(
                heating["heat_load_j_m2"][index - 1] if index else 0.0, previous_rate, metrics["heat_rate_w_m2"],
                dt_s if previous_rate is not None and np.isfinite(previous_rate) else 0.0,
            )
        for key in HEATING_METRIC_KEYS:
            heating[key][index] = metrics[key]
