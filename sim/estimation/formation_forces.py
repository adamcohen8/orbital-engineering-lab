"""Bind a data-only Earth ONP configuration to reproducible two-spacecraft trials."""

from __future__ import annotations

import re
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from math import isfinite

import numpy as np

from sim.data_io.time import at, parse_time
from sim.dynamics.orbit.accelerations import OrbitContext
from sim.dynamics.orbit.custom_force import CustomForceModel
from sim.dynamics.orbit.frames import frame_context_from_mapping
from sim.dynamics.orbit.spherical_harmonics import configure_spherical_harmonics_env
from sim.earth_reference import EARTH_MU_KM3_S2
from sim.frame_time import epoch_julian_date, tai_minus_utc

from .arc_maneuvers import ManeuverEvent, ManeuverSchedule, _propagate_samples
from .relative_onp_variational import _interval_widths

_CUSTOM = ContextVar("formation_accelerations", default=None)
_SWITCHES = {"j2", "j3", "j4", "drag", "srp", "third_body_sun", "third_body_moon"}
_EXP = {
    "exponential_" + k
    for k in ("reference_altitude_km", "scale_height_km", "reference_density_kg_m3", "ceiling_altitude_km")
}
_WEATHER = {"nrlmsise00_f107", "nrlmsise00_f107a", "nrlmsise00_ap"}


@contextmanager
def bind_formation_acceleration(sha256, acceleration):
    """Scope an explicitly trusted ONP callback to its caller-attested implementation and data digest."""
    if not isinstance(sha256, str) or not re.fullmatch("[a-f0-9]{64}", sha256) or not callable(acceleration):
        raise ValueError("Bind a trusted acceleration callable and lowercase SHA-256")
    if sha256 in (_CUSTOM.get() or {}):
        raise ValueError("Acceleration digest already bound")
    token = _CUSTOM.set({**(_CUSTOM.get() or {}), sha256: acceleration})
    try:
        yield
    finally:
        _CUSTOM.reset(token)


def _fields(obj, allowed, required=()):
    if not isinstance(obj, dict) or not set(required) <= obj.keys() <= set(allowed):
        raise ValueError(f"Expected ONP fields {sorted(allowed)}, required {sorted(required)}")


def _number(x, name, *, positive=False):
    if type(x) not in (int, float) or not isfinite(x) or (positive and x <= 0):
        raise ValueError(f"Invalid ONP {name}")
    return float(x)


def _vector(x):
    if not isinstance(x, list) or len(x) != 3:
        raise ValueError("Expected a three-component ECI vector")
    return np.array([_number(v, "vector component") for v in x])


def _orbit(orbit):
    _fields(orbit, _SWITCHES | {"spherical_harmonics", "model", "integrator", "numeric_backend"})
    if any(type(orbit[k]) is not bool for k in _SWITCHES & orbit.keys()):
        raise ValueError("ONP force switches must be booleans")
    for key, value in (("model", "two_body"), ("integrator", "rk4"), ("numeric_backend", "rust")):
        if orbit.get(key, value) != value:
            raise ValueError(f"Formation ONP requires {key}={value}")
    if "spherical_harmonics" not in orbit:
        return
    sh = orbit["spherical_harmonics"]
    _fields(sh, {"enabled", "degree", "order", "reference_radius_km", "terms"}, {"enabled", "terms"})
    if sh["enabled"] is not True or any(orbit.get(k) for k in ("j2", "j3", "j4")):
        raise ValueError("Use enabled inline harmonics without separate zonal switches")
    degree = sh.get("degree", 360)
    order = sh.get("order", degree)
    if type(degree) is not int or type(order) is not int or not 0 <= order <= degree <= 360 or degree < 2:
        raise ValueError("Invalid ONP harmonic degree or order")
    if "reference_radius_km" in sh:
        _number(sh["reference_radius_km"], "reference_radius_km", positive=True)
    if not isinstance(sh["terms"], list) or not sh["terms"]:
        raise ValueError("Supply nonempty inline spherical harmonic terms")
    for term in sh["terms"]:
        _fields(term, {"n", "m", "c_nm", "s_nm", "normalized"}, {"n", "m", "c_nm"})
        if (
            type(term["n"]) is not int
            or type(term["m"]) is not int
            or term["n"] > degree
            or term["m"] > order
            or type(term.get("normalized", False)) is not bool
        ):
            raise ValueError("Invalid or truncated ONP harmonic term")
        _number(term["c_nm"], "c_nm")
        _number(term.get("s_nm", 0), "s_nm")


def _environment(config, jd, stop):
    from sim.single_run import _apply_frame_context_to_environment

    orbit = config["orbit"]
    raw = config.get("environment", {})
    histories = {f"{body}_ephemeris_{key}" for body in ("sun", "moon") for key in ("time_s", "eci_km")}
    _fields(
        raw, {"ephemeris_mode", "srp_shadow_model", "atmosphere_model", "density_kg_m3"} | _EXP | _WEATHER | histories
    )
    for body in ("sun", "moon"):
        time_key, position_key = f"{body}_ephemeris_time_s", f"{body}_ephemeris_eci_km"
        if time_key not in raw and position_key not in raw:
            continue
        stamps, positions = raw.get(time_key), raw.get(position_key)
        if (
            not isinstance(stamps, list)
            or not isinstance(positions, list)
            or len(stamps) != len(positions)
            or len(stamps) < 2
            or not (orbit.get("third_body_" + body) or body == "sun" and orbit.get("srp"))
        ):
            raise ValueError(f"Supply a paired history for an active {body} force")
        tt = np.array([_number(t, "ephemeris time") for t in stamps])
        if tt[0] > 0 or tt[-1] < stop or np.any(np.diff(tt) <= 0):
            raise ValueError(f"Require ordered {body} ephemeris coverage through the last forecast")
        for vector in positions:
            if not np.any(_vector(vector)):
                raise ValueError("Expected a nonzero ephemeris position")
    if raw.get("ephemeris_mode", "analytic_enhanced") not in ("analytic_simple", "analytic_enhanced"):
        raise ValueError("Use an analytic ONP ephemeris")
    if "srp_shadow_model" in raw and (
        not orbit.get("srp") or raw["srp_shadow_model"] not in ("none", "cylindrical", "conical", "conical_ellipsoid")
    ):
        raise ValueError("Invalid or inactive SRP shadow model")
    density = "density_kg_m3" in raw
    atmosphere = raw.get("atmosphere_model")
    if (
        density + ("atmosphere_model" in raw) != int(orbit.get("drag", False))
        or ("atmosphere_model" in raw and atmosphere not in ("exponential", "ussa1976", "nrlmsise00"))
        or (atmosphere != "exponential" and _EXP & raw.keys())
        or (atmosphere != "nrlmsise00" and _WEATHER & raw.keys())
    ):
        raise ValueError("Drag requires exactly one matching atmosphere or density")
    if atmosphere == "nrlmsise00" and not _WEATHER <= raw.keys():
        raise ValueError("Supply explicit NRLMSISE-00 weather inputs")
    for k in (_EXP | _WEATHER | {"density_kg_m3"}) & raw.keys():
        value = _number(raw[k], k, positive=k in ("exponential_scale_height_km", "nrlmsise00_f107", "nrlmsise00_f107a"))
        if value < 0 and k != "exponential_reference_altitude_km":
            raise ValueError(f"Negative {k}")
    frames = config.get("frames", {})
    _fields(frames, {"model", "dut1_s", "xp_arcsec", "yp_arcsec", "dat_s", "ddpsi_rad", "ddeps_rad"})
    if frames.get("model", "simple_gmst") == "simple_gmst":
        if frames.keys() - {"model"}:
            raise ValueError("Earth orientation inputs require iau76_80_eop")
    elif frames.get("model") != "iau76_80_eop" or not {"dut1_s", "xp_arcsec", "yp_arcsec", "dat_s"} <= frames.keys():
        raise ValueError("Supply explicit Earth orientation inputs for iau76_80_eop")
    for k in frames.keys() - {"model"}:
        _number(frames[k], k)
    context = frame_context_from_mapping(frames, jd_utc_start=jd)
    env = configure_spherical_harmonics_env(
        dict({"ephemeris_mode": "analytic_enhanced"}, **raw, jd_utc_start=jd), orbit
    )
    return _apply_frame_context_to_environment(env, frame_context=context, orbit_cfg=orbit)


@dataclass
class _Vehicle:
    propagator: object
    context: OrbitContext
    environment: dict
    impulses: ManeuverSchedule
    burns: list
    step: float

    def trajectory(self, state, times):
        # Command and impulse boundaries are exact. Use the same ONP force
        # owner on every stage, including the scalar route for custom plugins.
        env = dict(self.environment)
        prop = self.propagator
        zero = np.zeros(3)
        if not self.burns and not self.impulses.events:
            widths, ends, starts = [], [], []
            for t, dt in zip(times, np.diff(times)):
                group = _interval_widths(dt, self.step)
                starts.extend(t + np.cumsum([0.0, *group[:-1]]))
                widths.extend(group)
                ends.append(len(widths))
            result = prop.try_propagate_sampled_steps(
                state, widths, ends, 0.0, zero, env, self.context, step_times=starts
            )
            if result is not None:
                return result

        def advance(x, dt, t):
            stop = t + dt
            cuts = [q for start, end, _ in self.burns for q in (start, end) if t < q < stop]
            for end in sorted(set(cuts)) + [stop]:
                command = next((a for left, right, a in self.burns if left <= t < right), zero)
                elapsed = 0.0
                for width in _interval_widths(end - t, self.step):
                    x = prop.propagate(x, width, t + elapsed, command, env, self.context)
                    elapsed += width
                t = end
            return x

        return _propagate_samples(state, 0.0, times, self.impulses, advance)


def _vehicle(raw, object_id, cfg, env, step, stop):
    from sim.runtime.satellite_factory import _build_orbit_propagator

    orbit = cfg.simulator.dynamics["orbit"]
    drag, srp = orbit.get("drag"), orbit.get("srp")
    required = {"mass_kg"} if drag or srp else set()
    allowed = {"mass_kg", "area_m2", "impulses", "burns", "custom_force_sha256"}
    if drag:
        required.add("cd")
        allowed.update(("cd", "drag_area_m2"))
    if srp:
        required.add("cr")
        allowed.update(("cr", "srp_area_m2"))
    _fields(raw, allowed, required)
    env = dict(env, object_id=object_id)
    for key in ("mass_kg", "area_m2", "cd", "cr", "drag_area_m2", "srp_area_m2"):
        if key in raw and _number(raw[key], key, positive=key == "mass_kg") < 0:
            raise ValueError(f"Negative {key}")
    for key in ("drag", "srp"):
        field = key + "_area_m2"
        if orbit.get(key) and field not in raw and "area_m2" not in raw:
            raise ValueError(f"Supply area_m2 or {field} per spacecraft")
        if field in raw:
            env[field] = raw[field]
    ctx = OrbitContext(
        EARTH_MU_KM3_S2, raw.get("mass_kg", 1.0), raw.get("area_m2", 1.0), raw.get("cd", 2.2), raw.get("cr", 1.2)
    )
    prop = _build_orbit_propagator(cfg, scenario_uses_aerodynamic_lift=False)
    if "custom_force_sha256" in raw:
        pin = raw["custom_force_sha256"]
        if not isinstance(pin, str) or pin not in (_CUSTOM.get() or {}):
            raise ValueError("Custom ONP force requires an explicitly bound trusted Python acceleration")
        prop.plugins.append(CustomForceModel((_CUSTOM.get() or {})[pin], cfg.simulator.initial_jd_utc, pin))
    for key in ("impulses", "burns"):
        if not isinstance(raw.get(key, []), list) or len(raw.get(key, [])) > 128:
            raise ValueError("Expected at most 128 scheduled events per type")
    impulses = []
    for i, event in enumerate(raw.get("impulses", [])):
        _fields(event, {"time_s", "delta_v_km_s"}, {"time_s", "delta_v_km_s"})
        time = _number(event["time_s"], "impulse time", positive=True)
        if time > stop:
            raise ValueError("Impulse outside forecast horizon")
        impulses.append(ManeuverEvent(time, _vector(event["delta_v_km_s"]), identifier=str(i)))
    burns = []
    for burn in raw.get("burns", []):
        keys = {"start_s", "end_s", "acceleration_eci_km_s2"}
        _fields(burn, keys, keys)
        start, end = (_number(burn[k], k) for k in ("start_s", "end_s"))
        if not (burns[-1][1] if burns else 0.0) <= start < end <= stop:
            raise ValueError("Finite burns must be chronological, disjoint and inside the schedule")
        burns.append((start, end, _vector(burn["acceleration_eci_km_s2"])))
    return _Vehicle(prop, ctx, env, ManeuverSchedule(tuple(impulses)), burns, step)


def configured_pair(config, epoch_utc, objects, step, times):
    """Use scenario force selection with no module imports or paths supplied by a request."""
    from sim.config.scenario.models import SimulationScenarioConfig, SimulatorSection

    if epoch_utc is None or not isinstance(objects, (list, tuple)) or len(objects) != 2:
        raise ValueError("Configured ONP requires the discovery epoch and ordered object pair")
    _fields(config, {"orbit", "environment", "frames", "chief", "deputy"}, {"orbit"})
    _orbit(config["orbit"])
    epoch = parse_time(epoch_utc)
    if tai_minus_utc(epoch) != tai_minus_utc(at(epoch, times[-1])):
        raise ValueError("ONP Earth environment requires a continuous UTC interval")
    jd = epoch_julian_date(epoch, "UTC")
    env = _environment(config, jd, times[-1])
    cfg = SimulationScenarioConfig(simulator=SimulatorSection(initial_jd_utc=jd))
    cfg.simulator.dynamics["orbit"] = config["orbit"]
    pair = []
    for name, object_id in zip(("chief", "deputy"), objects, strict=True):
        v = _vehicle(config.get(name, {}), object_id, cfg, env, step, times[-1])
        edges = np.unique(
            [*times, *(e.time_s for e in v.impulses.events), *(t for start, end, _ in v.burns for t in (start, end))]
        )
        if np.min(np.diff(edges)) <= 1e-12 or np.sum(np.ceil(np.diff(edges) / step)) > 20000:
            raise ValueError("ONP event schedule exceeds resolution or step budget")
        pair.append(v)
    return pair
