"""Decide from delivered belief and bounded onboard reference settings only."""

from __future__ import annotations

import numpy as np

from sim.dynamics.orbit.atmosphere import _spherical_lat_lon_deg_from_eci
from sim.dynamics.orbit.epoch import sun_position_eci_km_enhanced
from sim.estimation.tracking_events import SCHEMA, CommandSchedule
from sim.orbital_calculator.core import EARTH_RADIUS_KM, rocket_equation_mass_ratio, rv_to_robust_elements

from .behavior import GAINS, _calibrate, _decide, _features, _orbit_features, _pulses


class PolicyFailure(ValueError):
    """Retain the failed alternative and prevent promotion of a surviving model."""


def apply_command(state, t, delta):
    command = dict(id="policy", time_s=t, delta_v_eci_km_s=delta, origin="inferred")
    CommandSchedule(dict(schema=SCHEMA, commands=[command]), ()).jump(state, t, 1)


def _direction(state, normal=False):
    vector = np.cross(state[:3], state[3:]) if normal else state[3:]
    norm = np.linalg.norm(vector)
    if norm <= 0:
        raise PolicyFailure("undefined_command_direction")
    return vector / norm


def _trial(state, t, delta):
    result = state.copy()
    if any(delta):
        apply_command(result, t, delta)
    return result


def _consumption(vehicle, used, pulses, pulse_m_s):
    if not vehicle or not pulses:
        return 0.0
    if not vehicle["serviceable"] or pulses > vehicle["max_pulses"]:
        return None
    if vehicle["pulse_w"] > vehicle["available_w"]:
        return None
    if vehicle["temperature_k"] + pulses * vehicle["heating_k_per_pulse"] > vehicle["limit_k"]:
        return None
    fraction = rocket_equation_mass_ratio(pulses * pulse_m_s, vehicle["isp_s"]).propellant_fraction
    mass = (vehicle["mass_kg"] - used) * fraction
    return mass if used + mass <= vehicle["propellant_kg"] else None


def _height(state, spec):
    orbit = rv_to_robust_elements(*state)
    return orbit.perigee_altitude_km if spec["altitude"] == "perigee" else orbit.semi_major_axis_km - EARTH_RADIUS_KM


def choose_action(state, t, spec, target, policy, used):
    """Enumerate the specified finite pulse domain at this decision. No future observations."""
    vehicle = policy["vehicle"]
    parameters = policy["parameters"]
    limit = spec["max_pulses"]
    tolerance = parameters["tolerance_km"]
    weight = parameters.get("fuel_weight")
    direction = _direction(state)
    domain = range(min(limit + 1, parameters["budget"]))
    trials = []
    for n in domain:
        fuel = _consumption(vehicle, used, n, spec["pulse_m_s"])
        if fuel is None:
            trials.append(dict(pulses=n, feasible=False, reason="resource_limit"))
            continue
        delta = (direction * n * spec["pulse_m_s"] / 1000).tolist()
        height = _height(_trial(state, t, delta), spec)
        error = max(0.0, target - height - tolerance)
        if weight is None and error > 0:
            trials.append(dict(pulses=n, feasible=False, reason="altitude_floor"))
            continue
        cost = fuel if weight is None else weight * fuel / max(vehicle["propellant_kg"], 1.0e-12) + (1 - weight) * error
        trials.append(dict(pulses=n, feasible=True, propellant_kg=fuel, shortfall_km=error, cost=cost))
    if len(domain) != limit + 1:
        raise PolicyFailure("incomplete_search")
    feasible = [v for v in trials if v["feasible"]]
    if not feasible:
        raise PolicyFailure("no_feasible_action")
    best = min(feasible, key=lambda v: (v["cost"], v["pulses"]))
    ties = [v["pulses"] for v in feasible if v["cost"] == best["cost"]]
    return best["pulses"], dict(
        domain=[0, limit],
        budget=parameters["budget"],
        trials=trials,
        minimizing_pulses=ties,
        optimality="exhaustive_single_opportunity",
        global_mission_optimum=False,
    )


def _solar(state, epoch, t, parameters, spec):
    # Mean local hour of the osculating ascending node, relative to the enhanced Sun.
    sun = sun_position_eci_km_enhanced(epoch + t / 86400.0)
    ra = np.degrees(np.arctan2(sun[1], sun[0]))

    def offset(x):
        node = rv_to_robust_elements(*x).raan_deg
        if node is None:
            raise PolicyFailure("undefined_node")
        hour = (12 + (node - ra) / 15) % 24
        return float((hour - parameters["target_h"] + 12) % 24 - 12)

    difference = offset(state)
    n = _pulses(abs(difference) * parameters["gain_m_s_per_h"], spec)
    delta = _direction(state, normal=True) * n * spec["pulse_m_s"] / 1000
    action = min((0, 1, -1), key=lambda sign: abs(offset(_trial(state, t, (sign * delta).tolist()))))
    return n * abs(action), action * delta, dict(hour_error=difference, normal_sign=action)


def calibrate(policy, history, spec):
    kind = policy["mechanism"]
    if kind == "single_correction":
        kind = "fixed_schedule"
    if kind == "science_sequence" and not any(p["mode"] == "routine" for p in policy["parameters"]["phases"]):
        return dict(gain=spec[GAINS["altitude"]])
    if kind in ("minimum_propellant", "weighted_maintenance", "science_sequence"):
        kind = "altitude"
    if kind not in GAINS and kind != "fixed_schedule":
        return {}
    if not history or sum(h["pulses"] > 0 for h in history) < 2:
        raise PolicyFailure("insufficient_history")
    result = _calibrate(kind, history, spec)
    result["history_pulse_errors"] = [
        _decide(kind, result, h["at_s"], h["features"], spec) - h["pulses"] for h in history
    ]
    return result


def decide(policy, calibration, spec, *, t, belief, nodes, epoch, opportunity, used, executed):
    """The controller cannot access the physical simulation state or analyst observations."""
    kind = policy["mechanism"]
    params = policy["parameters"]
    detail = {}
    if kind in ("fixed_schedule", "single_correction"):
        n = 0 if kind == "single_correction" and executed else _decide("fixed_schedule", calibration, t, {}, spec)
        return n, None, detail
    if belief is None or belief.state is None:
        raise PolicyFailure("navigation_unavailable")
    state = np.asarray(belief.state)
    if kind == "ground_track":
        features = _features(state, nodes[-1], len(nodes) - 1, spec, nodes[0]["longitude_deg"])
    else:
        features = _orbit_features(state, spec)
    detail["features"] = features
    if kind in GAINS:
        n = _decide(kind, calibration, t, features, spec)
    elif kind == "local_solar_time":
        n, delta, solar = _solar(state, epoch, t, params, spec)
        return n, delta.tolist(), dict(detail, **solar)
    elif kind == "science_sequence":
        remaining = opportunity
        for index, phase in enumerate(params["phases"]):
            if remaining < phase["opportunities"]:
                detail["phase_index"] = index
                break
            remaining -= phase["opportunities"]
        else:
            return 0, None, dict(detail, mode="complete")
        mode = phase["mode"]
        detail["mode"] = mode
        n = 0
        if mode == "observation":
            latitude = _spherical_lat_lon_deg_from_eci(state[:3], belief.estimate_s, dict(initial_jd_utc=epoch))[0]
            lo, hi = phase["latitude_deg"]
            detail.update(latitude_deg=latitude, observation_enabled=lo <= latitude <= hi)
        elif mode == "routine":
            n = _decide("altitude", calibration, t, features, spec)
        elif mode == "altitude_transition":
            n = _pulses((phase["target_km"] - features["altitude"]) * calibration["gain"], spec)
    elif kind in ("minimum_propellant", "weighted_maintenance"):
        n, detail["optimization"] = choose_action(state, t, spec, calibration["trigger"], policy, used)
    else:
        raise PolicyFailure("unknown_policy")
    return n, (_direction(state) * n * spec["pulse_m_s"] / 1000).tolist(), detail
