"""Closed, data-only policy vocabulary for conditional Cartesian forecasts."""

from __future__ import annotations

import re
from copy import deepcopy

from sim.estimation.augmented_dynamics import canonical_digest

from .behavior import validate_rules
from .competition import _fields, _number
from .discovery import _schedule

SCHEMA = "oel.orbint.policy_study.v1"
DECLARATION = "oel.orbint.policy.v1"
# Only these reviewed names have execution paths. Unknown identifiers never become imports.
LIBRARY = {
    "passive_drift": ("control", "", "No further correction"),
    "density_change": ("control", "factor", "Constant density multiplier from issue"),
    "measurement_bias": ("control", "offset_km_km_s", "Constant reporting bias from issue"),
    "catalog_discontinuity": ("control", "offset_km_km_s", "Catalog reduction offset from issue"),
    "unknown": ("abstention", "", "All completed forecasts inadequate"),
    "single_correction": ("event", "", "Once at the next calibrated schedule opportunity"),
    "fixed_schedule": ("policy", "", "Continue fitted cadence independently of orbit feedback"),
    "altitude": ("policy", "", "Correct fitted altitude deficit"),
    "period": ("policy", "", "Correct fitted period deficit"),
    "ground_track": ("policy", "", "Correct fitted ascending-node longitude drift"),
    "local_solar_time": (
        "policy",
        "target_h gain_m_s_per_h",
        "Reduce local solar time error of the osculating ascending node",
    ),
    "science_sequence": ("phases", "phases", "Advance bounded commissioning, transit, observation and routine modes"),
    "minimum_propellant": ("objective", "tolerance_km budget", "Least propellant subject to an altitude floor"),
    "weighted_maintenance": ("objective", "tolerance_km budget fuel_weight", "Trade propellant against altitude error"),
}
FEEDBACK = {k for k, (level, _, _) in LIBRARY.items() if level in ("policy", "phases", "objective")} - {
    "fixed_schedule"
}


def _identifier(value):
    if not isinstance(value, str) or not re.fullmatch(r"[a-zA-Z][a-zA-Z0-9_-]{0,63}", value):
        raise ValueError("Expected a plain policy identifier")
    return value


def _integer(value, low=0, high=86400):
    if type(value) is not int or not low <= value <= high:
        raise ValueError("Integer policy parameter outside its domain")
    return value


def _range(value, low, high):
    x = _number(value)
    if not low <= x <= high:
        raise ValueError("Policy parameter outside its physical range")
    return x


def _vector(value):
    if not isinstance(value, list) or len(value) != 6:
        raise ValueError("Provide three position and three velocity components")
    return [_number(x) for x in value]


def _phases(phases):
    if not isinstance(phases, list) or not 1 <= len(phases) <= 12:
        raise ValueError("Declare one to twelve finite mission phases")
    normalized = []
    for p in phases:
        mode = p.get("mode") if isinstance(p, dict) else None
        if mode not in ("commissioning", "altitude_transition", "observation", "routine"):
            raise ValueError("Unknown mission phase")
        extra = {"observation": " latitude_deg", "altitude_transition": " target_km"}.get(mode, "")
        _fields(p, "mode opportunities" + extra)
        phase = dict(mode=mode, opportunities=_integer(p["opportunities"], 1, 64))
        if mode == "observation":
            limits = p["latitude_deg"]
            if (
                not isinstance(limits, list)
                or len(limits) != 2
                or not -90 <= _number(limits[0]) <= _number(limits[1]) <= 90
            ):
                raise ValueError("Invalid geocentric science latitude interval")
            phase["latitude_deg"] = list(map(float, limits))
        if mode == "altitude_transition":
            phase["target_km"] = _range(p["target_km"], 100, 2000)
        normalized.append(phase)
    return normalized


def _parameters(kind, params):
    _fields(params, LIBRARY[kind][1])
    if kind == "science_sequence":
        return dict(phases=_phases(params["phases"]))
    if kind == "density_change":
        return dict(factor=_range(params["factor"], 0.01, 100))
    if kind in ("measurement_bias", "catalog_discontinuity"):
        return dict(offset_km_km_s=_vector(params["offset_km_km_s"]))
    if kind == "local_solar_time":
        return dict(
            target_h=_range(params["target_h"], 0, 24) % 24, gain_m_s_per_h=_range(params["gain_m_s_per_h"], 1e-9, 1000)
        )
    if LIBRARY[kind][0] == "objective":
        options = dict(tolerance_km=_range(params["tolerance_km"], 0, 100), budget=_integer(params["budget"], 1, 10001))
        if kind == "weighted_maintenance":
            options["fuel_weight"] = _range(params["fuel_weight"], 0, 1)
        return options
    return {}


def _navigation(nav, step):
    _fields(nav, "source estimator cadence_s latency_s max_age_s drop_s bias_km_km_s internal_density_factor reference")
    if nav["source"] != "simulated_gnss" or nav["estimator"] not in ("sample_hold", "onp_prediction"):
        raise ValueError("Expected simulated GNSS with a reviewed navigation estimator")
    if not isinstance(nav["drop_s"], list) or len(nav["drop_s"]) > 128:
        raise ValueError("Use a bounded list of dropped acquisition epochs")
    cadence = _integer(nav["cadence_s"], 1, 600)
    if cadence % step or 600 % cadence:
        raise ValueError("Align acquisition cadence to ONP and the 600 s feature grid")
    drops = sorted({_integer(x, 0, 2592000) for x in nav["drop_s"]})
    if any(t % cadence for t in drops):
        raise ValueError("Dropped epoch must be an acquisition")
    return dict(
        source=nav["source"],
        estimator=nav["estimator"],
        cadence_s=cadence,
        latency_s=_integer(nav["latency_s"]),
        max_age_s=_integer(nav["max_age_s"]),
        drop_s=drops,
        bias_km_km_s=_vector(nav["bias_km_km_s"]),
        internal_density_factor=_range(nav["internal_density_factor"], 0.01, 100),
        reference=_identifier(nav["reference"]),
    )


def _vehicle(vehicle):
    _fields(
        vehicle,
        "mass_kg isp_s propellant_kg available_w pulse_w temperature_k limit_k heating_k_per_pulse serviceable max_pulses",
    )
    v = {k: _number(x) for k, x in vehicle.items() if k not in ("serviceable", "max_pulses")}
    if (
        type(vehicle["serviceable"]) is not bool
        or min(v.values()) < 0
        or min(v["temperature_k"], v["isp_s"], v["mass_kg"], v["limit_k"]) <= 0
        or v["propellant_kg"] >= v["mass_kg"]
    ):
        raise ValueError("Invalid resource limits or vehicle mass")
    return dict(v, serviceable=vehicle["serviceable"], max_pulses=_integer(vehicle["max_pulses"], 0, 10000))


def compile_study(request, data):
    """Return a stable physical identity per distinct model, independent of study weight and alias."""
    _fields(request, "schema plan models navigation vehicles")
    if request["schema"] != SCHEMA:
        raise ValueError("Unknown policy study version")
    plan = request["plan"]
    if not isinstance(plan, dict) or not isinstance(plan.get("behavior"), dict):
        raise ValueError("Declare a behavior plan")
    times = _schedule({k: v for k, v in plan.items() if k != "behavior"}, data)
    if "behavior" not in plan or "uncertainty" in plan["behavior"]:
        raise ValueError("Declare a deterministic behavior grid for each conditional model")
    validate_rules(plan, data, multiple=True)
    if any(t != int(t) for t in [data["cutoff_s"], *times]):
        raise ValueError("Declare integer-second issue and forecast clocks")
    if data["problem"]["inertial_frame"] != "EME2000":
        raise ValueError("Require EME2000 tracking for these onboard models")
    if plan["behavior"]["max_pulses"] > 10000 or times[-1] - data["cutoff_s"] > 86400:
        raise ValueError("Use at most 10000 pulses and one forecast day")
    if not isinstance(request["models"], list) or not 2 <= len(request["models"]) <= 32:
        raise ValueError("Declare 2 to 32 hypotheses")
    for field in ("navigation", "vehicles"):
        if not isinstance(request[field], dict) or len(request[field]) > 32:
            raise ValueError("Expected bounded context declarations")
    navs = {_identifier(k): _navigation(v, data["problem"]["step_s"]) for k, v in request["navigation"].items()}
    vehicles = {_identifier(k): _vehicle(v) for k, v in request["vehicles"].items()}
    known, issues, aliases = {}, [], set()
    for entry in request["models"]:
        _fields(entry, "id mechanism parameters navigation vehicle study_weight")
        label = _identifier(entry["id"])
        kind = _identifier(entry["mechanism"])
        if label in aliases:
            raise ValueError("Duplicate hypothesis ID")
        aliases.add(label)
        weight = _range(entry["study_weight"], 0, 1e6)
        if kind not in LIBRARY:
            issues.append(dict(id=label, status="capability_gap", mechanism=kind))
            continue
        level, _, forecast = LIBRARY[kind]
        params = _parameters(kind, entry["parameters"])
        needed = []
        contexts = {}
        for field, table, required in (
            ("navigation", navs, kind in FEEDBACK),
            ("vehicle", vehicles, level == "objective"),
        ):
            key = entry[field]
            if key is not None:
                _identifier(key)
            if required and key not in table:
                needed.append(field)
            elif field == "vehicle" and key is not None and level in ("policy", "event", "phases"):
                if key not in table:
                    needed.append(field)
                else:
                    contexts[field] = table[key]
            elif not required and key is not None:
                raise ValueError(f"Unused {field} binding for {kind}")
            else:
                contexts[field] = table.get(key)
        if needed:
            issues.append(dict(id=label, status="missing_context", required=needed))
            continue
        binding = dict(mechanism=kind, parameters=params, **contexts)
        identity = canonical_digest(binding)
        model = known.setdefault(
            identity,
            dict(
                schema=DECLARATION,
                id=identity,
                **binding,
                aliases=[],
                claim_level=level,
                forecast_rule=forecast,
                required_context=[k for k, v in contexts.items() if v is not None],
                regime="Inclined Earth orbit, period 4000 to 8000 s, Cartesian EME2000",
                nuisance_assumptions="Shared discovery fit and measurement covariance. Fixed policy and navigation settings.",
                expected_observations="Ordered Cartesian km and km/s at both reserved windows",
                contradiction=dict(min_upper_tail=plan["min_upper_tail"], test="joint innovation in each window"),
                failures=["missing_context", "insufficient_history", "policy_execution", "incomplete_search"],
            ),
        )
        model["aliases"].append(dict(id=label, study_weight=weight))
    for m in known.values():
        m["aliases"].sort(key=lambda a: a["id"])
    return dict(
        plan=deepcopy(plan),
        times_s=times,
        models=[known[k] for k in sorted(known)],
        issues=sorted(issues, key=lambda a: a["id"]),
    )
