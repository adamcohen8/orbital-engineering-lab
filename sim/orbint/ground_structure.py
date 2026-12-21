"""Earth-observation orbital structure diagnostics for ORBINT.

The adapter turns an as-supplied Cartesian history into a small, typed
description of three recurring Earth-observation structures.  Repeat
ground-track closure, secular nodal behaviour, and local-solar-time stability
are reported independently.  The module deliberately reuses
``orbital_features`` and the orbital-calculator J2/repeat owners.  It does not
propagate a new trajectory or assign an operator objective.

The result is a descriptive structure fit.  A candidate that is geometrically
compatible with a history is not evidence of a maintenance action or intent.
Any predictive comparison must use a later, independently supplied history
through :func:`compare_ground_structure`.
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict
from numbers import Real
from typing import Any, Mapping

import numpy as np

from sim.estimation.augmented_dynamics import canonical_digest
from sim.orbital_calculator.core import (
    EARTH_RADIUS_KM,
    j2_secular_rates_from_elements,
    repeat_ground_track_approximation,
)

from .delivery import _open, _seal
from .orbital_features import orbital_features

LIBRARY = "oel.orbint.ground_structure_library.v1"
REQUEST = "oel.orbint.ground_structure_request.v1"
FIT = "oel.orbint.ground_structure_fit.v1"
COMPARISON = "oel.orbint.ground_structure_comparison.v1"

ROUTES = {
    "inspect_ground_structure_library": (
        "read",
        "domain system",
        "",
        "List Earth-observation structure families, observables, conventions and qualification gaps.",
    ),
    "fit_ground_structure": (
        "compute",
        "request",
        "",
        "Describe repeat-track, secular nodal and local-solar-time structures from a frozen Cartesian history.",
    ),
    "compare_ground_structure": (
        "compute",
        "fit observations expected_sha256 observations_sha256",
        "",
        "Evaluate the descriptive structure on an independent later history without assigning intent.",
    ),
}

_HISTORY_FIELDS = {
    "schema",
    "epoch_utc",
    "times_s",
    "states",
    "frame",
    "options",
    "frame_context",
    "covariances",
}
_REQUEST_FIELDS = {"schema", "history", "candidate", "min_samples"}
_CANDIDATE_FIELDS = {"repeat_ground_track", "nodal_behavior", "local_solar_time"}


def _number(value: Any, name: str) -> float:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real) or not math.isfinite(float(value)):
        raise ValueError(f"{name} must be a finite number")
    return float(value)


def _text(value: Any, name: str) -> str:
    if not isinstance(value, str) or not value.strip() or value != value.strip():
        raise ValueError(f"{name} must be a non-empty trimmed string")
    return value


def _mapping(value: Any, name: str) -> dict[str, Any]:
    if not isinstance(value, Mapping):
        raise ValueError(f"{name} must be an object")
    return dict(value)


def _strict_json(value: Any, name: str) -> dict[str, Any]:
    try:
        result = json.loads(json.dumps(value, allow_nan=False))
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must contain strict JSON values") from exc
    if not isinstance(result, dict):
        raise ValueError(f"{name} must be an object")
    return result


def _unknown(value: Mapping[str, Any], allowed: set[str], name: str) -> None:
    extra = sorted(set(value) - allowed)
    if extra:
        raise ValueError(f"{name} contains unsupported field(s): {', '.join(extra)}")


def _history(value: Any, *, name: str = "history") -> dict[str, Any]:
    history = _mapping(value, name)
    _unknown(history, _HISTORY_FIELDS, name)
    for key in ("epoch_utc", "times_s", "states"):
        if key not in history:
            raise ValueError(f"{name}.{key} is required")
    if history.get("schema", "oel.orbint.history.v1") not in ("oel.orbint.history.v1", "oel.orbint.ground_history.v1"):
        raise ValueError(f"{name}.schema is unsupported")
    frame = str(history.get("frame", "EME2000")).upper()
    if frame != "EME2000":
        raise ValueError("Ground-structure history requires frame='EME2000'")
    times = np.asarray(history["times_s"], dtype=object)
    states = np.asarray(history["states"], dtype=object)
    if times.ndim != 1 or states.ndim != 2 or states.shape != (times.size, 6):
        raise ValueError("history.states must have shape (len(times_s), 6)")
    if not 3 <= times.size <= 4096:
        raise ValueError("Provide between 3 and 4096 history epochs")
    numeric_times = np.asarray([_number(item, f"{name}.times_s") for item in times], dtype=float)
    if numeric_times[0] < 0 or np.any(np.diff(numeric_times) <= 0):
        raise ValueError("history.times_s must be strictly increasing and non-negative")
    try:
        numeric_states = np.asarray(states, dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError("history.states must contain finite numbers") from exc
    if not np.all(np.isfinite(numeric_states)) or np.any(np.linalg.norm(numeric_states[:, :3], axis=1) <= 0):
        raise ValueError("history.states must contain finite, nonzero positions")
    options = history.get("options", {})
    if not isinstance(options, Mapping):
        raise ValueError("history.options must be an object")
    frame_context = history.get("frame_context", {})
    if not isinstance(frame_context, Mapping):
        raise ValueError("history.frame_context must be an object")
    # Let orbital_features validate its detailed options and frame context.
    normalized = dict(history, frame=frame, times_s=numeric_times.tolist(), states=numeric_states.tolist())
    return _strict_json(normalized, name)


def _candidate(value: Any) -> dict[str, dict[str, Any]]:
    if value is None:
        value = {}
    candidate = _mapping(value, "candidate")
    _unknown(candidate, _CANDIDATE_FIELDS, "candidate")
    out: dict[str, dict[str, Any]] = {}
    repeat = candidate.get("repeat_ground_track", {})
    repeat = _mapping(repeat, "candidate.repeat_ground_track")
    _unknown(repeat, {"max_days", "orbits", "longitude_shift_deg", "tolerance_deg"}, "candidate.repeat_ground_track")
    if "max_days" in repeat and (type(repeat["max_days"]) is not int or not 1 <= repeat["max_days"] <= 366):
        raise ValueError("candidate.repeat_ground_track.max_days must be an integer from 1 to 366")
    if "orbits" in repeat and _number(repeat["orbits"], "candidate.repeat_ground_track.orbits") <= 0:
        raise ValueError("candidate.repeat_ground_track.orbits must be positive")
    if "longitude_shift_deg" in repeat:
        _number(repeat["longitude_shift_deg"], "candidate.repeat_ground_track.longitude_shift_deg")
    if (
        "tolerance_deg" in repeat
        and _number(repeat["tolerance_deg"], "candidate.repeat_ground_track.tolerance_deg") <= 0
    ):
        raise ValueError("candidate.repeat_ground_track.tolerance_deg must be positive")
    out["repeat_ground_track"] = dict(repeat)

    nodal = candidate.get("nodal_behavior", {})
    nodal = _mapping(nodal, "candidate.nodal_behavior")
    _unknown(nodal, {"target_rate_deg_day", "tolerance_deg_day", "model"}, "candidate.nodal_behavior")
    model = nodal.get("model", "j2_secular")
    if model != "j2_secular":
        raise ValueError("candidate.nodal_behavior.model must be 'j2_secular'")
    if "target_rate_deg_day" in nodal:
        _number(nodal["target_rate_deg_day"], "candidate.nodal_behavior.target_rate_deg_day")
    if (
        "tolerance_deg_day" in nodal
        and _number(nodal["tolerance_deg_day"], "candidate.nodal_behavior.tolerance_deg_day") <= 0
    ):
        raise ValueError("candidate.nodal_behavior.tolerance_deg_day must be positive")
    out["nodal_behavior"] = dict(nodal)

    solar = candidate.get("local_solar_time", {})
    solar = _mapping(solar, "candidate.local_solar_time")
    _unknown(solar, {"target_h", "tolerance_h"}, "candidate.local_solar_time")
    if "target_h" in solar:
        target = _number(solar["target_h"], "candidate.local_solar_time.target_h")
        if not 0 <= target < 24:
            raise ValueError("candidate.local_solar_time.target_h must lie in [0, 24)")
    if "tolerance_h" in solar and _number(solar["tolerance_h"], "candidate.local_solar_time.tolerance_h") <= 0:
        raise ValueError("candidate.local_solar_time.tolerance_h must be positive")
    out["local_solar_time"] = dict(solar)
    return out


def library(domain: str = "earth_observation", system: str = "earth") -> dict[str, Any]:
    """Return the public Earth-observation structure catalogue.

    The catalogue contains candidate definitions and conventions only.  It
    contains no measured history and grants no support to any candidate.
    """

    if domain != "earth_observation" or system != "earth":
        return {"schema": LIBRARY, "status": "unsupported", "domain": domain, "system": system}
    return {
        "schema": LIBRARY,
        "status": "available",
        "domain": domain,
        "system": system,
        "frame": "EME2000",
        "center": "Earth",
        "units": {"position": "km", "velocity": "km/s", "angles": "deg", "time": "s"},
        "families": [
            {
                "id": "repeat_ground_track",
                "kind": "geometric_cycle",
                "parameters": ["repeat_days", "repeat_orbits", "longitude_shift_deg"],
                "owner": "sim.orbital_calculator.core.repeat_ground_track_approximation",
            },
            {
                "id": "nodal_behavior",
                "kind": "secular_dynamics",
                "parameters": ["raan_rate_deg_day", "inclination_deg", "eccentricity"],
                "owner": "sim.orbital_calculator.core.j2_secular_rates_from_elements",
            },
            {
                "id": "local_solar_time",
                "kind": "observation_geometry",
                "parameters": ["target_h", "dispersion_h"],
                "owner": "sim.orbint.orbital_features.orbital_features",
            },
        ],
        "conventions": {
            "elements": "osculating Earth-centered two-body elements",
            "ground_track": "geocentric longitude and latitude from the declared frame context",
            "solar_time": "apparent sidereal time with enhanced analytic Sun, unless a supplied frame context says otherwise",
            "nodal_model": "first-order secular J2 rates",
        },
        "gaps": [
            "No external catalog or mission qualification is included",
            "No drag, maneuver or attitude attribution is inferred",
            "Feature uncertainty is propagated only for the core orbital-element subset by orbital_features",
        ],
    }


def _wrapped_hour(value: float) -> float:
    return float((value + 12.0) % 24.0 - 12.0)


def _wrapped_angle(value: float) -> float:
    return float((value + 180.0) % 360.0 - 180.0)


def _circular_mean_hours(values: list[float]) -> tuple[float, float]:
    angles = np.asarray(values, dtype=float) * 2 * math.pi / 24.0
    z = np.mean(np.exp(1j * angles))
    mean = float((math.atan2(z.imag, z.real) * 24.0 / (2 * math.pi)) % 24.0)
    residuals = np.asarray([_wrapped_hour(v - mean) for v in values], dtype=float)
    return mean, float(np.sqrt(np.mean(residuals * residuals)))


def _fit_nodal(features: Mapping[str, Any], candidate: Mapping[str, Any]) -> dict[str, Any]:
    values = features["features"].get("raan_deg", [])
    times = np.asarray(features["times_s"], dtype=float)
    mask = np.asarray([value is not None for value in values], dtype=bool)
    if np.count_nonzero(mask) < 3:
        return {"id": "nodal_behavior", "status": "insufficient_data", "reason": "fewer_than_three_defined_nodes"}
    unwrapped = np.unwrap(np.deg2rad(np.asarray(values, dtype=float)[mask]))
    days = times[mask] / 86400.0
    design = np.column_stack((np.ones(days.size), days))
    intercept, rate_rad_day = np.linalg.lstsq(design, unwrapped, rcond=None)[0]
    rate_deg_day = float(np.rad2deg(rate_rad_day))
    residual = np.rad2deg(unwrapped - design @ np.array([intercept, rate_rad_day]))
    elements = [
        (a, e, inc)
        for a, e, inc in zip(
            features["features"].get("semi_major_axis_km", []),
            features["features"].get("eccentricity", []),
            features["features"].get("inclination_deg", []),
            strict=True,
        )
        if a is not None and e is not None and inc is not None
    ]
    a, e, inc = np.median(np.asarray(elements, dtype=float), axis=0)
    model = j2_secular_rates_from_elements(float(a), float(e), float(inc))
    target = candidate.get("target_rate_deg_day")
    if target is None:
        target = model.raan_rate_deg_day
    tolerance = float(candidate.get("tolerance_deg_day", 0.5))
    return {
        "id": "nodal_behavior",
        "status": "fitted",
        "supported": True,
        "parameters": {
            "estimated_raan_rate_deg_day": rate_deg_day,
            "j2_reference_rate_deg_day": float(model.raan_rate_deg_day),
            "target_rate_deg_day": float(target),
            "rate_residual_deg_day": float(rate_deg_day - target),
            "intercept_raan_deg": float(np.rad2deg(intercept) % 360.0),
            "rms_residual_deg": float(np.sqrt(np.mean(residual * residual))),
            "semi_major_axis_km": float(a),
            "eccentricity": float(e),
            "inclination_deg": float(inc),
        },
        "adequate": abs(rate_deg_day - target) <= tolerance,
        "tolerance_deg_day": tolerance,
        "units": {"rate": "deg/day", "residual": "deg"},
        "assumptions": "Linear RAAN trend and first-order J2 mean-element rates over the supplied arc.",
    }


def _fit_repeat(features: Mapping[str, Any], candidate: Mapping[str, Any]) -> dict[str, Any]:
    altitude = float(features["sample_altitude_km"]["median"])
    max_days = int(candidate.get("max_days", 30))
    result = repeat_ground_track_approximation(altitude, max_days)
    observed = [v for v in features["features"].get("ground_track_repeat_error_deg", []) if v is not None]
    target_orbits = candidate.get("orbits")
    target_shift = candidate.get("longitude_shift_deg", 0.0)
    tolerance = float(candidate.get("tolerance_deg", 1.0))
    if target_orbits is None:
        status = "descriptive_only"
        adequate = None
    elif not observed:
        status = "insufficient_data"
        adequate = None
    else:
        observed_error = float(np.median(observed))
        status = "fitted"
        adequate = abs(observed_error) <= tolerance
    payload = {
        "id": "repeat_ground_track",
        "status": status,
        "supported": bool(observed),
        "parameters": {
            "median_altitude_km": altitude,
            "repeat_days": int(result.repeat_days),
            "repeat_orbits": int(result.repeat_orbits),
            "predicted_closure_error_deg": float(result.ground_track_error_deg),
            "predicted_closure_error_km": float(result.ground_track_error_km),
            "exact_repeat_altitude_km": float(result.exact_repeat_altitude_km),
            "exact_repeat_period_s": float(result.exact_repeat_period_s),
            "target_orbits": target_orbits,
            "target_longitude_shift_deg": float(target_shift),
            "observed_repeat_error_deg": None if not observed else float(np.median(observed)),
        },
        "adequate": adequate,
        "tolerance_deg": tolerance,
        "units": {"altitude": "km", "closure_error": "deg", "period": "s"},
        "assumptions": "Circular spherical-Earth repeat approximation. J2, drag and maneuvers are not fitted.",
        "calculator_receipt": asdict(result),
    }
    return payload


def _fit_solar(features: Mapping[str, Any], candidate: Mapping[str, Any]) -> dict[str, Any]:
    values = [float(v) for v in features["features"].get("local_solar_time_h", []) if v is not None]
    if not values:
        return {"id": "local_solar_time", "status": "insufficient_data", "reason": "no_solar_time_samples"}
    mean, rms = _circular_mean_hours(values)
    target = candidate.get("target_h")
    tolerance = float(candidate.get("tolerance_h", 0.25))
    return {
        "id": "local_solar_time",
        "status": "fitted" if target is not None else "descriptive_only",
        "supported": True,
        "parameters": {
            "mean_h": mean,
            "rms_dispersion_h": rms,
            "target_h": None if target is None else float(target),
            "target_residual_h": None if target is None else _wrapped_hour(mean - float(target)),
            "sample_count": len(values),
        },
        "adequate": None if target is None else abs(_wrapped_hour(mean - float(target))) <= tolerance,
        "tolerance_h": tolerance,
        "units": {"time": "h"},
        "assumptions": "Apparent local solar time from the orbital-features frame and Sun convention.",
    }


def _analyze(request: Mapping[str, Any]) -> dict[str, Any]:
    history = _history(request["history"])
    candidate = _candidate(request.get("candidate"))
    minimum = request.get("min_samples", 3)
    if type(minimum) is not int or not 3 <= minimum <= 4096:
        raise ValueError("min_samples must be an integer from 3 to 4096")
    if len(history["times_s"]) < minimum:
        raise ValueError("history does not satisfy min_samples")
    feature_request = {key: value for key, value in history.items() if key != "schema"}
    repeat = candidate["repeat_ground_track"]
    if "orbits" in repeat:
        options = dict(feature_request.get("options", {}))
        options["repeat_target"] = {
            "orbits": float(repeat["orbits"]),
            "longitude_shift_deg": float(repeat.get("longitude_shift_deg", 0.0)),
        }
        feature_request["options"] = options
    features = orbital_features(feature_request)
    return {
        "history": history,
        "features": features,
        "candidate": candidate,
        "models": [
            _fit_repeat(features, candidate["repeat_ground_track"]),
            _fit_nodal(features, candidate["nodal_behavior"]),
            _fit_solar(features, candidate["local_solar_time"]),
        ],
    }


def fit_ground_structure(request: Mapping[str, Any]) -> dict[str, Any]:
    """Fit descriptive Earth-observation structure candidates to one history."""

    request = _strict_json(request, "request")
    _unknown(request, _REQUEST_FIELDS, "request")
    if request.get("schema") != REQUEST:
        raise ValueError(f"request.schema must be {REQUEST}")
    if "history" not in request:
        raise ValueError("request.history is required")
    result = _analyze(request)
    history = result.pop("history")
    features = result["features"]
    structure = {
        "schema": "oel.orbint.structure_definition.v1",
        "domain": "earth_observation",
        "center": "Earth",
        "frame": history["frame"],
        "epoch_utc": history["epoch_utc"],
        "time_scale": "UTC",
        "units": {"position": "km", "velocity": "km/s", "angles": "deg", "time": "s"},
        "reference_surface": f"spherical Earth radius {EARTH_RADIUS_KM:g} km",
        "independent_parameters": [
            "repeat_days",
            "repeat_orbits",
            "longitude_shift_deg",
            "raan_rate_deg_day",
            "target_local_solar_time_h",
        ],
        "phase_convention": "ascending-node crossing and UTC epoch where available",
        "invariances": ["angle wrapping", "equivalent longitude modulo 360 degrees"],
    }
    data = {
        "schema": FIT,
        "request_schema": REQUEST,
        "structure": structure,
        "source": {
            "history_sha256": canonical_digest(history),
            "feature_sha256": features["digest_sha256"],
            "epoch_utc": history["epoch_utc"],
            "sample_count": len(history["times_s"]),
            "cutoff_s": float(history["times_s"][-1]),
            "time_span_s": float(history["times_s"][-1] - history["times_s"][0]),
        },
        "candidate": result["candidate"],
        "features": features,
        "models": result["models"],
        "status": "issued",
        "intent_established": False,
        "limitations": [
            "The candidates are conditional geometric or secular descriptions.",
            "No model here identifies a maneuver, controller or operator objective.",
            "Predictive support requires an independent later interval and the same declared conventions.",
        ],
    }
    return _seal(data)


def compare_ground_structure(
    fit: Mapping[str, Any],
    observations: Mapping[str, Any],
    expected_sha256: str,
    observations_sha256: str,
) -> dict[str, Any]:
    """Apply an issued descriptive fit to an independent later history."""

    data = _open(fit, FIT, expected_sha256)
    if canonical_digest(observations) != observations_sha256:
        raise ValueError("Changed confirmation history")
    request = {
        "schema": REQUEST,
        "history": observations,
        "candidate": data["candidate"],
        "min_samples": 3,
    }
    later = _analyze(request)
    cutoff = float(data["source"]["cutoff_s"])
    times = np.asarray(observations["times_s"], dtype=float)
    if times[0] <= cutoff:
        raise ValueError("Confirmation history must begin after the discovery cutoff")
    scores = []
    for model in later["models"]:
        prior = next((m for m in data["models"] if m["id"] == model["id"]), None)
        if prior is None or model.get("status") == "insufficient_data":
            scores.append({"id": model["id"], "status": "insufficient_data", "consistent": None})
            continue
        if model["id"] == "nodal_behavior":
            residual = model["parameters"]["estimated_raan_rate_deg_day"] - prior["parameters"]["target_rate_deg_day"]
            tolerance = prior["tolerance_deg_day"]
        elif model["id"] == "local_solar_time":
            residual = _wrapped_hour(model["parameters"]["mean_h"] - prior["parameters"]["mean_h"])
            tolerance = max(prior["tolerance_h"], 3.0 * prior["parameters"]["rms_dispersion_h"])
        else:
            old = prior["parameters"].get("observed_repeat_error_deg")
            new = model["parameters"].get("observed_repeat_error_deg")
            residual = None if old is None or new is None else _wrapped_angle(new - old)
            tolerance = prior["tolerance_deg"]
        scores.append(
            {
                "id": model["id"],
                "status": "scored" if residual is not None else "insufficient_data",
                "residual": residual,
                "tolerance": tolerance,
                "consistent": None if residual is None else abs(residual) <= tolerance,
            }
        )
    return _seal(
        {
            "schema": COMPARISON,
            "status": "complete",
            "scores": scores,
            "fit_sha256": expected_sha256,
            "observations_sha256": observations_sha256,
            "intent_established": False,
            "limitations": "This is a descriptive continuation check. It does not establish a controller or mission objective.",
        }
    )


def dispatch(name: str, args: Mapping[str, Any]) -> dict[str, Any]:
    """Dispatch one registered operation for the ORBINT interface."""

    operations = {
        "inspect_ground_structure_library": library,
        "fit_ground_structure": fit_ground_structure,
        "compare_ground_structure": compare_ground_structure,
    }
    if name not in operations:
        raise ValueError(f"Unknown ground-structure operation {name}")
    return operations[name](**dict(args))


__all__ = [
    "LIBRARY",
    "REQUEST",
    "FIT",
    "COMPARISON",
    "ROUTES",
    "library",
    "fit_ground_structure",
    "compare_ground_structure",
    "dispatch",
]
