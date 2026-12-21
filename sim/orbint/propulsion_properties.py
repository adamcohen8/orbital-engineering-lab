"""Bounded propulsion and mass-property claims for ORBINT investigations.

The adapter fits a supplied, engine-produced sensitivity design.  It never
creates a second propagator.  A property is released only when the attached
U3 receipt says that the same rows and nuisance model distinguish it, and the
attached U2 packet supplies the covariance used for the fit.
"""

from __future__ import annotations

import hashlib
import json
from typing import Any, Mapping, Sequence

import numpy as np
from scipy.linalg import solve_triangular
from scipy.stats import chi2

from sim.estimation.physical_observability import analyze_physical_observability
from sim.estimation.uncertainty_propagation import (
    score_uncertainty_prediction,
    uncertainty_packet_digest,
    verify_uncertainty_packet,
)
from sim.estimation.weighting import prepare_covariance_whitener

SCHEMA = "oel.orbint.propulsion_properties.v1"
REQUEST_SCHEMA = "oel.orbint.propulsion_properties.request.v1"
U3_RESULT_SCHEMA = "oel.physical_observability.v1"


def _json(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return [_json(x) for x in value.tolist()]
    if isinstance(value, (np.integer, np.floating, np.bool_)):
        return value.item()
    if isinstance(value, Mapping):
        return {str(k): _json(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json(x) for x in value]
    return value


def _digest(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(_json(value), sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()


def _finite_array(value: Any, shape: tuple[int, ...] | None, name: str) -> np.ndarray:
    try:
        result = np.asarray(value, dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must contain finite numeric values") from exc
    if shape is not None and result.shape != shape:
        raise ValueError(f"{name} must have shape {shape}, got {result.shape}")
    if not np.all(np.isfinite(result)):
        raise ValueError(f"{name} must contain finite numeric values")
    return result


def _row_order(rows: Sequence[Mapping[str, Any]]) -> list[str]:
    components = ("x_km", "y_km", "z_km", "vx_km_s", "vy_km_s", "vz_km_s")
    result: list[str] = []
    for row in rows:
        identifier = row.get("measurement_id")
        if not isinstance(identifier, str) or not identifier:
            raise ValueError("Each observation needs a non-empty measurement_id")
        result.extend(f"{identifier}:{component}" for component in components)
    if len(result) != len(set(result)):
        raise ValueError("Observation IDs must be unique")
    return result


def _source_digest(request: Mapping[str, Any], rows: Sequence[Mapping[str, Any]]) -> str:
    """Digest the exact fitted measurements and row mask bound to U3."""

    return _digest(
        {
            "object_id": request.get("object_id"),
            "mass_model": request.get("mass_model"),
            "observations": [dict(row) for row in rows],
            "reference_states": request["reference_states"],
            "design": request["design"],
            "parameter_names": request["parameter_names"],
            "parameter_units": request.get("parameter_units"),
            "parameter_scales": request.get("parameter_scales"),
            "nuisance_names": request.get("nuisance_names"),
            "physical_names": request.get("physical_names"),
            "model": request.get("model"),
            "rank_rtol": request.get("rank_rtol"),
            "fit_through_s": request.get("fit_through_s"),
            "fit_row_ids": request.get("fit_row_ids"),
            "constraints": request.get("constraints", []),
        }
    )


def _validate_request(request: Mapping[str, Any]) -> tuple[list[dict[str, Any]], np.ndarray, np.ndarray, list[str]]:
    if not isinstance(request, Mapping) or request.get("schema") != REQUEST_SCHEMA:
        raise ValueError(f"request schema must be {REQUEST_SCHEMA!r}")
    required = {"observations", "reference_states", "design", "parameter_names", "u2_packet", "u3_request", "u3_result"}
    missing = sorted(required - set(request))
    if missing:
        raise ValueError(f"request is missing required fields: {missing}")
    raw_rows = request["observations"]
    if not isinstance(raw_rows, Sequence) or isinstance(raw_rows, (str, bytes)) or len(raw_rows) < 3:
        raise ValueError("observations must contain at least three rows")
    rows = [dict(row) for row in raw_rows]
    times = []
    observed = []
    for index, row in enumerate(rows):
        if "time_s" not in row or "state" not in row:
            raise ValueError(f"observation {index} needs time_s and state")
        time_s = float(row["time_s"])
        if not np.isfinite(time_s) or (times and time_s <= times[-1]):
            raise ValueError("observation times must be finite and strictly increasing")
        times.append(time_s)
        observed.append(_finite_array(row["state"], (6,), f"observations[{index}].state"))
        if "available_s" in row and float(row["available_s"]) < time_s:
            raise ValueError("observation availability precedes observation time")
    cutoff = float(request["fit_through_s"])
    if not np.isfinite(cutoff) or any(
        not time <= float(row.get("available_s", time)) <= cutoff for row, time in zip(rows, times, strict=True)
    ):
        raise ValueError("Only measurements available by the fit cutoff are permitted")
    observed_array = np.asarray(observed)
    reference = _finite_array(request["reference_states"], observed_array.shape, "reference_states")
    names = request["parameter_names"]
    if not isinstance(names, Sequence) or isinstance(names, (str, bytes)) or not names or len(set(names)) != len(names):
        raise ValueError("parameter_names must be unique")
    if any(not isinstance(name, str) or not name for name in names):
        raise ValueError("parameter_names must contain non-empty strings")
    units = request.get("parameter_units")
    if not isinstance(units, list) or len(units) != len(names):
        raise ValueError("Declare the native units of each parameter")
    required_units = {"integrated_dv_y_km_s": "km/s", "mass_scale": "1", "thrust_scale": "1", "bias_x_km": "km"}
    if any(required_units.get(name, unit) != unit for name, unit in zip(names, units, strict=True)):
        raise ValueError("Incorrect units for propulsion parameters")
    _finite_array(request["design"], (observed_array.size, len(names)), "design")
    fit_row_ids = request.get("fit_row_ids")
    row_ids = _row_order(rows)
    if fit_row_ids is not None and list(fit_row_ids) != row_ids:
        raise ValueError("fit_row_ids must exactly match the observation row mask")
    return rows, observed_array, reference, list(names)


def _validate_mass_model(request: Mapping[str, Any]) -> dict[str, Any]:
    model = request.get("mass_model")
    if model is None:
        return {"status": "unbound", "reason": "mass_model was not supplied"}
    if not isinstance(model, Mapping):
        raise ValueError("mass_model must be an object")
    required = {"owner", "initial_mass_kg", "force_N"}
    if not required <= set(model):
        raise ValueError("mass_model needs owner, initial_mass_kg and force_N")
    mass = float(model["initial_mass_kg"])
    force = float(model["force_N"])
    if not np.isfinite(mass) or mass <= 0.0 or not np.isfinite(force) or force <= 0.0:
        raise ValueError("mass_model mass and force must be positive finite values")
    if model["owner"] != "sim.dynamics.orbit.accelerations.OrbitContext":
        raise ValueError("mass_model must identify the OEL OrbitContext owner")
    try:
        from sim.dynamics.orbit.accelerations import OrbitContext

        owner = f"{OrbitContext.__module__}.{OrbitContext.__qualname__}"
        context = OrbitContext(float(model.get("mu_km3_s2", 398600.4418)), mass)
    except (TypeError, ValueError) as exc:
        raise ValueError("mass_model could not be instantiated by the OEL OrbitContext owner") from exc
    if owner != model["owner"] or not np.isclose(float(context.mass_kg), mass, rtol=0.0, atol=0.0):
        raise ValueError("mass_model does not bind the OEL OrbitContext implementation")
    expected = force / (mass * 1000.0)
    supplied = float(model.get("specific_acceleration_km_s2", expected))
    if not np.isclose(supplied, expected, rtol=1.0e-10, atol=1.0e-15):
        raise ValueError("mass_model specific acceleration does not equal force divided by mass")
    return {
        "status": "verified",
        "owner": model["owner"],
        "initial_mass_kg": mass,
        "force_N": force,
        "specific_acceleration_km_s2": expected,
    }


def _validate_bindings(request: Mapping[str, Any], rows: list[dict[str, Any]], names: list[str]) -> dict[str, Any]:
    order = _row_order(rows)
    packet = request["u2_packet"]
    try:
        if not verify_uncertainty_packet(packet):
            raise ValueError("U2 digest mismatch")
    except (TypeError, ValueError) as exc:
        raise ValueError(f"u2_packet failed validation: {exc}") from exc
    metadata = packet.get("metadata") or {}
    if metadata.get("order") != order:
        raise ValueError("U2 order does not exactly match propulsion observations")
    if metadata.get("units") != (["km"] * 3 + ["km/s"] * 3) * len(rows):
        raise ValueError("U2 units must match Cartesian position and velocity rows")
    forecast = packet.get("forecast") or {}
    covariance = _finite_array(forecast.get("covariance"), (len(order), len(order)), "U2 forecast covariance")
    if np.min(np.linalg.eigvalsh(0.5 * (covariance + covariance.T))) < -1.0e-10:
        raise ValueError("U2 covariance must be positive semidefinite")

    u3_request = request["u3_request"]
    if not isinstance(u3_request, Mapping):
        raise ValueError("u3_request must be an object")
    u3_request = dict(u3_request)
    if u3_request.get("row_ids") != order:
        raise ValueError("U3 row_ids do not exactly match propulsion observations")
    if u3_request.get("parameter_names") != names:
        raise ValueError("U3 parameter_names do not exactly match propulsion design")
    for field in ("parameter_units", "parameter_scales", "nuisance_names", "physical_names", "model", "rank_rtol"):
        if u3_request.get(field) != request.get(field):
            raise ValueError(f"U3 {field} does not exactly match propulsion request")
    if u3_request.get("design") != request["design"]:
        raise ValueError("U3 design does not exactly match propulsion design")
    if u3_request.get("u2_packet") != packet:
        raise ValueError("U3 must bind the same U2 packet")
    if u3_request.get("constraints", []) != request.get("constraints", []):
        raise ValueError("U3 constraints do not exactly match propulsion constraints")
    if u3_request.get("source_digest") != _source_digest(request, rows):
        raise ValueError("U3 source_digest does not bind the fitted measurements and row mask")
    u3_result = request["u3_result"]
    if not isinstance(u3_result, Mapping):
        raise ValueError("u3_result must be an object")
    if u3_result.get("schema") != U3_RESULT_SCHEMA or u3_result.get("request_digest") != _digest(u3_request):
        raise ValueError("U3 result is not bound to the supplied request")
    if u3_result.get("row_ids") != order or u3_result.get("parameter_names") != names:
        raise ValueError("U3 receipt identity does not match propulsion observations")
    # Re-run the local U3 owner so a copied result cannot silently change the claim gate.
    recomputed = analyze_physical_observability(u3_request)
    if _digest(recomputed) != _digest(u3_result):
        raise ValueError("U3 result replay digest mismatch")
    return {"order": order, "covariance": covariance, "u3": u3_result, "u3_request": u3_request}


def _solve(residual, design, binding):
    """Use the same native U2 covariance, column scales and rank cutoff as U3."""
    covariance = binding["covariance"]
    factor = prepare_covariance_whitener(covariance, dimension=len(residual))
    scales = np.asarray(binding["u3"]["parameter_scales"])
    z = solve_triangular(factor, residual, lower=True)
    matrix = solve_triangular(factor, design, lower=True) * scales
    u, singular, vt = np.linalg.svd(matrix, full_matrices=False)
    rank = binding["u3"]["data_only"]["rank"]
    if rank >= len(z):
        raise ValueError("Need redundant observations to check the propulsion fit")
    inverse = scales[:, None] * vt[:rank].T / singular[:rank]
    covariance_parameters = inverse @ inverse.T
    estimate = inverse @ (u[:, :rank].T @ z)
    fit_residual = residual - design @ estimate
    score = score_uncertainty_prediction(
        fit_residual,
        covariance,
        sample_ids=binding["order"],
        arc_id="propulsion-fit",
    )
    score["residual_dof"] = len(z) - rank
    score["fit_upper_tail"] = float(chi2.sf(score["joint_nis"], len(z) - rank))
    return estimate, covariance_parameters, score


def infer_propulsion(request: Mapping[str, Any]) -> dict[str, Any]:
    """Estimate supported integrated propulsion changes and return gated claims."""
    rows, observed, reference, names = _validate_request(request)
    mass_model = _validate_mass_model(request)
    binding = _validate_bindings(request, rows, names)
    design = _finite_array(request["design"], (observed.size, len(names)), "design")
    residual = (observed - reference).reshape(-1)
    estimate, parameter_covariance, fit_score = _solve(residual, design, binding)
    u3_data = binding["u3"]["data_only"]
    supported = set(u3_data.get("individually_supported_parameters", []))
    if fit_score["fit_upper_tail"] < 0.001:
        supported.clear()
    combinations = u3_data.get("observable_combinations", [])
    requested = request.get("claims", [])
    claims = []
    for claim in requested:
        if not isinstance(claim, Mapping) or not isinstance(claim.get("parameter_names"), Sequence):
            raise ValueError("Each claim needs parameter_names")
        claim_names = list(claim["parameter_names"])
        if not claim_names or any(name not in names for name in claim_names):
            raise ValueError("Each claim must name at least one known parameter")
        ok = all(name in supported for name in claim_names)
        claims.append(
            {
                "id": claim.get("id"),
                "parameter_names": claim_names,
                "supported": ok,
                "status": "released" if ok else "withheld",
                "reason": None if ok else "U3 only supports a combination or the rows do not distinguish this property",
            }
        )
    estimates = []
    integrated_index = names.index("integrated_dv_y_km_s") if "integrated_dv_y_km_s" in names else None
    integrated_supported = integrated_index is not None and names[integrated_index] in supported
    for index, name in enumerate(names):
        if name in supported:
            estimates.append(
                {
                    "parameter": name,
                    "estimate": float(estimate[index]),
                    "sigma": float(np.sqrt(max(parameter_covariance[index, index], 0.0))),
                    "unit": (request.get("parameter_units") or ["1"] * len(names))[index],
                }
            )
        else:
            estimates.append(
                {
                    "parameter": name,
                    "estimate": None,
                    "sigma": None,
                    "unit": None,
                    "withheld": True,
                    "reason": "The design or postfit residuals do not support an individual estimate",
                }
            )
    packet_digest = uncertainty_packet_digest(request["u2_packet"])
    result = {
        "schema": SCHEMA,
        "request_digest": _digest(request),
        "u2_digest": packet_digest,
        "u3_result_digest": _digest(binding["u3"]),
        "u3_request_digest": binding["u3"].get("request_digest"),
        "row_ids": binding["order"],
        "fit_through_s": float(request["fit_through_s"]),
        "mass_model": mass_model,
        "fit_integrated_delta_v_km_s": (
            float(estimate[integrated_index]) if integrated_supported and integrated_index is not None else None
        ),
        "fit_integrated_delta_v_status": "released" if integrated_supported else "withheld",
        "estimates": estimates,
        "claims": claims,
        "observable_combinations": combinations,
        "fit_score": fit_score,
        "postfit_whitened_rms": float(np.sqrt(fit_score["joint_nis"] / len(residual))),
        "mass_thrust_separate": all(name in supported for name in ("mass_scale", "thrust_scale")),
        "mass_thrust_conclusion": "Conditional on supplied design"
        if {"mass_scale", "thrust_scale"} <= supported
        else "Separate estimates withheld",
        "navigation_alternative": "open",
        "intent_established": False,
        "physical_accuracy_established": False,
    }
    result["sha256"] = _digest(result)
    return _json(result)


def verify_propulsion(request: Mapping[str, Any], receipt: Mapping[str, Any], *, expected_sha256: str) -> bool:
    """Replay the exact U2/U3-bound fit and reject altered row masks or claims."""
    if not isinstance(receipt, Mapping) or receipt.get("schema") != SCHEMA or receipt.get("sha256") != expected_sha256:
        raise ValueError("propulsion receipt digest mismatch")
    body = {key: value for key, value in receipt.items() if key != "sha256"}
    if _digest(body) != expected_sha256 or infer_propulsion(request)["sha256"] != expected_sha256:
        raise ValueError("propulsion receipt replay mismatch")
    return True


__all__ = ["SCHEMA", "REQUEST_SCHEMA", "infer_propulsion", "verify_propulsion"]
