"""Disjoint uncertainty calibration and forecast verification.

This module is the evidence boundary around the maintained covariance and
forecast owners.  It does not propagate a state, fit an orbit, or turn a
sequence of timestamps into independent evidence.  Calibration is performed
on named development units and evaluated on a disjoint set of named units.

The input covariance describes the complete error distribution being checked
for a unit.  If a reference trajectory has uncertainty, callers supply its
covariance and the estimate/reference cross covariance; this module forms the
effective error covariance with the same formula as the existing
forecast-verification owner.  The treatment of reference dependence stays
explicit and a source cannot be counted twice.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
from scipy.stats import binom, chi2

from .covariance import validate_covariance
from .covariance_calibration import apply_scale_profile, assess_covariance, fit_scale_profile

UNCERTAINTY_VERIFICATION_SCHEMA_VERSION = "oel.uncertainty_verification.v1"
_DEFAULT_PROBABILITIES = (0.5, 0.9, 0.95, 0.99)


def _canonical(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return _canonical(value.tolist())
    if isinstance(value, (np.integer, np.floating, np.bool_)):
        return value.item()
    if isinstance(value, Mapping):
        return {str(key): _canonical(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_canonical(item) for item in value]
    if isinstance(value, float) and not np.isfinite(value):
        raise ValueError("uncertainty packets cannot contain non-finite values")
    return value


def _digest(value: Any) -> str:
    payload = json.dumps(_canonical(value), sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    return hashlib.sha256(payload).hexdigest()


def _ids(values: Sequence[Any], *, name: str, allow_empty: bool = False) -> list[str]:
    if isinstance(values, (str, bytes)):
        raise ValueError(f"{name} must be a sequence of independent unit IDs")
    raw = list(values)
    if not allow_empty and not raw:
        raise ValueError(f"{name} must contain distinct non-empty IDs")
    if any(value is None or isinstance(value, (bool, np.bool_)) for value in raw):
        raise ValueError(f"{name} must contain distinct non-empty IDs")
    result = [str(value) for value in raw]
    if any(not value.strip() for value in result) or len(set(result)) != len(result):
        raise ValueError(f"{name} must contain distinct non-empty IDs")
    return result


def validate_independent_split(
    development_ids: Sequence[Any],
    verification_ids: Sequence[Any],
    *,
    minimum_development_members: int = 20,
    allow_empty_verification: bool = False,
) -> dict[str, Any]:
    """Validate a calibration split without inspecting numerical observations."""

    development = _ids(development_ids, name="development_ids")
    verification = _ids(verification_ids, name="verification_ids", allow_empty=allow_empty_verification)
    if type(minimum_development_members) is not int or minimum_development_members < 2:
        raise ValueError("minimum_development_members must be an integer >= 2")
    overlap = sorted(set(development) & set(verification))
    if overlap:
        raise ValueError(f"development and verification units overlap: {overlap}")
    if len(development) < minimum_development_members:
        raise ValueError(f"at least {minimum_development_members} independent development units are required")
    return {
        "development_ids": development,
        "verification_ids": verification,
        "development_count": len(development),
        "verification_count": len(verification),
        "independent_unit": "named arc or trial, never an adjacent timestamp",
    }


def _arrays(errors: Any, covariances: Any) -> tuple[np.ndarray, np.ndarray]:
    error = np.asarray(errors, dtype=float)
    covariance = np.asarray(covariances, dtype=float)
    if error.ndim != 2 or error.shape[0] < 1 or error.shape[1] < 1 or not np.all(np.isfinite(error)):
        raise ValueError("errors must be a finite non-empty (independent unit, dimension) array")
    if covariance.shape != (len(error), error.shape[1], error.shape[1]) or not np.all(np.isfinite(covariance)):
        raise ValueError("covariances must match errors as (unit, dimension, dimension)")
    for index, matrix in enumerate(covariance):
        validate_covariance(matrix, error.shape[1], name=f"covariance[{index}]")
        try:
            np.linalg.cholesky(matrix)
        except np.linalg.LinAlgError as exc:
            raise ValueError("uncertainty verification requires positive-definite covariances") from exc
    return error, covariance


def _probabilities(values: Sequence[float]) -> tuple[float, ...]:
    result = tuple(float(value) for value in values)
    if not result or len(set(result)) != len(result) or any(not 0.0 < value < 1.0 for value in result):
        raise ValueError("probabilities must be distinct values in (0, 1)")
    return result


def _coverage_acceptance(
    probabilities: Sequence[float], *, members: int, alpha: float, family_test_count: int, dimension: int
) -> list[dict[str, Any]]:
    """Freeze the count bands used by ``assess_covariance`` for a policy."""

    test_alpha = alpha / (family_test_count * (1 + len(probabilities) + dimension))
    return [
        {
            "probability": float(probability),
            "members": int(members),
            "count_range": [
                float(binom.ppf(test_alpha / 2, members, probability)),
                float(binom.ppf(1 - test_alpha / 2, members, probability)),
            ],
            "alpha_per_test": float(test_alpha),
        }
        for probability in probabilities
    ]


def _width_check(intervals: Mapping[str, Any], maximum_interval_width: float | None) -> dict[str, Any]:
    observed = max(
        float(np.max(np.asarray(values["per_unit"], dtype=float))) for values in intervals["widths"].values()
    )
    if maximum_interval_width is None:
        return {
            "declared": False,
            "passed": None,
            "observed_max": observed,
            "maximum": None,
            "note": "No useful-width limit was declared; coverage alone is not a qualification.",
        }
    limit = float(maximum_interval_width)
    if not np.isfinite(limit) or limit <= 0.0:
        raise ValueError("maximum_interval_width must be a finite positive scalar")
    return {
        "declared": True,
        "passed": bool(observed <= limit),
        "observed_max": observed,
        "maximum": limit,
        "note": "Maximum is applied to every reported coordinate width at every declared level.",
    }


def _calibration_payload(packet: Mapping[str, Any]) -> dict[str, Any]:
    return {
        key: value
        for key, value in packet.items()
        if key not in {"calibration_sha256", "packet_sha256", "status", "verification", "verification_input"}
    }


def interval_widths(covariances: Any, *, probabilities: Sequence[float] = _DEFAULT_PROBABILITIES) -> dict[str, Any]:
    """Return per-coordinate two-sided ellipsoidal widths and their summaries."""

    covariance = np.asarray(covariances, dtype=float)
    if covariance.ndim != 3 or covariance.shape[0] < 1 or covariance.shape[1] != covariance.shape[2]:
        raise ValueError("covariances must be a non-empty square covariance stack")
    for index, matrix in enumerate(covariance):
        validate_covariance(matrix, covariance.shape[1], name=f"covariance[{index}]")
    levels = _probabilities(probabilities)
    widths = {}
    for probability in levels:
        radius = np.sqrt(chi2.ppf(probability, covariance.shape[1]) * np.diagonal(covariance, axis1=1, axis2=2))
        values = 2.0 * radius
        widths[str(probability)] = {
            "per_unit": values.tolist(),
            "mean": values.mean(axis=0).tolist(),
            "median": np.median(values, axis=0).tolist(),
            "units": "declared covariance coordinate units",
        }
    return {"probabilities": list(levels), "dimension": covariance.shape[1], "widths": widths}


def _summary(
    errors: np.ndarray,
    covariances: np.ndarray,
    *,
    unit_ids: Sequence[str],
    probabilities: Sequence[float],
    alpha: float,
    family_test_count: int,
    minimum_members: int,
    development_ids: Sequence[str] = (),
    maximum_interval_width: float | None = None,
    reference_uncertainty_included: bool = False,
) -> dict[str, Any]:
    assessment = assess_covariance(
        errors,
        covariances,
        trial_ids=unit_ids,
        development_ids=development_ids,
        probabilities=probabilities,
        alpha=alpha,
        family_test_count=family_test_count,
        minimum_members=minimum_members,
    )
    # The effective covariance is formed before applying the frozen profile,
    # so pass-through to assess_covariance would double count the reference.
    # Preserve the provenance bit explicitly instead.
    assessment["reference_uncertainty_included"] = bool(reference_uncertainty_included)
    intervals = interval_widths(covariances, probabilities=probabilities)
    return {
        "assessment": assessment,
        "predictive_score": {
            "mean_negative_log_likelihood": assessment["mean_negative_log_likelihood"],
            "law": "Gaussian",
            "scope": "held-out units at the declared envelope and horizon",
        },
        "intervals": intervals,
        "width_check": _width_check(intervals, maximum_interval_width),
        "error_mean": errors.mean(axis=0).tolist(),
        "error_rms": np.sqrt(np.mean(errors * errors, axis=0)).tolist(),
        "unit_ids": list(unit_ids),
        "independent_unit_count": len(unit_ids),
    }


def _effective_covariances(
    covariances: np.ndarray,
    reference_covariances: Any | None,
    cross_covariances: Any | None,
) -> np.ndarray:
    if reference_covariances is None and cross_covariances is None:
        return covariances
    if reference_covariances is None or cross_covariances is None:
        raise ValueError("reference covariance and estimate/reference cross covariance must be supplied together")
    reference = np.asarray(reference_covariances, dtype=float)
    cross = np.asarray(cross_covariances, dtype=float)
    if reference.shape != covariances.shape or cross.shape != covariances.shape:
        raise ValueError("reference and cross covariance stacks must match covariances")
    effective = covariances + reference - cross - np.swapaxes(cross, -1, -2)
    for index, (estimate, ref, cross_block, matrix) in enumerate(
        zip(covariances, reference, cross, effective, strict=True)
    ):
        validate_covariance(
            np.block([[estimate, cross_block], [cross_block.T, ref]]),
            2 * estimate.shape[0],
            name=f"joint reference covariance[{index}]",
        )
        validate_covariance(matrix, estimate.shape[0], name=f"effective covariance[{index}]")
    return effective


def calibrate_uncertainty_profile(
    errors: Any,
    covariances: Any,
    *,
    unit_ids: Sequence[Any],
    development_ids: Sequence[Any],
    envelope: Mapping[str, Any],
    probabilities: Sequence[float] = _DEFAULT_PROBABILITIES,
    alpha: float = 0.01,
    family_test_count: int = 1,
    minimum_verification_members: int = 100,
    maximum_interval_width: float | None = None,
    reference_covariances: Any | None = None,
    estimate_reference_cross_covariances: Any | None = None,
    source_digest: str | None = None,
    model_digest: str | None = None,
) -> dict[str, Any]:
    """Fit a bounded covariance scale on development units and verify it later.

    ``unit_ids`` identify independent arcs or trials.  Adjacent samples from a
    single arc must be reduced to one unit before calling this function.
    ``envelope`` is mandatory and records the regime to which the fitted scale
    applies.  The verification set is every supplied unit outside the explicit
    development set.
    """

    error, covariance = _arrays(errors, covariances)
    ids = _ids(unit_ids, name="unit_ids")
    if len(ids) != len(error):
        raise ValueError("one unit ID is required per error row")
    development = _ids(development_ids, name="development_ids")
    if not isinstance(envelope, Mapping) or not envelope:
        raise ValueError("a non-empty calibration envelope is required")
    if set(development) - set(ids):
        raise ValueError("development_ids must be present in unit_ids")
    verification = [value for value in ids if value not in set(development)]
    validate_independent_split(
        development,
        verification,
        minimum_development_members=20,
        allow_empty_verification=True,
    )
    levels = _probabilities(probabilities)
    if not 0.0 < float(alpha) < 1.0 or type(family_test_count) is not int or family_test_count < 1:
        raise ValueError("invalid alpha or family_test_count")
    if type(minimum_verification_members) is not int or minimum_verification_members < 2:
        raise ValueError("minimum_verification_members must be an integer >= 2")
    if maximum_interval_width is not None:
        maximum_interval_width = float(maximum_interval_width)
        if not np.isfinite(maximum_interval_width) or maximum_interval_width <= 0.0:
            raise ValueError("maximum_interval_width must be a finite positive scalar")
    effective = _effective_covariances(covariance, reference_covariances, estimate_reference_cross_covariances)
    dev_indices = [ids.index(value) for value in development]
    verification_indices = [ids.index(value) for value in verification]
    profile = fit_scale_profile(
        error[dev_indices],
        effective[dev_indices],
        development_ids=development,
        envelope=dict(envelope),
    )
    packet: dict[str, Any] = {
        "schema": UNCERTAINTY_VERIFICATION_SCHEMA_VERSION,
        "status": "calibrated_unqualified_until_verification",
        "method": "development_mean_nees_scale",
        "envelope": dict(envelope),
        "covariance_semantics": "complete_error_covariance",
        "reference_uncertainty_supplied": reference_covariances is not None,
        "profile": profile,
        "source_digest": source_digest,
        "model_digest": model_digest,
        "split": {"development_ids": development, "verification_ids": verification},
        "policy": {
            "probabilities": list(levels),
            "alpha": float(alpha),
            "family_test_count": family_test_count,
            "minimum_verification_members": minimum_verification_members,
            "maximum_interval_width": maximum_interval_width,
            "coverage_acceptance_at_minimum": _coverage_acceptance(
                levels,
                members=minimum_verification_members,
                alpha=float(alpha),
                family_test_count=family_test_count,
                dimension=error.shape[1],
            ),
        },
    }
    packet["calibration_sha256"] = _digest(_calibration_payload(packet))
    if verification_indices:
        packet["verification"] = verify_uncertainty_profile(
            packet,
            error[verification_indices],
            covariance[verification_indices],
            unit_ids=verification,
            envelope=envelope,
            probabilities=levels,
            alpha=alpha,
            family_test_count=family_test_count,
            minimum_members=minimum_verification_members,
            maximum_interval_width=maximum_interval_width,
            reference_covariances=None
            if reference_covariances is None
            else np.asarray(reference_covariances)[verification_indices],
            estimate_reference_cross_covariances=None
            if estimate_reference_cross_covariances is None
            else np.asarray(estimate_reference_cross_covariances)[verification_indices],
        )
    else:
        packet["verification"] = {"status": "unavailable_no_verification_units"}
    packet["verification_input"] = {
        "errors": error[verification_indices].tolist(),
        "covariances": covariance[verification_indices].tolist(),
        "unit_ids": verification,
        "reference_covariances": None
        if reference_covariances is None
        else np.asarray(reference_covariances)[verification_indices].tolist(),
        "estimate_reference_cross_covariances": None
        if estimate_reference_cross_covariances is None
        else np.asarray(estimate_reference_cross_covariances)[verification_indices].tolist(),
    }
    packet["status"] = packet["verification"]["status"]
    packet["packet_sha256"] = _digest(packet)
    return packet


def verify_uncertainty_profile(
    packet: Mapping[str, Any],
    errors: Any,
    covariances: Any,
    *,
    unit_ids: Sequence[Any],
    envelope: Mapping[str, Any],
    probabilities: Sequence[float] | None = None,
    alpha: float | None = None,
    family_test_count: int | None = None,
    minimum_members: int | None = None,
    maximum_interval_width: float | None = None,
    reference_covariances: Any | None = None,
    estimate_reference_cross_covariances: Any | None = None,
) -> dict[str, Any]:
    """Evaluate a frozen profile on independent units without refitting."""

    if not isinstance(packet, Mapping) or packet.get("schema") != UNCERTAINTY_VERIFICATION_SCHEMA_VERSION:
        raise ValueError("uncertainty calibration packet schema mismatch")
    profile = packet.get("profile")
    if not isinstance(profile, Mapping) or profile.get("sha256") is None:
        raise ValueError("calibration packet has no profile")
    # The nested profile is owned by covariance_calibration and has its own
    # checksum.  The outer packet checksum is checked when a complete packet
    # is supplied, while a caller may pass a selected packet view for replay.
    if _digest({key: value for key, value in profile.items() if key != "sha256"}) != profile.get("sha256"):
        raise ValueError("calibration profile checksum mismatch")
    if _digest(_calibration_payload(packet)) != packet.get("calibration_sha256"):
        raise ValueError("calibration packet checksum mismatch")
    policy = packet.get("policy")
    if not isinstance(policy, Mapping):
        raise ValueError("calibration packet has no frozen verification policy")
    expected_levels = _probabilities(policy.get("probabilities", _DEFAULT_PROBABILITIES))
    levels = expected_levels if probabilities is None else _probabilities(probabilities)
    if levels != expected_levels:
        raise ValueError("verification probabilities do not match the frozen calibration policy")
    expected_alpha = float(policy.get("alpha", 0.01))
    alpha = expected_alpha if alpha is None else float(alpha)
    if alpha != expected_alpha:
        raise ValueError("verification alpha does not match the frozen calibration policy")
    expected_family_count = int(policy.get("family_test_count", 1))
    family_test_count = expected_family_count if family_test_count is None else family_test_count
    if family_test_count != expected_family_count:
        raise ValueError("verification family_test_count does not match the frozen calibration policy")
    expected_minimum = int(policy.get("minimum_verification_members", 100))
    minimum_members = expected_minimum if minimum_members is None else minimum_members
    if minimum_members != expected_minimum:
        raise ValueError("verification minimum_members does not match the frozen calibration policy")
    expected_width = policy.get("maximum_interval_width")
    if maximum_interval_width is not None and expected_width is None:
        raise ValueError("verification maximum_interval_width was not declared by calibration")
    if maximum_interval_width is None:
        maximum_interval_width = expected_width
    elif float(maximum_interval_width) != float(expected_width):
        raise ValueError("verification maximum_interval_width does not match the frozen calibration policy")
    if dict(envelope) != dict(profile.get("envelope", {})) or dict(envelope) != dict(packet.get("envelope", {})):
        raise ValueError("calibration envelope mismatch")
    error, covariance = _arrays(errors, covariances)
    ids = _ids(unit_ids, name="unit_ids")
    if len(ids) != len(error):
        raise ValueError("one unit ID is required per error row")
    development = _ids(packet["split"]["development_ids"], name="development_ids")
    if set(ids) & set(development):
        raise ValueError("verification units overlap calibration development")
    effective = _effective_covariances(covariance, reference_covariances, estimate_reference_cross_covariances)
    scaled = apply_scale_profile(profile, effective, trial_ids=ids, envelope=dict(envelope))
    if not 0.0 < float(alpha) < 1.0 or type(family_test_count) is not int or family_test_count < 1:
        raise ValueError("invalid alpha or family_test_count")
    if type(minimum_members) is not int or minimum_members < 2:
        raise ValueError("minimum_members must be an integer >= 2")
    if maximum_interval_width is not None:
        maximum_interval_width = float(maximum_interval_width)
        if not np.isfinite(maximum_interval_width) or maximum_interval_width <= 0.0:
            raise ValueError("maximum_interval_width must be a finite positive scalar")
    summary = _summary(
        error,
        scaled,
        unit_ids=ids,
        probabilities=levels,
        alpha=alpha,
        family_test_count=family_test_count,
        minimum_members=minimum_members,
        development_ids=development,
        maximum_interval_width=maximum_interval_width,
        reference_uncertainty_included=reference_covariances is not None,
    )
    assessment = summary["assessment"]
    width = summary["width_check"]
    status = "verified_consistent" if assessment["passed"] and width["passed"] is not False else "verified_inconsistent"
    if len(ids) < minimum_members:
        status = "descriptive_insufficient_independent_units"
    elif not width["declared"]:
        status = "verified_unqualified_no_width_limit"
    return {
        "schema": UNCERTAINTY_VERIFICATION_SCHEMA_VERSION,
        "status": status,
        "profile_sha256": profile["sha256"],
        "envelope": dict(envelope),
        "unit_ids": ids,
        "summary": summary,
        "qualification_performed": bool(len(ids) >= minimum_members),
        "qualification_ready": bool(
            len(ids) >= minimum_members
            and summary["assessment"]["passed"]
            and summary["width_check"]["declared"]
            and summary["width_check"]["passed"]
        ),
        "coverage_claim": "empirical_only_until_an_adequately_powered_regime_calibration_is_completed",
        "scope": "Gaussian calibration at the declared envelope and horizons; not operational qualification",
        "note": "Independent arcs or trials are the statistical units. Timestamps within one arc are descriptive only.",
    }


def replay_uncertainty_verification(packet: Mapping[str, Any]) -> dict[str, Any]:
    """Recompute a saved verification packet without fitting or propagation."""

    required = {"schema", "calibration_sha256", "packet_sha256", "profile", "verification_input", "envelope"}
    missing = sorted(required - set(packet))
    if missing:
        raise ValueError(f"verification packet missing required fields: {missing}")
    supplied = dict(packet)
    expected = supplied.pop("packet_sha256")
    if _digest(supplied) != expected:
        raise ValueError("verification packet checksum mismatch")
    input_data = packet["verification_input"]
    result = verify_uncertainty_profile(
        packet,
        input_data["errors"],
        input_data["covariances"],
        unit_ids=input_data["unit_ids"],
        envelope=packet["envelope"],
        probabilities=packet.get("policy", {}).get("probabilities", _DEFAULT_PROBABILITIES),
        alpha=packet.get("policy", {}).get("alpha", 0.01),
        family_test_count=packet.get("policy", {}).get("family_test_count", 1),
        minimum_members=packet.get("policy", {}).get("minimum_verification_members", 100),
        maximum_interval_width=packet.get("policy", {}).get("maximum_interval_width"),
        reference_covariances=input_data.get("reference_covariances"),
        estimate_reference_cross_covariances=input_data.get("estimate_reference_cross_covariances"),
    )
    result["replayed_without_fit_or_propagation"] = True
    result["packet_sha256"] = expected
    return result


__all__ = [
    "UNCERTAINTY_VERIFICATION_SCHEMA_VERSION",
    "calibrate_uncertainty_profile",
    "interval_widths",
    "replay_uncertainty_verification",
    "validate_independent_split",
    "verify_uncertainty_profile",
]
