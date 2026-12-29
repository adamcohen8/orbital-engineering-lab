"""Independent-arc marginal and simultaneous covariance coverage.

The forecast qualification owner records NEES and physical forecast metrics.
This module owns the narrower question of whether one, two, and three sigma
coverage is realistic.  It keeps marginal coordinate intervals separate from
simultaneous Mahalanobis ellipsoids, reports exact binomial confidence
intervals, and refuses empirical state claims when reference dependence is
unknown.  Inputs are saved error/covariance arrays, so replay does not invoke
an estimator.

The synthetic generator and covariance-scale controls are statistical
diagnostics only.  They are not replacements for OEL dynamics, measurement
models, or independent orbit products.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from functools import lru_cache
from statistics import NormalDist
from typing import Any

import numpy as np
from scipy.stats import beta, binom, chi2

from sim.estimation.covariance import _validate_normalized_covariance, validate_covariance

COVARIANCE_COVERAGE_SCHEMA_VERSION = 1
DEFAULT_SIGMA_LEVELS = (1.0, 2.0, 3.0)
EVIDENCE_CLASSES = frozenset(
    {"known_synthetic_truth", "independent_state_reference", "separately_generated_orbit_product"}
)
_MISSING = object()


def _json(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        # Float64 arrays already produce plain Python floats. Check their
        # finiteness together before materializing the same JSON lists.
        if type(value) is np.ndarray and value.dtype == np.float64 and np.isfinite(value).all():
            return value.tolist()
        return _json(value.tolist())
    if isinstance(value, (np.floating, np.integer, np.bool_)):
        value = value.item()
    if isinstance(value, Mapping):
        return {str(key): _json(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json(item) for item in value]
    if isinstance(value, float) and not np.isfinite(value):
        raise ValueError("coverage evidence cannot contain non-finite values")
    return value


def _digest(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(_json(value), sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()


def _coverage_digest(
    *,
    unit_ids: Sequence[str],
    errors: np.ndarray,
    effective_covariances: np.ndarray,
    estimate=None,
    reference=None,
    cross=None,
    evidence_class: str,
    reference_dependence: str,
    development_ids: Sequence[Any],
) -> str:
    return _digest(
        {
            "unit_ids": list(unit_ids),
            "errors": errors,
            "effective_covariances": effective_covariances,
            "estimate": effective_covariances if estimate is None else np.asarray(estimate, dtype=float),
            "reference": reference,
            "cross": cross,
            "evidence_class": evidence_class,
            "reference_dependence": reference_dependence,
            "development_ids": [str(item) for item in development_ids],
        }
    )


def _positive(value: Any, name: str) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be finite positive numeric data") from exc
    if not np.isfinite(result) or result <= 0:
        raise ValueError(f"{name} must be finite positive numeric data")
    return result


def _probability(value: Any, name: str, *, allow_zero=False) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be inside (0, 1)") from exc
    if not np.isfinite(result) or (result < 0.0 if allow_zero else result <= 0.0) or result >= 1.0:
        raise ValueError(f"{name} must be inside (0, 1)")
    return result


@dataclass(frozen=True)
class CoverageGate:
    """Allowed coverage interval for one sigma level and coverage kind."""

    sigma: float
    kind: str
    lower: float
    upper: float

    def __post_init__(self) -> None:
        sigma = _positive(self.sigma, "gate sigma")
        if self.kind not in {"marginal", "ellipsoid"}:
            raise ValueError("gate kind must be marginal or ellipsoid")
        lower = float(self.lower)
        upper = float(self.upper)
        if not np.isfinite(lower) or not np.isfinite(upper):
            raise ValueError("coverage gate must be finite")
        if not 0.0 <= lower < upper <= 1.0:
            raise ValueError("coverage gate must satisfy 0 <= lower < upper <= 1")
        object.__setattr__(self, "sigma", sigma)
        object.__setattr__(self, "lower", lower)
        object.__setattr__(self, "upper", upper)

    def to_dict(self) -> dict[str, Any]:
        return {"sigma": self.sigma, "kind": self.kind, "lower": self.lower, "upper": self.upper}


@dataclass(frozen=True)
class CoverageProtocol:
    """Frozen scope and statistical policy for independent-arc coverage."""

    regime: str
    dimension: int
    sigma_levels: tuple[float, ...] = DEFAULT_SIGMA_LEVELS
    minimum_independent_members: int = 100
    alpha_family: float = 0.01
    family_test_count: int = 6
    sampling_unit: str = "one complete independent arc"
    missing_data_policy: str = "unavailable"
    gates: tuple[CoverageGate, ...] = ()
    power_target: float | None = None
    power_effect: float | None = None
    ellipsoid_mode: str = "radius_sigma"

    def __post_init__(self) -> None:
        if not isinstance(self.regime, str) or not self.regime.strip():
            raise ValueError("regime must be a non-empty string")
        if type(self.dimension) is not int or self.dimension < 1:
            raise ValueError("dimension must be positive")
        levels = tuple(_positive(item, "sigma level") for item in self.sigma_levels)
        if (
            not levels
            or any(not 0 < 2 * NormalDist().cdf(k) - 1 < 1 for k in levels)
            or len(set(levels)) != len(levels)
            or tuple(sorted(levels)) != levels
        ):
            raise ValueError("sigma_levels must be unique and chronological")
        object.__setattr__(self, "sigma_levels", levels)
        if not isinstance(self.minimum_independent_members, int) or self.minimum_independent_members < 2:
            raise ValueError("minimum_independent_members must be at least two")
        alpha = _probability(self.alpha_family, "alpha_family")
        object.__setattr__(self, "alpha_family", alpha)
        if not isinstance(self.family_test_count, int) or self.family_test_count < 1:
            raise ValueError("family_test_count must be positive")
        object.__setattr__(
            self, "family_test_count", max(self.family_test_count, (self.dimension + 1) * len(levels) + 1)
        )
        if self.missing_data_policy not in {"unavailable", "reject"}:
            raise ValueError("missing_data_policy must be unavailable or reject")
        if self.alpha_family / (2 * self.family_test_count) < np.finfo(float).eps:
            raise ValueError("family alpha cannot be resolved numerically")
        if self.ellipsoid_mode not in {"radius_sigma", "marginal_probability"}:
            raise ValueError("ellipsoid_mode must be radius_sigma or marginal_probability")
        if not isinstance(self.sampling_unit, str) or not self.sampling_unit.strip():
            raise ValueError("sampling_unit must be declared")
        gates = tuple(item if isinstance(item, CoverageGate) else CoverageGate(**dict(item)) for item in self.gates)
        for gate in gates:
            if gate.sigma not in levels:
                raise ValueError("each gate sigma must be declared in sigma_levels")
        if len({(gate.sigma, gate.kind) for gate in gates}) != len(gates):
            raise ValueError("only one gate may target each sigma/kind pair")
        object.__setattr__(self, "gates", gates)
        if self.power_target is not None:
            target = _probability(self.power_target, "power_target")
            if target <= 0.5:
                raise ValueError("power_target must exceed 0.5")
            object.__setattr__(self, "power_target", target)
        if self.power_effect is not None:
            effect = float(self.power_effect)
            if not np.isfinite(effect) or effect <= 0 or effect >= 1:
                raise ValueError("power_effect must be inside (0, 1)")
            object.__setattr__(self, "power_effect", effect)
        if (self.power_target is None) != (self.power_effect is None):
            raise ValueError("power_target and power_effect must be supplied together")

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": COVARIANCE_COVERAGE_SCHEMA_VERSION,
            "regime": self.regime,
            "dimension": self.dimension,
            "sigma_levels": list(self.sigma_levels),
            "minimum_independent_members": self.minimum_independent_members,
            "alpha_family": self.alpha_family,
            "family_test_count": self.family_test_count,
            "sampling_unit": self.sampling_unit,
            "missing_data_policy": self.missing_data_policy,
            "gates": [gate.to_dict() for gate in self.gates],
            "power_target": self.power_target,
            "power_effect": self.power_effect,
            "ellipsoid_mode": self.ellipsoid_mode,
        }

    @classmethod
    def from_mapping(cls, value: Mapping[str, Any]) -> CoverageProtocol:
        data = dict(value)
        if data.pop("schema_version", COVARIANCE_COVERAGE_SCHEMA_VERSION) != COVARIANCE_COVERAGE_SCHEMA_VERSION:
            raise ValueError("unsupported coverage protocol schema")
        return cls(**data)

    @property
    def digest(self) -> str:
        return _digest(self.to_dict())

    @property
    def required_independent_members(self) -> int:
        return _exact_required_members(self)

    @property
    def power_plan(self) -> dict[str, Any]:
        if self.power_target is None:
            return {"declared": False, "method": "not_declared"}
        return {
            "declared": True,
            "method": "exact_two_sided_binomial_coverage_power_search",
            "target": self.power_target,
            "absolute_coverage_effect": self.power_effect,
            "required_independent_members": self.required_independent_members,
        }


def _check_positive_stack(matrices: np.ndarray, name: str) -> None:
    """Use the scalar validator's normalized PSD test when every coordinate has positive variance."""
    diagonal = np.diagonal(matrices, axis1=1, axis2=2)
    if not np.isfinite(matrices).all() or not (diagonal > 0).all():
        raise ValueError("requires per-member covariance validation")
    scales = np.sqrt(diagonal)
    normalized = matrices / (scales[:, :, None] * scales[:, None, :])
    _validate_normalized_covariance(normalized, name)


def _validate_members(matrices: np.ndarray, name: str) -> None:
    dimension = matrices.shape[-1]
    for start in range(0, len(matrices), 128):
        chunk = matrices[start : start + 128]
        if len(chunk) > 1 and dimension <= 32:
            try:
                with np.errstate(all="raise"):
                    _check_positive_stack(chunk, name)
                continue
            except (ValueError, FloatingPointError, np.linalg.LinAlgError):
                # Replay zero variances, exceptions and warnings in input order.
                pass
        for matrix in chunk:
            validate_covariance(matrix, dimension, name=name)


def _reference_errors(covariance, reference, cross, ids):
    effective = np.empty_like(covariance)
    dimension = covariance.shape[-1]
    for start in range(0, len(covariance), 128):
        block = slice(start, start + 128)
        estimate, ref, shared = covariance[block], reference[block], cross[block]
        if len(estimate) > 1 and dimension <= 32:
            try:
                with np.errstate(all="raise"):
                    transpose = shared.swapaxes(1, 2)
                    joint = np.block([[estimate, shared], [transpose, ref]])
                    _check_positive_stack(joint, "joint covariance")
                    effective[block] = estimate + ref - shared - transpose
                    _check_positive_stack(effective[block], "effective reference-error covariance")
                continue
            except (ValueError, FloatingPointError, np.linalg.LinAlgError):
                # Check joint and effective matrices together in member order,
                # preserving the original diagnostic and member ID on failure.
                pass
        for index in range(start, start + len(estimate)):
            matrix, ref_matrix, shared_matrix = covariance[index], reference[index], cross[index]
            joint = np.block([[matrix, shared_matrix], [shared_matrix.T, ref_matrix]])
            validate_covariance(joint, 2 * dimension, name=f"joint covariance member {ids[index]}")
            effective[index] = matrix + ref_matrix - shared_matrix - shared_matrix.T
            validate_covariance(effective[index], dimension, name="effective reference-error covariance")
    return effective


def _arrays(
    errors: Any,
    covariances: Any,
    protocol: CoverageProtocol,
    unit_ids: Sequence[Any],
    reference_covariances: Any | None,
    cross_covariances: Any | None,
    reference_dependence: str,
    development_ids: Sequence[Any],
) -> tuple[np.ndarray, np.ndarray, list[str], np.ndarray | None, np.ndarray | None, dict[str, Any]]:
    error = np.asarray(errors, dtype=float)
    covariance = np.asarray(covariances, dtype=float)
    for values in (unit_ids, development_ids):
        if (
            values is None
            or isinstance(values, (str, bytes))
            or any(
                not isinstance(x, (str, int, np.integer)) or isinstance(x, bool) or not str(x).strip() for x in values
            )
        ):
            raise ValueError("unit_ids and development_ids must contain distinct non-empty labels")
    ids = [str(item).strip() for item in unit_ids]
    if error.shape != (len(ids), protocol.dimension) or not np.all(np.isfinite(error)):
        raise ValueError("errors must be finite with shape (independent_members, protocol.dimension)")
    if not ids or len(set(ids)) != len(ids) or any(not item for item in ids):
        raise ValueError("unit_ids must be distinct non-empty independent-unit IDs")
    if set(ids) & {str(item).strip() for item in development_ids}:
        raise ValueError("qualification unit IDs overlap development IDs")
    if covariance.shape != (len(ids), protocol.dimension, protocol.dimension):
        raise ValueError("covariances must contain one matrix per independent member")
    _validate_members(covariance, "forecast covariance")
    reference = None if reference_covariances is None else np.asarray(reference_covariances, dtype=float)
    cross = None if cross_covariances is None else np.asarray(cross_covariances, dtype=float)
    if reference is not None:
        if reference.shape != covariance.shape:
            raise ValueError("reference_covariances must match covariance shape")
        _validate_members(reference, "reference covariance")
    if reference_dependence not in {"unknown", "independent", "known_cross_covariance"}:
        raise ValueError("reference_dependence must be unknown, independent, or known_cross_covariance")
    if reference is not None and reference_dependence == "unknown":
        return (
            error,
            covariance,
            ids,
            reference,
            cross,
            {"status": "unavailable", "reason": "unknown_reference_dependence"},
        )
    if reference_dependence == "known_cross_covariance":
        if cross is None or cross.shape != covariance.shape or not np.all(np.isfinite(cross)):
            raise ValueError("known_cross_covariance requires one finite cross covariance per member")
    elif cross is not None:
        raise ValueError("cross covariances require reference_dependence='known_cross_covariance'")
    if reference is None:
        if cross is not None:
            raise ValueError("cross covariance requires reference covariance")
        return error, covariance, ids, None, None, {"status": "ready", "reference_uncertainty_included": False}
    if reference_dependence == "independent":
        cross = np.zeros_like(covariance)
    effective = _reference_errors(covariance, reference, cross, ids)
    return error, effective, ids, reference, cross, {"status": "ready", "reference_uncertainty_included": True}


def _interval(count: int, total: int, confidence: float) -> tuple[float, float]:
    tail = (1.0 - confidence) / 2.0
    if count == 0:
        return 0.0, float(beta.ppf(1.0 - tail, 1, total))
    if count == total:
        return float(beta.ppf(tail, total, 1)), 1.0
    return float(beta.ppf(tail, count, total - count + 1)), float(beta.ppf(1.0 - tail, count + 1, total - count))


def _gate(fraction: float, interval: tuple[float, float], gate: CoverageGate | None) -> dict[str, Any]:
    if gate is None:
        return {"declared": False, "passed": True, "margins": {}}
    lower_margin = interval[0] - gate.lower
    upper_margin = gate.upper - interval[1]
    return {
        "declared": True,
        "passed": bool(lower_margin >= 0.0 and upper_margin >= 0.0),
        "lower_margin": lower_margin,
        "upper_margin": upper_margin,
        "fraction_margin_to_lower": fraction - gate.lower,
        "fraction_margin_to_upper": gate.upper - fraction,
        "requirement": gate.to_dict(),
    }


def _ellipsoid_threshold(sigma: float, protocol: CoverageProtocol) -> tuple[float, float]:
    marginal_probability = float(2.0 * NormalDist().cdf(sigma) - 1.0)
    if protocol.ellipsoid_mode == "marginal_probability":
        threshold = float(chi2.ppf(marginal_probability, protocol.dimension))
        return threshold, marginal_probability
    threshold = sigma**2
    return threshold, float(chi2.cdf(threshold, protocol.dimension))


def _feasible_alternatives(nominal: float, effect: float) -> tuple[float, ...]:
    alternatives = []
    for value in (nominal - effect, nominal + effect):
        if 0.0 <= value <= 1.0 and value != nominal:
            alternatives.append(value)
    return tuple(alternatives)


def _power_cases(protocol):
    probabilities = set()
    for sigma in protocol.sigma_levels:
        probabilities.update((2 * NormalDist().cdf(sigma) - 1, _ellipsoid_threshold(sigma, protocol)[1]))
    cases = []
    for null in sorted(probabilities):
        alternatives = _feasible_alternatives(null, protocol.power_effect)
        if not alternatives:
            raise ValueError("power effect is infeasible at a declared coverage probability")
        cases.extend((null, alt) for alt in alternatives)
    return tuple(cases)


def _minimum_power(n, cases, alpha):
    """Exact equal-tailed rejection probabilities for scalar or vector sample counts."""
    result = np.ones_like(n, dtype=float)
    for null, alt in cases:
        low = binom.ppf(alpha / 2, n, null)
        high = binom.isf(alpha / 2, n, null)
        # Include equality at a tail boundary. Most quantiles overshoot it.
        low -= binom.cdf(low, n, null) > alpha / 2
        high += binom.sf(high - 1, n, null) > alpha / 2
        result = np.minimum(result, binom.cdf(low, n, alt) + binom.sf(high - 1, n, alt))
    return result


@lru_cache(maxsize=128)
def _search_power(floor, cases, alpha, target):
    # The exact acceptance set changes discretely. A binary search on n
    # would skip isolated sample sizes that meet the requested power.
    for start in range(floor, 250001, 1024):
        counts = np.arange(start, min(250001, start + 1024))
        passed = counts[_minimum_power(counts, cases, alpha) >= target]
        if len(passed):
            return int(passed[0])
    raise ValueError("exact coverage power planning exceeded the 250000-member safety limit")


def _exact_required_members(protocol):
    if protocol.power_target is None:
        return protocol.minimum_independent_members
    return _search_power(
        protocol.minimum_independent_members,
        _power_cases(protocol),
        protocol.alpha_family / protocol.family_test_count,
        protocol.power_target,
    )


def assess_coverage(
    errors: Any,
    covariances: Any,
    *,
    protocol: CoverageProtocol | Mapping[str, Any],
    unit_ids: Sequence[Any],
    evidence_class: str = "known_synthetic_truth",
    reference_covariances: Any | None = None,
    cross_covariances: Any | None = None,
    reference_dependence: str = "unknown",
    development_ids: Sequence[Any] = (),
) -> dict[str, Any]:
    """Assess marginal k-sigma intervals and simultaneous ellipsoids."""

    protocol = protocol if isinstance(protocol, CoverageProtocol) else CoverageProtocol.from_mapping(protocol)
    if evidence_class not in EVIDENCE_CLASSES:
        raise ValueError(f"unsupported evidence_class {evidence_class!r}")
    if evidence_class == "independent_state_reference" and reference_covariances is None:
        if protocol.missing_data_policy == "reject":
            raise ValueError("independent state reference requires reference covariance")
        return _json(
            {
                "schema_version": COVARIANCE_COVERAGE_SCHEMA_VERSION,
                "verdict": "unavailable",
                "compatibility_verdict": "compatible_input_contract",
                "calibration_verdict": "unavailable",
                "evidence_class": evidence_class,
                "reason": "independent state reference requires reference covariance",
                "protocol": protocol.to_dict(),
                "protocol_sha256": protocol.digest,
            }
        )
    error, effective, ids, reference, cross, readiness = _arrays(
        errors,
        covariances,
        protocol,
        unit_ids,
        reference_covariances,
        cross_covariances,
        reference_dependence,
        development_ids,
    )
    if readiness["status"] == "unavailable":
        if protocol.missing_data_policy == "reject":
            raise ValueError(readiness["reason"])
        return _json(
            {
                "schema_version": COVARIANCE_COVERAGE_SCHEMA_VERSION,
                "verdict": "unavailable",
                "compatibility_verdict": "compatible_input_contract",
                "calibration_verdict": "unavailable",
                "evidence_class": evidence_class,
                "reason": readiness["reason"],
                "protocol": protocol.to_dict(),
                "protocol_sha256": protocol.digest,
                "independent_member_count": len(ids),
            }
        )
    try:
        factors = np.linalg.cholesky(effective)
    except np.linalg.LinAlgError as exc:
        raise ValueError("coverage requires positive definite error covariance") from exc
    standard = error / np.sqrt(np.diagonal(effective, axis1=1, axis2=2))
    white = np.linalg.solve(factors, error[..., None])[..., 0]
    squared = np.sum(white**2, axis=1)
    minimum = protocol.required_independent_members
    if evidence_class != "known_synthetic_truth":
        minimum = max(100, minimum)
    enough = len(ids) >= minimum
    power = protocol.power_plan
    if protocol.power_target is not None:
        actual = float(
            _minimum_power(len(ids), _power_cases(protocol), protocol.alpha_family / protocol.family_test_count)
        )
        power["minimum_at_observed_count"] = actual
        enough = bool(enough and actual >= protocol.power_target)
    confidence = 1.0 - protocol.alpha_family / protocol.family_test_count
    marginals = []
    ellipsoids = []
    for sigma in protocol.sigma_levels:
        marginal_expected = float(2.0 * NormalDist().cdf(sigma) - 1.0)
        marginal_hits = np.abs(standard) <= sigma
        marginal_counts = np.count_nonzero(marginal_hits, axis=0).astype(int)
        marginal_fractions = marginal_counts / len(ids)
        marginal_count = int(np.sum(marginal_counts))
        marginal_fraction = marginal_count / (len(ids) * protocol.dimension)
        marginal_intervals = [_interval(int(count), len(ids), confidence) for count in marginal_counts]
        marginal_gate = next((gate for gate in protocol.gates if gate.kind == "marginal" and gate.sigma == sigma), None)
        marginal_gate_by_coordinate = [
            _gate(float(fraction), interval, marginal_gate)
            for fraction, interval in zip(marginal_fractions, marginal_intervals, strict=True)
        ]
        marginals.append(
            {
                "sigma": sigma,
                "coordinate_count": protocol.dimension,
                "sample_count_per_coordinate": len(ids),
                "sample_count": len(ids) * protocol.dimension,
                "covered_count": marginal_count,
                "fraction": marginal_fraction,
                "fraction_by_coordinate": marginal_fractions.tolist(),
                "confidence": confidence,
                "confidence_interval_by_coordinate": [list(interval) for interval in marginal_intervals],
                "nominal_probability": marginal_expected,
                "nominal_consistency": all(
                    interval[0] <= marginal_expected <= interval[1] for interval in marginal_intervals
                ),
                "gate": {
                    "declared": marginal_gate is not None,
                    "passed": all(item["passed"] for item in marginal_gate_by_coordinate),
                    "by_coordinate": marginal_gate_by_coordinate,
                    "requirement": None if marginal_gate is None else marginal_gate.to_dict(),
                },
            }
        )
        ellipsoid_threshold, ellipsoid_probability = _ellipsoid_threshold(sigma, protocol)
        ellipsoid_hits = squared <= ellipsoid_threshold
        ellipsoid_count = int(np.count_nonzero(ellipsoid_hits))
        ellipsoid_fraction = ellipsoid_count / len(ids)
        ellipsoid_interval = _interval(ellipsoid_count, len(ids), confidence)
        ellipsoid_gate = next(
            (gate for gate in protocol.gates if gate.kind == "ellipsoid" and gate.sigma == sigma), None
        )
        ellipsoids.append(
            {
                "sigma": sigma,
                "sample_count": len(ids),
                "covered_count": ellipsoid_count,
                "fraction": ellipsoid_fraction,
                "confidence": confidence,
                "confidence_interval": list(ellipsoid_interval),
                "nominal_probability": ellipsoid_probability,
                "threshold_nees": ellipsoid_threshold,
                "nominal_consistency": ellipsoid_interval[0] <= ellipsoid_probability <= ellipsoid_interval[1],
                "gate": _gate(ellipsoid_fraction, ellipsoid_interval, ellipsoid_gate),
            }
        )
    gates = [*marginals, *ellipsoids]
    declared_gates_pass = all(item["gate"]["passed"] for item in gates if item["gate"]["declared"])
    nominal_coverage_pass = all(item["nominal_consistency"] for item in gates)
    # Bin membership alone cannot reveal the severity of a tail miss.
    # Under the same centered Gaussian null the sum of independent NEES
    # values is chi-squared. Allocate one additional family test to it.
    dof = len(ids) * protocol.dimension
    statistic = float(np.sum(squared))
    p_two = 2 * float(min(chi2.cdf(statistic, dof), chi2.sf(statistic, dof)))
    tail = protocol.alpha_family / (2 * protocol.family_test_count)
    mean_interval = [float(chi2.ppf(tail, dof) / len(ids)), float(chi2.isf(tail, dof) / len(ids))]
    nees_pass = p_two >= 2 * tail
    verdict = (
        ("passed" if declared_gates_pass and nominal_coverage_pass and nees_pass else "failed")
        if enough
        else "unavailable"
    )
    report = {
        "schema_version": COVARIANCE_COVERAGE_SCHEMA_VERSION,
        "verdict": verdict,
        "compatibility_verdict": "compatible_input_contract",
        "calibration_verdict": "unavailable" if evidence_class == "separately_generated_orbit_product" else verdict,
        "evidence_class": evidence_class,
        "claim_limit": {
            "known_synthetic_truth": "coverage consistency for the stated synthetic population",
            "independent_state_reference": "empirical state coverage within the tested envelope",
            "separately_generated_orbit_product": "coverage agreement with the product and its conventions",
        }[evidence_class],
        "protocol": protocol.to_dict(),
        "protocol_sha256": protocol.digest,
        "unit_ids": ids,
        "independent_member_count": len(ids),
        "minimum_independent_members": protocol.minimum_independent_members,
        "required_independent_members": minimum,
        "sufficient_independent_members": enough,
        "power": power,
        "reference_uncertainty_included": reference is not None,
        "reference_dependence": reference_dependence,
        "development_ids": [str(item) for item in development_ids],
        "marginal": marginals,
        "simultaneous_ellipsoid": ellipsoids,
        "nominal_coverage_consistent": nominal_coverage_pass,
        "mean_nees": float(np.mean(squared)),
        "mean_nees_test": {
            "expected": protocol.dimension,
            "dof": dof,
            "two_sided_p": p_two,
            "acceptance_interval": mean_interval,
            "consistent": nees_pass,
        },
        "largest_nees": {"unit_id": ids[int(np.argmax(squared))], "value": float(np.max(squared))},
        "nees_quantiles": {
            str(probability): float(np.quantile(squared, probability)) for probability in (0.5, 0.9, 0.95, 0.99)
        },
        "limitations": [
            "marginal coverage pools coordinate intervals and does not imply a simultaneous state bound",
            "The ellipsoid threshold follows the frozen radius or marginal-probability convention.",
            "The joint mean NEES test assumes independent centered Gaussian errors with fixed covariance.",
            "confidence intervals quantify sampling uncertainty and do not validate force or measurement models",
        ],
    }
    report["arrays_sha256"] = _coverage_digest(
        unit_ids=ids,
        errors=error,
        effective_covariances=effective,
        estimate=covariances,
        reference=reference,
        cross=cross,
        evidence_class=evidence_class,
        reference_dependence=reference_dependence,
        development_ids=development_ids,
    )
    return _json(report)


def reconstruct_coverage_report(
    packet: Mapping[str, Any],
    protocol: CoverageProtocol | Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Replay coverage from a JSON packet containing retained arrays."""

    if not isinstance(packet, Mapping):
        raise ValueError("coverage replay packet must be a mapping")
    packet_protocol = packet.get("protocol")
    if protocol is None:
        if not isinstance(packet_protocol, Mapping):
            raise ValueError("coverage replay packet requires a serialized protocol")
        protocol = CoverageProtocol.from_mapping(packet_protocol)
    else:
        protocol = protocol if isinstance(protocol, CoverageProtocol) else CoverageProtocol.from_mapping(protocol)
        if packet_protocol is not None and CoverageProtocol.from_mapping(packet_protocol).digest != protocol.digest:
            raise ValueError("coverage replay protocol digest mismatch")
    if "protocol_sha256" in packet and packet["protocol_sha256"] != protocol.digest:
        raise ValueError("coverage replay protocol digest mismatch")
    report = assess_coverage(
        packet.get("errors"),
        packet.get("covariances"),
        protocol=protocol,
        unit_ids=packet.get("unit_ids"),
        evidence_class=packet.get("evidence_class", "known_synthetic_truth"),
        reference_covariances=packet.get("reference_covariances"),
        cross_covariances=packet.get("cross_covariances"),
        reference_dependence=packet.get("reference_dependence", "unknown"),
        development_ids=packet.get("development_ids", ()),
    )
    if "arrays_sha256" in packet:
        if "arrays_sha256" not in report or packet["arrays_sha256"] != report["arrays_sha256"]:
            raise ValueError("coverage replay arrays, IDs, evidence class, or dependence metadata changed")
        report["replay_arrays_digest_checked"] = True
    report["reconstructed_from_saved_arrays"] = True
    return report


def covariance_scale_controls(
    errors: Any,
    covariances: Any,
    *,
    protocol: CoverageProtocol | Mapping[str, Any],
    unit_ids: Sequence[Any],
    scales: Sequence[float] = (0.25, 1.0, 4.0),
    evidence_class: str = "known_synthetic_truth",
) -> dict[str, Any]:
    """Run the nominal, too-small, and too-large covariance controls."""

    protocol = protocol if isinstance(protocol, CoverageProtocol) else CoverageProtocol.from_mapping(protocol)
    base = np.asarray(covariances, dtype=float)
    controls = {}
    for scale in scales:
        scale = _positive(scale, "covariance scale")
        controls[str(scale)] = assess_coverage(
            errors,
            base * scale,
            protocol=protocol,
            unit_ids=unit_ids,
            evidence_class=evidence_class,
        )
    negative = [key for key in controls if key != "1.0"]
    return _json(
        {
            "controls": controls,
            "nominal_scale": controls.get("1.0"),
            "negative_control_scales": negative,
            "negative_controls_failed": bool(negative)
            and all(controls[key]["verdict"] == "failed" for key in negative),
        }
    )


def simulate_covariance_population(
    protocol: CoverageProtocol | Mapping[str, Any],
    covariance: Any,
    *,
    members: int | None = None,
    seed: int = 0,
    truth_scale: float = 1.0,
    bias: Sequence[float] | None = None,
) -> dict[str, Any]:
    """Generate a statistical Gaussian control packet, never a physical arc."""

    protocol = protocol if isinstance(protocol, CoverageProtocol) else CoverageProtocol.from_mapping(protocol)
    count = protocol.required_independent_members if members is None else members
    if not isinstance(count, int) or count < 2:
        raise ValueError("members must be at least two")
    nominal = validate_covariance(np.asarray(covariance, dtype=float), protocol.dimension, name="simulation covariance")
    scale = _positive(truth_scale, "truth_scale")
    offset = np.zeros(protocol.dimension) if bias is None else np.asarray(bias, dtype=float)
    if offset.shape != (protocol.dimension,) or not np.all(np.isfinite(offset)):
        raise ValueError("bias must be a finite vector matching protocol.dimension")
    rng = np.random.default_rng(seed)
    errors = rng.multivariate_normal(np.zeros(protocol.dimension), nominal * scale, size=count) + offset
    unit_ids = [f"synthetic:{seed}:{index:04d}" for index in range(count)]
    covariance_array = np.repeat(nominal[None], count, axis=0)
    return {
        "schema_version": COVARIANCE_COVERAGE_SCHEMA_VERSION,
        "protocol": protocol.to_dict(),
        "protocol_sha256": protocol.digest,
        "unit_ids": unit_ids,
        "errors": errors.tolist(),
        "covariances": covariance_array.tolist(),
        "evidence_class": "known_synthetic_truth",
        "reference_dependence": "unknown",
        "arrays_sha256": _coverage_digest(
            unit_ids=unit_ids,
            errors=errors,
            effective_covariances=covariance_array,
            evidence_class="known_synthetic_truth",
            reference_dependence="unknown",
            development_ids=(),
        ),
        "simulation_scope": "statistical Gaussian control; no dynamics or measurement model",
    }


__all__ = [
    "COVARIANCE_COVERAGE_SCHEMA_VERSION",
    "CoverageGate",
    "CoverageProtocol",
    "assess_coverage",
    "covariance_scale_controls",
    "reconstruct_coverage_report",
    "simulate_covariance_population",
]
