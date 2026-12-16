"""Fail-closed six-state comparison against an independently supplied orbit.

The production estimator never calls this module while fitting.  A caller
supplies one frozen forecast/reference record per independent unit, including
the frame, epoch convention, state units, full estimate and reference
covariances, and their cross block.  The scorer refuses to normalize a state
error when any of those contracts is missing or ambiguous.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from scipy.special import betaincc
from scipy.stats import chi2

from sim.estimation.covariance import validate_covariance
from sim.estimation.covariance_calibration import _squared_errors, assess_covariance
from sim.estimation.curvilinear_uncertainty import curvilinear_forecast_error
from sim.estimation.forecast_verification import _rtn_matrix

STATE_LABELS = ("x", "y", "z", "vx", "vy", "vz")
STATE_UNITS = ("km", "km", "km", "km/s", "km/s", "km/s")
_COVARIANCE_UNITS = "native_state_squared"


def _finite(value: Any, name: str) -> float:
    if isinstance(value, (bool, str, np.bool_)):
        raise ValueError(f"{name} must be finite numeric data")
    try:
        result = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be finite numeric data") from exc
    if not np.isfinite(result):
        raise ValueError(f"{name} must be finite numeric data")
    return result


def _digest(value: Any) -> str:
    def normalize(item: Any) -> Any:
        if isinstance(item, np.ndarray):
            return normalize(item.tolist())
        if isinstance(item, (np.integer, np.floating, np.bool_)):
            return item.item()
        if isinstance(item, Mapping):
            return {str(key): normalize(value) for key, value in item.items()}
        if isinstance(item, (list, tuple)):
            return [normalize(value) for value in item]
        if isinstance(item, float) and not np.isfinite(item):
            raise ValueError("state-reference evidence cannot contain non-finite values")
        return item

    return hashlib.sha256(
        json.dumps(normalize(value), sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()


def _vector(value: Any, name: str) -> np.ndarray:
    result = np.asarray(value, dtype=float)
    if result.shape != (6,) or not np.all(np.isfinite(result)):
        raise ValueError(f"{name} must be a finite six-component state vector")
    return result


def _covariance(value: Any, name: str) -> np.ndarray:
    result = np.asarray(value, dtype=float)
    if result.shape != (6, 6):
        raise ValueError(f"{name} must be a six-state covariance matrix")
    return validate_covariance(result, 6, name=name).copy()


@dataclass(frozen=True)
class StateReferenceContract:
    """Coordinate, time and dependence convention for a reference packet."""

    frame: str = "ECI"
    origin: str = "Earth"
    epoch_scale: str = "UTC"
    state_labels: tuple[str, ...] = field(default_factory=lambda: STATE_LABELS)
    state_units: tuple[str, ...] = field(default_factory=lambda: STATE_UNITS)
    covariance_units: str = _COVARIANCE_UNITS
    reference_source: str = ""
    reference_digest: str = ""
    epoch_anchor: str = ""
    independence_basis: str = ""
    independence: str = "unknown"
    cross_covariance: str = "unknown"

    def __post_init__(self) -> None:
        for name in ("frame", "origin", "epoch_scale", "covariance_units"):
            if not isinstance(getattr(self, name), str) or not getattr(self, name).strip():
                raise ValueError(f"{name} must be a non-empty string")
        if self.frame not in {"ECI", "EME2000", "J2000", "GCRF"} or self.origin not in {"Earth", "NAIF:399"}:
            raise ValueError("state reference requires an Earth-centered inertial frame")
        if self.covariance_units != _COVARIANCE_UNITS:
            raise ValueError("state covariance units must be native_state_squared")
        labels = tuple(self.state_labels)
        units = tuple(self.state_units)
        if labels != STATE_LABELS or len(units) != 6 or units != STATE_UNITS:
            raise ValueError("state labels and units must use the canonical ECI km, km/s six-state order")
        object.__setattr__(self, "state_labels", labels)
        object.__setattr__(self, "state_units", units)
        if self.independence not in {"independent", "conditional", "unknown"}:
            raise ValueError("independence must be independent, conditional or unknown")
        if self.cross_covariance not in {"supplied", "zero_justified", "unknown"}:
            raise ValueError("cross_covariance must be supplied, zero_justified or unknown")
        if self.independence == "independent":
            for name in ("reference_source", "reference_digest", "epoch_anchor", "independence_basis"):
                if not isinstance(getattr(self, name), str) or not getattr(self, name).strip():
                    raise ValueError(f"independent reference requires {name}")
            if not re.fullmatch(r"[0-9a-fA-F]{64}", self.reference_digest):
                raise ValueError("independent reference_digest must be a SHA-256 hex digest")
            if self.cross_covariance == "unknown":
                raise ValueError("an independent reference needs a supplied or justified-zero cross covariance")

    @classmethod
    def from_mapping(cls, value: Mapping[str, Any]) -> StateReferenceContract:
        data = dict(value)
        if data.pop("schema_version", 1) != 1:
            raise ValueError("unsupported state reference contract version")
        for key in ("state_labels", "state_units"):
            if key in data:
                data[key] = tuple(data[key])
        return cls(**data)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": 1,
            "frame": self.frame,
            "origin": self.origin,
            "epoch_scale": self.epoch_scale,
            "state_labels": list(self.state_labels),
            "state_units": list(self.state_units),
            "covariance_units": self.covariance_units,
            "reference_source": self.reference_source,
            "reference_digest": self.reference_digest,
            "epoch_anchor": self.epoch_anchor,
            "independence_basis": self.independence_basis,
            "independence": self.independence,
            "cross_covariance": self.cross_covariance,
        }

    @property
    def digest(self) -> str:
        return _digest(self.to_dict())


def _metadata(row: Mapping[str, Any], contract: StateReferenceContract, index: int) -> None:
    for name, expected in (
        ("frame", contract.frame),
        ("origin", contract.origin),
        ("epoch_scale", contract.epoch_scale),
        ("covariance_units", contract.covariance_units),
        ("epoch_anchor", contract.epoch_anchor),
    ):
        if row.get(name) != expected:
            raise ValueError(f"state-reference record {index} has incompatible {name}")
    if tuple(row.get("state_labels", ())) != contract.state_labels:
        raise ValueError(f"state-reference record {index} has incompatible state labels")
    if tuple(row.get("state_units", ())) != contract.state_units:
        raise ValueError(f"state-reference record {index} has incompatible state units")
    if contract.reference_source and row.get("reference_source") != contract.reference_source:
        raise ValueError(f"state-reference record {index} has incompatible reference source")
    if contract.reference_digest and row.get("reference_digest") != contract.reference_digest:
        raise ValueError(f"state-reference record {index} has incompatible reference digest")
    if contract.independence_basis and row.get("independence_basis") != contract.independence_basis:
        raise ValueError(f"state-reference record {index} has incompatible independence basis")
    _finite(row.get("epoch_s"), f"record {index} epoch_s")


def _normalize_record(row: Mapping[str, Any], contract: StateReferenceContract, index: int) -> dict[str, Any]:
    if not isinstance(row, Mapping):
        raise ValueError(f"state-reference record {index} must be a mapping")
    _metadata(row, contract, index)
    member_id = row.get("member_id")
    unit_id = row.get("independent_unit_id")
    if any(not isinstance(v, str) or not v.strip() for v in (member_id, unit_id, row.get("arc_id", unit_id))):
        raise ValueError(f"state-reference record {index} needs member_id and independent_unit_id")
    horizon = _finite(row.get("horizon_s"), f"record {index} horizon_s")
    if horizon <= 0:
        raise ValueError(f"record {index} horizon_s must be positive")
    estimate = _vector(row.get("estimate"), f"record {index} estimate")
    reference = _vector(row.get("reference"), f"record {index} reference")
    estimate_covariance = _covariance(row.get("estimate_covariance"), f"record {index} estimate covariance")
    reference_covariance = _covariance(row.get("reference_covariance"), f"record {index} reference covariance")
    cross_value = row.get("estimate_reference_cross_covariance")
    if cross_value is None and contract.cross_covariance == "supplied":
        raise ValueError(f"record {index} needs estimate/reference cross covariance")
    cross = np.zeros((6, 6)) if cross_value is None else np.asarray(cross_value, dtype=float)
    if cross.shape != (6, 6) or not np.all(np.isfinite(cross)):
        raise ValueError(f"record {index} cross covariance must be a finite six-state matrix")
    if contract.cross_covariance == "zero_justified" and np.any(cross):
        raise ValueError("declared zero cross covariance conflicts with the supplied block")
    validate_covariance(
        np.block([[estimate_covariance, cross], [cross.T, reference_covariance]]),
        12,
        name=f"record {index} joint estimate/reference covariance",
    )
    effective = _covariance(
        estimate_covariance + reference_covariance - cross - cross.T,
        f"record {index} effective error covariance",
    )
    independence = row.get("independence", contract.independence)
    if contract.independence == "independent" and independence != "independent":
        raise ValueError(f"record {index} does not declare an independent reference")
    return {
        "member_id": member_id,
        "independent_unit_id": unit_id,
        "arc_id": str(row.get("arc_id", unit_id)),
        "epoch_s": _finite(row["epoch_s"], f"record {index} epoch_s"),
        "horizon_s": horizon,
        "estimate": estimate,
        "reference": reference,
        "error": estimate - reference,
        "estimate_covariance": estimate_covariance,
        "reference_covariance": reference_covariance,
        "cross_covariance": cross,
        "effective_covariance": effective,
    }


def state_error_diagnostics(errors, covariances, *, alpha=0.01, family_test_count=1):
    """Check marginal energies and all joint second moments at one horizon.

    Use one independent zero-mean Gaussian error per member and its effective
    covariance in the same axes. Whiten each member separately. Under the null
    each pair of component columns has independent uniform directions in R^n.
    Their squared cosine has a Beta(1/2, (n-1)/2) law. The zero-mean convention
    deliberately retains biases. These tests supplement the population gate.
    """
    if type(family_test_count) is not int or family_test_count < 1 or not 0 < alpha < 1:
        raise ValueError("invalid diagnostic family")
    e, cov, white, full, _ = _squared_errors(errors, covariances)
    n = len(e)
    if e.shape[1] != 6 or n < 2:
        raise ValueError("need at least two independent six-state errors")
    position = np.sum(white[:, :3] ** 2, axis=1)
    # The final three rows of the full whitening condition on the position.
    # Solve the marginal velocity block independently instead.
    velocity = _squared_errors(e[:, 3:], cov[:, 3:, 3:])[3]
    gram = white.T @ white
    if not np.isfinite(gram).all():
        raise ValueError("whitened second moment overflow")
    threshold = alpha / (23 * family_test_count)

    def energy(total, dof):
        p = float(2 * min(chi2.cdf(total, dof), chi2.sf(total, dof)))
        return dict(per_dof=float(total / dof), dof=dof, p=p, passed=p >= threshold)

    pairs = []
    for i, j in zip(*np.triu_indices(6, k=1), strict=True):
        scale = np.sqrt(gram[i, i]) * np.sqrt(gram[j, j])
        cosine = float(np.clip(gram[i, j] / scale, -1, 1)) if scale > 0 else None
        p = float(betaincc(0.5, (n - 1) / 2, cosine**2)) if cosine is not None else 0.0
        pairs.append(dict(indices=[int(i), int(j)], cosine=cosine, p=p, passed=p >= threshold))
    axes = [energy(value, n) for value in np.diag(gram)]
    marginals = dict(position=energy(position.sum(), 3 * n), velocity=energy(velocity.sum(), 3 * n))
    return dict(
        assumption="Independent zero-mean Gaussian errors, one per member at a fixed horizon",
        members=n,
        per_test_alpha=threshold,
        state_nees=full.tolist(),
        position_nees=position.tolist(),
        velocity_nees=velocity.tolist(),
        marginal_energy=marginals,
        whitened_second_moment=(gram / n).tolist(),
        whitened_energy=axes,
        whitened_pairs=pairs,
        passed=all(x["passed"] for x in [*marginals.values(), *axes, *pairs]),
    )


def _curved_report(rows, *, alpha=0.01, family_test_count=1):
    try:
        pairs = [curvilinear_forecast_error(r["estimate"], r["reference"], r["effective_covariance"]) for r in rows]
    except ValueError as exc:
        return {"status": "unavailable", "reason": str(exc)}
    errors, covariances = map(np.asarray, zip(*pairs, strict=True))
    white = np.linalg.solve(np.linalg.cholesky(covariances), errors[..., None])[..., 0]
    scores = np.sum(white**2, axis=1)
    shape = (
        state_error_diagnostics(errors, covariances, alpha=alpha, family_test_count=family_test_count)
        if len(rows) > 1
        else None
    )
    return dict(
        status="diagnostic_only",
        convention="forecast-centered curvilinear RIC with rotating fixed-plane rates",
        error_si=(1000 * errors).tolist(),
        covariance_si=(1e6 * covariances).tolist(),
        mean_nees=float(scores.mean()),
        state_nees=scores.tolist(),
        shape=shape,
    )


def compare_state_reference(
    records: Iterable[Mapping[str, Any]],
    contract: StateReferenceContract | Mapping[str, Any],
    *,
    minimum_independent_members: int = 100,
    alpha: float = 0.01,
    family_test_count: int = 1,
) -> dict[str, Any]:
    """Compare frozen six-state forecasts to a covariance-bearing reference.

    Every record is checked before scoring.  Missing reference uncertainty,
    unknown dependence, mismatched frames and unit errors fail closed with an
    ``unavailable_*`` status rather than producing a misleading NEES.
    """
    parsed = contract if isinstance(contract, StateReferenceContract) else StateReferenceContract.from_mapping(contract)
    if type(minimum_independent_members) is not int or minimum_independent_members < 2:
        raise ValueError("minimum_independent_members must be at least two")
    if not 0 < alpha < 1 or not isinstance(family_test_count, int) or family_test_count < 1:
        raise ValueError("invalid statistical policy")
    rows = [_normalize_record(row, parsed, index) for index, row in enumerate(records)]
    if not rows:
        return {"status": "unavailable_no_records", "contract": parsed.to_dict(), "member_count": 0}
    ids = [row["member_id"] for row in rows]
    units = [row["independent_unit_id"] for row in rows]
    if len(set(ids)) != len(ids) or len(set(units)) != len(units):
        raise ValueError("member_id and independent_unit_id must each be unique")
    if len({row["arc_id"] for row in rows}) != len(rows):
        raise ValueError("a forecast arc cannot be counted twice")
    identities = {_digest([row["epoch_s"], row["estimate"], row["reference"]]) for row in rows}
    if len(identities) != len(rows):
        raise ValueError("relabelled forecast/reference pairs")
    horizons = np.asarray([row["horizon_s"] for row in rows])
    if not np.allclose(horizons, horizons[0], rtol=0, atol=1e-9):
        raise ValueError("state-reference qualification requires one fixed horizon")
    if parsed.independence != "independent":
        return {
            "status": "unavailable_reference_dependence",
            "reason": "reference independence was not declared",
            "contract": parsed.to_dict(),
            "member_count": len(rows),
        }
    errors = np.asarray([row["error"] for row in rows])
    estimate_covariances = np.asarray([row["estimate_covariance"] for row in rows])
    reference_covariances = np.asarray([row["reference_covariance"] for row in rows])
    cross_covariances = np.asarray([row["cross_covariance"] for row in rows])
    assessment = assess_covariance(
        errors,
        estimate_covariances,
        trial_ids=ids,
        reference_covariances=reference_covariances,
        estimate_reference_cross_covariances=cross_covariances,
        alpha=alpha,
        family_test_count=family_test_count,
        minimum_members=minimum_independent_members,
    )
    reference_states = np.asarray([row["reference"] for row in rows])
    rtn_errors = []
    rtn_velocity = []
    rtn_full = []
    rtn_covariances = []

    for row in rows:
        basis = _rtn_matrix(row["reference"])
        transform = np.kron(np.eye(2), basis)
        rtn_full.append(transform @ row["effective_covariance"] @ transform.T * 1e6)
        rtn_velocity.append(basis @ row["error"][3:] * 1000)
        rtn_errors.append(basis @ (row["error"][:3] * 1000.0))
        rtn_covariances.append(basis @ row["effective_covariance"][:3, :3] @ basis.T * 1.0e6)
    if len(rows) == 1:
        _, _, white, nees, _ = _squared_errors(errors, [rows[0]["effective_covariance"]])
        position_nis = [float(white[0, :3] @ white[0, :3])]
        state_nees = nees.tolist()
        shape = None
    else:
        shape = state_error_diagnostics(
            errors, [row["effective_covariance"] for row in rows], alpha=alpha, family_test_count=family_test_count
        )
        position_nis = shape["position_nees"]
        state_nees = shape["state_nees"]
    result = {
        "status": "consistent_conditional_only"
        if assessment["passed"] and shape and shape["passed"] and len(rows) >= minimum_independent_members
        else "inconsistent"
        if len(rows) >= minimum_independent_members
        else "unavailable_insufficient_members",
        "contract": parsed.to_dict(),
        "contract_sha256": parsed.digest,
        "member_count": len(rows),
        "horizon_s": float(horizons[0]),
        "assessment": assessment,
        "curvilinear_ric": _curved_report(rows, alpha=alpha, family_test_count=family_test_count),
        "shape": shape,
        "position_rms_m": float(np.sqrt(np.mean(np.sum((errors[:, :3] * 1000.0) ** 2, axis=1)))),
        "velocity_rms_m_s": float(np.sqrt(np.mean(np.sum((errors[:, 3:] * 1000.0) ** 2, axis=1)))),
        "position_bias_m": np.mean(errors[:, :3] * 1000.0, axis=0).tolist(),
        "velocity_bias_m_s": np.mean(errors[:, 3:] * 1000.0, axis=0).tolist(),
        "rtn_velocity_error_m_s": np.asarray(rtn_velocity).tolist(),
        "rtn_effective_covariance_si": np.asarray(rtn_full).tolist(),
        "rtn_convention": "Inertial differences projected onto the reference RTN axes, metres and metres per second",
        "rtn_error_m": np.asarray(rtn_errors).tolist(),
        "rtn_covariance_m2": np.asarray(rtn_covariances).tolist(),
        "position_nis": position_nis,
        "state_nees": state_nees,
        "reference_state_digest": _digest(reference_states),
        "claim_limit": "Conditional on the supplied source, dependence and independence of units. IDs do not prove independence.",
    }
    return result


def validate_state_reference_record(
    record: Mapping[str, Any],
    contract: StateReferenceContract | Mapping[str, Any],
    *,
    forecast_row: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Validate one optional reference section and its forecast-row tie-in.

    This is a diagnostic boundary, not a qualification verdict. A caller
    must use :func:`compare_state_reference` over independent records before
    making a population claim.
    """
    parsed = contract if isinstance(contract, StateReferenceContract) else StateReferenceContract.from_mapping(contract)
    normalized = _normalize_record(record, parsed, 0)
    if parsed.independence != "independent":
        return {"status": "unavailable_reference_dependence", "qualification_status": "unavailable_single_record"}
    tie_in = {"status": "not_checked"}
    if forecast_row is not None:
        for name, expected in (
            ("frame", parsed.frame),
            ("origin", parsed.origin),
            ("epoch_scale", parsed.epoch_scale),
            ("epoch_anchor", parsed.epoch_anchor),
        ):
            if forecast_row.get(name) != expected:
                raise ValueError(f"forecast row has incompatible {name}")
        if "epoch_s" not in forecast_row or not np.isclose(
            _finite(forecast_row["epoch_s"], "forecast epoch_s"), normalized["epoch_s"], atol=1e-9, rtol=0
        ):
            raise ValueError("forecast row epoch_s does not match reference record")
        if "horizon_s" not in forecast_row or not np.isclose(
            _finite(forecast_row["horizon_s"], "forecast horizon_s"), normalized["horizon_s"], atol=1e-9, rtol=0
        ):
            raise ValueError("forecast row horizon_s does not match reference record")
        forecast_state = forecast_row.get("estimate", forecast_row.get("state", forecast_row.get("predicted_state")))
        forecast_covariance = forecast_row.get(
            "estimate_covariance", forecast_row.get("covariance", forecast_row.get("predicted_covariance"))
        )
        if forecast_state is None or forecast_covariance is None:
            tie_in = {"status": "unavailable_missing_forecast_state_or_covariance"}
        else:
            if not np.array_equal(_vector(forecast_state, "forecast state"), normalized["estimate"]):
                raise ValueError("forecast row state does not match reference record estimate")
            if not np.array_equal(
                _covariance(forecast_covariance, "forecast covariance"), normalized["estimate_covariance"]
            ):
                raise ValueError("forecast row covariance does not match reference record estimate covariance")
            tie_in = {"status": "matched", "forecast_row_digest": _digest(dict(forecast_row))}
    try:
        white = np.linalg.solve(np.linalg.cholesky(normalized["effective_covariance"]), normalized["error"])
    except np.linalg.LinAlgError as exc:
        raise ValueError("effective error covariance must be positive definite") from exc
    return {
        "status": "validated_record",
        "curvilinear_ric": _curved_report([normalized]),
        "state_nees": float(white @ white),
        "position_nis": float(white[:3] @ white[:3]),
        "qualification_status": "unavailable_single_record",
        "member_id": normalized["member_id"],
        "independent_unit_id": normalized["independent_unit_id"],
        "epoch_s": normalized["epoch_s"],
        "horizon_s": normalized["horizon_s"],
        "frame": parsed.frame,
        "origin": parsed.origin,
        "epoch_scale": parsed.epoch_scale,
        "reference_source": parsed.reference_source,
        "reference_digest": parsed.reference_digest,
        "tie_in": tie_in,
        "effective_covariance": normalized["effective_covariance"].tolist(),
        "state_error": normalized["error"].tolist(),
    }


def reconstruct_state_reference(packet: Mapping[str, Any]) -> dict[str, Any]:
    """Recompute a report from a saved packet without invoking an estimator."""
    if not isinstance(packet, Mapping) or not isinstance(packet.get("records"), Sequence):
        raise ValueError("state-reference packet needs a records sequence")
    contract = StateReferenceContract.from_mapping(packet.get("contract", {}))
    if packet.get("contract_sha256") and packet["contract_sha256"] != contract.digest:
        raise ValueError("state-reference contract digest mismatch")
    report = compare_state_reference(
        packet["records"],
        contract,
        minimum_independent_members=packet.get("minimum_independent_members", 100),
        alpha=float(packet.get("alpha", 0.01)),
        family_test_count=packet.get("family_test_count", 1),
    )
    report["packet_sha256"] = _digest(packet)
    report["reconstructed_without_estimator"] = True
    return report


__all__ = [
    "STATE_LABELS",
    "STATE_UNITS",
    "StateReferenceContract",
    "compare_state_reference",
    "state_error_diagnostics",
    "reconstruct_state_reference",
    "validate_state_reference_record",
]
