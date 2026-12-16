"""Evidence-bound forecast and covariance qualification.

This module owns the statistical boundary between an orbit-determination
forecast and a qualification claim.  It deliberately consumes saved forecast
records rather than an estimator object, so a second analyst can reconstruct
the result without rerunning the estimator.  One record is one forecast from
one independent unit at one issue time and horizon.  Adjacent timestamps from
one arc are not independent units.

The module does not turn a synthetic consistency result into an empirical
accuracy claim.  ``evidence_class`` is retained in every report and controls
which missing-reference gates apply.  The existing
``covariance_calibration.assess_covariance`` implementation remains the
authoritative fixed-horizon NEES and containment calculation; this owner adds
the multi-horizon protocol, physical error metrics, evidence disposition,
serializable reconstruction, and statistical controls around it.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass, replace
from statistics import NormalDist
from typing import Any

import numpy as np

from sim.estimation.covariance import validate_covariance
from sim.estimation.covariance_calibration import assess_covariance, innovation_diagnostics

FORECAST_QUALIFICATION_SCHEMA_VERSION = 1
EVIDENCE_CLASSES = frozenset(
    {
        "known_synthetic_truth",
        "independent_numerical_implementation",
        "untouched_measurements",
        "separately_generated_orbit_product",
        "independent_state_reference",
    }
)
FORECAST_MODES = ("filtered", "smoothed", "predicted")
_UNSET = object()
_MISSING = object()


def _finite_float(value: Any, name: str, *, minimum: float | None = None, strictly_positive: bool = False) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be finite numeric data") from exc
    if not np.isfinite(result):
        raise ValueError(f"{name} must be finite numeric data")
    if minimum is not None and (result < minimum or (strictly_positive and result <= minimum)):
        comparator = ">" if strictly_positive else ">="
        raise ValueError(f"{name} must be {comparator} {minimum}")
    return result


def _json_value(value: Any) -> Any:
    """Convert numpy/scalar containers while rejecting non-finite values."""

    if isinstance(value, np.ndarray):
        return _json_value(value.tolist())
    if isinstance(value, (np.floating, np.integer, np.bool_)):
        value = value.item()
    if isinstance(value, Mapping):
        return {str(key): _json_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_value(item) for item in value]
    if isinstance(value, float) and not np.isfinite(value):
        raise ValueError("qualification reports cannot contain non-finite values")
    return value


def _digest(value: Any) -> str:
    encoded = json.dumps(_json_value(value), sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    return hashlib.sha256(encoded).hexdigest()


@dataclass(frozen=True)
class ForecastRequirement:
    """A physical or covariance requirement for one mode and horizon.

    Limits are optional so a protocol can record a metric without silently
    inventing an acceptance threshold.  ``coverage_probability`` refers to
    the covariance ellipsoid probability used by NEES containment.
    """

    mode: str
    horizon_s: float
    vector_rms_max: float | None = None
    position_rms_max: float | None = None
    velocity_rms_max: float | None = None
    bias_norm_max: float | None = None
    error_norm_quantile_max: float | None = None
    error_norm_quantile_probability: float = 0.95
    mean_nees_min: float | None = None
    mean_nees_max: float | None = None
    coverage_probability: float = 0.95
    coverage_min: float | None = None
    coverage_max: float | None = None

    def __post_init__(self) -> None:
        if self.mode not in FORECAST_MODES:
            raise ValueError(f"unsupported forecast mode {self.mode!r}")
        object.__setattr__(self, "horizon_s", _finite_float(self.horizon_s, "requirement horizon_s", minimum=0.0))
        for name in (
            "vector_rms_max",
            "position_rms_max",
            "velocity_rms_max",
            "bias_norm_max",
            "error_norm_quantile_max",
            "mean_nees_min",
            "mean_nees_max",
            "coverage_min",
            "coverage_max",
        ):
            value = getattr(self, name)
            if value is not None:
                value = _finite_float(value, name, minimum=0.0)
                object.__setattr__(self, name, value)
        for name in ("error_norm_quantile_probability", "coverage_probability"):
            value = _finite_float(getattr(self, name), name)
            if not 0.0 < value < 1.0:
                raise ValueError(f"{name} must be inside (0, 1)")
            object.__setattr__(self, name, value)
        if (
            self.mean_nees_min is not None
            and self.mean_nees_max is not None
            and self.mean_nees_min > self.mean_nees_max
        ):
            raise ValueError("mean_nees_min cannot exceed mean_nees_max")
        if self.coverage_min is not None and self.coverage_max is not None and self.coverage_min > self.coverage_max:
            raise ValueError("coverage_min cannot exceed coverage_max")
        for name in ("coverage_min", "coverage_max"):
            value = getattr(self, name)
            if value is not None:
                value = _finite_float(value, name, minimum=0.0)
                if value > 1.0:
                    raise ValueError(f"{name} must be inside [0, 1]")
                object.__setattr__(self, name, value)

    def to_dict(self) -> dict[str, Any]:
        return _json_value(asdict(self))


@dataclass(frozen=True)
class ForecastProtocol:
    """Frozen scope, sampling, significance, and accuracy rules."""

    regime: str
    arc_duration_s: float
    sensor_mix: tuple[str, ...]
    force_products: tuple[str, ...]
    noise_sources: tuple[str, ...]
    prior: str
    issue_time_policy: str
    horizons_s: tuple[float, ...]
    sampling_unit: str
    minimum_independent_members: int = 100
    alpha_family: float = 0.01
    family_test_count: int = 1
    power_target: float | None = None
    power_effect_size: float | None = None
    missing_data_policy: str = "unavailable"
    reference_uncertainty_required: bool = False
    modes: tuple[str, ...] = FORECAST_MODES
    coordinate_labels: tuple[str, ...] = ()
    coordinate_units: tuple[str, ...] = ()
    requirements: tuple[ForecastRequirement, ...] = ()
    horizon_tolerance_s: float = 1.0e-8

    def __post_init__(self) -> None:
        if not isinstance(self.regime, str) or not self.regime.strip():
            raise ValueError("regime must be a non-empty string")
        object.__setattr__(
            self, "arc_duration_s", _finite_float(self.arc_duration_s, "arc_duration_s", strictly_positive=True)
        )
        for field in (
            "sensor_mix",
            "force_products",
            "noise_sources",
            "horizons_s",
            "modes",
            "coordinate_labels",
            "coordinate_units",
        ):
            values = tuple(getattr(self, field))
            if field != "horizons_s" and any(not isinstance(item, str) or not item.strip() for item in values):
                raise ValueError(f"{field} must contain non-empty strings")
            object.__setattr__(self, field, values)
        # Validate the matching tolerance before using it to canonicalize the
        # declared horizons and their requirements. A frozen protocol must
        # not contain two labels that the scorer would later treat as the
        # same horizon.
        horizon_tolerance = _finite_float(self.horizon_tolerance_s, "horizon_tolerance_s", strictly_positive=True)
        object.__setattr__(self, "horizon_tolerance_s", horizon_tolerance)
        if not self.horizons_s:
            raise ValueError("at least one forecast horizon is required")
        horizons = tuple(_finite_float(item, "forecast horizon_s", minimum=0.0) for item in self.horizons_s)
        if len(set(horizons)) != len(horizons) or tuple(sorted(horizons)) != horizons:
            raise ValueError("forecast horizons must be unique and chronological")
        if any(right - left <= horizon_tolerance for left, right in zip(horizons, horizons[1:])):
            raise ValueError("forecast horizons must be separated by more than horizon_tolerance_s")
        object.__setattr__(self, "horizons_s", horizons)
        if not isinstance(self.prior, str) or not self.prior.strip():
            raise ValueError("prior must be a declared non-empty description")
        if not isinstance(self.issue_time_policy, str) or not self.issue_time_policy.strip():
            raise ValueError("issue_time_policy must be declared")
        if not isinstance(self.sampling_unit, str) or not self.sampling_unit.strip():
            raise ValueError("sampling_unit must be declared")
        if not isinstance(self.minimum_independent_members, int) or self.minimum_independent_members < 2:
            raise ValueError("minimum_independent_members must be at least two")
        object.__setattr__(self, "alpha_family", _finite_float(self.alpha_family, "alpha_family"))
        if not 0.0 < self.alpha_family < 1.0:
            raise ValueError("alpha_family must be inside (0, 1)")
        if not isinstance(self.family_test_count, int) or self.family_test_count < 1:
            raise ValueError("family_test_count must be positive")
        if self.power_target is not None:
            power_target = _finite_float(self.power_target, "power_target")
            if not 0.5 < power_target < 1.0:
                raise ValueError("power_target must be inside (0.5, 1)")
            object.__setattr__(self, "power_target", power_target)
        if self.power_effect_size is not None:
            object.__setattr__(
                self,
                "power_effect_size",
                _finite_float(self.power_effect_size, "power_effect_size", strictly_positive=True),
            )
        if (self.power_target is None) != (self.power_effect_size is None):
            raise ValueError("power_target and power_effect_size must be supplied together")
        if self.missing_data_policy not in {"unavailable", "reject"}:
            raise ValueError("missing_data_policy must be 'unavailable' or 'reject'")
        if not isinstance(self.reference_uncertainty_required, bool):
            raise ValueError("reference_uncertainty_required must be boolean")
        if not self.modes or any(mode not in FORECAST_MODES for mode in self.modes):
            raise ValueError("modes must be a non-empty subset of filtered, smoothed, predicted")
        if len(set(self.modes)) != len(self.modes):
            raise ValueError("modes must be unique")
        if (
            self.coordinate_labels
            and self.coordinate_units
            and len(self.coordinate_labels) != len(self.coordinate_units)
        ):
            raise ValueError("coordinate labels and units must have equal length")
        requirements = tuple(
            item if isinstance(item, ForecastRequirement) else ForecastRequirement(**dict(item))
            for item in self.requirements
        )
        canonical_requirements = []
        for requirement in requirements:
            matching = [
                horizon
                for mode in self.modes
                for horizon in self.horizons_s
                if requirement.mode == mode
                and np.isclose(requirement.horizon_s, horizon, atol=horizon_tolerance, rtol=0.0)
            ]
            if len(matching) != 1:
                raise ValueError("each requirement must target a declared mode and horizon")
            # Store the protocol's exact horizon label. Otherwise two
            # requirements that differ only below the matching tolerance can
            # both be accepted and requirement_for() would silently choose
            # whichever happened to be listed first.
            canonical_requirements.append(replace(requirement, horizon_s=matching[0]))
        requirements = tuple(canonical_requirements)
        keys = [(item.mode, item.horizon_s) for item in requirements]
        if len(set(keys)) != len(keys):
            raise ValueError("only one requirement may target each mode and horizon")
        object.__setattr__(self, "requirements", requirements)

    @classmethod
    def from_mapping(cls, value: Mapping[str, Any]) -> ForecastProtocol:
        """Build a protocol from a JSON-compatible frozen protocol mapping."""

        data = dict(value)
        data.pop("schema_version", None)
        if "minimum_independent_members" not in data and "minimum_members" in data:
            data["minimum_independent_members"] = data.pop("minimum_members")
        if "requirements" in data:
            data["requirements"] = tuple(
                item if isinstance(item, ForecastRequirement) else ForecastRequirement(**item)
                for item in data["requirements"]
            )
        return cls(**data)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": FORECAST_QUALIFICATION_SCHEMA_VERSION,
            "regime": self.regime,
            "arc_duration_s": self.arc_duration_s,
            "sensor_mix": list(self.sensor_mix),
            "force_products": list(self.force_products),
            "noise_sources": list(self.noise_sources),
            "prior": self.prior,
            "issue_time_policy": self.issue_time_policy,
            "horizons_s": list(self.horizons_s),
            "sampling_unit": self.sampling_unit,
            "minimum_independent_members": self.minimum_independent_members,
            "alpha_family": self.alpha_family,
            "family_test_count": self.family_test_count,
            "power_target": self.power_target,
            "power_effect_size": self.power_effect_size,
            "missing_data_policy": self.missing_data_policy,
            "reference_uncertainty_required": self.reference_uncertainty_required,
            "modes": list(self.modes),
            "coordinate_labels": list(self.coordinate_labels),
            "coordinate_units": list(self.coordinate_units),
            "requirements": [item.to_dict() for item in self.requirements],
            "horizon_tolerance_s": self.horizon_tolerance_s,
        }

    @property
    def digest(self) -> str:
        return _digest(self.to_dict())

    def requirement_for(self, mode: str, horizon_s: float) -> ForecastRequirement | None:
        for requirement in self.requirements:
            if requirement.mode == mode and np.isclose(
                requirement.horizon_s, horizon_s, atol=self.horizon_tolerance_s, rtol=0.0
            ):
                return requirement
        return None

    @property
    def required_independent_members(self) -> int:
        """Return the larger of the protocol floor and optional power gate.

        ``power_effect_size`` is a standardized two-sided mean-bias effect. It
        is a planning gate, not a post-hoc claim that a failed test had a
        particular achieved power.
        """

        if self.power_target is None:
            return self.minimum_independent_members
        alpha = self.alpha_family / (2.0 * self.family_test_count)
        z_alpha = NormalDist().inv_cdf(1.0 - alpha)
        z_power = NormalDist().inv_cdf(self.power_target)
        planned = math.ceil(((z_alpha + z_power) / self.power_effect_size) ** 2)
        return max(self.minimum_independent_members, planned)

    @property
    def power_plan(self) -> dict[str, Any]:
        if self.power_target is None:
            return {"declared": False, "method": "not_declared"}
        return {
            "declared": True,
            "method": "normal_approximation_two_sided_standardized_mean_bias",
            "target": self.power_target,
            "effect_size": self.power_effect_size,
            "required_independent_members": self.required_independent_members,
            "alpha_per_bias_test": self.alpha_family / (2.0 * self.family_test_count),
        }


def _as_array(value: Any, name: str, dimension: int | None = None) -> np.ndarray:
    array = np.asarray(value, dtype=float)
    if dimension is not None and array.shape != (dimension,):
        raise ValueError(f"{name} must have shape ({dimension},)")
    if array.ndim != 1 or not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must be a finite one-dimensional vector")
    return array


def _as_covariance(value: Any, name: str, dimension: int) -> np.ndarray:
    return validate_covariance(np.asarray(value, dtype=float), dimension, name=name).copy()


def _row_value(row: Mapping[str, Any], *names: str, default: Any = _MISSING) -> Any:
    for name in names:
        if name in row:
            return row[name]
    if default is not _MISSING:
        return default
    raise ValueError(f"forecast record is missing one of {', '.join(names)}")


def _normalize_record(row: Mapping[str, Any], protocol: ForecastProtocol, index: int) -> dict[str, Any]:
    if not isinstance(row, Mapping):
        raise ValueError(f"forecast record {index} must be a mapping")
    member_id = _row_value(row, "member_id", "trial_id", "arc_id", "independent_unit_id")
    if not isinstance(member_id, (str, int)) or not str(member_id):
        raise ValueError(f"forecast record {index} requires a non-empty member_id")
    mode = str(row.get("mode", "predicted"))
    if mode not in protocol.modes:
        raise ValueError(f"forecast record {index} has unsupported mode {mode!r}")
    horizon = _finite_float(
        _row_value(row, "horizon_s", "forecast_horizon_s"), f"record {index} horizon_s", minimum=0.0
    )
    matching = [
        item for item in protocol.horizons_s if np.isclose(item, horizon, atol=protocol.horizon_tolerance_s, rtol=0.0)
    ]
    if len(matching) != 1:
        raise ValueError(f"record {index} horizon_s {horizon} is not in the frozen protocol")
    horizon = matching[0]
    estimate = _row_value(row, "estimate", "forecast_state", "state", default=_UNSET)
    truth = _row_value(row, "truth", "truth_state", "reference", default=_UNSET)
    if estimate is _UNSET and truth is _UNSET:
        error_value = _row_value(row, "error", "forecast_error", default=_UNSET)
        if error_value is _UNSET:
            raise ValueError(f"forecast record {index} requires estimate/truth or a canonical error")
        estimate = error_value
        truth = np.zeros(len(np.asarray(error_value).reshape(-1)))
    elif estimate is _UNSET or truth is _UNSET:
        raise ValueError(f"forecast record {index} must provide both estimate and truth")
    estimate = _as_array(estimate, f"record {index} estimate")
    truth = _as_array(truth, f"record {index} truth", len(estimate))
    if protocol.coordinate_labels and len(protocol.coordinate_labels) != len(estimate):
        raise ValueError("protocol coordinate_labels dimension does not match forecast state")
    if protocol.coordinate_units and len(protocol.coordinate_units) != len(estimate):
        raise ValueError("protocol coordinate_units dimension does not match forecast state")
    covariance = _as_covariance(
        _row_value(row, "estimate_covariance", "forecast_covariance", "covariance"),
        f"record {index} estimate covariance",
        len(estimate),
    )
    reference_covariance_value = _row_value(row, "reference_covariance", "truth_covariance", default=None)
    cross_keys = {"estimate_reference_cross_covariance", "truth_estimate_cross_covariance", "cross_covariance"}
    if len(cross_keys.intersection(row)) > 1:
        raise ValueError("supply only one estimate/reference cross covariance")
    cross_value = _row_value(
        row,
        "estimate_reference_cross_covariance",
        "truth_estimate_cross_covariance",
        "cross_covariance",
        default=None,
    )
    if cross_value is not None and reference_covariance_value is None:
        raise ValueError("estimate/reference cross covariance requires reference covariance")
    reference_covariance = (
        None
        if reference_covariance_value is None
        else _as_covariance(reference_covariance_value, f"record {index} reference covariance", len(estimate))
    )
    cross = None if cross_value is None else np.asarray(cross_value, dtype=float)
    if cross is not None:
        if "truth_estimate_cross_covariance" in row:
            cross = cross.T
        if cross.shape != covariance.shape or not np.all(np.isfinite(cross)):
            raise ValueError(f"record {index} estimate/reference cross covariance shape or finiteness is invalid")
        validate_covariance(
            np.block([[covariance, cross], [cross.T, reference_covariance]]),
            2 * len(estimate),
            name=f"record {index} joint estimate/reference covariance",
        )
    effective = covariance
    if reference_covariance is not None:
        effective = covariance + reference_covariance
        if cross is not None:
            effective = effective - cross - cross.T
        effective = _as_covariance(effective, f"record {index} effective error covariance", len(estimate))
    return {
        "member_id": str(member_id),
        "mode": mode,
        "horizon_s": horizon,
        "estimate": estimate,
        "truth": truth,
        "error": estimate - truth,
        "estimate_covariance": covariance,
        "reference_covariance": reference_covariance,
        "cross_covariance": cross,
        "independence": row.get("independence", row.get("reference_dependence")),
        "effective_covariance": effective,
        "arc_id": row.get("arc_id", member_id),
        "independent_unit_id": row.get("independent_unit_id", member_id),
        "sequence_id": row.get("sequence_id", row.get("arc_id", member_id)),
        "sequence_index": row.get("sequence_index", row.get("sample_index")),
        "issue_time_s": row.get("issue_time_s"),
    }


def _requirement_checks(metrics: Mapping[str, Any], requirement: ForecastRequirement | None) -> dict[str, Any]:
    if requirement is None:
        return {"declared": False, "passed": True, "checks": {}, "margins": {}}
    checks: dict[str, bool] = {}
    margins: dict[str, float] = {}

    def upper(name: str, limit: float | None) -> None:
        if limit is None:
            return
        observed = float(metrics[name])
        checks[name] = observed <= limit
        margins[name] = limit - observed

    def lower(name: str, limit: float | None) -> None:
        if limit is None:
            return
        observed = float(metrics[name])
        checks[name] = observed >= limit
        margins[name] = observed - limit

    upper("vector_rms", requirement.vector_rms_max)
    upper("position_rms", requirement.position_rms_max)
    upper("velocity_rms", requirement.velocity_rms_max)
    upper("bias_norm", requirement.bias_norm_max)
    upper("error_norm_quantile", requirement.error_norm_quantile_max)
    lower("mean_nees", requirement.mean_nees_min)
    upper("mean_nees", requirement.mean_nees_max)
    coverage = metrics.get("coverage_at_requirement_probability")
    if requirement.coverage_min is not None:
        checks["coverage"] = coverage is not None and coverage >= requirement.coverage_min
        margins["coverage"] = None if coverage is None else coverage - requirement.coverage_min
    if requirement.coverage_max is not None:
        checks["coverage_upper"] = coverage is not None and coverage <= requirement.coverage_max
        margins["coverage_upper"] = None if coverage is None else requirement.coverage_max - coverage
    return {
        "declared": True,
        "passed": all(checks.values()) if checks else True,
        "checks": checks,
        "margins": margins,
        "requirement": requirement.to_dict(),
    }


def _error_metrics(
    errors: np.ndarray, covariance_report: Mapping[str, Any], requirement: ForecastRequirement | None
) -> dict[str, Any]:
    dimension = errors.shape[1]
    norms = np.linalg.norm(errors, axis=1)
    component_rms = np.sqrt(np.mean(errors**2, axis=0))
    metrics: dict[str, Any] = {
        "dimension": dimension,
        "rms": component_rms.tolist(),
        "vector_rms": float(np.sqrt(np.mean(norms**2))),
        "bias": np.mean(errors, axis=0).tolist(),
        "bias_norm": float(np.linalg.norm(np.mean(errors, axis=0))),
        "error_norm_quantiles": {
            str(probability): float(np.quantile(norms, probability)) for probability in (0.5, 0.9, 0.95, 0.99)
        },
        "position_rms": float(np.sqrt(np.mean(np.sum(errors[:, :3] ** 2, axis=1)))) if dimension >= 3 else None,
        "velocity_rms": float(np.sqrt(np.mean(np.sum(errors[:, 3:6] ** 2, axis=1)))) if dimension >= 6 else None,
        "mean_nees": float(covariance_report["mean_nees"]),
    }
    coverage = (
        next(
            (
                row["fraction"]
                for row in covariance_report["coverage"]
                if np.isclose(row["probability"], requirement.coverage_probability)
            ),
            None,
        )
        if requirement is not None
        else None
    )
    metrics["coverage_at_requirement_probability"] = coverage
    if requirement is not None:
        metrics["error_norm_quantile"] = float(np.quantile(norms, requirement.error_norm_quantile_probability))
    return metrics


def _temporal_whiteness(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Describe lag-one whitened forecast error without pooling across arcs."""

    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        if row["sequence_index"] is not None:
            groups[str(row["sequence_id"])].append(dict(row))
    if not groups:
        return {"status": "unavailable_no_sequence_indices", "arcs": 0}
    acfs = []
    for values in groups.values():
        values.sort(key=lambda item: float(item["sequence_index"]))
        if len(values) < 3 or len({item["horizon_s"] for item in values}) > 1:
            continue
        errors = np.asarray([item["error"] for item in values])
        covariance = np.asarray([item["effective_covariance"] for item in values])
        whitened = np.stack(
            [np.linalg.solve(np.linalg.cholesky(p), error) for error, p in zip(errors, covariance, strict=True)]
        )
        left = whitened[:-1] - np.mean(whitened[:-1], axis=0)
        right = whitened[1:] - np.mean(whitened[1:], axis=0)
        denominator = np.sqrt(np.sum(left**2, axis=0) * np.sum(right**2, axis=0))
        with np.errstate(divide="ignore", invalid="ignore"):
            acf = np.divide(
                np.sum(left * right, axis=0), denominator, where=denominator > 0, out=np.full(denominator.shape, np.nan)
            )
        acfs.append(acf)
    if not acfs:
        return {"status": "unavailable_insufficient_sequence_samples", "arcs": 0}
    values = np.asarray(acfs)
    return {
        "status": "descriptive_only",
        "arcs": int(len(values)),
        "lag1_by_component": [None if not np.isfinite(item) else float(item) for item in np.mean(values, axis=0)],
        "absolute_max_lag1": float(np.nanmax(np.abs(values))) if np.any(np.isfinite(values)) else None,
        "scope": "raw forecast-error dependence; full joint prediction covariance is required for a whiteness gate",
    }


def _score_group(
    rows: Sequence[dict[str, Any]],
    protocol: ForecastProtocol,
    mode: str,
    horizon_s: float,
    *,
    reference_required: bool = False,
) -> dict[str, Any]:
    requirement = protocol.requirement_for(mode, horizon_s)
    if not rows:
        return {
            "mode": mode,
            "horizon_s": horizon_s,
            "status": "unavailable",
            "eligibility": {"reason": "no_records_for_declared_mode_and_horizon", "independent_member_count": 0},
            "missing": ["forecast records"],
            "requirement": None if requirement is None else requirement.to_dict(),
        }
    ids = [row["member_id"] for row in rows]
    if len(set(ids)) != len(ids):
        raise ValueError(f"duplicate independent member at mode={mode!r}, horizon_s={horizon_s}")
    for field in ("arc_id", "independent_unit_id"):
        units = [row[field] for row in rows]
        if any(u is None or not str(u).strip() for u in units) or len(set(map(str, units))) != len(rows):
            raise ValueError(f"missing or repeated {field} at mode={mode!r}, horizon_s={horizon_s}")
    errors = np.asarray([row["error"] for row in rows])
    covariances = np.asarray([row["estimate_covariance"] for row in rows])
    reference_covariances = None
    cross_covariances = None
    if any(row["reference_covariance"] is not None for row in rows):
        if not all(row["reference_covariance"] is not None for row in rows):
            return {
                "mode": mode,
                "horizon_s": horizon_s,
                "status": "unavailable",
                "eligibility": {
                    "reason": "reference_covariance_missing_for_some_members",
                    "independent_member_count": len(rows),
                },
                "missing": ["reference covariance for every member"],
                "requirement": None if requirement is None else requirement.to_dict(),
            }
        reference_covariances = np.asarray([row["reference_covariance"] for row in rows])
        cross_covariances = np.asarray(
            [
                row["cross_covariance"]
                if row["cross_covariance"] is not None
                else np.zeros_like(row["estimate_covariance"])
                for row in rows
            ]
        )
    if (protocol.reference_uncertainty_required or reference_required) and reference_covariances is None:
        return {
            "mode": mode,
            "horizon_s": horizon_s,
            "status": "unavailable",
            "eligibility": {"reason": "reference_uncertainty_not_supplied", "independent_member_count": len(rows)},
            "missing": ["reference covariance and cross covariance"],
            "requirement": None if requirement is None else requirement.to_dict(),
        }
    if reference_covariances is not None:
        unknown_dependence = [
            row["member_id"]
            for row in rows
            if row["reference_covariance"] is not None
            and row["cross_covariance"] is None
            and row["independence"] not in {"independent", "independent_reference"}
        ]
        if unknown_dependence:
            return {
                "mode": mode,
                "horizon_s": horizon_s,
                "status": "unavailable",
                "eligibility": {
                    "reason": "estimate_reference_dependence_is_unknown",
                    "independent_member_count": len(rows),
                    "members_with_unknown_dependence": unknown_dependence,
                },
                "missing": [
                    "explicit zero cross covariance with independent-reference declaration or known cross covariance"
                ],
                "requirement": None if requirement is None else requirement.to_dict(),
            }
    probabilities = [0.5, 0.9, 0.95, 0.99]
    if requirement is not None and requirement.coverage_probability not in probabilities:
        probabilities.append(requirement.coverage_probability)
    covariance_report = assess_covariance(
        errors,
        covariances,
        trial_ids=ids,
        reference_covariances=reference_covariances,
        estimate_reference_cross_covariances=cross_covariances,
        alpha=protocol.alpha_family,
        family_test_count=protocol.family_test_count,
        minimum_members=protocol.required_independent_members,
        probabilities=probabilities,
    )
    metrics = _error_metrics(errors, covariance_report, requirement)
    checks = _requirement_checks(metrics, requirement)
    covariance_passed = bool(covariance_report["passed"])
    required = max(100 if reference_required else 2, protocol.required_independent_members)
    enough = len(rows) >= required
    status = "passed" if enough and covariance_passed and checks["passed"] else "failed"
    return {
        "mode": mode,
        "horizon_s": horizon_s,
        "status": status,
        "eligibility": {
            "independent_member_count": len(rows),
            "minimum_independent_members": protocol.minimum_independent_members,
            "required_independent_members": required,
            "sufficient_independent_members": enough,
            "reference_uncertainty_included": reference_covariances is not None,
        },
        "covariance": covariance_report,
        "metrics": metrics,
        "requirements": checks,
        "temporal_dependence": _temporal_whiteness(rows),
    }


def _prepare_protocol(protocol: ForecastProtocol | Mapping[str, Any]) -> ForecastProtocol:
    return protocol if isinstance(protocol, ForecastProtocol) else ForecastProtocol.from_mapping(protocol)


def qualify_forecast_records(
    records: Iterable[Mapping[str, Any]],
    protocol: ForecastProtocol | Mapping[str, Any],
    *,
    evidence_class: str = "known_synthetic_truth",
    reconstructed: bool = False,
) -> dict[str, Any]:
    """Score saved multi-horizon forecast records under a frozen protocol.

    ``records`` may be ordinary JSON-decoded dictionaries.  The function
    validates all rows before scoring, rejects duplicate independent units at a
    fixed mode/horizon, and leaves missing mode/horizon combinations explicitly
    unavailable.  It never drops a malformed row as an outlier.
    """

    protocol = _prepare_protocol(protocol)
    if evidence_class not in EVIDENCE_CLASSES:
        raise ValueError(f"unknown evidence_class {evidence_class!r}")
    normalized = [_normalize_record(row, protocol, index) for index, row in enumerate(records)]
    grouped: dict[tuple[str, float], list[dict[str, Any]]] = defaultdict(list)
    for row in normalized:
        grouped[(row["mode"], row["horizon_s"])].append(row)
    groups = [
        _score_group(
            grouped.get((mode, horizon), []),
            protocol,
            mode,
            horizon,
            reference_required=evidence_class == "independent_state_reference",
        )
        for mode in protocol.modes
        for horizon in protocol.horizons_s
    ]
    statuses = [group["status"] for group in groups]
    if any(status == "failed" for status in statuses):
        verdict = "failed"
    elif any(status == "passed" for status in statuses):
        verdict = "passed" if all(status == "passed" for status in statuses) else "partial"
    else:
        verdict = "unavailable"
    predicted = [group for group in groups if group["mode"] == "predicted"]
    last_tested_horizon = None
    for group in predicted:
        if group["status"] != "passed":
            break
        last_tested_horizon = group["horizon_s"]
    claim_limits = {
        "known_synthetic_truth": "consistency for the stated synthetic simulation population",
        "independent_numerical_implementation": "agreement under matched conventions and tested inputs",
        "untouched_measurements": "predictive performance in observation space, not state accuracy",
        "separately_generated_orbit_product": "agreement with the supplied product and its conventions",
        "independent_state_reference": "empirical state consistency within the tested envelope when reference uncertainty and dependence are characterized",
    }
    report = {
        "schema_version": FORECAST_QUALIFICATION_SCHEMA_VERSION,
        "verdict": verdict,
        "evidence_class": evidence_class,
        "claim_limit": claim_limits[evidence_class],
        "reconstructed_from_saved_records": bool(reconstructed),
        "protocol": protocol.to_dict(),
        "protocol_sha256": protocol.digest,
        "record_count": len(normalized),
        "sampling_sha256": _digest(
            [
                evidence_class,
                [
                    {
                        key: row[key]
                        for key in (
                            "member_id",
                            "arc_id",
                            "independent_unit_id",
                            "sequence_id",
                            "sequence_index",
                            "issue_time_s",
                            "independence",
                        )
                    }
                    for row in normalized
                ],
            ]
        ),
        "record_sha256": _digest(
            [
                {
                    "member_id": row["member_id"],
                    "mode": row["mode"],
                    "horizon_s": row["horizon_s"],
                    "estimate": row["estimate"].tolist(),
                    "truth": row["truth"].tolist(),
                    "estimate_covariance": row["estimate_covariance"].tolist(),
                    "reference_covariance": None
                    if row["reference_covariance"] is None
                    else row["reference_covariance"].tolist(),
                    "cross_covariance": None if row["cross_covariance"] is None else row["cross_covariance"].tolist(),
                }
                for row in normalized
            ]
        ),
        "groups": groups,
        "last_tested_passing_predicted_horizon_s": last_tested_horizon,
        "limitations": [
            "independent-member count is evaluated per mode and horizon; timestamps within one arc do not increase it",
            "a passing covariance test is not independent physical-model validation",
            "untested horizons and unavailable reference uncertainty remain open",
        ],
    }
    return _json_value(report)


def reconstruct_forecast_report(
    saved_records_or_packet: Sequence[Mapping[str, Any]] | Mapping[str, Any],
    protocol: ForecastProtocol | Mapping[str, Any] | None = None,
    *,
    evidence_class: str = "known_synthetic_truth",
) -> dict[str, Any]:
    """Recreate a qualification report from saved records or a saved packet.

    A packet may contain ``records`` and a serialized ``protocol``.  If a
    caller supplies a protocol, its digest must match the packet to prevent a
    changed requirement from being mistaken for a replay.
    """

    if isinstance(saved_records_or_packet, Mapping):
        packet = saved_records_or_packet
        records = packet.get("records")
        if not isinstance(records, Sequence):
            raise ValueError("saved packet must contain a records sequence")
        packet_protocol = packet.get("protocol")
        if protocol is None:
            if not isinstance(packet_protocol, Mapping):
                raise ValueError("saved packet must contain a serialized protocol")
            protocol = ForecastProtocol.from_mapping(packet_protocol)
        else:
            parsed = _prepare_protocol(protocol)
            if packet.get("protocol_sha256") and packet["protocol_sha256"] != parsed.digest:
                raise ValueError("saved packet protocol digest does not match the supplied protocol")
            protocol = parsed
        if "protocol_sha256" in packet and packet["protocol_sha256"] != protocol.digest:
            raise ValueError("saved packet protocol digest does not match the supplied protocol")
        if packet_protocol is not None and ForecastProtocol.from_mapping(packet_protocol).digest != protocol.digest:
            raise ValueError("serialized protocol digest does not match the supplied protocol")
        if "evidence_class" in packet:
            if evidence_class != "known_synthetic_truth" and packet["evidence_class"] != evidence_class:
                raise ValueError("saved packet evidence class does not match replay")
            evidence_class = packet["evidence_class"]
    else:
        records = saved_records_or_packet
        if protocol is None:
            raise ValueError("protocol is required when reconstructing from a record sequence")
    result = qualify_forecast_records(records, protocol, evidence_class=evidence_class, reconstructed=True)
    if isinstance(saved_records_or_packet, Mapping):
        for key in ("record_sha256", "sampling_sha256"):
            if key in packet and packet[key] != result[key]:
                raise ValueError(f"saved packet {key} does not match records")
    return result


def records_from_error_members(
    members: Iterable[Mapping[str, Any]],
    *,
    horizon_s: float,
    phase: str = "forecast",
    mode: str = "predicted",
) -> list[dict[str, Any]]:
    """Adapt saved error/covariance members from an existing qualification run.

    Existing covariance campaigns intentionally save errors rather than a
    redundant estimate/truth pair.  This adapter preserves that representation
    while producing the canonical record contract.  It performs no fitting,
    filtering, rejection, or rescaling.
    """

    if not isinstance(phase, str) or not phase.strip():
        raise ValueError("phase must be a non-empty string")
    rows = []
    error_names = (f"{phase}_error", "forecast_error") if phase == "forecast" else (f"{phase}_error",)
    covariance_names = (
        (f"{phase}_covariance", "forecast_covariance") if phase == "forecast" else (f"{phase}_covariance",)
    )
    for index, member in enumerate(members):
        if not isinstance(member, Mapping):
            raise ValueError(f"error member {index} must be a mapping")
        member_id = _row_value(member, "member_id", "trial_id", "arc_id", "independent_unit_id")
        error = _row_value(member, *error_names, default=_UNSET)
        covariance = _row_value(member, *covariance_names, default=_UNSET)
        if error is _UNSET or covariance is _UNSET:
            raise ValueError(f"error member {index} is missing {phase} error or covariance")
        row: dict[str, Any] = {
            "member_id": member_id,
            "mode": mode,
            "horizon_s": horizon_s,
            "error": np.asarray(error, dtype=float).tolist(),
            "covariance": np.asarray(covariance, dtype=float).tolist(),
        }
        for name in (
            "arc_id",
            "independent_unit_id",
            "independence",
            "reference_dependence",
            "truth_estimate_cross_covariance",
            "reference_covariance",
            "truth_covariance",
            "estimate_reference_cross_covariance",
            "cross_covariance",
        ):
            if name in member:
                row[name] = member[name]
        if "sequence_id" in member:
            row["sequence_id"] = member["sequence_id"]
        if "sequence_index" in member or "sample_index" in member:
            row["sequence_index"] = member.get("sequence_index", member.get("sample_index"))
        rows.append(row)
    return rows


def qualify_innovation_records(
    records: Iterable[Mapping[str, Any]],
    protocol: ForecastProtocol | Mapping[str, Any],
    *,
    evidence_class: str = "untouched_measurements",
) -> dict[str, Any]:
    """Score untouched measurement innovations with terminal NIS and whiteness.

    Each row contains ``member_id``, ``horizon_s``, ``sequence_index``,
    ``innovation`` and ``innovation_covariance``.  Rows are grouped into
    independent arcs before calling the existing NIS/whiteness owner.
    At each horizon, a declared arc or independent unit may belong to
    only one member. Multiple samples do not increase the member count.
    """

    protocol = _prepare_protocol(protocol)
    if evidence_class != "untouched_measurements":
        raise ValueError("innovation qualification requires evidence_class='untouched_measurements'")
    grouped: dict[float, dict[str, list[tuple[int, np.ndarray, np.ndarray]]]] = defaultdict(lambda: defaultdict(list))
    identities = {}
    owners = {}
    required = max(100, protocol.required_independent_members)
    for index, row in enumerate(records):
        if not isinstance(row, Mapping):
            raise ValueError(f"innovation record {index} must be a mapping")
        member = _row_value(row, "member_id", "trial_id", "arc_id", "independent_unit_id")
        if not isinstance(member, (str, int)) or isinstance(member, bool) or not str(member).strip():
            raise ValueError(f"innovation record {index} requires a non-empty member_id")
        member_id = str(member).strip()
        horizon = _finite_float(
            _row_value(row, "horizon_s", "forecast_horizon_s"), f"innovation record {index} horizon_s", minimum=0.0
        )
        matches = [
            item
            for item in protocol.horizons_s
            if np.isclose(item, horizon, atol=protocol.horizon_tolerance_s, rtol=0.0)
        ]
        if len(matches) != 1:
            raise ValueError(f"innovation record {index} horizon must match exactly one frozen horizon")
        for field in ("arc_id", "independent_unit_id"):
            unit = row.get(field, member_id)
            if not isinstance(unit, (str, int)) or isinstance(unit, bool) or not str(unit).strip():
                raise ValueError(f"innovation record {index} requires a non-empty {field}")
            identity = str(unit).strip()
            if identities.setdefault((matches[0], member_id, field), identity) != identity:
                raise ValueError(f"innovation member {member_id} changed {field}")
            if owners.setdefault((matches[0], field, identity), member_id) != member_id:
                raise ValueError(f"repeated {field} across innovation members at horizon {matches[0]}")
        sequence_index = _row_value(row, "sequence_index", "sample_index", "time_index")
        if not isinstance(sequence_index, (int, np.integer)) or sequence_index < 0:
            raise ValueError("innovation sequence_index must be a nonnegative integer")
        innovation = np.asarray(_row_value(row, "innovation"), dtype=float)
        covariance = np.asarray(_row_value(row, "innovation_covariance"), dtype=float)
        if innovation.ndim != 1 or not np.all(np.isfinite(innovation)):
            raise ValueError("innovation must be a finite vector")
        validate_covariance(covariance, len(innovation), name="innovation covariance")
        grouped[matches[0]][member_id].append((int(sequence_index), innovation, covariance))
    horizon_reports = []
    for horizon in protocol.horizons_s:
        members = grouped.get(horizon, {})
        if not members:
            horizon_reports.append({"horizon_s": horizon, "status": "unavailable", "reason": "no innovation records"})
            continue
        ids = sorted(members)
        arcs = []
        arc_ids = []
        covariances = []
        missing = []
        for member_id in ids:
            values = sorted(members[member_id], key=lambda item: item[0])
            if len(values) < 3:
                missing.append({"member_id": member_id, "reason": "fewer than three innovation samples"})
                continue
            if len({value[0] for value in values}) != len(values):
                raise ValueError(f"duplicate innovation sequence index for member {member_id}")
            arcs.append(np.asarray([value[1] for value in values]))
            covariances.append(np.asarray([value[2] for value in values]))
            arc_ids.append(member_id)
        if not arcs:
            horizon_reports.append({"horizon_s": horizon, "status": "unavailable", "missing": missing})
            continue
        dimensions = {arc.shape[1] for arc in arcs}
        lengths = {len(arc) for arc in arcs}
        if len(dimensions) != 1 or len(lengths) != 1:
            raise ValueError("innovation arcs at one horizon must have matched cadence and component dimensions")
        report = innovation_diagnostics(
            np.asarray(arcs),
            np.asarray(covariances),
            trial_ids=arc_ids,
            alpha=protocol.alpha_family,
            minimum_members=required,
        )
        enough = len(arcs) >= required
        status = "passed" if enough and report["passed"] else "failed"
        horizon_reports.append(
            {
                "horizon_s": horizon,
                "status": status,
                "eligibility": {
                    "independent_member_count": len(arcs),
                    "minimum_independent_members": protocol.minimum_independent_members,
                    "required_independent_members": required,
                    "sufficient_independent_members": enough,
                    "incomplete_members": missing,
                },
                "innovation": report,
            }
        )
    statuses = [item["status"] for item in horizon_reports]
    verdict = (
        "failed"
        if "failed" in statuses
        else "passed"
        if statuses and all(item == "passed" for item in statuses)
        else "unavailable"
    )
    return _json_value(
        {
            "schema_version": FORECAST_QUALIFICATION_SCHEMA_VERSION,
            "verdict": verdict,
            "evidence_class": evidence_class,
            "claim_limit": "predictive performance in observation space, not state accuracy",
            "protocol": protocol.to_dict(),
            "protocol_sha256": protocol.digest,
            "horizons": horizon_reports,
            "limitations": [
                "terminal NIS is scored per independent arc; adjacent samples are not independent members",
                "full temporal whiteness requires the joint prediction covariance, not raw lag correlation alone",
            ],
        }
    )


def simulate_gaussian_forecasts(
    protocol: ForecastProtocol | Mapping[str, Any],
    covariance: np.ndarray | Mapping[float, np.ndarray],
    *,
    members: int | None = None,
    seed: int = 0,
    truth_covariance_scale: float = 1.0,
    reported_covariance_scale: float = 1.0,
    bias: Sequence[float] | None = None,
    mode: str = "predicted",
) -> list[dict[str, Any]]:
    """Generate statistical controls, not physical trajectories.

    This helper is intentionally limited to a zero-mean Gaussian population
    for protocol tests and power/sensitivity checks.  It must not be used as a
    substitute for an OEL propagator, measurement model, or real-data study.
    The returned rows are ordinary JSON-compatible forecast records.
    """

    protocol = _prepare_protocol(protocol)
    if mode not in protocol.modes:
        raise ValueError(f"mode {mode!r} is not enabled by the protocol")
    count = protocol.required_independent_members if members is None else members
    if not isinstance(count, int) or count < 2:
        raise ValueError("members must be at least two")
    truth_scale = _finite_float(truth_covariance_scale, "truth_covariance_scale", strictly_positive=True)
    report_scale = _finite_float(reported_covariance_scale, "reported_covariance_scale", strictly_positive=True)
    if isinstance(covariance, Mapping):
        covariances = {
            float(horizon): _as_covariance(value, "simulation covariance", len(np.asarray(value)))
            for horizon, value in covariance.items()
        }
    else:
        array = np.asarray(covariance, dtype=float)
        covariances = {
            horizon: _as_covariance(array, "simulation covariance", array.shape[0]) for horizon in protocol.horizons_s
        }
    if any(
        not any(np.isclose(key, horizon, atol=protocol.horizon_tolerance_s, rtol=0.0) for key in covariances)
        for horizon in protocol.horizons_s
    ):
        raise ValueError("simulation covariance must provide every declared horizon")
    dimension = next(iter(covariances.values())).shape[0]
    offset = np.zeros(dimension) if bias is None else _as_array(bias, "simulation bias", dimension)
    rng = np.random.default_rng(seed)
    records = []
    for member in range(count):
        for horizon in protocol.horizons_s:
            nominal = next(
                value
                for key, value in covariances.items()
                if np.isclose(key, horizon, atol=protocol.horizon_tolerance_s, rtol=0.0)
            )
            truth = np.zeros(dimension)
            error = rng.multivariate_normal(np.zeros(dimension), nominal * truth_scale) + offset
            records.append(
                {
                    "member_id": f"synthetic:{member:04d}",
                    "mode": mode,
                    "horizon_s": horizon,
                    "estimate": (truth + error).tolist(),
                    "truth": truth.tolist(),
                    "estimate_covariance": (nominal * report_scale).tolist(),
                }
            )
    return records


__all__ = [
    "EVIDENCE_CLASSES",
    "FORECAST_MODES",
    "FORECAST_QUALIFICATION_SCHEMA_VERSION",
    "ForecastProtocol",
    "ForecastRequirement",
    "qualify_forecast_records",
    "qualify_innovation_records",
    "records_from_error_members",
    "reconstruct_forecast_report",
    "simulate_gaussian_forecasts",
]
