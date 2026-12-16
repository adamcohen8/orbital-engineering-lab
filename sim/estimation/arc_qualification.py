"""Qualification of pre-frozen, independent orbit-forecast arcs.

This is the small population-level boundary around the forecast scoring
owners.  It deliberately accepts saved forecast records and never fits an
estimator, selects a force model, or chooses a reference after looking at the
error.  A record is one issue time and one declared horizon.  Rows from the
same issue, station pass, arc, or correlation group are not silently counted
as independent issues.

The release workflow starts with :func:`lock_arc_forecasts`, which accepts only
forecasts and a frozen protocol.  After the lock digest is retained externally,
:func:`score_locked_arc_forecasts` joins blind references by exact case key.
The post-hoc :func:`freeze_scored_arc_forecasts` and
:func:`replay_scored_arc_qualification` functions remain available for audit
of an already joined packet, but cannot serve as the release-time lock.
State vectors use OEL's native ``km, km/s`` Cartesian convention by default.
Position and velocity accuracy metrics are reported in metres and
metres/second, while NEES remains dimensionless.
"""

from __future__ import annotations

import hashlib
import json
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
from scipy.stats import chi2

from sim.estimation.covariance import validate_covariance
from sim.estimation.covariance_calibration import assess_covariance
from sim.estimation.forecast_verification import verify_forecast_partition

ARC_QUALIFICATION_SCHEMA_VERSION = 1
_STATE_DIMENSION = 6
_STATE_UNITS = ("km", "km", "km", "km/s", "km/s", "km/s")
_MISSING = object()
_REFERENCE_FIELDS = frozenset(
    {
        "reference_state",
        "truth_state",
        "truth",
        "reference",
        "reference_covariance",
        "truth_covariance",
        "estimate_reference_cross_covariance",
        "truth_estimate_cross_covariance",
        "cross_covariance",
        "reference_dependence",
        "reference_id",
        "reference_source_digest",
        "reference_ancestry_id",
        "reference_parent_id",
        "reference_digest",
        "reference_evidence_identity",
        "independence",
        "error",
        "forecast_error",
    }
)
_PARTITION_FIELDS = frozenset(
    {
        "forecast_origin_s",
        "forecast_time_s",
        "fit_end_s",
        "fit_times_s",
        "fit_sample_ids",
        "forecast_sample_ids",
    }
)
_EVIDENCE_IDENTITY_FIELDS = (
    "forecast_evidence_identity",
    "evidence_identity",
    "evidence_id",
    "packet_id",
)
_REFERENCE_IDENTITY_FIELDS = ("evidence_identity", "reference_evidence_identity")
_REFERENCE_COVARIANCE_FIELDS = ("reference_covariance", "truth_covariance")
_CROSS_COVARIANCE_FIELDS = (
    "estimate_reference_cross_covariance",
    "truth_estimate_cross_covariance",
    "cross_covariance",
)


def _jsonable(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return _jsonable(value.tolist())
    if isinstance(value, (np.integer, np.floating, np.bool_)):
        value = value.item()
    if isinstance(value, Mapping):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_jsonable(item) for item in value]
    if isinstance(value, float) and not np.isfinite(value):
        raise ValueError("qualification evidence cannot contain non-finite values")
    return value


def _digest(value: Any) -> str:
    payload = json.dumps(_jsonable(value), sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    return hashlib.sha256(payload).hexdigest()


def _finite(value: Any, name: str, *, minimum: float | None = None, positive: bool = False) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be finite numeric data") from exc
    if not np.isfinite(result):
        raise ValueError(f"{name} must be finite numeric data")
    if minimum is not None and (result < minimum or positive and result <= minimum):
        comparator = ">" if positive else ">="
        raise ValueError(f"{name} must be {comparator} {minimum}")
    return result


def _text(value: Any, name: str, *, required: bool = True) -> str | None:
    if value is None and not required:
        return None
    if not isinstance(value, (str, int)) or isinstance(value, bool) or not str(value).strip():
        raise ValueError(f"{name} must be a non-empty identifier")
    return str(value)


@dataclass(frozen=True)
class ArcMetricGate:
    """A predeclared two-sided or one-sided acceptance bound.

    The gate is applied conservatively to the requested bootstrap confidence
    bound.  For an upper limit the confidence upper bound must pass.  For a
    lower limit the confidence lower bound must pass.
    """

    metric: str
    lower: float | None = None
    upper: float | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.metric, str) or not self.metric.strip():
            raise ValueError("metric gate name must be non-empty")
        if self.lower is None and self.upper is None:
            raise ValueError("metric gate requires a lower or upper bound")
        for field in ("lower", "upper"):
            value = getattr(self, field)
            if value is not None:
                object.__setattr__(self, field, _finite(value, f"metric gate {field}"))
        if self.lower is not None and self.upper is not None and self.lower > self.upper:
            raise ValueError("metric gate lower cannot exceed upper")

    @classmethod
    def from_mapping(cls, value: Mapping[str, Any]) -> ArcMetricGate:
        data = dict(value)
        if "name" in data and "metric" not in data:
            data["metric"] = data.pop("name")
        return cls(**data)

    def to_dict(self) -> dict[str, Any]:
        return _jsonable(asdict(self))


@dataclass(frozen=True)
class ArcQualificationProtocol:
    """Frozen population scope and integrity policy.

    ``regime="all"`` discovers regimes in the saved rows.  Otherwise every
    row must belong to the named regime.  To qualify more than one regime,
    supply ``regimes`` and use ``regime="all"``.
    """

    regime: str = "all"
    horizon_s: float = 0.0
    minimum_independent_issues: int = 100
    minimum_samples_per_issue: int = 1
    alpha: float = 0.01
    confidence: float = 0.95
    coverage_probability: float = 0.95
    evidence_class: str = "known_synthetic_truth"
    state_units: tuple[str, ...] = _STATE_UNITS
    regimes: tuple[str, ...] = ()
    metric_gates: tuple[ArcMetricGate, ...] = ()
    reference_ancestry_policy: str = "unique_reference"
    require_reference_uncertainty: bool = False
    require_evidence_identity: bool = True
    require_source_digests: bool = False
    require_partition_integrity: bool = False
    evidence_identity: str | None = None
    development_issue_ids: tuple[str, ...] = ()
    bootstrap_replicates: int = 2000
    bootstrap_seed: int = 1600
    horizon_tolerance_s: float = 1.0e-6

    def __post_init__(self) -> None:
        if not isinstance(self.regime, str) or not self.regime.strip():
            raise ValueError("regime must be a non-empty string")
        object.__setattr__(self, "horizon_s", _finite(self.horizon_s, "horizon_s", minimum=0.0, positive=True))
        for name in (
            "minimum_independent_issues",
            "minimum_samples_per_issue",
            "bootstrap_replicates",
            "bootstrap_seed",
        ):
            value = getattr(self, name)
            if not isinstance(value, int) or isinstance(value, bool):
                raise ValueError(f"{name} must be an integer")
            if name == "minimum_independent_issues" and value < 2:
                raise ValueError("minimum_independent_issues must be at least two")
            if name == "minimum_samples_per_issue" and value < 1:
                raise ValueError("minimum_samples_per_issue must be positive")
            if name == "bootstrap_replicates" and value < 100:
                raise ValueError("bootstrap_replicates must be at least 100")
            if name == "bootstrap_seed" and value < 0:
                raise ValueError("bootstrap_seed must be nonnegative")
        object.__setattr__(self, "alpha", _finite(self.alpha, "alpha"))
        object.__setattr__(self, "confidence", _finite(self.confidence, "confidence"))
        object.__setattr__(self, "coverage_probability", _finite(self.coverage_probability, "coverage_probability"))
        if not 0.0 < self.alpha < 1.0 or not 0.5 < self.confidence < 1.0 or not 0.0 < self.coverage_probability < 1.0:
            raise ValueError("alpha and coverage_probability must be inside (0,1), confidence inside (0.5,1)")
        object.__setattr__(self, "state_units", tuple(self.state_units))
        if self.state_units != _STATE_UNITS:
            raise ValueError("arc qualification requires OEL native state units km and km/s")
        regimes = tuple(self.regimes)
        if any(not isinstance(item, str) or not item.strip() for item in regimes):
            raise ValueError("regimes must contain non-empty strings")
        if len(set(regimes)) != len(regimes):
            raise ValueError("regimes must be unique")
        if self.regime != "all" and regimes and self.regime not in regimes:
            raise ValueError("regime must be present in regimes")
        object.__setattr__(self, "regimes", regimes)
        gates = tuple(
            item if isinstance(item, ArcMetricGate) else ArcMetricGate.from_mapping(item) for item in self.metric_gates
        )
        if len({item.metric for item in gates}) != len(gates):
            raise ValueError("metric gates must have unique metric names")
        object.__setattr__(self, "metric_gates", gates)
        if self.reference_ancestry_policy not in {"none", "declared", "unique_reference", "independent"}:
            raise ValueError("unsupported reference_ancestry_policy")
        if not isinstance(self.require_reference_uncertainty, bool):
            raise ValueError("require_reference_uncertainty must be boolean")
        if not isinstance(self.require_evidence_identity, bool) or not isinstance(self.require_source_digests, bool):
            raise ValueError("identity policies must be boolean")
        if not isinstance(self.require_partition_integrity, bool):
            raise ValueError("require_partition_integrity must be boolean")
        issue_ids = tuple(str(value) for value in self.development_issue_ids)
        if len(set(issue_ids)) != len(issue_ids):
            raise ValueError("development_issue_ids must be unique")
        object.__setattr__(self, "development_issue_ids", issue_ids)
        if self.evidence_identity is not None:
            object.__setattr__(self, "evidence_identity", _text(self.evidence_identity, "evidence_identity"))
        object.__setattr__(
            self, "horizon_tolerance_s", _finite(self.horizon_tolerance_s, "horizon_tolerance_s", minimum=0.0)
        )

    @classmethod
    def from_mapping(cls, value: Mapping[str, Any]) -> ArcQualificationProtocol:
        data = dict(value)
        data.pop("schema_version", None)
        if "minimum_independent_members" in data and "minimum_independent_issues" not in data:
            data["minimum_independent_issues"] = data.pop("minimum_independent_members")
        if "horizons_s" in data and "horizon_s" not in data:
            horizons = tuple(data.pop("horizons_s"))
            if len(horizons) != 1:
                raise ValueError("arc qualification protocol takes one fixed horizon")
            data["horizon_s"] = horizons[0]
        if "requirements" in data and "metric_gates" not in data:
            requirements = data.pop("requirements")
            converted = []
            for item in requirements:
                item = dict(item)
                mode = item.pop("mode", None)
                if mode not in (None, "predicted"):
                    continue
                if "horizon_s" in item and "horizon_s" not in data:
                    data["horizon_s"] = item.pop("horizon_s")
                if "position_rms_max" in item:
                    converted.append({"metric": "position_rms_m", "upper": float(item["position_rms_max"]) * 1000.0})
                if "velocity_rms_max" in item:
                    converted.append({"metric": "velocity_rms_mps", "upper": float(item["velocity_rms_max"]) * 1000.0})
                if "mean_nees_min" in item or "mean_nees_max" in item:
                    converted.append(
                        {"metric": "mean_nees", "lower": item.get("mean_nees_min"), "upper": item.get("mean_nees_max")}
                    )
                if "coverage_min" in item or "coverage_max" in item:
                    converted.append(
                        {"metric": "coverage", "lower": item.get("coverage_min"), "upper": item.get("coverage_max")}
                    )
            data["metric_gates"] = tuple(converted)
        if "metric_gates" in data:
            data["metric_gates"] = tuple(
                item if isinstance(item, ArcMetricGate) else ArcMetricGate.from_mapping(item)
                for item in data["metric_gates"]
            )
        return cls(**data)

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["metric_gates"] = [item.to_dict() for item in self.metric_gates]
        return _jsonable(data)

    @property
    def digest(self) -> str:
        return _digest(self.to_dict())


def _value(row: Mapping[str, Any], names: Sequence[str], default: Any = _MISSING) -> Any:
    for name in names:
        if name in row:
            return row[name]
    if default is not _MISSING:
        return default
    raise ValueError(f"forecast row is missing one of {', '.join(names)}")


def _optional_alias(
    row: Mapping[str, Any], names: Sequence[str], index: int, label: str
) -> tuple[str | None, Any]:
    """Return one optional alias and reject ambiguous duplicate aliases."""

    present = [name for name in names if name in row]
    populated = [name for name in present if row[name] is not None]
    if len(populated) > 1:
        raise ValueError(f"row {index} supplies multiple {label} aliases")
    if populated:
        return populated[0], row[populated[0]]
    if not present:
        return None, None
    return present[0], row[present[0]]


def _row_identity(row: Mapping[str, Any], index: int, names: Sequence[str], label: str) -> str | None:
    """Read identity aliases and reject conflicting declarations."""

    values = []
    for name in names:
        if name not in row or row[name] is None:
            continue
        values.append(_text(row[name], f"row {index} {name}", required=False))
    if len(set(values)) > 1:
        raise ValueError(f"row {index} {label} aliases do not agree")
    return values[0] if values else None


def _state(value: Any, name: str) -> np.ndarray:
    result = np.asarray(value, dtype=float)
    if result.shape != (_STATE_DIMENSION,) or not np.all(np.isfinite(result)):
        raise ValueError(f"{name} must be a finite six-component state")
    return result


def _covariance(value: Any, name: str) -> np.ndarray:
    result = np.asarray(value, dtype=float)
    return validate_covariance(result, _STATE_DIMENSION, name=name).copy()


def _normalize_row(
    row: Mapping[str, Any],
    protocol: ArcQualificationProtocol,
    index: int,
    *,
    allow_reference: bool = True,
    require_partition: bool = False,
) -> dict[str, Any]:
    if not isinstance(row, Mapping):
        raise ValueError(f"forecast row {index} must be a mapping")
    if not allow_reference and _REFERENCE_FIELDS.intersection(row):
        raise ValueError(f"forecast row {index} contains reference data before the forecast lock")
    nested_partition = row.get("partition")
    if (
        not allow_reference
        and isinstance(nested_partition, Mapping)
        and _REFERENCE_FIELDS.intersection(nested_partition)
    ):
        raise ValueError(f"forecast row {index} partition contains reference data before the forecast lock")
    issue = _text(
        _value(row, ("issue_id", "member_id", "trial_id", "independent_unit_id", "arc_id")), f"row {index} issue_id"
    )
    regime = str(row.get("regime", protocol.regime if protocol.regime != "all" else "unknown"))
    if not regime.strip():
        raise ValueError(f"row {index} regime must be non-empty")
    if protocol.regime != "all" and regime != protocol.regime:
        raise ValueError(f"row {index} regime does not match the frozen protocol")
    if protocol.regimes and regime not in protocol.regimes:
        raise ValueError(f"row {index} regime is outside the frozen protocol regimes")
    horizon = _finite(_value(row, ("horizon_s", "forecast_horizon_s")), f"row {index} horizon_s", minimum=0.0)
    if not np.isclose(horizon, protocol.horizon_s, rtol=0.0, atol=protocol.horizon_tolerance_s):
        raise ValueError(f"row {index} horizon does not match the frozen protocol")
    estimate_value = _value(row, ("predicted_state", "forecast_state", "estimate", "state"), default=_MISSING)
    reference_value = (
        _MISSING
        if not allow_reference
        else _value(row, ("reference_state", "truth_state", "truth", "reference"), default=_MISSING)
    )
    if estimate_value is _MISSING and reference_value is _MISSING:
        error_value = _value(row, ("error", "forecast_error"), default=_MISSING)
        if error_value is _MISSING:
            raise ValueError(f"row {index} requires a predicted state")
        estimate_value = error_value
        reference_value = np.zeros(_STATE_DIMENSION)
    elif estimate_value is _MISSING or reference_value is _MISSING:
        if not allow_reference and estimate_value is not _MISSING:
            reference_value = np.zeros(_STATE_DIMENSION)
        else:
            raise ValueError(f"row {index} must provide both predicted and reference states")
    estimate = _state(estimate_value, f"row {index} predicted_state")
    reference = _state(reference_value, f"row {index} reference_state")
    covariance = _covariance(
        _value(row, ("predicted_covariance", "forecast_covariance", "estimate_covariance", "covariance")),
        f"row {index} predicted_covariance",
    )
    state_units = tuple(row.get("state_units", protocol.state_units))
    if state_units != protocol.state_units:
        raise ValueError(f"row {index} state units do not match the frozen protocol")
    _, reference_covariance_value = _optional_alias(
        row, _REFERENCE_COVARIANCE_FIELDS, index, "reference covariance"
    )
    cross_name, cross_value = _optional_alias(row, _CROSS_COVARIANCE_FIELDS, index, "cross covariance")
    reference_covariance = (
        None
        if reference_covariance_value is None
        else _covariance(reference_covariance_value, f"row {index} reference_covariance")
    )
    cross = None if cross_value is None else np.asarray(cross_value, dtype=float)
    if cross is not None and cross_name == "truth_estimate_cross_covariance":
        # The canonical block is C_estimate,reference.  This alias supplies
        # the transpose block C_reference,estimate.
        cross = cross.T
    if cross is not None:
        if cross.shape != covariance.shape or not np.all(np.isfinite(cross)):
            raise ValueError(f"row {index} cross covariance must be a finite 6x6 matrix")
        if reference_covariance is None:
            raise ValueError(f"row {index} cross covariance requires reference covariance")
        validate_covariance(
            np.block([[covariance, cross], [cross.T, reference_covariance]]), 12, name=f"row {index} joint covariance"
        )
    _, dependence = _optional_alias(row, ("reference_dependence", "independence"), index, "reference dependence")
    if reference_covariance is not None and cross is None:
        if dependence in {"independent", "independent_reference", "zero_cross_covariance"}:
            cross = np.zeros_like(covariance)
        else:
            # Do not turn absent dependence information into a zero covariance.
            cross = None
    if reference_covariance is not None and cross is not None:
        effective = covariance + reference_covariance - cross - cross.T
        effective = _covariance(effective, f"row {index} effective error covariance")
    else:
        effective = covariance
    sample_count = row.get("sample_count", row.get("forecast_sample_count", 1))
    if not isinstance(sample_count, int) or isinstance(sample_count, bool) or sample_count < 1:
        raise ValueError(f"row {index} sample_count must be a positive integer")
    partition = None
    partition_inputs = None
    nested_partition = dict(nested_partition) if isinstance(nested_partition, Mapping) else {}
    has_partition = bool(nested_partition) or bool(_PARTITION_FIELDS.intersection(row))
    if require_partition or has_partition:
        origin = row.get("forecast_origin_s", nested_partition.get("forecast_origin_s"))
        forecast_time = row.get("forecast_time_s", nested_partition.get("forecast_time_s"))
        fit_times_value = row.get("fit_times_s", nested_partition.get("fit_times_s"))
        fit_end = row.get("fit_end_s", nested_partition.get("fit_end_s"))
        if origin is None or forecast_time is None or (fit_times_value is None and fit_end is None):
            raise ValueError(f"row {index} forecast partition is incomplete")
        fit_times = list(fit_times_value) if fit_times_value is not None else [fit_end]
        forecast_sample_ids = row.get("forecast_sample_ids", nested_partition.get("forecast_sample_ids"))
        fit_sample_ids = row.get("fit_sample_ids", nested_partition.get("fit_sample_ids"))
        if require_partition:
            if forecast_sample_ids is None or fit_sample_ids is None:
                raise ValueError(f"row {index} forecast partition requires fit and forecast sample IDs")
            try:
                forecast_ids_empty = len(forecast_sample_ids) == 0
                fit_ids_empty = len(fit_sample_ids) == 0
            except TypeError as exc:
                raise ValueError(f"row {index} forecast partition sample IDs must be sequences") from exc
            if forecast_ids_empty or fit_ids_empty:
                raise ValueError(f"row {index} forecast partition requires fit and forecast sample IDs")
        forecast_sample_ids = list(forecast_sample_ids) if forecast_sample_ids is not None else [issue]
        fit_sample_ids = list(fit_sample_ids) if fit_sample_ids is not None else []
        partition_inputs = {
            "forecast_origin_s": float(origin),
            "forecast_time_s": float(forecast_time),
            "fit_times_s": [float(value) for value in fit_times],
            "fit_sample_ids": [str(value) for value in fit_sample_ids],
            "forecast_sample_ids": [str(value) for value in forecast_sample_ids],
        }
        if not np.isclose(
            partition_inputs["forecast_time_s"] - partition_inputs["forecast_origin_s"],
            horizon,
            rtol=0.0,
            atol=protocol.horizon_tolerance_s,
        ):
            partition = {
                "passed": False,
                "error": "forecast time does not match the declared horizon",
                **partition_inputs,
            }
            if require_partition:
                raise ValueError(f"row {index} forecast time does not match its horizon")
            # Preserve the invalid receipt so post-hoc scoring cannot pass it.
            partition_inputs = dict(partition_inputs)
        else:
            try:
                partition = verify_forecast_partition(
                    fit_times_s=partition_inputs["fit_times_s"],
                    forecast_times_s=[partition_inputs["forecast_time_s"]],
                    forecast_origin_s=partition_inputs["forecast_origin_s"],
                    forecast_sample_ids=partition_inputs["forecast_sample_ids"],
                    fit_sample_ids=partition_inputs["fit_sample_ids"],
                )
            except ValueError as exc:
                partition = {"passed": False, "error": str(exc), **partition_inputs}
            if require_partition and not partition["passed"]:
                raise ValueError(f"row {index} has an invalid forecast partition")
    return {
        "issue_id": issue,
        "regime": regime,
        "horizon_s": protocol.horizon_s,
        "estimate": estimate,
        "reference": reference,
        "error": estimate - reference,
        "predicted_covariance": covariance,
        "reference_covariance": reference_covariance,
        "cross_covariance": cross,
        "effective_covariance": effective,
        "reference_dependence": dependence,
        "reference_id": _text(row.get("reference_id"), f"row {index} reference_id", required=False),
        "reference_source_digest": _text(
            row.get("reference_source_digest"), f"row {index} reference_source_digest", required=False
        ),
        "reference_ancestry_id": _text(
            row.get("reference_ancestry_id", row.get("reference_parent_id")),
            f"row {index} reference_ancestry_id",
            required=False,
        ),
        "evidence_identity": _row_identity(row, index, _EVIDENCE_IDENTITY_FIELDS, "evidence identity"),
        "forecast_digest": _text(row.get("forecast_digest"), f"row {index} forecast_digest", required=False),
        "reference_digest": _text(row.get("reference_digest"), f"row {index} reference_digest", required=False),
        "correlation_group_id": _text(
            row.get("correlation_group_id", row.get("correlated_group_id")),
            f"row {index} correlation_group_id",
            required=False,
        ),
        "sample_count": sample_count,
        "partition": partition,
        "partition_inputs": partition_inputs,
    }


def _record_payload(rows: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    result = []
    for row in rows:
        result.append(
            {
                "issue_id": row["issue_id"],
                "regime": row["regime"],
                "horizon_s": row["horizon_s"],
                "estimate": row["estimate"].tolist(),
                "reference": row["reference"].tolist(),
                "predicted_covariance": row["predicted_covariance"].tolist(),
                "reference_covariance": None
                if row["reference_covariance"] is None
                else row["reference_covariance"].tolist(),
                "cross_covariance": None if row["cross_covariance"] is None else row["cross_covariance"].tolist(),
                "reference_dependence": row["reference_dependence"],
                "reference_id": row["reference_id"],
                "reference_source_digest": row["reference_source_digest"],
                "reference_ancestry_id": row["reference_ancestry_id"],
                "evidence_identity": row["evidence_identity"],
                "forecast_digest": row["forecast_digest"],
                "reference_digest": row["reference_digest"],
                "correlation_group_id": row["correlation_group_id"],
                "sample_count": row["sample_count"],
                "partition": row["partition_inputs"],
            }
        )
    return result


def _bootstrap(values: np.ndarray, seed: int, replicates: int, confidence: float, statistic) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    n = len(values)
    indexes = rng.integers(0, n, size=(replicates, n))
    sampled = values[indexes]
    estimates = np.asarray(statistic(sampled), dtype=float)
    tail = (1.0 - confidence) / 2.0
    return {
        "estimate": float(statistic(values)),
        "lower": float(np.quantile(estimates, tail)),
        "upper": float(np.quantile(estimates, 1.0 - tail)),
    }


def _score_group(rows: Sequence[Mapping[str, Any]], protocol: ArcQualificationProtocol, regime: str) -> dict[str, Any]:
    issues = [row["issue_id"] for row in rows]
    unique_issue = len(set(issues)) == len(issues)
    correlation_groups = [row["correlation_group_id"] for row in rows if row["correlation_group_id"] is not None]
    repeated_correlations = sorted({group for group in correlation_groups if correlation_groups.count(group) > 1})
    sample_ok = all(row["sample_count"] >= protocol.minimum_samples_per_issue for row in rows)
    ancestry_ids = [row["reference_id"] for row in rows if row["reference_id"] is not None]
    repeated_reference_ids = sorted({item for item in ancestry_ids if ancestry_ids.count(item) > 1})
    ancestry_missing = [row["issue_id"] for row in rows if row["reference_id"] is None]
    ancestry_ok = protocol.reference_ancestry_policy == "none" or (not ancestry_missing and not repeated_reference_ids)
    if protocol.reference_ancestry_policy == "independent":
        ancestry_tokens = [row["reference_ancestry_id"] for row in rows]
        ancestry_ok = ancestry_ok and all(ancestry_tokens) and len(set(ancestry_tokens)) == len(ancestry_tokens)
    source_digests_missing = [row["issue_id"] for row in rows if row["reference_source_digest"] is None]
    if protocol.reference_ancestry_policy == "independent" and source_digests_missing:
        ancestry_ok = False
    identity_missing = [row["issue_id"] for row in rows if row["evidence_identity"] is None]
    source_identity_missing = [
        row["issue_id"] for row in rows if row["forecast_digest"] is None or row["reference_digest"] is None
    ]
    partitions_failed = [
        row["issue_id"] for row in rows if row["partition"] is not None and not row["partition"]["passed"]
    ]
    missing_dependence = [
        row["issue_id"] for row in rows if row["reference_covariance"] is not None and row["cross_covariance"] is None
    ]
    reference_missing = [row["issue_id"] for row in rows if row["reference_covariance"] is None]
    count = len(rows)
    integrity = {
        "unique_issue_ids": unique_issue,
        "repeated_issue_ids": sorted({item for item in issues if issues.count(item) > 1}),
        "correlated_groups_are_single_issue_units": not repeated_correlations,
        "repeated_correlation_groups": repeated_correlations,
        "sample_floor_passed": sample_ok,
        "reference_ancestry_passed": ancestry_ok,
        "reference_ids_missing": ancestry_missing,
        "repeated_reference_ids": repeated_reference_ids,
        "source_digests_missing": source_digests_missing,
        "evidence_identity_passed": not identity_missing,
        "evidence_identity_missing": identity_missing,
        "source_digest_passed": not source_identity_missing,
        "source_digest_missing": source_identity_missing,
        "forecast_partition_passed": not partitions_failed,
        "forecast_partition_failed": partitions_failed,
        "reference_dependence_known": not missing_dependence,
        "reference_dependence_missing": missing_dependence,
        "reference_uncertainty_present": not reference_missing,
        "reference_uncertainty_missing": reference_missing,
    }
    floor_ok = count >= protocol.minimum_independent_issues
    eligible = unique_issue and not repeated_correlations and sample_ok and ancestry_ok
    if protocol.require_evidence_identity:
        eligible = eligible and not identity_missing
    if protocol.require_source_digests:
        eligible = eligible and not source_identity_missing
    # A supplied but invalid partition is never scored as a passing forecast,
    # even for a descriptive post-hoc call.  Strict qualification additionally
    # requires every row to carry a partition receipt.
    eligible = eligible and not partitions_failed
    if protocol.require_partition_integrity:
        eligible = eligible and all(row["partition"] is not None for row in rows)
    if protocol.require_reference_uncertainty:
        eligible = eligible and not reference_missing and not missing_dependence
    if protocol.evidence_class == "independent_state_reference":
        eligible = eligible and not reference_missing and not missing_dependence
    if not eligible or not floor_ok or not rows:
        unavailable_evidence = (
            (protocol.require_reference_uncertainty and (bool(reference_missing) or bool(missing_dependence)))
            or (
                protocol.evidence_class == "independent_state_reference"
                and (bool(reference_missing) or bool(missing_dependence))
            )
            or (
                protocol.require_partition_integrity
                and (bool(partitions_failed) or any(row["partition"] is None for row in rows))
            )
            or (protocol.require_source_digests and bool(source_identity_missing))
        )
        return {
            "regime": regime,
            "status": "unavailable" if unavailable_evidence else "failed" if rows else "unavailable",
            "independent_issue_count": count,
            "minimum_independent_issues": protocol.minimum_independent_issues,
            "sample_floor_passed": sample_ok,
            "independent_issue_floor_passed": floor_ok,
            "integrity": integrity,
            "metrics": {},
            "uncertainty": {},
            "metric_gates": {
                "declared": bool(protocol.metric_gates),
                "passed": False,
                "checks": {},
                "missing": ["eligible independent issue population"],
            },
        }
    errors = np.asarray([row["error"] for row in rows], dtype=float)
    covariances = np.asarray([row["effective_covariance"] for row in rows], dtype=float)
    probabilities = tuple(dict.fromkeys((0.5, protocol.confidence, 0.95, 0.99)))
    estimate_covariances = np.asarray([row["predicted_covariance"] for row in rows], dtype=float)
    # Preserve the reference contribution in the authoritative covariance
    # report whenever every row supplies a characterized reference.  Rows with
    # unknown dependence were already excluded for protocols that make an
    # independent-state claim; descriptive calls retain their legacy effective
    # covariance while exposing the missing-dependence integrity flag.
    scored_reference_covariances = None
    scored_cross_covariances = None
    if all(row["reference_covariance"] is not None and row["cross_covariance"] is not None for row in rows):
        scored_reference_covariances = np.asarray([row["reference_covariance"] for row in rows], dtype=float)
        scored_cross_covariances = np.asarray([row["cross_covariance"] for row in rows], dtype=float)
    covariance = assess_covariance(
        errors,
        estimate_covariances if scored_reference_covariances is not None else covariances,
        trial_ids=issues,
        development_ids=protocol.development_issue_ids,
        reference_covariances=scored_reference_covariances,
        estimate_reference_cross_covariances=scored_cross_covariances,
        alpha=protocol.alpha,
        minimum_members=2,
        probabilities=probabilities,
    )
    position_norms_m = np.linalg.norm(errors[:, :3] * 1000.0, axis=1)
    velocity_norms_mps = np.linalg.norm(errors[:, 3:6] * 1000.0, axis=1)
    # Recompute NEES from the same effective covariance used by the covariance owner.
    nees = np.asarray([error @ np.linalg.solve(cov, error) for error, cov in zip(errors, covariances, strict=True)])
    coverage_probability = protocol.coverage_probability
    coverage_count = int(np.count_nonzero(nees <= chi2.ppf(coverage_probability, _STATE_DIMENSION)))
    coverage_fraction = coverage_count / count
    metrics = {
        "position_rms_m": float(np.sqrt(np.mean(position_norms_m**2))),
        "velocity_rms_mps": float(np.sqrt(np.mean(velocity_norms_mps**2))),
        "mean_nees": float(np.mean(nees)),
        "coverage": coverage_fraction,
        "coverage_probability": coverage_probability,
        "error_bias_position_m": np.mean(errors[:, :3] * 1000.0, axis=0).tolist(),
        "error_bias_velocity_mps": np.mean(errors[:, 3:6] * 1000.0, axis=0).tolist(),
        "covariance": covariance,
    }
    uncertainty = {
        "method": "issue-level_percentile_bootstrap",
        "confidence": protocol.confidence,
        "replicates": protocol.bootstrap_replicates,
        "seed": protocol.bootstrap_seed,
        "position_rms_m": _bootstrap(
            position_norms_m,
            protocol.bootstrap_seed,
            protocol.bootstrap_replicates,
            protocol.confidence,
            lambda x: np.sqrt(np.mean(x**2, axis=-1)),
        ),
        "velocity_rms_mps": _bootstrap(
            velocity_norms_mps,
            protocol.bootstrap_seed + 1,
            protocol.bootstrap_replicates,
            protocol.confidence,
            lambda x: np.sqrt(np.mean(x**2, axis=-1)),
        ),
        "mean_nees": _bootstrap(
            nees,
            protocol.bootstrap_seed + 2,
            protocol.bootstrap_replicates,
            protocol.confidence,
            lambda x: np.mean(x, axis=-1),
        ),
        "coverage": _bootstrap(
            (nees <= chi2.ppf(coverage_probability, _STATE_DIMENSION)).astype(float),
            protocol.bootstrap_seed + 3,
            protocol.bootstrap_replicates,
            protocol.confidence,
            lambda x: np.mean(x, axis=-1),
        ),
    }
    metric_values = {key: metrics[key] for key in ("position_rms_m", "velocity_rms_mps", "mean_nees", "coverage")}
    gate_checks = {}
    gate_margins = {}
    for gate in protocol.metric_gates:
        metric_name = "coverage" if gate.metric.startswith("coverage_") else gate.metric
        if metric_name not in metric_values:
            gate_checks[gate.metric] = False
            continue
        interval = uncertainty[metric_name]
        checks = []
        if gate.lower is not None:
            checks.append(interval["lower"] >= gate.lower)
            gate_margins[f"{gate.metric}_lower"] = interval["lower"] - gate.lower
        if gate.upper is not None:
            checks.append(interval["upper"] <= gate.upper)
            gate_margins[f"{gate.metric}_upper"] = gate.upper - interval["upper"]
        gate_checks[gate.metric] = bool(all(checks))
    metric_gate_passed = (
        bool(protocol.metric_gates) and all(gate_checks.values()) and len(gate_checks) == len(protocol.metric_gates)
    )
    metric_gate_report = {
        "declared": bool(protocol.metric_gates),
        "passed": metric_gate_passed,
        "checks": gate_checks,
        "margins": gate_margins,
        "gates": [gate.to_dict() for gate in protocol.metric_gates],
    }
    status = "passed" if metric_gate_passed else "failed"
    return {
        "regime": regime,
        "status": status,
        "independent_issue_count": count,
        "minimum_independent_issues": protocol.minimum_independent_issues,
        "sample_floor_passed": floor_ok,
        "independent_issue_floor_passed": floor_ok,
        "integrity": integrity,
        "metrics": metrics,
        "uncertainty": uncertainty,
        "metric_gates": metric_gate_report,
    }


def _prepare_protocol(protocol: ArcQualificationProtocol | Mapping[str, Any]) -> ArcQualificationProtocol:
    return (
        protocol if isinstance(protocol, ArcQualificationProtocol) else ArcQualificationProtocol.from_mapping(protocol)
    )


def qualify_arc_forecasts(
    records: Iterable[Mapping[str, Any]] | Mapping[str, Any],
    protocol: ArcQualificationProtocol | Mapping[str, Any],
    *,
    evidence_class: str | None = None,
    evidence_identity: str | None = None,
    reconstructed: bool = False,
) -> dict[str, Any]:
    """Score already joined forecast/reference records post hoc.

    A packet mapping may contain ``records``, ``protocol_sha256``,
    ``records_sha256``, ``packet_sha256`` and ``evidence_identity``.  If those
    fields are present, every digest is checked before any metric is scored.
    This function is intentionally not the pre-release boundary.  Use
    :func:`lock_arc_forecasts` before any reference is available, then use
    :func:`score_locked_arc_forecasts` for an exact-key blind join.
    """

    protocol = _prepare_protocol(protocol)
    packet = records if isinstance(records, Mapping) else None
    if packet is not None:
        rows_input = packet.get("records")
        if not isinstance(rows_input, Sequence):
            raise ValueError("qualification packet must contain a records sequence")
        if packet.get("protocol_sha256") is not None and packet["protocol_sha256"] != protocol.digest:
            raise ValueError("qualification packet protocol digest does not match protocol")
        packet_identity = packet.get("evidence_identity")
        if evidence_identity is not None and packet_identity is not None and evidence_identity != packet_identity:
            raise ValueError("qualification packet evidence identity does not match supplied identity")
        evidence_identity = evidence_identity or packet_identity
        if packet.get("packet_sha256") is not None:
            unsigned = {key: value for key, value in packet.items() if key != "packet_sha256"}
            if packet["packet_sha256"] != _digest(unsigned):
                raise ValueError("qualification packet digest does not match saved packet")
    else:
        rows_input = list(records)
    normalized = [_normalize_row(row, protocol, index) for index, row in enumerate(rows_input)]
    identities = {row["evidence_identity"] for row in normalized if row["evidence_identity"] is not None}
    if len(identities) > 1:
        raise ValueError("forecast rows do not share one evidence identity")
    if evidence_identity is None and identities:
        evidence_identity = next(iter(identities))
    if evidence_identity is not None:
        evidence_identity = _text(evidence_identity, "evidence_identity")
        for row in normalized:
            if row["evidence_identity"] is not None and row["evidence_identity"] != evidence_identity:
                raise ValueError("forecast rows do not share the packet evidence identity")
            row["evidence_identity"] = evidence_identity
    if protocol.evidence_identity is not None and evidence_identity != protocol.evidence_identity:
        raise ValueError("evidence identity does not match the frozen protocol")
    normalized_payload = _record_payload(normalized)
    if (
        packet is not None
        and packet.get("records_sha256") is not None
        and packet["records_sha256"] != _digest(normalized_payload)
    ):
        raise ValueError("qualification packet records digest does not match saved rows")
    evidence_class = (
        evidence_class or (packet.get("evidence_class") if packet is not None else None) or protocol.evidence_class
    )
    if evidence_class != protocol.evidence_class:
        raise ValueError("evidence class does not match the frozen protocol")
    regimes = list(protocol.regimes)
    if protocol.regime != "all" and protocol.regime not in regimes:
        regimes.append(protocol.regime)
    if not regimes:
        regimes = sorted({row["regime"] for row in normalized})
    if protocol.regime != "all":
        unexpected = sorted({row["regime"] for row in normalized if row["regime"] != protocol.regime})
        if unexpected:
            raise ValueError(f"forecast rows contain regimes outside the frozen protocol: {unexpected}")
    grouped = defaultdict(list)
    for row in normalized:
        grouped[row["regime"]].append(row)
    groups = [_score_group(grouped.get(regime, []), protocol, regime) for regime in regimes]
    statuses = [group["status"] for group in groups]
    verdict = (
        "passed"
        if statuses and all(status == "passed" for status in statuses)
        else "failed"
        if any(status == "failed" for status in statuses)
        else "unavailable"
    )
    report = {
        "schema_version": ARC_QUALIFICATION_SCHEMA_VERSION,
        "verdict": verdict,
        "qualification_performed": bool(normalized),
        "qualification_mode": "posthoc_scored_records",
        "reconstructed_from_saved_records": bool(reconstructed),
        "evidence_class": evidence_class,
        "evidence_identity": evidence_identity,
        "claim_limit": {
            "known_synthetic_truth": "consistency for the stated synthetic population",
            "independent_numerical_implementation": "agreement under matched conventions and inputs",
            "untouched_measurements": "forecast performance in the measured observable space",
            "separately_generated_orbit_product": "agreement with the supplied product conventions",
            "independent_state_reference": "state consistency in the tested reference envelope",
        }.get(evidence_class, "declared evidence class"),
        "protocol": protocol.to_dict(),
        "protocol_sha256": protocol.digest,
        "record_count": len(normalized),
        "records_sha256": _digest(normalized_payload),
        "groups": groups,
        "integrity": {
            "packet_identity_present": evidence_identity is not None,
            "protocol_frozen": True,
            "one_fixed_horizon": True,
            "issue_level_scoring": True,
            "correlated_units_not_pooled": all(
                not group["integrity"].get("repeated_correlation_groups") for group in groups
            ),
        },
        "limitations": [
            "qualification is limited to the declared regime, horizon, units and evidence class",
            "bootstrap intervals quantify issue-level sampling uncertainty and do not establish model completeness",
            "a passing covariance consistency gate is not operational flight qualification",
        ],
    }
    return _jsonable(report)


def _lock_case_contract(case: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "case_key": case["case_key"],
        "predicted_state": case["predicted_state"],
        "predicted_covariance": case["predicted_covariance"],
        "state_units": case["state_units"],
        "sample_count": case["sample_count"],
        "correlation_group_id": case.get("correlation_group_id"),
        "partition": case["partition"],
    }


def _case_key(row: Mapping[str, Any], protocol: ArcQualificationProtocol) -> tuple[str, str, float]:
    key = row.get("case_key")
    if isinstance(key, Mapping):
        regime = key.get("regime")
        issue = key.get("issue_id", key.get("independent_unit_id"))
        horizon = key.get("horizon_s")
    else:
        regime = row.get("regime")
        issue = row.get("issue_id", row.get("independent_unit_id", row.get("member_id")))
        horizon = row.get("horizon_s", row.get("forecast_horizon_s"))
    regime = _text(regime, "case regime")
    issue = _text(issue, "case issue_id")
    horizon = _finite(horizon, "case horizon_s", minimum=0.0)
    if not np.isclose(horizon, protocol.horizon_s, rtol=0.0, atol=protocol.horizon_tolerance_s):
        raise ValueError("case horizon does not match the frozen protocol")
    return regime, issue, protocol.horizon_s


def _lock_case_from_row(row: Mapping[str, Any], protocol: ArcQualificationProtocol, index: int) -> dict[str, Any]:
    normalized = _normalize_row(row, protocol, index, allow_reference=False, require_partition=True)
    case = {
        "case_key": {
            "regime": normalized["regime"],
            "issue_id": normalized["issue_id"],
            "horizon_s": normalized["horizon_s"],
        },
        "predicted_state": normalized["estimate"].tolist(),
        "predicted_covariance": normalized["predicted_covariance"].tolist(),
        "state_units": list(protocol.state_units),
        "sample_count": normalized["sample_count"],
        "correlation_group_id": normalized["correlation_group_id"],
        "partition": normalized["partition_inputs"],
    }
    case["forecast_content_sha256"] = _digest(_lock_case_contract(case))
    return case


def _validate_lock(
    lock: Mapping[str, Any],
    protocol: ArcQualificationProtocol | Mapping[str, Any] | None,
    *,
    expected_lock_digest: str,
) -> tuple[ArcQualificationProtocol, list[dict[str, Any]]]:
    if not isinstance(lock, Mapping) or lock.get("kind") != "forecast_lock":
        raise ValueError("expected a pre-release forecast lock")
    if not isinstance(expected_lock_digest, str) or not expected_lock_digest.strip():
        raise ValueError("an externally retained lock digest is required")
    if lock.get("lock_sha256") != expected_lock_digest:
        raise ValueError("external lock digest does not match the supplied forecast lock")
    unsigned = {key: value for key, value in lock.items() if key != "lock_sha256"}
    if _digest(unsigned) != expected_lock_digest:
        raise ValueError("forecast lock content does not match its lock digest")
    if (
        lock.get("locked_without_reference") is not True
        or lock.get("references_excluded") is not True
        or lock.get("partition_required") is not True
    ):
        raise ValueError("forecast lock is not reference-free")
    parsed = _prepare_protocol(protocol if protocol is not None else lock.get("protocol", {}))
    if lock.get("protocol_sha256") != parsed.digest:
        raise ValueError("forecast lock protocol digest does not match the supplied protocol")
    lock_identity = _text(lock.get("forecast_evidence_identity"), "forecast_evidence_identity")
    if parsed.evidence_identity is not None and lock_identity != parsed.evidence_identity:
        raise ValueError("forecast lock evidence identity does not match the frozen protocol")
    if lock.get("evidence_class") != parsed.evidence_class:
        raise ValueError("forecast lock evidence class does not match the supplied protocol")
    cases = lock.get("cases")
    if not isinstance(cases, Sequence) or not cases:
        raise ValueError("forecast lock must contain non-empty cases")
    if lock.get("cases_sha256") != _digest(cases):
        raise ValueError("forecast lock case digest does not match saved cases")
    normalized_cases = []
    keys = []
    for index, case in enumerate(cases):
        if not isinstance(case, Mapping) or _REFERENCE_FIELDS.intersection(case):
            raise ValueError(f"forecast lock case {index} contains reference data")
        case_key = _case_key(case, parsed)
        if case_key in keys:
            raise ValueError(f"forecast lock repeats exact case key {case_key}")
        keys.append(case_key)
        if case.get("forecast_content_sha256") != _digest(_lock_case_contract(case)):
            raise ValueError(f"forecast lock case {index} content digest does not match")
        row = {
            "issue_id": case_key[1],
            "regime": case_key[0],
            "horizon_s": case_key[2],
            "predicted_state": case.get("predicted_state"),
            "predicted_covariance": case.get("predicted_covariance"),
            "state_units": case.get("state_units"),
            "sample_count": case.get("sample_count"),
            "correlation_group_id": case.get("correlation_group_id"),
            **(case.get("partition") or {}),
        }
        normalized = _normalize_row(row, parsed, index, allow_reference=False, require_partition=True)
        normalized["forecast_digest"] = case["forecast_content_sha256"]
        normalized_cases.append(normalized)
    return parsed, normalized_cases


def lock_arc_forecasts(
    records: Iterable[Mapping[str, Any]],
    protocol: ArcQualificationProtocol | Mapping[str, Any],
    *,
    evidence_identity: str,
    evidence_class: str | None = None,
) -> dict[str, Any]:
    """Lock forecasts and protocol before references are released.

    The lock rejects any truth, reference, error, or reference-covariance field.
    Every case must carry a valid future-data partition.  The resulting digest
    is intended to be retained outside the run directory and supplied back to
    :func:`score_locked_arc_forecasts`.
    """

    parsed = _prepare_protocol(protocol)
    if not parsed.metric_gates:
        raise ValueError("pre-release forecast locks require predeclared metric gates")
    identity = _text(evidence_identity, "evidence_identity")
    if parsed.evidence_identity is not None and parsed.evidence_identity != identity:
        raise ValueError("forecast evidence identity does not match the frozen protocol")
    rows = list(records)
    if not rows:
        raise ValueError("pre-release forecast lock requires at least one forecast case")
    cases = []
    for index, row in enumerate(rows):
        if not isinstance(row, Mapping):
            raise ValueError(f"forecast row {index} must be a mapping")
        explicit_identity = _row_identity(row, index, _EVIDENCE_IDENTITY_FIELDS, "evidence identity")
        if explicit_identity is not None and explicit_identity != identity:
            raise ValueError("forecast row evidence identity does not match the lock identity")
        cases.append(_lock_case_from_row(row, parsed, index))
    keys = [_case_key(case, parsed) for case in cases]
    if len(set(keys)) != len(keys):
        raise ValueError("pre-release forecast lock requires unique regime, issue and horizon keys")
    if any(case["correlation_group_id"] is not None for case in cases):
        groups = [case["correlation_group_id"] for case in cases if case["correlation_group_id"] is not None]
        if len(groups) != len(set(groups)):
            raise ValueError("pre-release forecast lock cannot contain repeated correlated units")
    payload = {
        "schema_version": ARC_QUALIFICATION_SCHEMA_VERSION,
        "kind": "forecast_lock",
        "locked_without_reference": True,
        "references_excluded": True,
        "partition_required": True,
        "protocol": parsed.to_dict(),
        "protocol_sha256": parsed.digest,
        "evidence_class": evidence_class or parsed.evidence_class,
        "forecast_evidence_identity": identity,
        "cases": cases,
    }
    if payload["evidence_class"] != parsed.evidence_class:
        raise ValueError("evidence class does not match the frozen protocol")
    payload["cases_sha256"] = _digest(cases)
    payload["lock_sha256"] = _digest(payload)
    return _jsonable(payload)


def _reference_key(row: Mapping[str, Any], protocol: ArcQualificationProtocol) -> tuple[str, str, float]:
    return _case_key(row, protocol)


def score_locked_arc_forecasts(
    lock: Mapping[str, Any],
    references: Iterable[Mapping[str, Any]],
    *,
    expected_lock_digest: str,
    reference_evidence_identity: str,
    protocol: ArcQualificationProtocol | Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Join blind references to a verified lock and score the exact population.

    The join is exact over ``(regime, issue_id, horizon_s)``.  Missing or
    additional references are errors rather than omissions.  A reference
    population can qualify as independent state evidence only when every
    reference supplies reference covariance and either an explicit cross block
    or an explicit independence declaration.
    """

    parsed, cases = _validate_lock(lock, protocol, expected_lock_digest=expected_lock_digest)
    reference_identity = _text(reference_evidence_identity, "reference_evidence_identity")
    reference_rows = list(references)
    by_key: dict[tuple[str, str, float], Mapping[str, Any]] = {}
    for index, row in enumerate(reference_rows):
        if not isinstance(row, Mapping):
            raise ValueError(f"reference row {index} must be a mapping")
        identity = _row_identity(row, index, _REFERENCE_IDENTITY_FIELDS, "reference evidence identity")
        if identity is None:
            raise ValueError(f"reference row {index} evidence_identity must be declared")
        if identity != reference_identity:
            raise ValueError("reference evidence identity does not match the declared identity")
        key = _reference_key(row, parsed)
        if key in by_key:
            raise ValueError(f"reference population repeats exact case key {key}")
        by_key[key] = row
    joined = []
    missing = []
    lock_keys = []
    lock_identity = _text(lock.get("forecast_evidence_identity"), "forecast_evidence_identity")
    for case in cases:
        key = _case_key(case, parsed)
        lock_keys.append(key)
        reference = by_key.get(key)
        if reference is None:
            missing.append(key)
            continue
        row = {
            "issue_id": key[1],
            "regime": key[0],
            "horizon_s": key[2],
            "predicted_state": case["estimate"].tolist(),
            "predicted_covariance": case["predicted_covariance"].tolist(),
            "state_units": list(parsed.state_units),
            "sample_count": case["sample_count"],
            "correlation_group_id": case["correlation_group_id"],
            "evidence_identity": lock_identity,
            "forecast_digest": case.get("forecast_content_sha256"),
            **(case.get("partition_inputs") or {}),
        }
        for key_name in (
            "reference_state",
            "truth_state",
            "truth",
            "reference",
            "reference_covariance",
            "truth_covariance",
            "estimate_reference_cross_covariance",
            "truth_estimate_cross_covariance",
            "cross_covariance",
            "reference_dependence",
            "independence",
            "reference_id",
            "reference_source_digest",
            "reference_ancestry_id",
            "reference_parent_id",
            "reference_digest",
        ):
            if key_name in reference:
                row[key_name] = reference[key_name]
        joined.append(row)
    additional = sorted(set(by_key) - set(lock_keys))
    if missing or additional:
        raise ValueError(f"blind reference join is not exact, missing={missing}, additional={additional}")
    if parsed.evidence_class == "independent_state_reference":
        for index, row in enumerate(joined):
            has_covariance = any(row.get(name) is not None for name in _REFERENCE_COVARIANCE_FIELDS)
            has_cross = any(row.get(name) is not None for name in _CROSS_COVARIANCE_FIELDS)
            dependence = row.get("reference_dependence", row.get("independence"))
            declared_independent = dependence in {
                "independent",
                "independent_reference",
                "zero_cross_covariance",
            }
            if not has_covariance or not (has_cross or declared_independent):
                raise ValueError(f"independent reference row {index} lacks covariance/dependence characterization")
    report = qualify_arc_forecasts(joined, parsed, evidence_identity=lock_identity)
    report["qualification_mode"] = "locked_forecast_blind_reference"
    report["lock_sha256"] = expected_lock_digest
    report["reference_evidence_identity"] = reference_identity
    report["blind_reference_join"] = {
        "exact": True,
        "lock_case_count": len(cases),
        "reference_case_count": len(reference_rows),
        "joined_case_count": len(joined),
        "missing": [],
        "additional": [],
    }
    return report


def freeze_scored_arc_forecasts(
    records: Iterable[Mapping[str, Any]],
    protocol: ArcQualificationProtocol | Mapping[str, Any],
    *,
    evidence_identity: str,
    evidence_class: str | None = None,
) -> dict[str, Any]:
    """Create a post-hoc packet from records that already contain references.

    This is useful for replay and audit of an existing scored population.  It
    is not a pre-release lock because references have already been joined.
    Use :func:`lock_arc_forecasts` for a release-time forecast lock.
    """

    protocol = _prepare_protocol(protocol)
    identity = _text(evidence_identity, "evidence_identity")
    rows_input = list(records)
    normalized = [_normalize_row(item, protocol, index) for index, item in enumerate(rows_input)]
    for row in normalized:
        row["evidence_identity"] = identity
    report = qualify_arc_forecasts(rows_input, protocol, evidence_class=evidence_class, evidence_identity=identity)
    payload = {
        "schema_version": ARC_QUALIFICATION_SCHEMA_VERSION,
        "kind": "scored_arc_packet",
        "posthoc": True,
        "protocol": report["protocol"],
        "protocol_sha256": report["protocol_sha256"],
        "evidence_class": report["evidence_class"],
        "evidence_identity": identity,
        "records": [
            {
                "issue_id": row["issue_id"],
                "regime": row["regime"],
                "horizon_s": row["horizon_s"],
                "predicted_state": row["estimate"].tolist(),
                "reference_state": row["reference"].tolist(),
                "predicted_covariance": row["predicted_covariance"].tolist(),
                "reference_covariance": None
                if row["reference_covariance"] is None
                else row["reference_covariance"].tolist(),
                "cross_covariance": None if row["cross_covariance"] is None else row["cross_covariance"].tolist(),
                "reference_dependence": row["reference_dependence"],
                "reference_id": row["reference_id"],
                "reference_source_digest": row["reference_source_digest"],
                "reference_ancestry_id": row["reference_ancestry_id"],
                "evidence_identity": identity,
                "forecast_digest": row["forecast_digest"],
                "reference_digest": row["reference_digest"],
                "correlation_group_id": row["correlation_group_id"],
                "sample_count": row["sample_count"],
                "partition": row["partition_inputs"],
            }
            for row in normalized
        ],
    }
    # The digest is over the canonical normalized contract, so an auditor can
    # verify it after JSON key aliases have been normalized again.
    payload["records_sha256"] = _digest(_record_payload(normalized))
    payload["packet_sha256"] = _digest(payload)
    return _jsonable(payload)


def replay_scored_arc_qualification(
    packet: Mapping[str, Any], protocol: ArcQualificationProtocol | Mapping[str, Any] | None = None
) -> dict[str, Any]:
    """Replay a post-hoc scored packet after checking all content digests."""

    if not isinstance(packet, Mapping):
        raise ValueError("qualification packet must be a mapping")
    if packet.get("kind") != "scored_arc_packet" or packet.get("posthoc") is not True:
        raise ValueError("packet is not a post-hoc scored arc packet")
    parsed = _prepare_protocol(protocol if protocol is not None else packet.get("protocol", {}))
    return qualify_arc_forecasts(packet, parsed, reconstructed=True)


__all__ = [
    "ARC_QUALIFICATION_SCHEMA_VERSION",
    "ArcMetricGate",
    "ArcQualificationProtocol",
    "freeze_scored_arc_forecasts",
    "lock_arc_forecasts",
    "qualify_arc_forecasts",
    "replay_scored_arc_qualification",
    "score_locked_arc_forecasts",
]
