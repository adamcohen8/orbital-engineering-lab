"""Bounded nonlinear physical-parameter profiles.

This module is an analysis adapter around OEL's existing measurement and
whitening owners.  It does not propagate an orbit or introduce a force model.
Callers provide a prediction callback for one already-defined numerical model,
and the adapter holds one physical parameter fixed while refitting nuisance
parameters at each grid point.

The result deliberately keeps the data-only profile separate from an optional
prior-augmented profile.  A bounded grid can show disconnected solutions or a
minimum at a regime boundary, but it cannot establish global uniqueness.
"""

from __future__ import annotations

import copy
import hashlib
import json
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.optimize import least_squares

from .weighting import prepare_covariance_whitener, whiten_residual_with_factor

PHYSICAL_PROFILE_SCHEMA_VERSION = "oel.physical_profile.v1"
STEP_REFINEMENT_SCHEMA_VERSION = "oel.physical_profile_step_refinement.v1"
_DEFAULT_MAX_GRID_POINTS = 257
_DEFAULT_OPTIMIZER_MAX_NFEV = 200

PredictionEvaluator = Callable[[Mapping[str, float]], Sequence[float] | np.ndarray]


def _canonical(value: Any) -> Any:
    """Convert supported numerical values into deterministic JSON values."""

    if isinstance(value, np.ndarray):
        return _canonical(value.tolist())
    if isinstance(value, (np.integer, np.floating, np.bool_)):
        return value.item()
    if isinstance(value, Mapping):
        return {str(key): _canonical(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_canonical(item) for item in value]
    if isinstance(value, float) and not np.isfinite(value):
        raise ValueError("physical profile results cannot contain non-finite values")
    return value


def _digest(value: Any) -> str:
    payload = json.dumps(_canonical(value), sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _names(value: Sequence[str], *, name: str) -> tuple[str, ...]:
    if isinstance(value, (str, bytes)):
        raise ValueError(f"{name} must be a sequence of unique non-empty strings")
    result = tuple(value)
    if any(not isinstance(item, str) or not item.strip() for item in result):
        raise ValueError(f"{name} must contain unique non-empty strings")
    if len(result) != len(set(result)):
        raise ValueError(f"{name} must contain unique entries")
    return result


def _vector(value: Any, *, name: str, expected: int | None = None) -> np.ndarray:
    array = np.asarray(value, dtype=float)
    if array.ndim != 1 or not array.size or not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must be a non-empty finite one-dimensional array")
    if expected is not None and array.size != expected:
        raise ValueError(f"{name} must contain {expected} entries")
    return array


def _scalar(value: Any, *, name: str, positive: bool = False, nonnegative: bool = False) -> float:
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{name} must be a finite scalar")
    try:
        result = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a finite scalar") from exc
    if not np.isfinite(result):
        raise ValueError(f"{name} must be finite")
    if positive and result <= 0.0:
        raise ValueError(f"{name} must be positive")
    if nonnegative and result < 0.0:
        raise ValueError(f"{name} must be nonnegative")
    return result


def _row_ids(value: Sequence[str] | None, size: int) -> tuple[str, ...]:
    if value is None:
        return tuple(f"row-{index:04d}" for index in range(size))
    result = _names(value, name="row_ids")
    if len(result) != size:
        raise ValueError(f"row_ids must contain {size} entries")
    return result


def _row_units(value: Sequence[str | None] | None, size: int) -> tuple[str | None, ...]:
    if value is None:
        return (None,) * size
    if isinstance(value, (str, bytes)):
        raise ValueError("row_units must be a sequence with one entry per row")
    result = tuple(value)
    if len(result) != size:
        raise ValueError(f"row_units must contain {size} entries")
    for item in result:
        if item is not None and (not isinstance(item, str) or not item.strip()):
            raise ValueError("row_units entries must be non-empty strings or None")
    return result


def _covariance_matrix(value: Any, size: int) -> tuple[np.ndarray, np.ndarray | None]:
    """Return a covariance matrix and its OEL-owned Cholesky whitener."""

    if value is None:
        matrix = np.eye(size, dtype=float)
        return matrix, None
    raw = np.asarray(value, dtype=float)
    if raw.ndim == 1:
        if raw.size != size or not np.all(np.isfinite(raw)) or np.any(raw <= 0.0):
            raise ValueError("measurement variances must be finite and positive")
        matrix = np.diag(raw)
    elif raw.ndim == 2:
        if raw.shape != (size, size) or not np.all(np.isfinite(raw)):
            raise ValueError(f"measurement covariance must be a finite ({size}, {size}) matrix")
        matrix = raw
    else:
        raise ValueError("measurement covariance must be a variance vector or square matrix")
    factor = prepare_covariance_whitener(matrix, dimension=size, field_name="measurement covariance")
    return matrix.copy(), factor


def _whiten(residual: np.ndarray, factor: np.ndarray | None) -> np.ndarray:
    if factor is None:
        return np.asarray(residual, dtype=float).copy()
    return whiten_residual_with_factor(residual, factor, field_name="measurement covariance")


def _evaluate(
    evaluator: PredictionEvaluator,
    parameters: Mapping[str, float],
    expected: int,
    *,
    context: str,
) -> np.ndarray:
    if not callable(evaluator):
        raise ValueError("evaluator must be callable")
    try:
        predicted = np.asarray(evaluator(dict(parameters)), dtype=float)
    except Exception as exc:
        raise ValueError(f"prediction evaluator failed at {context}") from exc
    if predicted.ndim != 1 or predicted.size != expected or not np.all(np.isfinite(predicted)):
        raise ValueError(f"prediction evaluator must return {expected} finite values at {context}")
    return predicted


def _mapping_values(
    value: Mapping[str, float] | Sequence[float] | None,
    names: tuple[str, ...],
    *,
    name: str,
) -> np.ndarray:
    if not names:
        if value is None:
            return np.empty(0, dtype=float)
        if isinstance(value, Mapping) and not value:
            return np.empty(0, dtype=float)
        values = np.asarray(value, dtype=float)
        if values.size == 0:
            return np.empty(0, dtype=float)
        raise ValueError(f"{name} must be empty when nuisance_names is empty")
    if value is None:
        return np.zeros(len(names), dtype=float)
    if isinstance(value, Mapping):
        unknown = sorted(set(value) - set(names))
        missing = sorted(set(names) - set(value))
        if unknown or missing:
            raise ValueError(f"{name} must contain exactly nuisance names, missing={missing}, unknown={unknown}")
        raw = [value[item] for item in names]
    else:
        raw = value
    values = _vector(raw, name=name, expected=len(names))
    return values.copy()


def _nuisance_bounds(
    value: Mapping[str, Sequence[float]] | tuple[Sequence[float], Sequence[float]] | None,
    names: tuple[str, ...],
) -> tuple[np.ndarray, np.ndarray]:
    if not names:
        if value is not None:
            raise ValueError("nuisance_bounds must be omitted when nuisance_names is empty")
        return np.empty(0, dtype=float), np.empty(0, dtype=float)
    if value is None:
        return np.full(len(names), -np.inf), np.full(len(names), np.inf)
    if isinstance(value, Mapping):
        unknown = sorted(set(value) - set(names))
        missing = sorted(set(names) - set(value))
        if unknown or missing:
            raise ValueError(
                f"nuisance_bounds must contain exactly nuisance names, missing={missing}, unknown={unknown}"
            )
        pairs = [value[item] for item in names]
        try:
            lower = np.asarray([pair[0] for pair in pairs], dtype=float)
            upper = np.asarray([pair[1] for pair in pairs], dtype=float)
        except (IndexError, TypeError, ValueError) as exc:
            raise ValueError("each nuisance bound must contain (lower, upper)") from exc
    else:
        try:
            bound_parts = list(value)
        except TypeError as exc:
            raise ValueError("nuisance_bounds must be a name mapping or (lower, upper)") from exc
        if len(bound_parts) != 2:
            raise ValueError("nuisance_bounds must be a name mapping or (lower, upper)")
        try:
            lower = np.asarray(bound_parts[0], dtype=float).reshape(-1)
            upper = np.asarray(bound_parts[1], dtype=float).reshape(-1)
        except (TypeError, ValueError) as exc:
            raise ValueError("nuisance bounds must be finite numeric sequences") from exc
    if (
        lower.size != len(names)
        or upper.size != len(names)
        or not np.all(np.isfinite(lower))
        or not np.all(np.isfinite(upper))
        or np.any(lower >= upper)
    ):
        raise ValueError("nuisance bounds must be finite and strictly increasing")
    return lower, upper


def _regime_bounds(value: Sequence[float] | None) -> tuple[float, float] | None:
    if value is None:
        return None
    if isinstance(value, (str, bytes)) or len(value) != 2:
        raise ValueError("regime_bounds must contain (lower, upper)")
    lower = _scalar(value[0], name="regime_bounds lower")
    upper = _scalar(value[1], name="regime_bounds upper")
    if lower >= upper:
        raise ValueError("regime_bounds lower must be less than upper")
    return lower, upper


def _regime_status(value: float, bounds: tuple[float, float] | None) -> str:
    if bounds is None:
        return "undeclared"
    lower, upper = bounds
    tolerance = 16.0 * np.finfo(float).eps * max(1.0, abs(lower), abs(upper))
    if abs(value - lower) <= tolerance:
        return "lower_boundary"
    if abs(value - upper) <= tolerance:
        return "upper_boundary"
    return "inside"


def _intervals(
    values: np.ndarray,
    objectives: np.ndarray,
    accepted: np.ndarray,
    *,
    lower_boundary: bool,
    upper_boundary: bool,
) -> list[dict[str, Any]]:
    intervals: list[dict[str, Any]] = []
    start: int | None = None
    for index, is_accepted in enumerate(accepted):
        if is_accepted and start is None:
            start = index
        if start is not None and (not is_accepted or index == len(accepted) - 1):
            end = index if is_accepted and index == len(accepted) - 1 else index - 1
            indexes = list(range(start, end + 1))
            intervals.append(
                {
                    "indices": indexes,
                    "parameter_min": float(values[start]),
                    "parameter_max": float(values[end]),
                    "objective_min": float(np.min(objectives[start : end + 1])),
                    "grid_points": len(indexes),
                    "touches_lower_boundary": bool(lower_boundary and start == 0),
                    "touches_upper_boundary": bool(upper_boundary and end == len(values) - 1),
                    "closed_by_grid": True,
                }
            )
            start = None
    return intervals


def _best_indices(objectives: np.ndarray) -> tuple[int, ...]:
    minimum = float(np.min(objectives))
    tolerance = max(1.0e-12, 1.0e-10 * max(1.0, abs(minimum)))
    return tuple(int(index) for index in np.flatnonzero(np.abs(objectives - minimum) <= tolerance))


def _summary(
    values: np.ndarray,
    objectives: np.ndarray,
    threshold: float,
    *,
    regime_bounds: tuple[float, float] | None,
) -> dict[str, Any]:
    minimum = float(np.min(objectives))
    accepted = objectives <= minimum + threshold + 1.0e-12
    lower_boundary = regime_bounds is not None and abs(values[0] - regime_bounds[0]) <= max(
        16.0 * np.finfo(float).eps * max(1.0, abs(regime_bounds[0]), abs(regime_bounds[1])), 1.0e-15
    )
    upper_boundary = regime_bounds is not None and abs(values[-1] - regime_bounds[1]) <= max(
        16.0 * np.finfo(float).eps * max(1.0, abs(regime_bounds[0]), abs(regime_bounds[1])), 1.0e-15
    )
    intervals = _intervals(
        values,
        objectives,
        accepted,
        lower_boundary=bool(lower_boundary),
        upper_boundary=bool(upper_boundary),
    )
    best = _best_indices(objectives)
    touching = any(item["touches_lower_boundary"] or item["touches_upper_boundary"] for item in intervals)
    if len(intervals) > 1:
        status = "disconnected_solutions"
    elif touching:
        status = "regime_boundary_limited"
    elif len(intervals) == 1 and intervals[0]["grid_points"] == len(values):
        status = "unconstrained_within_grid"
    else:
        status = "bounded_profile_interval"
    return {
        "minimum_objective": minimum,
        "best_indices": list(best),
        "best_parameter_values": [float(values[index]) for index in best],
        "accepted_indices": [int(index) for index in np.flatnonzero(accepted)],
        "accepted_intervals": intervals,
        "disconnected_solution_count": len(intervals),
        "disconnected": len(intervals) > 1,
        "status": status,
        "threshold": float(threshold),
        "bounded_grid": True,
        "global_uniqueness": False,
    }


@dataclass(frozen=True)
class PhysicalProfileResult:
    """JSON-ready result for one bounded physical-parameter profile."""

    packet: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return copy.deepcopy(self.packet)

    def to_json(self, *, indent: int | None = None) -> str:
        return json.dumps(self.packet, sort_keys=True, indent=indent, allow_nan=False)

    @property
    def data_only(self) -> dict[str, Any]:
        return copy.deepcopy(self.packet["data_only"])

    @property
    def input_binding(self) -> dict[str, Any]:
        return copy.deepcopy(self.packet["input_binding"])


def profile_parameter(
    observed: Sequence[float] | np.ndarray,
    parameter_name: str,
    parameter_values: Sequence[float] | np.ndarray,
    evaluator: PredictionEvaluator,
    *,
    nuisance_names: Sequence[str] = (),
    nuisance_initial: Mapping[str, float] | Sequence[float] | None = None,
    nuisance_bounds: Mapping[str, Sequence[float]] | tuple[Sequence[float], Sequence[float]] | None = None,
    measurement_covariance: Sequence[float] | Sequence[Sequence[float]] | np.ndarray | None = None,
    row_ids: Sequence[str] | None = None,
    row_units: Sequence[str | None] | None = None,
    units: Sequence[str | None] | None = None,
    parameter_unit: str | None = None,
    nuisance_units: Mapping[str, str] | None = None,
    prior: Mapping[str, float] | None = None,
    delta_objective_threshold: float = 1.0,
    regime_bounds: Sequence[float] | None = None,
    regime_labels: Sequence[str] | None = None,
    source_digest: str | None = None,
    issue_cutoff_s: float | None = None,
    max_grid_points: int = _DEFAULT_MAX_GRID_POINTS,
    optimizer_max_nfev: int = _DEFAULT_OPTIMIZER_MAX_NFEV,
) -> PhysicalProfileResult:
    """Run a bounded scalar profile and refit nuisance terms at every point.

    ``evaluator`` receives a fresh mapping containing the fixed physical
    parameter and the current nuisance values, and returns one prediction for
    each row in ``observed``.  The covariance is a vector of independent
    variances or a full positive-definite matrix.  Every row remains bound to
    its declared ID in the returned input packet.
    """

    if not isinstance(parameter_name, str) or not parameter_name.strip():
        raise ValueError("parameter_name must be a non-empty string")
    if not callable(evaluator):
        raise ValueError("evaluator must be callable")
    observations = _vector(observed, name="observed")
    grid = _vector(parameter_values, name="parameter_values")
    if np.any(np.diff(grid) <= 0.0):
        raise ValueError("parameter_values must be strictly increasing and unique")
    if type(max_grid_points) is not int or max_grid_points < 2:
        raise ValueError("max_grid_points must be an integer >= 2")
    if grid.size > max_grid_points:
        raise ValueError(f"parameter_values exceeds max_grid_points={max_grid_points}")
    threshold = _scalar(delta_objective_threshold, name="delta_objective_threshold", nonnegative=True)
    if type(optimizer_max_nfev) is not int or optimizer_max_nfev < 1:
        raise ValueError("optimizer_max_nfev must be an integer >= 1")
    nuisance = _names(nuisance_names, name="nuisance_names")
    if parameter_name in nuisance:
        raise ValueError("parameter_name and nuisance_names must be disjoint")
    initial = _mapping_values(nuisance_initial, nuisance, name="nuisance_initial")
    lower, upper = _nuisance_bounds(nuisance_bounds, nuisance)
    if np.any(initial < lower) or np.any(initial > upper):
        raise ValueError("nuisance_initial must lie within nuisance_bounds")
    if units is not None:
        if row_units is not None:
            raise ValueError("provide only one of row_units or units")
        row_units = units
    ids = _row_ids(row_ids, observations.size)
    declared_units = _row_units(row_units, observations.size)
    regime = _regime_bounds(regime_bounds)
    if regime is not None and (np.any(grid < regime[0]) or np.any(grid > regime[1])):
        raise ValueError("all parameter_values must lie within regime_bounds")
    if regime_labels is None:
        labels: tuple[str | None, ...] = (None,) * grid.size
    else:
        if isinstance(regime_labels, (str, bytes)):
            raise ValueError("regime_labels must contain one label per grid point")
        labels = tuple(regime_labels)
        if len(labels) != grid.size or any(not isinstance(item, str) or not item.strip() for item in labels):
            raise ValueError("regime_labels must contain non-empty strings for every grid point")
    if parameter_unit is not None and (not isinstance(parameter_unit, str) or not parameter_unit.strip()):
        raise ValueError("parameter_unit must be a non-empty string or None")
    if nuisance_units is not None:
        if not isinstance(nuisance_units, Mapping) or set(nuisance_units) != set(nuisance):
            raise ValueError("nuisance_units must contain exactly nuisance names")
        if any(not isinstance(item, str) or not item.strip() for item in nuisance_units.values()):
            raise ValueError("nuisance_units values must be non-empty strings")
    if source_digest is not None and (not isinstance(source_digest, str) or not source_digest.strip()):
        raise ValueError("source_digest must be a non-empty string or None")
    cutoff = None if issue_cutoff_s is None else _scalar(issue_cutoff_s, name="issue_cutoff_s")
    covariance, factor = _covariance_matrix(measurement_covariance, observations.size)

    prior_record: dict[str, float] | None = None
    if prior is not None:
        if not isinstance(prior, Mapping) or set(prior) != {"mean", "sigma"}:
            raise ValueError("prior must contain exactly mean and sigma")
        prior_record = {
            "mean": _scalar(prior["mean"], name="prior mean"),
            "sigma": _scalar(prior["sigma"], name="prior sigma", positive=True),
        }

    records: list[dict[str, Any]] = []
    data_objectives: list[float] = []
    prior_objectives: list[float] = []
    for index, value in enumerate(grid):
        fixed = float(value)
        regime_status = _regime_status(fixed, regime)

        def residual_for(nuisance_values: np.ndarray, fixed_value: float = fixed) -> np.ndarray:
            parameters = {parameter_name: fixed_value}
            parameters.update({name: float(item) for name, item in zip(nuisance, nuisance_values, strict=True)})
            prediction = _evaluate(
                evaluator, parameters, observations.size, context=f"{parameter_name}={fixed_value:g}"
            )
            return _whiten(observations - prediction, factor)

        if nuisance:
            fit = least_squares(
                residual_for,
                initial,
                bounds=(lower, upper),
                method="trf",
                max_nfev=optimizer_max_nfev,
            )
            nuisance_values = np.asarray(fit.x, dtype=float)
            whitened = residual_for(nuisance_values)
            converged = bool(fit.success)
            optimizer_status = int(fit.status)
            optimizer_message = str(fit.message)
            nfev = int(fit.nfev)
        else:
            nuisance_values = np.empty(0, dtype=float)
            parameters = {parameter_name: fixed}
            prediction = _evaluate(evaluator, parameters, observations.size, context=f"{parameter_name}={fixed:g}")
            whitened = _whiten(observations - prediction, factor)
            converged = True
            optimizer_status = 0
            optimizer_message = "No nuisance parameters were supplied"
            nfev = 1
        # Preserve native residuals without applying an inverse whitening step.
        parameters = {parameter_name: fixed}
        parameters.update({name: float(item) for name, item in zip(nuisance, nuisance_values, strict=True)})
        prediction = _evaluate(evaluator, parameters, observations.size, context=f"{parameter_name}={fixed:g}")
        native_residual = observations - prediction
        objective = float(np.dot(whitened, whitened))
        prior_penalty = (
            0.0 if prior_record is None else float(((fixed - prior_record["mean"]) / prior_record["sigma"]) ** 2)
        )
        data_objectives.append(objective)
        prior_objectives.append(objective + prior_penalty)
        records.append(
            {
                "index": index,
                "parameter_value": fixed,
                "parameter_unit": parameter_unit,
                "regime_status": regime_status,
                "regime_label": labels[index],
                "nuisance_values": {name: float(item) for name, item in zip(nuisance, nuisance_values, strict=True)},
                "predicted": prediction.tolist(),
                "residual": native_residual.tolist(),
                "whitened_residual": whitened.tolist(),
                "objective_data": objective,
                "prior_penalty": prior_penalty,
                "objective_with_prior": objective + prior_penalty,
                "converged": converged,
                "optimizer_status": optimizer_status,
                "optimizer_message": optimizer_message,
                "nfev": nfev,
            }
        )

    data_array = np.asarray(data_objectives, dtype=float)
    prior_array = np.asarray(prior_objectives, dtype=float)
    data_summary = _summary(grid, data_array, threshold, regime_bounds=regime)
    data_summary["all_nuisance_fits_converged"] = all(item["converged"] for item in records)
    data_summary["nonconverged_indices"] = [item["index"] for item in records if not item["converged"]]
    prior_summary = None if prior_record is None else _summary(grid, prior_array, threshold, regime_bounds=regime)
    if prior_summary is not None:
        prior_summary["all_nuisance_fits_converged"] = data_summary["all_nuisance_fits_converged"]
        prior_summary["nonconverged_indices"] = data_summary["nonconverged_indices"]
    prior_influence = {
        "provided": prior_record is not None,
        "data_only_preserved": True,
        "data_best_parameter_values": data_summary["best_parameter_values"],
        "with_prior_best_parameter_values": None if prior_summary is None else prior_summary["best_parameter_values"],
        "best_changed": False
        if prior_summary is None
        else set(data_summary["best_indices"]) != set(prior_summary["best_indices"]),
        "warning": "A tight prior can narrow the prior-augmented profile while the data-only result remains the qualification conclusion.",
    }
    transitions = [
        {"from_index": index - 1, "to_index": index, "from_label": labels[index - 1], "to_label": labels[index]}
        for index in range(1, len(labels))
        if labels[index] is not None and labels[index] != labels[index - 1]
    ]
    boundary = {
        "declared": regime is not None,
        "bounds": None if regime is None else [float(regime[0]), float(regime[1])],
        "touches_lower": bool(
            regime is not None and any(item["regime_status"] == "lower_boundary" for item in records)
        ),
        "touches_upper": bool(
            regime is not None and any(item["regime_status"] == "upper_boundary" for item in records)
        ),
        "data_best_at_lower": bool(
            regime is not None
            and any(records[index]["regime_status"] == "lower_boundary" for index in data_summary["best_indices"])
        ),
        "data_best_at_upper": bool(
            regime is not None
            and any(records[index]["regime_status"] == "upper_boundary" for index in data_summary["best_indices"])
        ),
        "regime_label_transitions": transitions,
    }
    row_bindings = [
        {"row_id": row_id, "unit": unit, "observed": float(observation)}
        for row_id, unit, observation in zip(ids, declared_units, observations, strict=True)
    ]
    input_binding = {
        "row_ids": list(ids),
        "row_count": len(ids),
        "row_ids_sha256": _digest(list(ids)),
        "rows": row_bindings,
        "observed_sha256": _digest(observations.tolist()),
        "measurement_covariance": None if measurement_covariance is None else covariance.tolist(),
        "measurement_covariance_sha256": _digest(None if measurement_covariance is None else covariance.tolist()),
        "source_digest": source_digest,
        "issue_cutoff_s": cutoff,
    }
    packet: dict[str, Any] = {
        "schema": PHYSICAL_PROFILE_SCHEMA_VERSION,
        "parameter_name": parameter_name,
        "parameter_unit": parameter_unit,
        "nuisance_names": list(nuisance),
        "nuisance_units": None if nuisance_units is None else dict(nuisance_units),
        "grid_values": grid.tolist(),
        "regime_bounds": None if regime is None else [float(regime[0]), float(regime[1])],
        "regime_labels": None if all(item is None for item in labels) else list(labels),
        "delta_objective_threshold": threshold,
        "profiles": records,
        "data_only": data_summary,
        "with_prior": prior_summary,
        "prior": prior_record,
        "prior_influence": prior_influence,
        "regime_boundary": boundary,
        "claim_scope": "bounded_local_profile_grid",
        "global_uniqueness": False,
        "input_binding": input_binding,
    }
    packet["sha256"] = _digest(packet)
    return PhysicalProfileResult(packet)


run_profile_grid = profile_parameter


def _parameter_mapping(value: Mapping[str, float], *, name: str) -> dict[str, float]:
    if not isinstance(value, Mapping) or not value:
        raise ValueError(f"{name} must be a non-empty mapping")
    result = {}
    for key, item in value.items():
        if not isinstance(key, str) or not key.strip():
            raise ValueError(f"{name} keys must be non-empty strings")
        result[key] = _scalar(item, name=f"{name}[{key}]")
    return result


def _bound_mapping(
    value: Mapping[str, Sequence[float]] | None, names: tuple[str, ...]
) -> dict[str, tuple[float, float]]:
    if value is None:
        return {}
    if not isinstance(value, Mapping) or set(value) != set(names):
        raise ValueError("parameter_bounds must contain exactly nominal parameter names")
    result = {}
    for name in names:
        pair = value[name]
        if isinstance(pair, (str, bytes)) or len(pair) != 2:
            raise ValueError(f"parameter_bounds[{name}] must contain (lower, upper)")
        lower = _scalar(pair[0], name=f"parameter_bounds[{name}] lower")
        upper = _scalar(pair[1], name=f"parameter_bounds[{name}] upper")
        if lower >= upper:
            raise ValueError(f"parameter_bounds[{name}] lower must be less than upper")
        result[name] = (lower, upper)
    return result


@dataclass(frozen=True)
class StepRefinementResult:
    """JSON-ready derivative refinement evidence."""

    packet: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return copy.deepcopy(self.packet)

    def to_json(self, *, indent: int | None = None) -> str:
        return json.dumps(self.packet, sort_keys=True, indent=indent, allow_nan=False)


def check_step_refinement(
    evaluator: PredictionEvaluator,
    nominal_parameters: Mapping[str, float],
    steps: Mapping[str, float],
    *,
    independent_evaluator: PredictionEvaluator | None = None,
    row_ids: Sequence[str] | None = None,
    measurement_covariance: Sequence[float] | Sequence[Sequence[float]] | np.ndarray | None = None,
    parameter_bounds: Mapping[str, Sequence[float]] | None = None,
    tolerance: float = 1.0e-3,
    source_digest: str | None = None,
    issue_cutoff_s: float | None = None,
) -> StepRefinementResult:
    """Compare central derivatives at ``h`` and ``h/2``.

    When ``independent_evaluator`` is supplied, the refined derivative is also
    compared with a separately implemented prediction path.  A result without
    that path is useful diagnostics, but is marked unverified for qualification.
    Perturbations that cross a declared parameter regime boundary are reported
    without calling the model outside its declared regime.
    """

    if not callable(evaluator):
        raise ValueError("evaluator must be callable")
    nominal = _parameter_mapping(nominal_parameters, name="nominal_parameters")
    names = tuple(nominal)
    if not isinstance(steps, Mapping) or set(steps) != set(names):
        raise ValueError("steps must contain exactly nominal parameter names")
    step_values = {name: _scalar(steps[name], name=f"steps[{name}]", positive=True) for name in names}
    if independent_evaluator is not None and not callable(independent_evaluator):
        raise ValueError("independent_evaluator must be callable")
    limit = _scalar(tolerance, name="tolerance", positive=True)
    bounds = _bound_mapping(parameter_bounds, names)
    cutoff = None if issue_cutoff_s is None else _scalar(issue_cutoff_s, name="issue_cutoff_s")
    if source_digest is not None and (not isinstance(source_digest, str) or not source_digest.strip()):
        raise ValueError("source_digest must be a non-empty string or None")
    try:
        nominal_prediction = np.asarray(evaluator(dict(nominal)), dtype=float)
    except Exception as exc:
        raise ValueError("prediction evaluator failed at nominal") from exc
    if nominal_prediction.ndim != 1 or not nominal_prediction.size or not np.all(np.isfinite(nominal_prediction)):
        raise ValueError("evaluator must return a non-empty finite one-dimensional vector at nominal")
    rows = nominal_prediction.size
    ids = _row_ids(row_ids, rows)
    covariance, factor = _covariance_matrix(measurement_covariance, rows)

    def derivative_for(callback: PredictionEvaluator, name: str, half_step: bool) -> np.ndarray:
        h = step_values[name] / (2.0 if half_step else 1.0)
        plus = dict(nominal)
        minus = dict(nominal)
        plus[name] += h
        minus[name] -= h
        return _whiten(
            _evaluate(callback, plus, rows, context=f"{name}=+{h:g}")
            - _evaluate(callback, minus, rows, context=f"{name}=-{h:g}"),
            factor,
        ) / (2.0 * h)

    reports: list[dict[str, Any]] = []
    for name in names:
        h = step_values[name]
        bound = bounds.get(name)
        crossed = bound is not None and (nominal[name] - h < bound[0] or nominal[name] + h > bound[1])
        half_crossed = bound is not None and (nominal[name] - h / 2.0 < bound[0] or nominal[name] + h / 2.0 > bound[1])
        if crossed or half_crossed:
            reports.append(
                {
                    "parameter_name": name,
                    "nominal_value": nominal[name],
                    "step": h,
                    "status": "regime_boundary_crossed",
                    "qualified": False,
                    "regime_bounds": None if bound is None else list(bound),
                    "coarse_derivative": None,
                    "refined_derivative": None,
                    "refinement_error": None,
                    "independent_derivative": None,
                    "independent_error": None,
                }
            )
            continue
        coarse = derivative_for(evaluator, name, False)
        refined = derivative_for(evaluator, name, True)
        refinement_error = float(np.linalg.norm(refined - coarse) / max(np.linalg.norm(refined), 1.0e-15))
        independent = None
        independent_error = None
        if independent_evaluator is not None:
            independent = derivative_for(independent_evaluator, name, True)
            independent_error = float(
                np.linalg.norm(refined - independent)
                / max(np.linalg.norm(refined), np.linalg.norm(independent), 1.0e-15)
            )
        qualified = refinement_error <= limit and independent_evaluator is not None and independent_error <= limit
        if independent_evaluator is None:
            status = "refinement_only"
        elif refinement_error > limit or independent_error > limit:
            status = "refinement_unstable"
        else:
            status = "converged"
        reports.append(
            {
                "parameter_name": name,
                "nominal_value": nominal[name],
                "step": h,
                "status": status,
                "qualified": qualified,
                "regime_bounds": None if bound is None else list(bound),
                "coarse_derivative": coarse.tolist(),
                "refined_derivative": refined.tolist(),
                "refinement_error": refinement_error,
                "independent_derivative": None if independent is None else independent.tolist(),
                "independent_error": independent_error,
            }
        )
    overall = "converged"
    if any(item["status"] == "regime_boundary_crossed" for item in reports):
        overall = "regime_boundary_crossed"
    elif any(item["status"] == "refinement_unstable" for item in reports):
        overall = "refinement_unstable"
    elif independent_evaluator is None:
        overall = "unverified_independent_path"
    packet: dict[str, Any] = {
        "schema": STEP_REFINEMENT_SCHEMA_VERSION,
        "parameter_names": list(names),
        "nominal_parameters": nominal,
        "steps": step_values,
        "tolerance": limit,
        "independent_path_supplied": independent_evaluator is not None,
        "status": overall,
        "qualified": bool(independent_evaluator is not None and overall == "converged"),
        "parameters": reports,
        "input_binding": {
            "row_ids": list(ids),
            "row_count": rows,
            "row_ids_sha256": _digest(list(ids)),
            "nominal_prediction_sha256": _digest(nominal_prediction.tolist()),
            "measurement_covariance": None if measurement_covariance is None else covariance.tolist(),
            "measurement_covariance_sha256": _digest(None if measurement_covariance is None else covariance.tolist()),
            "source_digest": source_digest,
            "issue_cutoff_s": cutoff,
        },
        "claim_scope": "local_step_refinement",
        "global_uniqueness": False,
    }
    packet["sha256"] = _digest(packet)
    return StepRefinementResult(packet)


refine_profile_steps = check_step_refinement


__all__ = [
    "PHYSICAL_PROFILE_SCHEMA_VERSION",
    "STEP_REFINEMENT_SCHEMA_VERSION",
    "PhysicalProfileResult",
    "StepRefinementResult",
    "PredictionEvaluator",
    "profile_parameter",
    "run_profile_grid",
    "check_step_refinement",
    "refine_profile_steps",
]
