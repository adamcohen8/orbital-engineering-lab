"""Native range and range-rate comparisons for cislunar structure fits.

The structure fitter works in Cartesian rotating-frame states.  This module
provides the O5 boundary that turns those frozen state forecasts into native
scalar observations, with an explicit observer state and a jointly declared
measurement covariance.  It never reconstructs a position from a range
measurement and it never samples a future observation while issuing a
prediction.
"""

from __future__ import annotations

from copy import deepcopy
from math import isfinite
from typing import Any

import numpy as np

from sim.estimation.augmented_dynamics import canonical_digest
from sim.estimation.forecast_verification import score_correlated_innovations

from .comparison_contract import digest, text
from .competition import _fields
from .delivery import _open, _seal
from .prediction import gaussian_log_score

FIT = "oel.orbint.structure_fit.v1"
SCHEDULE = "oel.orbint.periodic_observation_schedule.v1"
OBSERVATIONS = "oel.orbint.periodic_observations.v1"
PREDICTIONS = "oel.orbint.periodic_native_predictions.v1"
ISSUE = "oel.orbint.periodic_observation_issue.v1"
RESULT = "oel.orbint.periodic_observation_comparison.v1"

_COMPONENTS = {
    "range_km": "km",
    "range_rate_km_s": "km/s",
}
_FRAME = "Earth-Moon barycentric rotating"

ROUTES = {
    "issue_periodic_observation_predictions": (
        "compute",
        "fit schedule expected_sha256 schedule_sha256",
        "",
        "Project each frozen cislunar structure model into an explicit native range or range-rate schedule.",
    ),
    "compare_periodic_observations": (
        "compute",
        "issue observations expected_sha256 observations_sha256",
        "",
        "Score a sealed native cislunar observation arc against frozen structure and free-state forecasts.",
    ),
    "make_periodic_observations": (
        "compute",
        "schedule values expected_sha256",
        "",
        "Seal delivered native observations against one immutable cislunar schedule.",
    ),
}


def _finite(value: Any, field: str) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{field} must be finite numeric data")
    try:
        result = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{field} must be finite numeric data") from exc
    if not isfinite(result):
        raise ValueError(f"{field} must be finite numeric data")
    return result


def _array(value: Any, shape: tuple[int, ...], field: str) -> np.ndarray:
    try:
        result = np.asarray(value, dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{field} must be numeric") from exc
    if result.shape != shape or not np.isfinite(result).all():
        raise ValueError(f"{field} must have shape {shape} and finite values")
    return result


def _positive_covariance(value: Any, count: int, field: str) -> np.ndarray:
    matrix = _array(value, (count, count), field)
    if not np.allclose(matrix, matrix.T, rtol=0.0, atol=1e-14):
        raise ValueError(f"{field} must be symmetric")
    try:
        np.linalg.cholesky(matrix)
    except np.linalg.LinAlgError as exc:
        raise ValueError(f"{field} must be positive definite") from exc
    return matrix


def _semidefinite_covariance(value: Any, count: int, field: str) -> np.ndarray:
    """Validate a state-prediction covariance, which may contain exact constraints."""

    matrix = _array(value, (count, count), field)
    if not np.allclose(matrix, matrix.T, rtol=0.0, atol=1e-12):
        raise ValueError(f"{field} must be symmetric")
    eigenvalues = np.linalg.eigvalsh((matrix + matrix.T) / 2)
    scale = max(1.0, float(np.max(np.abs(eigenvalues))))
    if float(np.min(eigenvalues)) < -1e-10 * scale:
        raise ValueError(f"{field} must be positive semidefinite")
    return matrix


def _schedule(schedule: dict[str, Any]) -> dict[str, Any]:
    """Validate and normalize a native observation schedule.

    Rows are scalar components.  Range and range-rate rows at one epoch share
    the same observer state.  Their order is the declared covariance order and
    is preserved through every sealed product.
    """

    if not isinstance(schedule, dict):
        raise ValueError("Expected a cislunar observation schedule")
    _fields(
        schedule,
        "schema arc_id frame time_system observer_id rows covariance min_margin_nats min_upper_tail fidelity",
    )
    if schedule["schema"] != SCHEDULE:
        raise ValueError("Unsupported periodic observation schedule schema")
    if schedule["frame"] != _FRAME:
        raise ValueError("Native periodic observations require the declared barycentric rotating frame")
    text(schedule["arc_id"])
    text(schedule["time_system"])
    text(schedule["observer_id"])
    rows = schedule["rows"]
    if not isinstance(rows, list) or not 2 <= len(rows) <= 256:
        raise ValueError("Use 2 to 256 native scalar rows")
    ids: list[str] = []
    times: list[float] = []
    unique_times: list[float] = []
    observer_by_time: dict[float, np.ndarray] = {}
    for row in rows:
        _fields(row, "measurement_id time_s component units observer_state_km_s")
        measurement_id = text(row["measurement_id"])
        if measurement_id in ids:
            raise ValueError("Native measurement IDs must be unique")
        ids.append(measurement_id)
        time_s = _finite(row["time_s"], "time_s")
        if time_s < 0 or times and time_s < times[-1]:
            raise ValueError("Native rows must be ordered by nondecreasing epoch")
        times.append(time_s)
        component = text(row["component"])
        if component not in _COMPONENTS or row["units"] != _COMPONENTS[component]:
            raise ValueError("Use range_km in km or range_rate_km_s in km/s")
        observer = _array(row["observer_state_km_s"], (6,), "observer_state_km_s")
        if time_s not in observer_by_time:
            observer_by_time[time_s] = observer
            unique_times.append(time_s)
        elif not np.array_equal(observer_by_time[time_s], observer):
            raise ValueError("Range and range-rate rows at one epoch need one observer state")
    if len(unique_times) < 2 or unique_times[0] <= 0:
        raise ValueError("Require at least two strictly future native epochs")
    covariance = _positive_covariance(schedule["covariance"], len(rows), "covariance")
    margin = _finite(schedule["min_margin_nats"], "min_margin_nats")
    tail = _finite(schedule["min_upper_tail"], "min_upper_tail")
    if margin <= 0 or not 0 < tail < 1:
        raise ValueError("Require a positive score margin and a tail probability between zero and one")
    fidelity = schedule["fidelity"]
    if not isinstance(fidelity, dict):
        raise ValueError("Declare matched dynamics, ephemeris, frame and measurement fidelity")
    _fields(fidelity, "dynamics ephemeris frame_transform measurement_operator")
    for key in ("dynamics", "ephemeris", "frame_transform", "measurement_operator"):
        text(fidelity[key])
    return dict(
        schedule=schedule,
        ids=ids,
        times=np.asarray(times, dtype=float),
        unique_times=np.asarray(unique_times, dtype=float),
        observer_by_time=observer_by_time,
        covariance=covariance,
        fidelity=fidelity,
    )


def _state_rows(model: dict[str, Any], times: np.ndarray) -> np.ndarray:
    predictions = _array(model.get("predictions"), (len(times), 6), "model predictions")
    return predictions


def _native_value(state: np.ndarray, observer: np.ndarray, component: str) -> tuple[float, np.ndarray]:
    relative_position = state[:3] - observer[:3]
    relative_velocity = state[3:] - observer[3:]
    distance = float(np.linalg.norm(relative_position))
    if distance <= 0:
        raise ValueError("Range operator is undefined at a coincident observer and target")
    direction = relative_position / distance
    if component == "range_km":
        return distance, np.r_[direction, np.zeros(3)]
    value = float(relative_position @ relative_velocity / distance)
    position_gradient = relative_velocity / distance - relative_position * (relative_position @ relative_velocity) / distance**3
    return value, np.r_[position_gradient, direction]


def _project_model(model: dict[str, Any], checked: dict[str, Any]) -> dict[str, Any]:
    times = checked["unique_times"]
    states = _state_rows(model, times)
    by_time = {float(t): i for i, t in enumerate(times)}
    values: list[float] = []
    jacobian = np.zeros((len(checked["ids"]), len(times) * 6))
    units: list[str] = []
    for row_index, row in enumerate(checked["schedule"]["rows"]):
        index = by_time[float(row["time_s"])]
        value, gradient = _native_value(states[index], checked["observer_by_time"][float(row["time_s"])], row["component"])
        values.append(value)
        units.append(row["units"])
        jacobian[row_index, 6 * index : 6 * index + 6] = gradient
    covariance = checked["covariance"].copy()
    raw_prediction_covariance = model.get("prediction_covariance")
    prediction_covariance = None
    if raw_prediction_covariance is not None:
        state_covariance = _semidefinite_covariance(raw_prediction_covariance, len(times) * 6, "prediction_covariance")
        prediction_covariance = jacobian @ state_covariance @ jacobian.T
        covariance = covariance + prediction_covariance
    return dict(
        schema=PREDICTIONS,
        model_id=text(model.get("id")),
        schedule_sha256=canonical_digest(checked["schedule"]),
        values=values,
        units=units,
        rows=[
            dict(
                measurement_id=row["measurement_id"],
                time_s=row["time_s"],
                component=row["component"],
                units=row["units"],
                predicted=value,
            )
            for row, value in zip(checked["schedule"]["rows"], values, strict=True)
        ],
        covariance=covariance.tolist(),
        measurement_covariance=checked["covariance"].tolist(),
        prediction_covariance=None if prediction_covariance is None else prediction_covariance.tolist(),
        fidelity=deepcopy(checked["fidelity"]),
        operator="instantaneous two-body range and range-rate in the declared rotating frame",
        model_uncertainty="included from the candidate Cartesian prediction covariance"
        if prediction_covariance is not None
        else "not supplied; score is conditional on the candidate state",
    )


def issue_periodic_observation_predictions(fit, schedule, expected_sha256, schedule_sha256):
    """Freeze native predictions for every fitted structure candidate."""

    fit_data = _open(fit, FIT, digest(expected_sha256))
    checked = _schedule(schedule)
    if digest(schedule_sha256) != canonical_digest(schedule):
        raise ValueError("Changed native observation schedule")
    request = fit_data.get("request")
    if not isinstance(request, dict) or request.get("domain") != "cislunar":
        raise ValueError("Periodic native observations require a cislunar structure fit")
    requested_times = np.asarray(request.get("future_s"), dtype=float)
    if requested_times.shape != checked["unique_times"].shape or not np.array_equal(requested_times, checked["unique_times"]):
        raise ValueError("Native schedule epochs must equal the frozen structure forecast epochs")
    models = fit_data.get("models")
    if not isinstance(models, list) or len(models) < 2:
        raise ValueError("Require a free-state and at least one structure candidate")
    predictions = []
    for model in models:
        if not isinstance(model, dict) or "id" not in model:
            raise ValueError("Structure models need stable IDs")
        if model.get("status") != "fitted":
            predictions.append(dict(id=text(model["id"]), status=model.get("status", "failed"), reason=model.get("reason")))
            continue
        try:
            predictions.append(dict(id=text(model["id"]), status="complete", **_project_model(model, checked)))
        except (KeyError, TypeError, ValueError, np.linalg.LinAlgError) as exc:
            predictions.append(dict(id=text(model["id"]), status="failed", reason=str(exc)))
    completed = sum(item["status"] == "complete" for item in predictions)
    free_available = any(item.get("id") == "free" and item.get("status") == "complete" for item in predictions)
    status = "issued" if completed >= 2 and free_available else "review_required"
    return _seal(
        dict(
            schema=ISSUE,
            arc_id=checked["schedule"]["arc_id"],
            order=checked["ids"],
            fit_sha256=expected_sha256,
            schedule_sha256=schedule_sha256,
            fidelity=deepcopy(checked["fidelity"]),
            min_margin_nats=float(checked["schedule"]["min_margin_nats"]),
            min_upper_tail=float(checked["schedule"]["min_upper_tail"]),
            predictions=predictions,
            status=status,
            planned=len(predictions),
            completed=completed,
            free_available=free_available,
            intent_established=False,
            limitations="Conditional native range comparison in ideal circular restricted dynamics."
            " This does not establish a real spacecraft orbit or operator intent.",
        )
    )


def make_periodic_observations(schedule, values, expected_sha256):
    """Seal delivered native values against a schedule and its row order."""

    checked = _schedule(schedule)
    if digest(expected_sha256) != canonical_digest(schedule):
        raise ValueError("Changed native observation schedule")
    if not isinstance(values, dict) or set(values) != set(checked["ids"]):
        raise ValueError("Provide exactly one value for every scheduled measurement")
    numeric = {measurement_id: _finite(values[measurement_id], measurement_id) for measurement_id in checked["ids"]}
    return _seal(
        dict(
            schema=OBSERVATIONS,
            arc_id=schedule["arc_id"],
            schedule_sha256=expected_sha256,
            values=numeric,
            order=checked["ids"],
            fidelity=deepcopy(checked["fidelity"]),
        )
    )


def _score(item, observed, ids, arc_id, tail):
    covariance = np.asarray(item["covariance"], dtype=float)
    values = np.asarray(item["values"], dtype=float)
    residual = np.asarray(observed, dtype=float) - values
    checks = score_correlated_innovations(residual, covariance, sample_ids=ids, arc_id=arc_id)
    return dict(
        id=item["model_id"],
        log_score=gaussian_log_score(checks["joint_nis"], covariance),
        joint_nis=checks["joint_nis"],
        nis_per_observation=checks["joint_nis"] / len(ids),
        upper_tail=checks["upper_tail_probability"],
        adequate=checks["upper_tail_probability"] >= tail,
        residuals=residual.tolist(),
        row_ids=list(ids),
    )


def compare_periodic_observations(issue, observations, expected_sha256, observations_sha256):
    """Compare all frozen native forecasts on one independent observation arc."""

    issue_data = _open(issue, ISSUE, digest(expected_sha256))
    observed_data = _open(observations, OBSERVATIONS, digest(observations_sha256))
    if any(issue_data[key] != observed_data.get(key) for key in ("schedule_sha256", "arc_id", "fidelity")):
        raise ValueError("Native observation schedule changed between issue and confirmation")
    records = [item for item in issue_data["predictions"] if item.get("status") == "complete"]
    # Older issues carry the frozen covariance order on each projected model.
    orders = [[row["measurement_id"] for row in item["rows"]] for item in records]
    order = issue_data.get("order", orders[0] if orders else None)
    values = observed_data.get("values")
    if (
        not isinstance(order, list)
        or len(set(order)) != len(order)
        or any(ids != order for ids in orders)
        or observed_data.get("order") != order
        or not isinstance(values, dict)
        or set(values) != set(order)
    ):
        raise ValueError("Observation packet must match the issued schedule and row order")
    result: dict[str, Any] = dict(
        schema=RESULT,
        issue_sha256=expected_sha256,
        observations_sha256=observations_sha256,
        schedule_sha256=issue_data["schedule_sha256"],
        arc_id=issue_data["arc_id"],
        fidelity=deepcopy(issue_data["fidelity"]),
        order=order,
        status=issue_data["status"],
        outcome=None,
        preferred=None,
        scores=[],
        intent_established=False,
        limitations="A native predictive comparison is evidence for the tested model set only.",
    )
    if issue_data["status"] != "issued" or len(records) < 2:
        result.update(status="review_required", reason="Native prediction issue is incomplete")
        return _seal(result)
    observed = [_finite(values[measurement_id], measurement_id) for measurement_id in order]
    scores = [
        _score(item, observed, order, issue_data["arc_id"], issue_data["min_upper_tail"])
        for item in records
    ]
    scores.sort(key=lambda item: (-item["log_score"], item["id"]))
    free = next((item for item in scores if item["id"] == "free"), None)
    best = scores[0]
    # Recover the threshold from the issue-independent schedule metadata.  A
    # score result stays numerically useful when older issues lack these fields.
    margin_limit = float(issue_data["min_margin_nats"])
    best_adequate = next((item for item in scores if item["adequate"]), None)
    alternatives = (
        [
            item["id"]
            for item in scores
            if item["adequate"] and best_adequate["log_score"] - item["log_score"] < margin_limit
        ]
        if best_adequate is not None
        else []
    )
    strongest_structure = next((item for item in scores if item["id"] != "free"), None)
    if best_adequate is None:
        outcome = "no_supported_hypothesis"
    elif best["adequate"] and len(alternatives) == 1:
        outcome = "free_state_preferred" if best["id"] == "free" else "supported_within_model_set"
    else:
        outcome = "ambiguous"
    result.update(
        status="complete",
        outcome=outcome,
        preferred=best["id"] if outcome == "supported_within_model_set" else None,
        scores=scores,
        alternatives=alternatives,
        best_adequate=best_adequate["id"] if best_adequate is not None else None,
        compatible_geometries=[
            item["id"] for item in scores if item["adequate"] and item["id"] != "free"
        ],
        strongest_structure=strongest_structure["id"] if strongest_structure is not None else None,
        best_tested=best["id"],
        margin_nats=best["log_score"] - scores[1]["log_score"] if len(scores) > 1 else None,
        gain_over_free_nats=(strongest_structure["log_score"] - free["log_score"])
        if free is not None and strongest_structure is not None
        else None,
    )
    return _seal(result)


def dispatch(name, args):
    return {
        "issue_periodic_observation_predictions": issue_periodic_observation_predictions,
        "compare_periodic_observations": compare_periodic_observations,
        "make_periodic_observations": make_periodic_observations,
    }[name](**args)
