"""Project frozen policy forecasts into OEL's native measurement owner.

The policy search stores Cartesian states because that is the common state used
by its controller.  This module is the narrow bridge to U1.  It evaluates
those states through ``TrackingMeasurementModel`` at the requested epochs and
projects the *state* part of the frozen joint covariance through the returned
measurement Jacobians.  Measurement noise is left to the native observation
contract and is never added to the projected covariance here.
"""

from __future__ import annotations

import copy
import math
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from sim.estimation.augmented_dynamics import canonical_digest
from sim.estimation.covariance import validate_covariance
from sim.estimation.measurement_prediction import predict_measurements
from sim.pro_tracking_od.continuous import validate_problem

from .competition import _cartesian
from .delivery import _open, _seal

SCHEMA = "oel.orbint.native_policy_prediction.v1"
ISSUE_SCHEMA = "oel.orbint.policy_issue.v1"
_REPORTING_MECHANISMS = {"bias", "measurement_bias", "catalog_discontinuity"}


def _finite(value: Any, name: str) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{name} must be finite numeric data")
    try:
        result = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{name} must be finite numeric data") from exc
    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite numeric data")
    return result


def _array(value: Any, name: str, *, ndim: int | None = None) -> np.ndarray:
    try:
        result = np.asarray(value, dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a finite numeric array") from exc
    if ndim is not None and result.ndim != ndim:
        raise ValueError(f"{name} must have {ndim} dimensions")
    if result.size == 0 or not np.isfinite(result).all():
        raise ValueError(f"{name} must contain finite numeric data")
    return result


def _state_covariance(forecast, issued, count):
    """Remove the observation noise once from the full unconditional covariance."""
    joint = _array(forecast.get("joint_covariance"), "joint_covariance", ndim=2)
    measurement = _array(issued.get("measurement_covariance"), "measurement_covariance", ndim=2)
    validate_covariance(measurement, 6)
    validate_covariance(joint, 6 * count)
    state = joint - np.kron(np.eye(count), measurement)
    return validate_covariance(state, 6 * count, name="policy state covariance")


def _time_index(times: Sequence[Any], value: Any) -> int:
    target = _finite(value, "request.time_s")
    matches = [index for index, item in enumerate(times) if abs(_finite(item, "forecast time") - target) <= 1.0e-9]
    if len(matches) != 1:
        raise ValueError("native request time must equal one frozen policy epoch")
    return matches[0]


def _validate_requests(requests: Sequence[Mapping[str, Any]], frame: str) -> list[dict[str, Any]]:
    if isinstance(requests, (str, bytes)) or not isinstance(requests, Sequence) or not requests:
        raise ValueError("requests must be a nonempty sequence of native measurement rows")
    rows = []
    seen: set[str] = set()
    for item in requests:
        if not isinstance(item, Mapping):
            raise ValueError("each native measurement request must be a mapping")
        row = copy.deepcopy(dict(item))
        identity = row.get("measurement_id")
        if not isinstance(identity, str) or not identity.strip() or identity in seen:
            raise ValueError("native measurement IDs must be unique nonempty strings")
        if row.get("inertial_frame", frame) != frame:
            raise ValueError("native measurement frame does not match the frozen policy frame")
        if row.get("time_system", "UTC") != "UTC":
            raise ValueError("native measurement rows must use UTC")
        seen.add(identity)
        rows.append(row)
    return rows


def _failure(code: str, message: str, origin: str) -> dict[str, Any]:
    return {"status": "failed", "origin_sha256": origin, "failure": {"code": code, "message": message}}


def project_policy_predictions(
    issue: Mapping[str, Any],
    snapshot: Mapping[str, Any],
    requests: Sequence[Mapping[str, Any]],
    *,
    expected_issue_sha256: str,
    expected_discovery_sha256: str,
) -> dict[str, Any]:
    """Evaluate every issued policy forecast through the native U1 owner.

    ``issue`` is the sealed F issue document and ``snapshot`` is the sealed,
    as-delivered discovery snapshot used to issue it.  The problem is taken
    only from that pinned snapshot, which prevents an unrelated tracking model
    from being substituted.  Every request time must be one of the frozen
    policy epochs.  The result is sealed and contains one successful native
    packet or an explicit failure per hypothesis.
    """

    if not expected_issue_sha256 or not expected_discovery_sha256:
        raise ValueError("Pin both the policy issue and discovery snapshot")
    frozen = _open(issue, ISSUE_SCHEMA, expected_issue_sha256)
    if frozen.get("status") != "issued":
        raise ValueError("Policy issue is not executable")
    if frozen.get("discovery_sha256") != expected_discovery_sha256:
        raise ValueError("Policy issue is bound to a different discovery snapshot")
    problem_data = _cartesian(snapshot, expected_discovery_sha256)
    problem = problem_data.get("problem")
    if not isinstance(problem, Mapping):
        raise ValueError("discovery snapshot has no validated tracking problem")
    problem_digest = canonical_digest(problem)
    search = frozen.get("search")
    if not isinstance(search, Mapping):
        raise ValueError("policy issue has no frozen search")
    issued_packet = search.get("data")
    if not isinstance(issued_packet, Mapping):
        raise ValueError("policy issue has no issued search data")
    issued = issued_packet.get("issued", {}).get("data")
    if not isinstance(issued, Mapping):
        raise ValueError("policy issue has no frozen issued data")
    times = issued.get("design", {}).get("times_s")
    if not isinstance(times, Sequence) or isinstance(times, (str, bytes)) or not times:
        raise ValueError("frozen policy issue has no forecast epochs")
    times = [_finite(item, "forecast time") for item in times]
    if any(right <= left for left, right in zip(times, times[1:])):
        raise ValueError("frozen policy epochs must be strictly increasing")
    frame = issued.get("frame")
    object_id = issued.get("object_id")
    epoch = issued.get("epoch_jd_utc")
    if frame not in {"EME2000", "GCRF"} or not isinstance(object_id, str) or not object_id:
        raise ValueError("frozen issue lacks a physical object/frame binding")
    rows = _validate_requests(requests, frame)
    for row in rows:
        # A supplied row is a schedule known at issuance, never a later acquisition.
        row.setdefault("available_s", issued["cutoff_s"])
        if _finite(row["available_s"], "schedule availability") > issued["cutoff_s"]:
            raise ValueError("Schedule was unavailable at issue")
    # Validate schedule membership before attempting any owner calls.  A
    # mismatched epoch cannot be interpolated through an impulse.
    for row in rows:
        _time_index(times, row.get("time_s"))
    # Rebuild the maintained model from the supplied problem.  This validates
    # scenario/frame/epoch identity and prevents an arbitrary model object from
    # being substituted for the issue's physical context.
    _, _, _, measurement_model, _ = validate_problem(copy.deepcopy(dict(problem)))
    if measurement_model.inertial_frame != frame or measurement_model.target != object_id:
        raise ValueError("tracking model is not bound to the policy issue object and frame")
    if _finite(problem.get("epoch_jd_utc"), "problem.epoch_jd_utc") != _finite(epoch, "issue epoch_jd_utc"):
        raise ValueError("tracking problem and policy issue use different absolute epochs")
    native_requests = rows
    results: dict[str, dict[str, Any]] = {}
    declared = {item.get("id") for item in frozen.get("models", ()) if isinstance(item, Mapping)}
    forecasts = issued.get("forecasts", ())
    if not isinstance(forecasts, Sequence):
        raise ValueError("issued forecasts must be a sequence")
    for forecast in forecasts:
        if (
            not isinstance(forecast, Mapping)
            or not isinstance(forecast.get("ids"), Sequence)
            or len(forecast["ids"]) != 1
        ):
            raise ValueError("each issued forecast requires one hypothesis ID")
        hypothesis_id = forecast["ids"][0]
        if hypothesis_id not in declared:
            raise ValueError("forecast hypothesis is absent from the frozen declaration")
        origin = canonical_digest(forecast)
        variant = forecast.get("variant", {})
        mechanism = variant.get("kind") if isinstance(variant, Mapping) else None
        if mechanism in _REPORTING_MECHANISMS or (isinstance(variant, Mapping) and "offset_km_km_s" in variant):
            results[hypothesis_id] = _failure(
                "nonphysical_reporting_offset",
                "measurement or catalog offsets cannot be represented as a physical trajectory",
                origin,
            )
            continue
        try:
            predictions = _array(forecast.get("predictions"), "forecast predictions", ndim=2)
            if predictions.shape != (len(times), 6):
                raise ValueError("forecast predictions must contain one six-state row per frozen epoch")
            state_covariance = _state_covariance(forecast, issued, len(times))
            trajectory = {
                "object_id": object_id,
                "center": "Earth",
                "frame": frame,
                "epoch": epoch,
                "times_s": times,
                "states": predictions.tolist(),
                "metadata": {"policy_issue_sha256": expected_issue_sha256, "hypothesis_id": hypothesis_id},
            }
            packet = predict_measurements(
                measurement_model,
                trajectory,
                native_requests,
                include_jacobian=True,
                issue_cutoff_s=issued["cutoff_s"],
            )
            packet_rows = packet["rows"]
            if any(row.get("status") != "predicted" for row in packet_rows):
                raise ValueError("native measurement owner could not predict every requested row")
            # U1 canonicalizes row order.  Select the corresponding Cartesian
            # covariance blocks in exactly that order before applying Jacobians.
            by_id = {row["measurement_id"]: row for row in packet_rows}
            ordered = [
                by_id[row["measurement_id"]]
                for row in sorted(native_requests, key=lambda x: (x["time_s"], x["measurement_id"]))
            ]
            state_indices = np.concatenate(
                [
                    np.arange(6 * index, 6 * index + 6)
                    for index in [_time_index(times, row["time_s"]) for row in ordered]
                ]
            )
            selected = state_covariance[np.ix_(state_indices, state_indices)]
            dimensions = [len(row["predicted"]) for row in ordered]
            total = sum(dimensions)
            projected_jacobian = np.zeros((total, 6 * len(ordered)), dtype=float)
            cursor = 0
            for index, row in enumerate(ordered):
                jacobian = _array(row.get("jacobian"), "native prediction Jacobian", ndim=2)
                if jacobian.shape != (dimensions[index], 6):
                    raise ValueError("native Jacobian shape does not match its prediction")
                projected_jacobian[cursor : cursor + dimensions[index], index * 6 : (index + 1) * 6] = jacobian
                cursor += dimensions[index]
            projected = projected_jacobian @ selected @ projected_jacobian.T
            projected = (projected + projected.T) / 2.0
            if float(np.min(np.linalg.eigvalsh(projected))) < -1.0e-8 * max(1.0, float(np.max(np.abs(projected)))):
                raise ValueError("projected native state covariance is not positive semidefinite")
            order = [[row["measurement_id"], component] for row in ordered for component in row["components"]]
            results[hypothesis_id] = {
                "status": "predicted",
                "origin_sha256": origin,
                "packet": packet,
                "covariance": projected.tolist(),
                "covariance_kind": "state_only",
                "covariance_order": order,
                "model_sha256": packet["model"]["sha256"],
            }
        except (ArithmeticError, KeyError, TypeError, ValueError, np.linalg.LinAlgError) as exc:
            results[hypothesis_id] = _failure("native_prediction", str(exc), origin)
    body = {
        "schema": SCHEMA,
        "issue_sha256": expected_issue_sha256,
        "discovery_sha256": expected_discovery_sha256,
        "problem_sha256": problem_digest,
        "object_id": object_id,
        "frame": frame,
        "epoch_jd_utc": epoch,
        "request_ids": [row["measurement_id"] for row in rows],
        "forecast_times_s": times,
        "hypotheses": results,
        "scope": "Native U1 prediction with state-only projected U2 covariance; measurement noise remains in each native row.",
    }
    return _seal(body)


__all__ = ["SCHEMA", "project_policy_predictions"]
