"""Bound recurring operating constraints to OEL resource histories.

The resource owner already emits scalar resource histories and sparse activity
records. This adapter compares a deliberately small family of operational
rules against those records: a resource threshold and a periodic schedule.
The result is an operational, model-dependent comparison. It is not a claim
about operator intent, hardware qualification, or an unobserved physical
parameter.

Every comparison is bound to the same operation IDs, OEL subsystem histories,
U2 joint uncertainty packet, and U3 physical-observability request/result. A
receipt can therefore be replayed without silently changing the row mask or
substituting a different observability analysis.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from sim.estimation.augmented_dynamics import canonical_digest
from sim.estimation.physical_observability import analyze_physical_observability
from sim.estimation.uncertainty_propagation import (
    score_uncertainty_prediction,
    verify_uncertainty_packet,
)
from sim.spacecraft_resources.artifacts import normalize_resource_histories

from .prediction import gaussian_log_score

REQUEST_SCHEMA = "oel.orbint.resource_properties.request.v1"
RESULT_SCHEMA = "oel.orbint.resource_properties.v1"
_STATUS_INTERRUPTED = frozenset({"suspended", "interrupted", "withheld", "missed", "failed", "blocked"})
_STATUS_COMPLETED = frozenset({"completed", "served", "active", "accepted", "nominal"})
_POLICY_FIELDS = {"min_margin_nats", "min_upper_tail", "min_accuracy"}


def _json(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return [_json(item) for item in value.tolist()]
    if isinstance(value, (np.integer, np.floating, np.bool_)):
        return value.item()
    if isinstance(value, Mapping):
        return {str(key): _json(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json(item) for item in value]
    return value


def _number(value: Any, name: str, *, positive: bool = False, nonnegative: bool = False) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float, np.integer, np.floating)):
        raise ValueError(f"{name} must be a finite number")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{name} must be a finite number")
    if positive and result <= 0.0:
        raise ValueError(f"{name} must be positive")
    if nonnegative and result < 0.0:
        raise ValueError(f"{name} must be nonnegative")
    return result


def _text(value: Any, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty string")
    return value.strip()


def _rows(value: Any) -> list[dict[str, Any]]:
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes, bytearray)):
        raise ValueError("operations must be a list")
    result: list[dict[str, Any]] = []
    seen: set[str] = set()
    required = {
        "operation_id",
        "activity_id",
        "cycle_id",
        "time_s",
        "status",
        "metric",
        "metric_value",
        "metric_unit",
    }
    for index, raw in enumerate(value):
        if not isinstance(raw, Mapping):
            raise ValueError(f"operations[{index}] must be an object")
        missing = required - set(raw)
        if missing:
            raise ValueError(f"operations[{index}] missing {sorted(missing)}")
        operation_id = _text(raw["operation_id"], f"operations[{index}].operation_id")
        if operation_id in seen:
            raise ValueError(f"duplicate operation_id {operation_id!r}")
        seen.add(operation_id)
        status = _text(raw["status"], f"operations[{index}].status").lower()
        if status not in _STATUS_INTERRUPTED | _STATUS_COMPLETED:
            raise ValueError(f"operations[{index}].status is not a supported resource outcome")
        result.append(
            {
                "operation_id": operation_id,
                "activity_id": _text(raw["activity_id"], f"operations[{index}].activity_id"),
                "cycle_id": _text(raw["cycle_id"], f"operations[{index}].cycle_id"),
                "time_s": _number(raw["time_s"], f"operations[{index}].time_s", nonnegative=True),
                "status": status,
                "metric": _text(raw["metric"], f"operations[{index}].metric"),
                "metric_value": _number(raw["metric_value"], f"operations[{index}].metric_value"),
                "metric_unit": _text(raw["metric_unit"], f"operations[{index}].metric_unit"),
            }
        )
    if len({(row["activity_id"], row["time_s"]) for row in result}) != len(result):
        raise ValueError("Repeated activity record")
    if len(result) < 3:
        raise ValueError("operations need at least three repeated observations")
    if [row["time_s"] for row in result] != sorted(row["time_s"] for row in result):
        raise ValueError("operations must be ordered by time_s")
    if len({row["cycle_id"] for row in result}) < 2:
        raise ValueError("operations need at least two cycles")
    metrics = {(row["metric"], row["metric_unit"]) for row in result}
    if len(metrics) != 1:
        raise ValueError("all operations must use one repeated metric and unit")
    return result


def _activity_records(
    histories: Mapping[str, Any],
) -> tuple[dict[str, list[dict[str, Any]]], dict[str, list[dict[str, Any]]]]:
    try:
        objects, records = normalize_resource_histories(histories)
    except (TypeError, ValueError, KeyError) as exc:
        raise ValueError(f"invalid OEL resource histories: {exc}") from exc
    activities = records.get("resource_activities", [])
    by_activity: dict[str, list[dict[str, Any]]] = {}
    for item in activities:
        if not isinstance(item, Mapping):
            raise ValueError("normalized resource activities must be objects")
        activity_id = item.get("activity_id")
        if activity_id is not None:
            by_activity.setdefault(str(activity_id), []).append(dict(item))
    return objects, by_activity


def _scalar_metric(objects: Mapping[str, Any], object_id: str, operation: Mapping[str, Any]) -> float:
    rows = objects.get(object_id)
    if not isinstance(rows, Sequence) or isinstance(rows, (str, bytes, bytearray)):
        raise ValueError(f"resource object {object_id!r} is missing")
    exact = [
        row
        for row in rows
        if isinstance(row, Mapping)
        and abs(_number(row.get("time_s"), "resource row time") - operation["time_s"]) <= 1.0e-9
    ]
    if len(exact) != 1:
        raise ValueError(f"metric {operation['metric']!r} needs one exact OEL resource sample at {operation['time_s']}")
    return _number(exact[0].get(operation["metric"]), f"resource metric {operation['metric']}")


def _source_digest(request: Mapping[str, Any]) -> str:
    """Digest observations plus the declared dynamics and constraint context."""

    return canonical_digest(
        {
            "object_id": request.get("object_id"),
            "histories": request.get("histories"),
            "operations": request.get("operations"),
            "rules": request.get("rules"),
            "dynamics": request.get("dynamics"),
            "constraints": request.get("constraints", []),
        }
    )


def _rule(raw: Any, index: int) -> dict[str, Any]:
    if not isinstance(raw, Mapping):
        raise ValueError(f"rules[{index}] must be an object")
    identifier = _text(raw.get("id"), f"rules[{index}].id")
    kind = _text(raw.get("kind"), f"rules[{index}].kind").lower()
    action = _text(raw.get("action", "suspend"), f"rules[{index}].action").lower()
    if action not in {"suspend", "complete"}:
        raise ValueError("rule action must be suspend or complete")
    model = raw.get("model", {})
    if not isinstance(model, Mapping):
        raise ValueError(f"rules[{index}].model must be an object")
    if kind == "threshold":
        allowed = {"id", "kind", "metric", "threshold", "direction", "action", "claim_parameter", "model"}
        unknown = set(raw) - allowed
        if unknown:
            raise ValueError(f"unsupported threshold rule fields: {sorted(unknown)}")
        direction = _text(raw.get("direction"), f"rules[{index}].direction").lower()
        if direction not in {"above", "below"}:
            raise ValueError("threshold direction must be above or below")
        return {
            **dict(raw),
            "id": identifier,
            "kind": kind,
            "metric": _text(raw.get("metric"), f"rules[{index}].metric"),
            "threshold": _number(raw.get("threshold"), f"rules[{index}].threshold"),
            "direction": direction,
            "action": action,
            "model": dict(model),
        }
    if kind == "schedule":
        allowed = {"id", "kind", "period_s", "phase_s", "window_s", "action", "claim_parameter", "model"}
        unknown = set(raw) - allowed
        if unknown:
            raise ValueError(f"unsupported schedule rule fields: {sorted(unknown)}")
        period = _number(raw.get("period_s"), f"rules[{index}].period_s", positive=True)
        phase = _number(raw.get("phase_s", 0.0), f"rules[{index}].phase_s")
        window = _number(raw.get("window_s"), f"rules[{index}].window_s", positive=True)
        if window > period:
            raise ValueError("schedule window_s must not exceed period_s")
        return {
            **dict(raw),
            "id": identifier,
            "kind": kind,
            "period_s": period,
            "phase_s": phase % period,
            "window_s": window,
            "action": action,
            "model": dict(model),
        }
    raise ValueError("rule kind must be threshold or schedule")


def _trigger(rule: Mapping[str, Any], row: Mapping[str, Any]) -> bool:
    if rule["kind"] == "threshold":
        if row["metric"] != rule["metric"]:
            return False
        if rule["direction"] == "above":
            return row["metric_value"] >= rule["threshold"]
        return row["metric_value"] <= rule["threshold"]
    phase = (row["time_s"] - rule["phase_s"]) % rule["period_s"]
    return phase < rule["window_s"]


def _outcome(rule, row):
    if rule["kind"] == "threshold" and rule["metric"] != row["metric"]:
        raise ValueError("Rule metric must match the observed resource")
    return float(_trigger(rule, row) == (rule["action"] == "suspend"))


def resource_rule_design(rules, rows):
    """Dimensionless candidate responses plus a common activity-offset nuisance."""
    rules = [_rule(item, i) for i, item in enumerate(rules)]
    labels = [rule["claim_parameter"] for rule in rules]
    if any(not isinstance(key, str) or not key.strip() for key in labels) or len(set(labels)) != len(labels):
        raise ValueError("Provide a unique response parameter per rule")
    return dict(
        parameter_names=[*labels, "activity_bias"],
        physical_names=labels,
        nuisance_names=["activity_bias"],
        parameter_units=["1"] * (len(labels) + 1),
        parameter_scales=[1.0] * (len(labels) + 1),
        design=[[*(_outcome(rule, row) for rule in rules), 1.0] for row in rows],
    )


def _score_rule(
    rule: Mapping[str, Any],
    rows: Sequence[Mapping[str, Any]],
    values: np.ndarray,
    covariance: np.ndarray,
    indices: Sequence[int],
) -> dict[str, Any]:
    indices = list(indices)
    selected_rows = [rows[index] for index in indices]
    predicted = np.asarray([_outcome(rule, row) for row in selected_rows])
    residual = values[indices] - predicted
    selected_covariance = covariance[np.ix_(indices, indices)]
    score = score_uncertainty_prediction(
        residual,
        selected_covariance,
        sample_ids=[row["operation_id"] for row in selected_rows],
        arc_id=f"resource:{rule['id']}",
    )
    correct = int(np.count_nonzero(np.isclose(residual, 0.0)))
    return {
        "rule_id": rule["id"],
        "kind": rule["kind"],
        "model": _json(rule.get("model", {})),
        "claim_parameter": rule.get("claim_parameter"),
        "u3_supported": False,
        "predicted_suspended": predicted.astype(bool).tolist(),
        "operation_ids": [row["operation_id"] for row in selected_rows],
        "correct": correct,
        "count": len(selected_rows),
        "accuracy": correct / len(selected_rows),
        "joint_nis": float(score["joint_nis"]),
        "upper_tail_probability": float(score["upper_tail_probability"]),
        "log_score": gaussian_log_score(score["joint_nis"], selected_covariance),
        "score_digest": score["score_digest"],
    }


def _validate_u2(
    request: Mapping[str, Any], rows: Sequence[Mapping[str, Any]], source_digest: str
) -> tuple[dict[str, Any], np.ndarray]:
    packet = request.get("u2_packet")
    try:
        valid = verify_uncertainty_packet(packet)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"u2_packet failed validation: {exc}") from exc
    if not valid:
        raise ValueError("u2_packet digest mismatch")
    metadata = packet.get("metadata")
    if not isinstance(metadata, Mapping):
        raise ValueError("u2_packet metadata is required")
    operation_ids = [row["operation_id"] for row in rows]
    if metadata.get("order") != operation_ids or metadata.get("measurement_ids") != operation_ids:
        raise ValueError("U2 order and measurement_ids must exactly match operation IDs")
    if metadata.get("units") != ["1"] * len(rows):
        raise ValueError("U2 units must match the binary resource-outcome rows")
    if metadata.get("source_digest") != source_digest:
        raise ValueError("U2 source digest does not match histories, dynamics and constraints")
    if metadata.get("activity_ids") != [row["activity_id"] for row in rows]:
        raise ValueError("U2 activity IDs must exactly match the OEL activity records")
    covariance = np.asarray((packet.get("forecast") or {}).get("covariance"), dtype=float)
    if covariance.shape != (len(rows), len(rows)) or not np.all(np.isfinite(covariance)):
        raise ValueError("U2 covariance must cover every operation row")
    if not np.allclose(covariance, covariance.T, rtol=1e-12, atol=0.0):
        raise ValueError("U2 covariance must be symmetric")
    covariance = 0.5 * (covariance + covariance.T)
    try:
        np.linalg.cholesky(covariance)
    except np.linalg.LinAlgError as exc:
        raise ValueError("U2 covariance must be positive definite") from exc
    return dict(packet), covariance


def _u3_binding(
    request: Mapping[str, Any], rows: Sequence[Mapping[str, Any]], packet: Mapping[str, Any], source_digest: str
) -> dict[str, Any]:
    u3_request = request.get("u3_request")
    supplied = request.get("u3_result")
    if not isinstance(u3_request, Mapping) or not isinstance(supplied, Mapping):
        raise ValueError("resource properties require u3_request and u3_result")
    operation_ids = [row["operation_id"] for row in rows]
    if list(u3_request.get("row_ids", ())) != operation_ids:
        raise ValueError("U3 row_ids must exactly match operation IDs")
    if u3_request.get("u2_packet") != packet:
        raise ValueError("U3 must use the same U2 packet")
    if u3_request.get("source_digest") != source_digest:
        raise ValueError("U3 source digest does not match resource observations")
    expected = resource_rule_design(request["rules"], rows)
    if any(u3_request.get(key) != value for key, value in expected.items()):
        raise ValueError("U3 design must describe the declared resource rules on these rows")
    if u3_request.get("model") != request.get("dynamics"):
        raise ValueError("U3 model must exactly match the declared resource dynamics")
    if u3_request.get("constraints", []) != request.get("constraints", []):
        raise ValueError("U3 constraints must exactly match the resource request")
    if supplied.get("schema") != "oel.physical_observability.v1":
        raise ValueError("U3 result has an unsupported schema")
    if supplied.get("request_digest") != canonical_digest(_json(u3_request)):
        raise ValueError("U3 result is not bound to the supplied request")
    if supplied.get("row_ids") != operation_ids or supplied.get("source_digest") != source_digest:
        raise ValueError("U3 result identity does not match resource measurements")
    covariance_binding = supplied.get("covariance_binding")
    if not isinstance(covariance_binding, Mapping) or covariance_binding.get("packet_digest") != packet.get("digest"):
        raise ValueError("U3 result is not bound to the supplied U2 packet")
    # Recompute and compare the complete JSON result, including rank,
    # singular directions, constraints and data-only withholding decisions.
    recomputed = analyze_physical_observability(dict(u3_request))
    if canonical_digest(recomputed) != canonical_digest(supplied):
        raise ValueError("U3 result replay digest mismatch")
    data_only = recomputed.get("data_only")
    if not isinstance(data_only, Mapping):
        raise ValueError("U3 result is missing data-only observability")
    return {
        "request_digest": canonical_digest(_json(u3_request)),
        "result_digest": canonical_digest(_json(supplied)),
        "source_digest": source_digest,
        "measurement_ids": operation_ids,
        "u2_digest": packet["digest"],
        "data_only": _json(data_only),
        "supported_parameters": list(data_only.get("individually_supported_parameters", [])),
    }


def _validate_inputs(
    request: Mapping[str, Any],
) -> tuple[list[dict[str, Any]], dict[str, Any], dict[str, Any], np.ndarray, dict[str, Any]]:
    if not isinstance(request, Mapping) or request.get("schema", REQUEST_SCHEMA) != REQUEST_SCHEMA:
        raise ValueError(f"expected {REQUEST_SCHEMA}")
    allowed = {
        "schema",
        "object_id",
        "histories",
        "operations",
        "rules",
        "u2_packet",
        "u3_request",
        "u3_result",
        "claim_policy",
        "dynamics",
        "constraints",
    }
    unknown = set(request) - allowed
    if unknown:
        raise ValueError(f"unsupported resource request fields: {sorted(unknown)}")
    object_id = _text(request.get("object_id"), "object_id")
    histories = request.get("histories")
    if not isinstance(histories, Mapping):
        raise ValueError("histories must be an OEL resource-history mapping")
    objects, by_activity = _activity_records(histories)
    rows = _rows(request.get("operations"))
    if object_id not in objects:
        raise ValueError(f"histories do not contain object {object_id!r}")
    if not by_activity:
        raise ValueError("histories need resource_activities from the OEL resource owner")
    for row in rows:
        candidates = [
            item
            for item in by_activity.get(row["activity_id"], [])
            if str(item.get("object_id", object_id)) == object_id
            and abs(_number(item.get("time_s"), "activity time") - row["time_s"]) <= 1.0e-9
        ]
        if len(candidates) != 1:
            raise ValueError(f"operation {row['operation_id']} does not bind one OEL activity record")
        activity_status = str(candidates[0].get("status", "")).lower()
        if activity_status != row["status"]:
            raise ValueError(f"operation {row['operation_id']} status disagrees with OEL activity")
        if abs(_scalar_metric(objects, object_id, row) - row["metric_value"]) > 1.0e-12:
            raise ValueError(f"operation {row['operation_id']} metric is not the OEL resource sample")
    source_digest = _source_digest(request)
    packet, covariance = _validate_u2(request, rows, source_digest)
    constraints = request.get("constraints", [])
    if not isinstance(constraints, Sequence) or isinstance(constraints, (str, bytes, bytearray)):
        raise ValueError("constraints must be a list")
    policy = request.get("claim_policy", {})
    if not isinstance(policy, Mapping):
        raise ValueError("claim_policy must be an object")
    policy_unknown = set(policy) - _POLICY_FIELDS
    if policy_unknown:
        raise ValueError(f"unsupported claim_policy fields: {sorted(policy_unknown)}")
    policy = {"min_margin_nats": 2.0, "min_upper_tail": 0.001, "min_accuracy": 0.75, **dict(policy)}
    policy["min_margin_nats"] = _number(policy["min_margin_nats"], "claim_policy.min_margin_nats", nonnegative=True)
    policy["min_upper_tail"] = _number(policy["min_upper_tail"], "claim_policy.min_upper_tail", nonnegative=True)
    policy["min_accuracy"] = _number(policy["min_accuracy"], "claim_policy.min_accuracy", nonnegative=True)
    if policy["min_accuracy"] > 1.0 or policy["min_upper_tail"] > 1.0:
        raise ValueError("claim policy probabilities must not exceed one")
    context = {
        "object_id": object_id,
        "histories": _json(histories),
        "dynamics": _json(request.get("dynamics")),
        "constraints": _json(list(constraints)),
    }
    return rows, context, packet, covariance, {"policy": policy, "source_digest": source_digest}


def infer_resources(request: Mapping[str, Any]) -> dict[str, Any]:
    """Compare repeated threshold and schedule rules against OEL ledgers."""

    rows, context, packet, covariance, binding = _validate_inputs(request)
    rules_raw = request.get("rules")
    if not isinstance(rules_raw, Sequence) or isinstance(rules_raw, (str, bytes, bytearray)) or len(rules_raw) < 2:
        raise ValueError("declare at least two admissible rules")
    rules = [_rule(item, index) for index, item in enumerate(rules_raw)]
    if len({rule["id"] for rule in rules}) != len(rules):
        raise ValueError("rule IDs must be unique")
    u3 = _u3_binding(request, rows, packet, binding["source_digest"])
    supported = set(u3["supported_parameters"])
    values = np.asarray([1.0 if row["status"] in _STATUS_INTERRUPTED else 0.0 for row in rows])
    all_indices = list(range(len(rows)))
    comparisons = []
    for rule in rules:
        comparison = _score_rule(rule, rows, values, covariance, all_indices)
        comparison["u3_supported"] = rule.get("claim_parameter") in supported
        comparisons.append(comparison)
    comparisons.sort(key=lambda item: (-item["log_score"], item["rule_id"]))
    top = comparisons[0]
    second = comparisons[1]
    margin = float(top["log_score"] - second["log_score"])
    cycle_ids = sorted({row["cycle_id"] for row in rows})
    leave_one_cycle: dict[str, str | None] = {}
    leave_one_cycle_scores: dict[str, list[dict[str, Any]]] = {}
    for cycle in cycle_ids:
        keep = [index for index, row in enumerate(rows) if row["cycle_id"] != cycle]
        if not keep:
            leave_one_cycle[cycle] = None
            leave_one_cycle_scores[cycle] = []
            continue
        reduced = []
        for rule in rules:
            score = _score_rule(rule, rows, values, covariance, keep)
            reduced.append({"rule_id": score["rule_id"], "log_score": score["log_score"]})
        reduced.sort(key=lambda item: (-item["log_score"], item["rule_id"]))
        gap = reduced[0]["log_score"] - reduced[1]["log_score"]
        leave_one_cycle[cycle] = (
            reduced[0]["rule_id"] if gap > 0 and gap >= binding["policy"]["min_margin_nats"] else None
        )
        leave_one_cycle_scores[cycle] = reduced
    robust = bool(leave_one_cycle) and all(value == top["rule_id"] for value in leave_one_cycle.values())
    policy = binding["policy"]
    gate = bool(
        top["u3_supported"]
        and top["accuracy"] >= policy["min_accuracy"]
        and top["upper_tail_probability"] >= policy["min_upper_tail"]
        and margin > 0
        and margin >= policy["min_margin_nats"]
        and robust
    )
    if gate:
        claim = {
            "status": "supported",
            "rule_id": top["rule_id"],
            "claim_parameter": top["claim_parameter"],
            "model_dependent": True,
            "reason": None,
        }
    elif not top["u3_supported"]:
        claim = {
            "status": "withheld",
            "rule_id": None,
            "claim_parameter": None,
            "model_dependent": True,
            "reason": "U3 does not individually support the top rule parameter",
        }
    else:
        claim = {
            "status": "withheld",
            "rule_id": None,
            "claim_parameter": None,
            "model_dependent": True,
            "reason": "competing rule, uncertainty, margin or leave-one-cycle check prevents a stable preference",
        }
    body = {
        "schema": RESULT_SCHEMA,
        "request_sha256": canonical_digest(_json(request)),
        "source_digest": binding["source_digest"],
        "object_id": context["object_id"],
        "operation_ids": [row["operation_id"] for row in rows],
        "u2_binding": {
            "digest": packet["digest"],
            "order": [row["operation_id"] for row in rows],
            "measurement_ids": [row["operation_id"] for row in rows],
            "activity_ids": [row["activity_id"] for row in rows],
            "source_digest": binding["source_digest"],
        },
        "u3_binding": {key: value for key, value in u3.items() if key != "data_only"},
        "u3_data_only": u3["data_only"],
        "comparisons": comparisons,
        "preferred_rule_id": top["rule_id"] if gate else None,
        "margin_nats": margin,
        "leave_one_cycle_preference": leave_one_cycle,
        "leave_one_cycle_scores": leave_one_cycle_scores,
        "robust_across_cycles": robust,
        "claim": claim,
        "intent_established": False,
        "limitations": [
            "The result describes an effective operating constraint under the supplied resource model.",
            "It does not identify operator intent or establish hardware qualification.",
            "A rule preference is withheld when U3 supports only a combination or a competing model remains plausible.",
        ],
    }
    return {**body, "sha256": canonical_digest(body)}


def verify_resources(request: Mapping[str, Any], receipt: Mapping[str, Any], *, expected_sha256: str) -> bool:
    """Replay a receipt and reject changed rows, U2/U3 evidence, or rank."""

    if not isinstance(expected_sha256, str) or not expected_sha256:
        raise ValueError("expected_sha256 is required for resource-property verification")
    if (
        not isinstance(receipt, Mapping)
        or receipt.get("schema") != RESULT_SCHEMA
        or receipt.get("sha256") != expected_sha256
    ):
        raise ValueError("resource-property receipt digest mismatch")
    digest = receipt["sha256"]
    if canonical_digest({key: value for key, value in receipt.items() if key != "sha256"}) != digest:
        raise ValueError("resource-property receipt body changed")
    replay = infer_resources(request)
    if replay != dict(receipt):
        raise ValueError("resource-property replay mismatch")
    return True


__all__ = ["REQUEST_SCHEMA", "RESULT_SCHEMA", "resource_rule_design", "infer_resources", "verify_resources"]
