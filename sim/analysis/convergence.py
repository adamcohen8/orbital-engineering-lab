"""Numerical-refinement and convergence evidence for deterministic studies.

The module owns comparison semantics only. A caller supplies an OEL solver
through a runner callback. The runner receives one normalized refinement level
and returns retained scalar metrics, decision fields, and optional events.
Missing quantities remain unavailable and never become numeric zero.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

CONVERGENCE_PLAN_SCHEMA = "oel.numerical_convergence_plan.v1"
CONVERGENCE_EVIDENCE_SCHEMA = "oel.numerical_convergence_evidence.v1"
NUMERICAL_CONVERGENCE_PLAN_SCHEMA = CONVERGENCE_PLAN_SCHEMA
NUMERICAL_CONVERGENCE_EVIDENCE_SCHEMA = CONVERGENCE_EVIDENCE_SCHEMA
MAX_CONVERGENCE_LEVELS = 16
MAX_CONVERGENCE_METRICS = 128
MAX_CONVERGENCE_JSON_BYTES = 16 * 1024 * 1024
_IDENTIFIER = re.compile(r"^[a-z][a-z0-9_-]{0,127}$")
_DIGEST = re.compile(r"^[0-9a-f]{64}$")
_ALLOWED_KINDS = frozenset({"numeric", "discrete", "event"})
_ALLOWED_DIRECTIONS = frozenset({"declared", "decreasing", "increasing"})
_ALLOWED_STATUSES = frozenset({"completed", "incomplete", "failed", "unsupported"})


class ConvergenceError(ValueError):
    """Raised for malformed plans, runners, or retained evidence."""


NumericalConvergenceError = ConvergenceError


def _text(value: Any, field_name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ConvergenceError(f"{field_name} must be a non-empty string.")
    return value.strip()


def _finite(value: Any, field_name: str) -> float:
    if isinstance(value, bool):
        raise ConvergenceError(f"{field_name} must be finite.")
    try:
        result = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ConvergenceError(f"{field_name} must be finite.") from exc
    if not math.isfinite(result):
        raise ConvergenceError(f"{field_name} must be finite.")
    return result


def _integer(value: Any, field_name: str, *, minimum: int = 0, maximum: int | None = None) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ConvergenceError(f"{field_name} must be an integer.")
    if value < minimum or (maximum is not None and value > maximum):
        limit = f" and at most {maximum}" if maximum is not None else ""
        raise ConvergenceError(f"{field_name} must be at least {minimum}{limit}.")
    return value


def _mapping(value: Any, field_name: str) -> dict[str, Any]:
    if not isinstance(value, Mapping):
        raise ConvergenceError(f"{field_name} must be a JSON object.")
    return dict(value)


def _digest(value: Any) -> str:
    try:
        encoded = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    except (TypeError, ValueError) as exc:
        raise ConvergenceError(f"Value is not canonical JSON: {exc}") from exc
    return hashlib.sha256(encoded).hexdigest()


def _valid_digest(value: Any, field_name: str) -> str:
    result = _text(value, field_name).lower()
    if not _DIGEST.fullmatch(result):
        raise ConvergenceError(f"{field_name} must be a lowercase SHA-256 digest.")
    return result


def _json_copy(value: Any) -> Any:
    try:
        return json.loads(json.dumps(value, sort_keys=True, allow_nan=False))
    except (TypeError, ValueError) as exc:
        raise ConvergenceError(f"Value is not JSON-compatible: {exc}") from exc


@dataclass(frozen=True, slots=True)
class ConvergenceMetric:
    """One scalar or discrete quantity compared between adjacent levels."""

    name: str
    units: str = "unitless"
    absolute_tolerance: float = 0.0
    relative_tolerance: float = 0.0
    kind: str = "numeric"
    required: bool = True
    limit: float | None = None

    def __post_init__(self) -> None:
        name = _text(self.name, "metric.name")
        if not _IDENTIFIER.fullmatch(name):
            raise ConvergenceError("metric.name must contain lowercase letters, digits, underscores, or hyphens.")
        units = _text(self.units, f"metric {name}.units")
        kind = _text(self.kind, f"metric {name}.kind").lower()
        if kind not in _ALLOWED_KINDS:
            raise ConvergenceError(f"metric {name}.kind must be numeric, discrete, or event.")
        atol = _finite(self.absolute_tolerance, f"metric {name}.absolute_tolerance")
        rtol = _finite(self.relative_tolerance, f"metric {name}.relative_tolerance")
        if atol < 0.0 or rtol < 0.0:
            raise ConvergenceError(f"metric {name} tolerances must be nonnegative.")
        if not isinstance(self.required, bool):
            raise ConvergenceError(f"metric {name}.required must be boolean.")
        if self.limit is not None:
            if kind == "discrete":
                raise ConvergenceError("Discrete metrics cannot declare a numerical limit.")
            object.__setattr__(self, "limit", _finite(self.limit, f"metric {name}.limit"))
        object.__setattr__(self, "name", name)
        object.__setattr__(self, "units", units)
        object.__setattr__(self, "kind", kind)
        object.__setattr__(self, "absolute_tolerance", atol)
        object.__setattr__(self, "relative_tolerance", rtol)

    @classmethod
    def from_mapping(cls, value: Mapping[str, Any]) -> ConvergenceMetric:
        raw = _mapping(value, "metric")
        allowed = {
            "name",
            "units",
            "absolute_tolerance",
            "relative_tolerance",
            "kind",
            "required",
            "atol",
            "rtol",
            "limit",
        }
        unknown = sorted(set(raw) - allowed)
        if unknown:
            raise ConvergenceError(f"metric contains unknown fields: {', '.join(unknown)}.")
        return cls(
            name=raw.get("name"),
            units=raw.get("units", "unitless"),
            absolute_tolerance=raw.get("absolute_tolerance", raw.get("atol", 0.0)),
            relative_tolerance=raw.get("relative_tolerance", raw.get("rtol", 0.0)),
            kind=raw.get("kind", "numeric"),
            required=raw.get("required", True),
            limit=raw.get("limit"),
        )

    def to_mapping(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "units": self.units,
            "absolute_tolerance": self.absolute_tolerance,
            "relative_tolerance": self.relative_tolerance,
            "kind": self.kind,
            "required": self.required,
            "limit": self.limit,
        }


@dataclass(frozen=True, slots=True)
class ConvergenceLevel:
    """One requested refinement level in declaration order."""

    label: str
    value: float
    controls: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        label = _text(self.label, "level.label")
        if not _IDENTIFIER.fullmatch(label):
            raise ConvergenceError("level.label must contain lowercase letters, digits, underscores, or hyphens.")
        value = _finite(self.value, f"level {label}.value")
        if value <= 0.0:
            raise ConvergenceError(f"level {label}.value must be positive.")
        controls = _mapping(self.controls, f"level {label}.controls")
        _json_copy(controls)
        object.__setattr__(self, "label", label)
        object.__setattr__(self, "value", value)
        object.__setattr__(self, "controls", controls)

    @classmethod
    def from_mapping(cls, value: Mapping[str, Any], index: int = 0) -> ConvergenceLevel:
        raw = _mapping(value, f"levels[{index}]")
        unknown = sorted(set(raw) - {"label", "name", "value", "parameter_value", "controls"})
        if unknown:
            raise ConvergenceError(f"levels[{index}] contains unknown fields: {', '.join(unknown)}.")
        if "value" in raw and "parameter_value" in raw:
            raise ConvergenceError(f"levels[{index}] cannot contain both value and parameter_value.")
        return cls(
            label=raw.get("label", raw.get("name", f"level-{index + 1}")),
            value=raw.get("value", raw.get("parameter_value")),
            controls=raw.get("controls", {}),
        )

    def to_mapping(self) -> dict[str, Any]:
        return {"label": self.label, "value": self.value, "controls": _json_copy(self.controls)}


@dataclass(frozen=True, slots=True)
class ConvergencePlan:
    """Validated finite refinement plan independent of a solver implementation."""

    study_id: str
    parameter: str
    levels: tuple[ConvergenceLevel, ...]
    metrics: tuple[ConvergenceMetric, ...]
    base_problem: Mapping[str, Any] = field(default_factory=dict)
    direction: str = "declared"
    minimum_successive_pairs: int = 2
    decision_fields: tuple[str, ...] = ()
    require_event_sequence: bool = True
    failure_policy: str = "continue"
    resource_budget: Mapping[str, Any] = field(default_factory=dict)
    schema_version: str = CONVERGENCE_PLAN_SCHEMA

    def __post_init__(self) -> None:
        study_id = _text(self.study_id, "study_id")
        if not _IDENTIFIER.fullmatch(study_id):
            raise ConvergenceError("study_id must contain lowercase letters, digits, underscores, or hyphens.")
        parameter = _text(self.parameter, "parameter")
        levels, metrics = tuple(self.levels), tuple(self.metrics)
        if not 2 <= len(levels) <= MAX_CONVERGENCE_LEVELS:
            raise ConvergenceError(f"levels must contain between 2 and {MAX_CONVERGENCE_LEVELS} entries.")
        if not 1 <= len(metrics) <= MAX_CONVERGENCE_METRICS:
            raise ConvergenceError("metrics must contain at least one entry.")
        if len({level.label for level in levels}) != len(levels):
            raise ConvergenceError("level labels must be unique.")
        if len({metric.name for metric in metrics}) != len(metrics):
            raise ConvergenceError("metric names must be unique.")
        if not any(metric.required for metric in metrics):
            raise ConvergenceError("At least one metric must be required.")
        if self.schema_version != CONVERGENCE_PLAN_SCHEMA:
            raise ConvergenceError("Unsupported convergence plan schema.")
        direction = _text(self.direction, "direction").lower()
        if direction not in _ALLOWED_DIRECTIONS:
            raise ConvergenceError("direction must be declared, decreasing, or increasing.")
        pairs = _integer(self.minimum_successive_pairs, "minimum_successive_pairs", minimum=1, maximum=len(levels) - 1)
        failure_policy = _text(self.failure_policy, "failure_policy").lower()
        if failure_policy not in {"continue", "stop"}:
            raise ConvergenceError("failure_policy must be continue or stop.")
        decision_fields = tuple(_text(item, "decision_fields item") for item in self.decision_fields)
        base_problem, budget = (
            _mapping(self.base_problem, "base_problem"),
            _mapping(self.resource_budget, "resource_budget"),
        )
        _json_copy(base_problem)
        _json_copy(budget)
        if direction == "decreasing" and any(a.value <= b.value for a, b in zip(levels, levels[1:])):
            raise ConvergenceError("levels must strictly decrease for direction=decreasing.")
        if direction == "increasing" and any(a.value >= b.value for a, b in zip(levels, levels[1:])):
            raise ConvergenceError("levels must strictly increase for direction=increasing.")
        if not isinstance(self.require_event_sequence, bool):
            raise ConvergenceError("require_event_sequence must be boolean.")
        object.__setattr__(self, "study_id", study_id)
        object.__setattr__(self, "parameter", parameter)
        object.__setattr__(self, "levels", levels)
        object.__setattr__(self, "metrics", metrics)
        object.__setattr__(self, "base_problem", base_problem)
        object.__setattr__(self, "direction", direction)
        object.__setattr__(self, "minimum_successive_pairs", pairs)
        object.__setattr__(self, "decision_fields", decision_fields)
        object.__setattr__(self, "failure_policy", failure_policy)
        object.__setattr__(self, "resource_budget", budget)

    @classmethod
    def from_mapping(cls, value: Mapping[str, Any]) -> ConvergencePlan:
        raw = _mapping(value, "convergence plan")
        version = raw.get("schema_version", raw.get("contract_version", CONVERGENCE_PLAN_SCHEMA))
        if version != CONVERGENCE_PLAN_SCHEMA:
            raise ConvergenceError(f"Unsupported convergence plan schema {version!r}.")
        required = {"study_id", "parameter", "levels", "metrics"}
        missing = sorted(required - set(raw))
        if missing:
            raise ConvergenceError(f"convergence plan is missing required fields: {', '.join(missing)}.")
        allowed = {
            "schema_version",
            "contract_version",
            "study_id",
            "parameter",
            "levels",
            "metrics",
            "base_problem",
            "direction",
            "minimum_successive_pairs",
            "decision_fields",
            "require_event_sequence",
            "failure_policy",
            "resource_budget",
        }
        unknown = sorted(set(raw) - allowed)
        if unknown:
            raise ConvergenceError(f"convergence plan contains unknown fields: {', '.join(unknown)}.")
        if not isinstance(raw["levels"], (list, tuple)) or not isinstance(raw["metrics"], (list, tuple)):
            raise ConvergenceError("levels and metrics must be JSON arrays.")
        if not isinstance(raw.get("decision_fields", []), (list, tuple)):
            raise ConvergenceError("decision_fields must be an array.")
        levels_raw = raw["levels"]
        return cls(
            study_id=raw["study_id"],
            parameter=raw["parameter"],
            levels=tuple(ConvergenceLevel.from_mapping(item, index) for index, item in enumerate(raw["levels"])),
            metrics=tuple(ConvergenceMetric.from_mapping(item) for item in raw["metrics"]),
            base_problem=raw.get("base_problem", {}),
            direction=raw.get("direction", "declared"),
            minimum_successive_pairs=raw.get("minimum_successive_pairs", min(2, len(levels_raw) - 1)),
            decision_fields=tuple(raw.get("decision_fields", ())),
            require_event_sequence=raw.get("require_event_sequence", True),
            failure_policy=raw.get("failure_policy", "continue"),
            resource_budget=raw.get("resource_budget", {}),
        )

    def to_mapping(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "study_id": self.study_id,
            "parameter": self.parameter,
            "levels": [level.to_mapping() for level in self.levels],
            "metrics": [metric.to_mapping() for metric in self.metrics],
            "base_problem": _json_copy(self.base_problem),
            "direction": self.direction,
            "minimum_successive_pairs": self.minimum_successive_pairs,
            "decision_fields": list(self.decision_fields),
            "require_event_sequence": self.require_event_sequence,
            "failure_policy": self.failure_policy,
            "resource_budget": _json_copy(self.resource_budget),
        }

    @property
    def semantic_sha256(self) -> str:
        return _digest(self.to_mapping())


NumericalConvergencePlan = ConvergencePlan
NumericalConvergenceMetric = ConvergenceMetric
NumericalConvergenceLevel = ConvergenceLevel


def validate_convergence_plan(value: Mapping[str, Any] | ConvergencePlan) -> ConvergencePlan:
    return value if isinstance(value, ConvergencePlan) else ConvergencePlan.from_mapping(value)


def _normalize_metric_value(value: Any, metric: ConvergenceMetric, field_name: str) -> dict[str, Any]:
    if isinstance(value, Mapping):
        raw = dict(value)
        allowed = {"value", "units", "available", "reason", "source", "time_s", "component"}
        unknown = sorted(set(raw) - allowed)
        if unknown:
            raise ConvergenceError(f"{field_name} contains unknown fields: {', '.join(unknown)}.")
        available = raw.get("available", raw.get("value") is not None)
        if not isinstance(available, bool):
            raise ConvergenceError(f"{field_name}.available must be boolean.")
        units = str(raw.get("units", metric.units)).strip()
        if not units:
            raise ConvergenceError(f"{field_name}.units must be non-empty.")
        result = {"available": available, "units": units, "reason": str(raw.get("reason", ""))}
        for key in ("source", "time_s", "component"):
            if key in raw:
                result[key] = _json_copy(raw[key])
        if available:
            if raw.get("value") is None:
                raise ConvergenceError(f"{field_name} requires value when available=true.")
            result["value"] = _json_copy(raw["value"])
        else:
            result["value"] = None
            result["reason"] = result["reason"].strip() or "metric_unavailable"
        return result
    if value is None:
        return {"available": False, "value": None, "units": metric.units, "reason": "metric_missing"}
    return {"available": True, "value": _json_copy(value), "units": metric.units, "reason": ""}


def _normalize_events(value: Any, field_name: str) -> list[dict[str, Any]]:
    if value is None:
        return []
    if not isinstance(value, (list, tuple)):
        raise ConvergenceError(f"{field_name} must be an array.")
    events = []
    for index, item in enumerate(value):
        raw = _mapping(item, f"{field_name}[{index}]")
        if "id" not in raw and "kind" not in raw and "event" not in raw:
            raise ConvergenceError(f"{field_name}[{index}] needs id, kind, or event.")
        raw_identity = raw.get("id", raw.get("kind", raw.get("event")))
        identity = str(raw_identity).strip()
        if raw_identity is None or not identity:
            raise ConvergenceError(f"{field_name}[{index}] has an empty identity.")
        event = {"id": identity, **{key: _json_copy(value) for key, value in raw.items() if key != "time_s"}}
        if "time_s" in raw:
            event["time_s"] = _finite(raw["time_s"], f"{field_name}[{index}].time_s")
        events.append(event)
    return events


def _normalize_record(
    level: ConvergenceLevel, value: Mapping[str, Any], *, parameter: str
) -> dict[str, Any]:
    raw = _mapping(value, f"runner result {level.label}")
    for key, expected in level.to_mapping().items():
        if key not in raw:
            continue
        # Level values are normalized to floats. Preserve integer equivalents
        # without conflating JSON booleans with numeric values or controls.
        if key == "value" and type(raw[key]) in (int, float) and raw[key] == expected:
            continue
        if _digest(raw[key]) != _digest(expected):
            raise ConvergenceError(f"record {level.label} contradicts its declared {key}.")
    status = str(raw.get("status", "completed")).strip().lower()
    if status not in _ALLOWED_STATUSES:
        raise ConvergenceError(f"runner result {level.label}.status is unsupported: {status!r}.")
    metrics_raw = raw.get("metrics", {})
    if not isinstance(metrics_raw, Mapping):
        raise ConvergenceError(f"runner result {level.label}.metrics must be an object.")
    result = {
        "label": level.label,
        "value": level.value,
        "controls": _json_copy(level.controls),
        "status": status,
        "metrics": {str(key): _json_copy(item) for key, item in metrics_raw.items()},
        "decision": _json_copy(raw.get("decision", {})),
        "events": _normalize_events(raw.get("events", []), f"runner result {level.label}.events"),
        "effective_resolution": _json_copy(raw.get("effective_resolution", raw.get("resolution"))),
        "metadata": _json_copy(_mapping(raw.get("metadata", {}), "metadata")),
    }
    # Adapters retain the request separately from the step the solver
    # honored. Only the former must match the declared refinement level.
    resolution = result["effective_resolution"]
    for source in (resolution, result["metadata"]):
        if isinstance(source, Mapping) and source.get("requested_parameter", parameter) != parameter:
            raise ConvergenceError(f"record {level.label} contradicts its declared requested_parameter.")
    if isinstance(resolution, Mapping):
        fields = ("requested_value",)
        if parameter == "retained_history_spacing_s":
            fields += ("requested_spacing_s",)
        elif "requested_spacing_s" in resolution and "solver_step_s" in resolution:
            # Legacy history receipts recorded both the thinned grid and
            # the fixed solver step, without naming the parameter.
            raise ConvergenceError(
                f"record {level.label} requested_spacing_s describes retained_history_spacing_s, not {parameter}."
            )
        for key in fields:
            if key in resolution and (type(resolution[key]) not in (int, float) or resolution[key] != level.value):
                raise ConvergenceError(f"record {level.label} contradicts its declared {key}.")
    if "error" in raw:
        result["error"] = str(raw["error"])
    if status != "completed" and "error" not in result:
        result["error"] = str(raw.get("reason", "level_not_completed"))
    return result


def _invoke_runner(
    runner: Callable[[Mapping[str, Any]], Mapping[str, Any]], level: ConvergenceLevel, plan: ConvergencePlan
) -> dict[str, Any]:
    if not callable(runner):
        raise ConvergenceError("runner must be callable.")
    request = level.to_mapping()
    request["parameter"] = plan.parameter
    request["base_problem"] = _json_copy(plan.base_problem)
    try:
        result = runner(request)
    except Exception as exc:
        return {
            "status": "failed",
            "error": f"{type(exc).__name__}: {exc}",
            "metrics": {},
            "events": [],
            "decision": {},
            "effective_resolution": None,
        }
    if not isinstance(result, Mapping):
        return {
            "status": "failed",
            "error": "runner must return a JSON object.",
            "metrics": {},
            "events": [],
            "decision": {},
            "effective_resolution": None,
        }
    return dict(result)


def _metric_for(record: Mapping[str, Any], metric: ConvergenceMetric) -> dict[str, Any]:
    # The normalized record also carries solver status and the requested
    # level value. Neither is evidence for a missing, similarly named metric.
    raw = record["metrics"].get(metric.name)
    return _normalize_metric_value(raw, metric, f"level {record.get('label', '?')}.metrics.{metric.name}")


def _metric_pair(metric: ConvergenceMetric, coarse: Mapping[str, Any], fine: Mapping[str, Any]) -> dict[str, Any]:
    left, right = _metric_for(coarse, metric), _metric_for(fine, metric)
    result = {
        "name": metric.name,
        "kind": metric.kind,
        "units": metric.units,
        "coarse": left,
        "fine": right,
        "absolute_tolerance": metric.absolute_tolerance,
        "relative_tolerance": metric.relative_tolerance,
        "required": metric.required,
    }
    if not left["available"] or not right["available"]:
        result.update({"status": "missing", "passed": False, "reason": "metric_unavailable"})
        return result
    if left["units"] != right["units"] or left["units"] != metric.units:
        result.update({"status": "unsupported", "passed": False, "reason": "units_incompatible"})
        return result
    if _digest(left.get("component")) != _digest(right.get("component")):
        result.update(status="unsupported", passed=False, reason="component_changed")
        return result
    if metric.kind == "discrete":
        passed = _digest(left["value"]) == _digest(right["value"])
        result.update(
            {"status": "passed" if passed else "failed", "passed": passed, "reason": "equal" if passed else "changed"}
        )
        return result
    if any(isinstance(v["value"], bool) for v in (left, right)):
        result.update(status="unsupported", passed=False, reason="numeric_value_required")
        return result
    try:
        coarse_value, fine_value = float(left["value"]), float(right["value"])
    except (TypeError, ValueError, OverflowError) as exc:
        result.update({"status": "unsupported", "passed": False, "reason": "numeric_value_required", "error": str(exc)})
        return result
    if not math.isfinite(coarse_value) or not math.isfinite(fine_value):
        result.update({"status": "unsupported", "passed": False, "reason": "nonfinite_value"})
        return result
    delta = abs(fine_value - coarse_value)
    threshold = metric.absolute_tolerance + metric.relative_tolerance * max(abs(coarse_value), abs(fine_value))
    if not math.isfinite(delta) or not math.isfinite(threshold):
        result.update(status="unsupported", passed=False, reason="comparison_overflow")
        return result
    if metric.limit is not None:
        distance = abs(fine_value - metric.limit)
        result["distance_to_limit"] = distance
        result["margin_spanned"] = delta > 0 and delta >= distance
    passed = delta <= threshold and not result.get("margin_spanned", False)
    result.update(
        {
            "status": "passed" if passed else "failed",
            "passed": passed,
            "coarse_value": coarse_value,
            "fine_value": fine_value,
            "absolute_delta": delta,
            "threshold": threshold,
            "reason": "margin_spanned"
            if result.get("margin_spanned")
            else ("within_tolerance" if passed else "outside_tolerance"),
        }
    )
    return result


def _event_sequence(record: Mapping[str, Any]) -> list[dict[str, Any]]:
    return [{key: value for key, value in event.items() if key != "time_s"} for event in record.get("events", [])]


def _decision_projection(plan: ConvergencePlan, record: Mapping[str, Any]) -> dict[str, Any]:
    """Return the decision fields that are part of this convergence contract.

    Solver metadata may grow between releases, but an adapter must declare
    which discrete decisions affect the study.  When no fields are declared,
    the complete decision object remains the backwards-compatible contract.
    """

    decision = record.get("decision", {})
    if not isinstance(decision, Mapping):
        return {"_invalid_decision": _json_copy(decision)}
    if not plan.decision_fields:
        return _json_copy(decision)
    return {name: _json_copy(decision.get(name)) for name in plan.decision_fields}


def _effective_step(record: Mapping[str, Any]) -> float | None:
    resolution = record.get("effective_resolution")
    if isinstance(resolution, Mapping):
        resolution = resolution.get("effective_step_s")
    if resolution is None:
        return None
    step = _finite(resolution, "effective resolution")
    return step if step > 0 else None


def _pair_result(
    plan: ConvergencePlan, coarse: Mapping[str, Any], fine: Mapping[str, Any], index: int
) -> dict[str, Any]:
    result = {
        "pair_index": index,
        "coarse_label": coarse["label"],
        "fine_label": fine["label"],
        "coarse_value": coarse["value"],
        "fine_value": fine["value"],
        "coarse_status": coarse["status"],
        "fine_status": fine["status"],
        "metrics": [_metric_pair(metric, coarse, fine) for metric in plan.metrics],
    }
    complete = coarse["status"] == "completed" and fine["status"] == "completed"
    required = [item for item in result["metrics"] if item["required"]]
    metric_pass = complete and all(item["passed"] and item["status"] == "passed" for item in required)
    coarse_events, fine_events = _event_sequence(coarse), _event_sequence(fine)
    event_same = _digest(coarse_events) == _digest(fine_events)
    coarse_decision = _decision_projection(plan, coarse)
    fine_decision = _decision_projection(plan, fine)
    decision_same = _digest(coarse_decision) == _digest(fine_decision)
    decision_missing = any(
        "_invalid_decision" in projection or any(projection.get(key) is None for key in plan.decision_fields)
        for projection in (coarse_decision, fine_decision)
    )
    h0, h1 = _effective_step(coarse), _effective_step(fine)
    result["effective_steps"] = [h0, h1]
    direction = plan.levels[1].value < plan.levels[0].value
    # A step in seconds must shrink, even when the requested parameter
    # counts samples. Unlabelled scalar resolutions follow the plan axis.
    step_parameter = plan.parameter.rsplit(".", 1)[-1] in {
        "dt_s", "orbit_substep_s", "attitude_substep_s", "max_step_s",
        "step_scale", "retained_history_spacing_s",
    }
    coarse_seconds = isinstance(coarse["effective_resolution"], Mapping)
    fine_seconds = isinstance(fine["effective_resolution"], Mapping)
    identities = ("solver_owner", "physical_base_sha256", "base_problem_sha256", "model_sha256", "backend", "domain")
    mismatches = [
        key for key in identities if _digest(coarse["metadata"].get(key)) != _digest(fine["metadata"].get(key))
    ]
    if event_same:
        result["event_time_changes"] = [
            {"index": i, "id": a["id"], "delta_s": b["time_s"] - a["time_s"]}
            for i, (a, b) in enumerate(zip(coarse["events"], fine["events"], strict=True))
            if "time_s" in a and "time_s" in b
        ]
    result.update(
        {
            "event_sequence_equal": event_same,
            "decision_equal": decision_same,
            "event_sequence": {"coarse": coarse_events, "fine": fine_events},
            "decision": {
                "coarse": coarse_decision,
                "fine": fine_decision,
            },
        }
    )
    missing_required = any(item["status"] in {"missing", "unsupported"} for item in required)
    if not complete:
        result.update({"status": "incomplete", "passed": False, "reason": "level_not_completed"})
    elif mismatches:
        result.update(status="incomplete", passed=False, reason="incompatible_models", changed_fields=mismatches)
    elif decision_missing:
        result.update(status="incomplete", passed=False, reason="decision_unavailable")
    elif h0 is None or h1 is None:
        result.update(status="incomplete", passed=False, reason="effective_step_unavailable")
    elif (
        h0 == h1 or fine["value"] == coarse["value"]
        or (step_parameter and not direction)
        # On a growing axis, a scalar must increase while seconds must
        # decrease. A mixed pair cannot establish either ordering.
        or (not direction and coarse_seconds != fine_seconds)
        or (h1 < h0) != (coarse_seconds or direction)
        or (fine["value"] < coarse["value"]) != direction
    ):
        result.update(status="incomplete", passed=False, reason="effective_step_not_refined")
    elif plan.require_event_sequence and not event_same:
        result.update({"status": "decision_changed", "passed": False, "reason": "event_sequence_changed"})
    elif plan.require_event_sequence and any(
        ("time_s" in a) != ("time_s" in b) for a, b in zip(coarse["events"], fine["events"])
    ):
        result.update(status="incomplete", passed=False, reason="event_time_unavailable")
    elif not decision_same or any(item["kind"] == "discrete" and item["status"] == "failed" for item in required):
        result.update({"status": "decision_changed", "passed": False, "reason": "decision_changed"})
    elif missing_required:
        result.update({"status": "incomplete", "passed": False, "reason": "metric_unavailable"})
    elif not metric_pass:
        result.update({"status": "failed", "passed": False, "reason": "metric_outside_tolerance"})
    else:
        result.update({"status": "passed", "passed": True, "reason": "within_declared_limits"})
    if any(item["status"] == "missing" for item in result["metrics"] if not item["required"]):
        result["optional_metrics_missing"] = True
    return result


def _estimate_orders(
    plan: ConvergencePlan, records: Sequence[Mapping[str, Any]], pairs: Sequence[Mapping[str, Any]]
) -> dict[str, float]:
    if len(records) < 3 or len(pairs) < 2:
        return {}
    orders = {}
    for metric in plan.metrics:
        if metric.kind != "numeric":
            continue
        first, second = pairs[-2], pairs[-1]
        if any(
            pair["status"] in {"incomplete", "decision_changed"}
            or not pair["decision_equal"] or not pair["event_sequence_equal"]
            for pair in (first, second)
        ):
            continue
        one = next(item for item in first["metrics"] if item["name"] == metric.name)
        two = next(item for item in second["metrics"] if item["name"] == metric.name)
        if "absolute_delta" not in one or "absolute_delta" not in two:
            continue
        d1, d2 = float(one["absolute_delta"]), float(two["absolute_delta"])
        h0, h1 = first["effective_steps"]
        h2 = second["effective_steps"][1]
        if h0 is None or h1 is None or h2 is None or not h0 > h1 > h2:
            continue
        if not math.isclose(h0 / h1, h1 / h2, rel_tol=1e-6) or not d1 > d2 > 0.0:
            continue
        if (one["fine_value"] - one["coarse_value"]) * (two["fine_value"] - two["coarse_value"]) <= 0:
            continue
        order = math.log(d1 / d2) / math.log(h0 / h1)
        if math.isfinite(order):
            orders[metric.name] = order
    return orders


@dataclass(frozen=True, slots=True)
class ConvergenceResult:
    plan: ConvergencePlan
    records: tuple[Mapping[str, Any], ...]
    pairs: tuple[Mapping[str, Any], ...]
    status: str
    disposition: str
    passed: bool
    metrics: Mapping[str, Any]
    semantic_sha256: str
    plan_semantic_sha256: str

    def to_mapping(self) -> dict[str, Any]:
        return {
            "schema_version": CONVERGENCE_EVIDENCE_SCHEMA,
            "study_id": self.plan.study_id,
            "plan": self.plan.to_mapping(),
            "plan_semantic_sha256": self.plan_semantic_sha256,
            "records": [_json_copy(item) for item in self.records],
            "pairs": [_json_copy(item) for item in self.pairs],
            "status": self.status,
            "disposition": self.disposition,
            "passed": self.passed,
            "metrics": _json_copy(self.metrics),
            "semantic_sha256": self.semantic_sha256,
            "claim_limits": [
                "Passing establishes stability only over the retained finite levels and declared tolerances.",
                "Convergence evidence is numerical verification, not independent physical validation or qualification.",
            ],
        }


NumericalConvergenceResult = ConvergenceResult


def _result_from_records(plan: ConvergencePlan, records: Sequence[Mapping[str, Any]]) -> ConvergenceResult:
    if len(records) != len(plan.levels):
        raise ConvergenceError("records must contain one entry for every declared level.")
    normalized = tuple(
        _normalize_record(level, record, parameter=plan.parameter)
        for level, record in zip(plan.levels, records, strict=True)
    )
    pairs = tuple(
        _pair_result(plan, normalized[index], normalized[index + 1], index) for index in range(len(normalized) - 1)
    )
    required_pairs = max(2, plan.minimum_successive_pairs)
    stable_pairs = pairs[-required_pairs:] if len(pairs) >= required_pairs else ()
    all_complete = all(record["status"] == "completed" for record in normalized)
    has_incomplete = any(pair["status"] == "incomplete" for pair in pairs)
    has_decision_change = any(pair["status"] == "decision_changed" for pair in pairs)
    stable = (
        bool(stable_pairs)
        and len(stable_pairs) == required_pairs
        and all(item["passed"] for item in stable_pairs)
    )
    if stable and all_complete and not has_incomplete and not has_decision_change:
        disposition = "converged"
    elif has_decision_change:
        disposition = "decision_changed"
    elif has_incomplete or not all_complete:
        disposition = "incomplete"
    else:
        disposition = "unresolved"
    metric_summary = {}
    for metric in plan.metrics:
        by_pair = [next(item for item in pair["metrics"] if item["name"] == metric.name) for pair in pairs]
        changes = [item["fine_value"] - item["coarse_value"] for item in by_pair if "absolute_delta" in item]
        trend = "undetermined"
        if len(changes) >= 2:
            a, b = changes[-2:]
            if a * b < 0:
                trend = "oscillating"
            elif abs(b) > abs(a):
                trend = "diverging"
            else:
                trend = "constant" if a == b == 0 else "nonincreasing_change"
        metric_summary[metric.name] = {
            "trend": trend,
            "units": metric.units,
            "kind": metric.kind,
            "pair_count": len(by_pair),
            "passed_pair_count": sum(1 for item in by_pair if item.get("passed")),
            "missing_pair_count": sum(1 for item in by_pair if item.get("status") == "missing"),
            "maximum_absolute_delta": max(
                (float(item["absolute_delta"]) for item in by_pair if "absolute_delta" in item), default=None
            ),
            "convergence_order": None,
        }
    for name, value in _estimate_orders(plan, normalized, pairs).items():
        metric_summary[name]["convergence_order"] = value
    payload = {
        "schema_version": CONVERGENCE_EVIDENCE_SCHEMA,
        "study_id": plan.study_id,
        "plan": plan.to_mapping(),
        "plan_semantic_sha256": plan.semantic_sha256,
        "records": [_json_copy(item) for item in normalized],
        "pairs": [_json_copy(item) for item in pairs],
        "status": "completed" if all_complete else "incomplete",
        "disposition": disposition,
        "passed": disposition == "converged",
        "metrics": metric_summary,
    }
    semantic = _digest(payload)
    return ConvergenceResult(
        plan,
        normalized,
        pairs,
        payload["status"],
        disposition,
        bool(payload["passed"]),
        metric_summary,
        semantic,
        plan.semantic_sha256,
    )


def run_convergence(
    plan: Mapping[str, Any] | ConvergencePlan,
    runner: Callable[[Mapping[str, Any]], Mapping[str, Any]],
    *,
    resume_from: str | Path | Mapping[str, Any] | None = None,
    checkpoint_path: str | Path | None = None,
    output_path: str | Path | None = None,
) -> ConvergenceResult:
    """Evaluate all levels, retaining failures and supporting checkpoint resume."""
    normalized_plan = validate_convergence_plan(plan)
    records: list[Mapping[str, Any]] = [{"status": "incomplete"} for _ in normalized_plan.levels]
    if resume_from is not None:
        prior = (
            read_convergence_evidence(resume_from)
            if isinstance(resume_from, (str, Path))
            else _mapping(resume_from, "resume evidence")
        )
        if isinstance(resume_from, Mapping):
            verify_convergence_evidence(prior)
        if prior.get("plan_semantic_sha256") != normalized_plan.semantic_sha256:
            raise ConvergenceError("resume evidence does not match the convergence plan digest.")
        # With failure_policy=continue a failed level can precede completed
        # ones. Preserve the entire verified packet while filling its gaps.
        records = _json_copy(prior["records"])
    wrote_checkpoint = False
    for index, level in enumerate(normalized_plan.levels):
        previous = records[index]
        if previous["status"] == "completed":
            continue
        record = _normalize_record(
            level, _invoke_runner(runner, level, normalized_plan), parameter=normalized_plan.parameter
        )
        if record["status"] != "completed" and previous["status"] == "failed":
            record["error"] = f"{record['error']} (previous failure: {previous['error']})"
        records[index] = record
        if checkpoint_path is not None:
            _write_json_atomic(checkpoint_path, _result_from_records(normalized_plan, records).to_mapping())
            wrote_checkpoint = True
        if record["status"] != "completed" and normalized_plan.failure_policy == "stop":
            break
    result = _result_from_records(normalized_plan, records)
    if checkpoint_path is not None and not wrote_checkpoint:
        _write_json_atomic(checkpoint_path, result.to_mapping())
    if output_path is not None:
        write_convergence_evidence(result, output_path)
    return result


def evaluate_convergence(
    plan: Mapping[str, Any] | ConvergencePlan,
    values: Sequence[Mapping[str, Any]] | Callable[[Mapping[str, Any]], Mapping[str, Any]],
) -> ConvergenceResult:
    """Evaluate retained records, or run a supplied deterministic callback."""
    if callable(values):
        return run_convergence(plan, values)
    normalized_plan = validate_convergence_plan(plan)
    if not isinstance(values, Sequence) or isinstance(values, (str, bytes)):
        raise ConvergenceError("values must be retained records or a runner callable.")
    return _result_from_records(normalized_plan, values)


evaluate_numerical_convergence = evaluate_convergence


def _write_json_atomic(path: str | Path, payload: Mapping[str, Any]) -> Path:
    target = Path(path).expanduser().absolute()
    if target.is_symlink():
        raise ConvergenceError(f"Refusing to write through symlink: {target}")
    target.parent.mkdir(parents=True, exist_ok=True)
    content = json.dumps(dict(payload), indent=2, sort_keys=True, allow_nan=False) + "\n"
    if len(content.encode("utf-8")) > MAX_CONVERGENCE_JSON_BYTES:
        raise ConvergenceError("convergence evidence exceeds the JSON size limit.")
    fd, temporary = tempfile.mkstemp(prefix=f".{target.name}.", dir=target.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            stream.write(content)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, target)
    finally:
        try:
            Path(temporary).unlink()
        except FileNotFoundError:
            pass
    return target


def write_convergence_evidence(result: ConvergenceResult | Mapping[str, Any], output_path: str | Path) -> Path:
    payload = result.to_mapping() if isinstance(result, ConvergenceResult) else _mapping(result, "convergence result")
    verify_convergence_evidence(payload)
    return _write_json_atomic(output_path, payload)


write_numerical_convergence_evidence = write_convergence_evidence


def _read_json(path: str | Path) -> dict[str, Any]:
    source = Path(path).expanduser().absolute()
    if source.is_symlink() or not source.is_file():
        raise ConvergenceError(f"convergence evidence must be a regular file: {source}")
    if source.stat().st_size <= 0 or source.stat().st_size > MAX_CONVERGENCE_JSON_BYTES:
        raise ConvergenceError("convergence evidence has an invalid size.")
    try:
        value = json.loads(source.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ConvergenceError(f"could not read convergence evidence: {exc}") from exc
    return _mapping(value, "convergence evidence")


def _payload_without_digest(value: Mapping[str, Any]) -> dict[str, Any]:
    payload = dict(value)
    payload.pop("semantic_sha256", None)
    payload.pop("claim_limits", None)
    return payload


def verify_convergence_evidence(path_or_value: str | Path | Mapping[str, Any]) -> dict[str, Any]:
    """Verify a retained packet without rerunning its solver."""
    raw = (
        _read_json(path_or_value)
        if isinstance(path_or_value, (str, Path))
        else _mapping(path_or_value, "convergence evidence")
    )
    if raw.get("schema_version") != CONVERGENCE_EVIDENCE_SCHEMA:
        raise ConvergenceError("unsupported convergence evidence schema.")
    expected = _valid_digest(raw.get("semantic_sha256"), "semantic_sha256")
    if (
        _digest(_payload_without_digest(raw)) != expected
        and _digest({key: value for key, value in raw.items() if key != "semantic_sha256"}) != expected
    ):
        raise ConvergenceError("convergence evidence semantic digest does not match its content.")
    plan = validate_convergence_plan(raw.get("plan", {}))
    if raw.get("plan_semantic_sha256") != plan.semantic_sha256:
        raise ConvergenceError("convergence evidence plan digest does not match the retained plan.")
    result = _result_from_records(plan, raw.get("records", []))
    if result.semantic_sha256 != expected or _digest(raw) != _digest(result.to_mapping()):
        raise ConvergenceError("convergence evidence does not reproduce its retained result.")
    if raw.get("disposition") != result.disposition or bool(raw.get("passed")) != result.passed:
        raise ConvergenceError("convergence evidence disposition changed during verification.")
    return {
        "status": "verified",
        "study_id": plan.study_id,
        "disposition": result.disposition,
        "passed": result.passed,
        "semantic_sha256": expected,
    }


def read_convergence_evidence(path: str | Path) -> dict[str, Any]:
    raw = _read_json(path)
    verify_convergence_evidence(raw)
    return raw


def replay_convergence_evidence(
    path: str | Path, runner: Callable[[Mapping[str, Any]], Mapping[str, Any]]
) -> dict[str, Any]:
    raw = read_convergence_evidence(path)
    plan = validate_convergence_plan(raw["plan"])
    replayed = run_convergence(plan, runner)
    actual = replayed.to_mapping()
    mismatches = {}
    if raw.get("disposition") != actual.get("disposition"):
        mismatches["disposition"] = {"expected": raw.get("disposition"), "actual": actual.get("disposition")}
    if _digest(raw["records"]) != _digest(actual["records"]):
        mismatches["records"] = {"expected": raw.get("records"), "actual": actual.get("records")}
    return {
        "status": "replayed",
        "matched": not mismatches,
        "expected_semantic_sha256": raw.get("semantic_sha256"),
        "actual_semantic_sha256": actual.get("semantic_sha256"),
        "mismatches": mismatches,
    }


replay_numerical_convergence_evidence = replay_convergence_evidence


__all__ = [
    "CONVERGENCE_EVIDENCE_SCHEMA",
    "CONVERGENCE_PLAN_SCHEMA",
    "MAX_CONVERGENCE_JSON_BYTES",
    "MAX_CONVERGENCE_LEVELS",
    "NumericalConvergenceError",
    "NumericalConvergenceLevel",
    "NumericalConvergenceMetric",
    "NumericalConvergencePlan",
    "NumericalConvergenceResult",
    "ConvergenceError",
    "ConvergenceLevel",
    "ConvergenceMetric",
    "ConvergencePlan",
    "ConvergenceResult",
    "evaluate_convergence",
    "evaluate_numerical_convergence",
    "read_convergence_evidence",
    "replay_convergence_evidence",
    "replay_numerical_convergence_evidence",
    "run_convergence",
    "validate_convergence_plan",
    "verify_convergence_evidence",
    "write_convergence_evidence",
    "write_numerical_convergence_evidence",
]
