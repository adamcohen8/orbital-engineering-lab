"""Availability-aware engineering requirements and margin evaluation.

This module deliberately operates on retained evidence.  It does not rerun a
solver or infer a missing measurement from a numeric placeholder.  A metric
may be present in a packet while its value is unavailable, for example when a
screening run did not enable the thermal model.  The availability record is
therefore part of the engineering conclusion.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

MARGIN_SCHEMA = "oel.engineering_margin.v1"
AVAILABILITY_STATUSES = (
    "evaluated",
    "available",
    "unavailable",
    "disabled",
    "invalid",
    "outside_model",
    "out_of_domain",
    "failed",
    "missing",
    "insufficient_evidence",
    "insufficient",
    "not_evaluated",
)
MARGIN_STATUSES = (
    "passed",
    "violated",
    "not_evaluated",
    "unsupported",
    "error",
)
_IDENTIFIER = re.compile(r"^[a-z][a-z0-9_-]{0,63}$")
_SHA256 = re.compile(r"^[0-9a-f]{64}$")
_KNOWN_UNITS = {
    "unitless", "fraction", "count", "s", "m/s^2", "km/s^2", "km", "m", "km/s", "m/s", "deg", "rad", "kg", "K",
    "W", "Wh", "N", "N m", "Pa", "J", "J/m^2", "W/m^2", "J/kg/K", "W/m/K", "J/K",
    "km^2", "m^2", "km^2/s", "m^2/s", "km^2/s^2", "m^2/s^2", "kg/m^3", "Hz", "dB",
    "bytes", "bits", "bytes/s", "bits/s", "deg/s", "rad/s", "kg/s",
}
_AVAILABILITY_FIELDS = frozenset({
    "availability", "status", "reason", "source", "units", "component", "time_s", "time_utc",
    "input_semantic_sha256", "result_semantic_sha256", "input_identity", "result_identity",
    "evidence_pointer",
})
_PROVENANCE_FIELDS = frozenset(_AVAILABILITY_FIELDS - {"availability", "status", "reason"})
_THERMAL_METRICS = frozenset({"peak_temp_k", "peak_temperature_k", "temperature_k"})


class EngineeringMarginError(ValueError):
    """Raised when a requirement or retained metric is malformed."""


def canonical_unit(value: str) -> str:
    """Normalize the small unit vocabulary used by requirement packets."""

    aliases = {
        "1": "unitless",
        "unitless": "unitless",
        "fraction": "fraction",
        "frac": "fraction",
        "count": "count",
        "kilometer": "km",
        "kilometers": "km",
        "kilometre": "km",
        "kilometres": "km",
        "meter": "m",
        "meters": "m",
        "metre": "m",
        "metres": "m",
        "second": "s",
        "seconds": "s",
        "w": "W",
        "wh": "Wh",
        "n": "N",
        "n m": "N m",
        "n*m": "N m",
        "db": "dB",
        "k": "K",
        "km": "km",
        "m": "m",
        "m/s": "m/s",
        "km/s": "km/s",
        "deg": "deg",
        "rad": "rad",
        "kg": "kg",
        "pa": "Pa",
        "j": "J",
        "j/m^2": "J/m^2",
        "w/m^2": "W/m^2",
        "j/kg/k": "J/kg/K",
        "w/m/k": "W/m/K",
        "j/k": "J/K",
        "km^2": "km^2",
        "m^2": "m^2",
        "km^2/s": "km^2/s",
        "m^2/s": "m^2/s",
        "km^2/s^2": "km^2/s^2",
        "m^2/s^2": "m^2/s^2",
        "kg/m^3": "kg/m^3",
        "hz": "Hz",
        "bytes": "bytes",
        "bits": "bits",
        "bytes/s": "bytes/s",
        "bits/s": "bits/s",
    }
    normalized = str(value).strip().lower().replace("²", "^2")
    return aliases.get(normalized, normalized)


def inferred_units(pointer: str) -> str | None:
    """Infer only units that are unambiguous from OEL's evidence field names."""

    leaf = pointer.rsplit("/", 1)[-1].replace("~1", "/").replace("~0", "~").lower()
    if leaf.endswith("_km_s") or leaf.endswith("_km/s"):
        return "km/s"
    if leaf.endswith("_m_s") or leaf.endswith("_m/s"):
        return "m/s"
    if leaf.endswith("_kg_m2"):
        return None  # Ambiguous between area density and a moment of inertia.
    if leaf.endswith("_n_m"):
        return "N m"
    for suffix, unit in (
        ("_km2_s2", "km^2/s^2"), ("_m2_s2", "m^2/s^2"),
        ("_km2_s", "km^2/s"), ("_m2_s", "m^2/s"),
        ("_w_m2", "W/m^2"), ("_j_m2", "J/m^2"), ("_kg_m3", "kg/m^3"),
        ("_j_kg_k", "J/kg/K"), ("_w_m_k", "W/m/K"), ("_j_k", "J/K"), ("_k", "K"),
        ("_km_s2", "km/s^2"), ("_m_s2", "m/s^2"),
        ("_km2", "km^2"), ("_m2", "m^2"),
        ("_deg", "deg"), ("_rad", "rad"), ("_kg", "kg"),
        ("_j", "J"), ("_pa", "Pa"), ("_hz", "Hz"),
        ("_bytes_s", "bytes/s"), ("_bits_s", "bits/s"),
        ("_deg_s", "deg/s"), ("_rad_s", "rad/s"), ("_kg_s", "kg/s"),
        ("_bytes", "bytes"), ("_bits", "bits"),
    ):
        if leaf.endswith(suffix):
            return unit
    for suffix, unit in (
        ("_fraction", "fraction"), ("_km", "km"), ("_meters", "m"), ("_m", "m"),
        ("_seconds", "s"), ("_s", "s"), ("_wh", "Wh"), ("_w", "W"), ("_n", "N"),
        ("_db", "dB"),
    ):
        if leaf.endswith(suffix):
            return unit
    if leaf.endswith(("_count", "_samples", "_events", "_candidates", "_steps")):
        return "count"
    return None


def _finite(value: Any, field: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float, str)):
        raise EngineeringMarginError(f"{field} must be a finite number.")
    try:
        result = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise EngineeringMarginError(f"{field} must be a finite number.") from exc
    if not math.isfinite(result):
        raise EngineeringMarginError(f"{field} must be a finite number.")
    return result


def _path_parts(path: str) -> tuple[str, ...]:
    parts = tuple(item for item in str(path).replace("/", ".").split(".") if item)
    if not parts:
        raise EngineeringMarginError("Metric path cannot be empty.")
    return parts


def resolve_metric(value: Any, quantity: str) -> tuple[bool, Any]:
    """Resolve a dotted or slash-delimited metric from a JSON-like value."""

    current = value
    for part in _path_parts(quantity):
        if isinstance(current, Mapping) and part in current:
            current = current[part]
        elif isinstance(current, list) and part.isdigit() and int(part) < len(current):
            current = current[int(part)]
        else:
            return False, None
    return True, current


def _resolve_pointer(value: Any, pointer: str) -> tuple[bool, Any]:
    if not isinstance(pointer, str) or not pointer.startswith("/"):
        return False, None
    current = value
    if pointer == "/":
        return True, current
    for token in pointer.split("/")[1:]:
        token = token.replace("~1", "/").replace("~0", "~")
        if isinstance(current, Mapping) and token in current:
            current = current[token]
        elif isinstance(current, list) and token.isdigit() and int(token) < len(current):
            current = current[int(token)]
        else:
            return False, None
    return True, current


def _availability_key(quantity: str) -> tuple[str, ...]:
    return _path_parts(quantity)


def _normalize_availability_status(raw: Any) -> str:
    status = str(raw).strip().lower()
    if status in {"complete", "completed", "ok", "valid", "available", "measured"}:
        return "evaluated"
    if status == "insufficient":
        return "insufficient_evidence"
    return status


def _validate_provenance_field(name: str, value: Any) -> Any:
    if name in {"source", "component", "time_utc", "evidence_pointer"}:
        if not isinstance(value, str) or not value.strip():
            raise EngineeringMarginError(f"availability {name} must be a non-empty string.")
        if name == "evidence_pointer" and not value.startswith("/"):
            raise EngineeringMarginError("availability evidence_pointer must begin with '/'.")
        return value.strip()
    if name == "time_s":
        return _finite(value, "availability time_s")
    if name in {"input_semantic_sha256", "result_semantic_sha256"}:
        if not isinstance(value, str) or _SHA256.fullmatch(value.strip().lower()) is None:
            raise EngineeringMarginError(f"availability {name} must be a lowercase SHA-256 digest.")
        return value.strip().lower()
    if name in {"input_identity", "result_identity"}:
        if not isinstance(value, (str, int)) or isinstance(value, bool) or not str(value).strip():
            raise EngineeringMarginError(f"availability {name} must be a non-empty identity.")
        return str(value).strip()
    if name == "units":
        if not isinstance(value, str) or not value.strip():
            raise EngineeringMarginError("availability_units_invalid")
        normalized = canonical_unit(value)
        if normalized not in _KNOWN_UNITS:
            raise EngineeringMarginError(f"availability_units_unknown: {value!r}")
        return normalized
    return value


def _normalize_availability_declaration(value: Any, *, field: str = "availability") -> dict[str, Any]:
    """Normalize a status declaration while preserving supplied provenance."""

    if isinstance(value, str):
        status = _normalize_availability_status(value)
        if status not in AVAILABILITY_STATUSES:
            return {"status": "invalid", "reason": f"unknown availability status {value!r}"}
        return {"status": status}
    if not isinstance(value, Mapping):
        return {"status": "invalid", "reason": f"{field} declaration must be an object or string"}
    unknown = set(value) - _AVAILABILITY_FIELDS
    if unknown:
        return {"status": "invalid", "reason": "unknown_availability_fields"}
    result: dict[str, Any] = {}
    raw_status = value.get("status", value.get("availability", "evaluated"))
    if "availability" in value and "status" in value:
        return {"status": "invalid", "reason": "duplicate_availability_status_fields"}
    status = _normalize_availability_status(raw_status)
    if status not in AVAILABILITY_STATUSES:
        return {"status": "invalid", "reason": f"unknown availability status {raw_status!r}"}
    result["status"] = status
    try:
        for name in _PROVENANCE_FIELDS:
            if name in value:
                result[name] = _validate_provenance_field(name, value[name])
    except EngineeringMarginError as exc:
        return {"status": "invalid", "reason": str(exc)}
    if "reason" in value:
        reason = value["reason"]
        if reason is not None and (not isinstance(reason, str) or not reason.strip()):
            return {"status": "invalid", "reason": "availability reason must be a non-empty string"}
        if reason is not None:
            result["reason"] = reason.strip()
    if status == "evaluated":
        result.pop("reason", None)
    return result


def _availability_from_value(value: Any) -> dict[str, Any]:
    """Read a metric wrapper or return the legacy evaluated interpretation."""

    if not isinstance(value, Mapping):
        return {"status": "evaluated"}
    if "availability" not in value and "status" not in value and "units" not in value:
        return {"status": "evaluated"}
    # ``value`` is the measured member of a wrapper, not an availability
    # declaration field.  Filter it before validating provenance.
    declaration = {key: item for key, item in value.items() if key in _AVAILABILITY_FIELDS}
    return _normalize_availability_declaration(declaration)


def _lookup_availability_declaration(evidence: Mapping[str, Any], quantity: str) -> Any:
    """Follow the measured path, preferring the closest applicable declaration."""

    parts = _path_parts(quantity)
    found, raw = resolve_metric(evidence, quantity)
    if not found and isinstance(evidence.get("summary"), Mapping):
        found, raw = resolve_metric(evidence["summary"], quantity)
        if found:
            parts = ("summary", *parts)
    dotted = ".".join(parts)
    slash = "/" + "/".join(parts)
    declaration = None
    current = evidence
    for depth, part in enumerate(parts):
        if isinstance(current, Mapping):
            if summary_consistency(current) is not None:
                return {"status": "invalid", "reason": "contradicted_summary"}
            if "metric_availability" in current:
                availability = current["metric_availability"]
                if not isinstance(availability, Mapping):
                    return {"status": "invalid", "reason": "metric_availability_must_be_object"}
                # A case may key its map relative to its own root, while a
                # packet may supply the full path. Both can be nested maps.
                relative = ".".join(parts[depth:])
                relative_slash = "/" + "/".join(parts[depth:])
                for key in (dotted, slash, relative, relative_slash, quantity, parts[-1]):
                    if key in availability:
                        declared, value = True, availability[key]
                        break
                else:
                    declared, value = resolve_metric(availability, relative)
                    if not declared and relative != dotted:
                        declared, value = resolve_metric(availability, dotted)
                if declared:
                    if value is None:
                        return {"status": "invalid", "reason": "availability declaration must be an object or string"}
                    declaration = value
            if part not in current:
                break
            current = current[part]
        elif isinstance(current, list) and part.isdigit() and int(part) < len(current):
            current = current[int(part)]
        else:
            break
    if found and isinstance(raw, Mapping) and "value" in raw:
        wrapper = _availability_from_value(raw)
        if declaration is None:
            return wrapper
        state = _normalize_availability_declaration(declaration)
        if state["status"] == "evaluated":
            if wrapper["status"] != "evaluated":
                return wrapper
            if "units" in state and "units" in wrapper and state["units"] != wrapper["units"]:
                return {"status": "invalid", "reason": "conflicting_metric_units"}
            return {**wrapper, **state}
    return declaration


def _legacy_thermal_disabled(
    evidence: Mapping[str, Any], quantity: str, candidate: Mapping[str, Any] | None,
) -> tuple[bool, str | None]:
    """Recognize the old screen packet convention without trusting zero values."""

    if quantity.rsplit(".", 1)[-1] not in _THERMAL_METRICS:
        return False, None
    records: list[Mapping[str, Any]] = []
    if isinstance(candidate, Mapping):
        records.append(candidate)
    if isinstance(evidence, Mapping):
        records.append(evidence)
        if isinstance(evidence.get("summary"), Mapping):
            records.append(evidence["summary"])
        for key in ("resources", "config", "candidate"):
            item = evidence.get(key)
            if isinstance(item, Mapping):
                records.append(item)
        current: Any = evidence
        for part in _path_parts(quantity):
            if isinstance(current, Mapping) and part in current:
                current = current[part]
            elif isinstance(current, list) and part.isdigit() and int(part) < len(current):
                current = current[int(part)]
            else:
                break
            if isinstance(current, Mapping):
                records.append(current)
                for key in ("resources", "config", "candidate"):
                    item = current.get(key)
                    if isinstance(item, Mapping):
                        records.append(item)
    for record in records:
        thermal = record.get("thermal", record.get("thermal_enabled", record.get("thermal_model")))
        if isinstance(thermal, Mapping):
            thermal = thermal.get("enabled")
        if thermal is False or (
            thermal is not None and str(thermal).strip().lower() in {"disabled", "off", "false", "none"}
        ):
            return True, "thermal_model_not_integrated"
        fidelity = str(record.get("fidelity", "")).strip().lower()
        if fidelity == "screen":
            return True, "thermal_model_not_integrated"
        packet_status = str(record.get("status", "")).strip().lower()
        if packet_status in {"screen", "screening", "thermal_disabled"}:
            return True, "thermal_model_not_integrated"
    return False, None


def summary_consistency(evidence: Mapping[str, Any]) -> dict[str, Any] | None:
    """Return a contradiction record for status/feasibility summaries."""

    if not isinstance(evidence, Mapping):
        return {"status": "contradicted", "reason": "evidence_must_be_object"}
    summary = evidence.get("summary")
    records: list[tuple[str, Mapping[str, Any]]] = [("evidence", evidence)]
    if isinstance(summary, Mapping):
        records.append(("summary", summary))
    statuses: list[tuple[str, str]] = []
    for name, record in records:
        if "status" in record and "feasible" in record:
            status = str(record["status"]).strip().lower()
            feasible = record["feasible"]
            if not isinstance(feasible, bool):
                return {"status": "contradicted", "reason": "feasible_not_boolean", "component": name}
            # A completed trajectory may still miss a declared requirement.
            # The runner reports those shortfalls separately from termination.
            if feasible != (status == "completed" and not record.get("violations")):
                return {
                    "status": "contradicted", "reason": "status_feasible_conflict", "component": name,
                    "status_value": status, "feasible": feasible,
                }
        if "status" in record:
            statuses.append((name, str(record["status"]).strip().lower()))
    if len(statuses) == 2 and statuses[0][1] != statuses[1][1]:
        return {
            "status": "contradicted", "reason": "summary_status_conflict",
            "component": f"{statuses[0][0]}:{statuses[1][0]}",
        }
    return None


def metric_availability(
    evidence: Mapping[str, Any], quantity: str, *, candidate: Mapping[str, Any] | None = None
) -> dict[str, Any]:
    """Return an explicit availability record for a metric.

    New evidence may provide ``metric_availability`` as a mapping keyed by the
    dotted quantity.  A metric wrapper may also contain ``value`` and
    ``availability``.  Legacy plain numeric fields remain evaluated.  The
    atmospheric screen convention is handled here so a zero placeholder for a
    disabled thermal model cannot satisfy an upper bound.
    """

    quantity = str(quantity).strip().replace("/", ".")
    if not quantity:
        return {"status": "invalid", "reason": "metric_name_empty"}
    if not isinstance(evidence, Mapping):
        return {"status": "invalid", "reason": "evidence_must_be_object"}
    found, raw = resolve_metric(evidence, quantity)
    # Domain packets commonly keep the summary under ``summary`` while the
    # availability map sits beside it.  Resolve both shapes without requiring
    # callers to copy or flatten retained evidence.
    resolved_quantity = quantity
    if not found and isinstance(evidence.get("summary"), Mapping):
        found, raw = resolve_metric(evidence["summary"], quantity)
        if found:
            resolved_quantity = f"summary.{quantity}"
    declaration = _lookup_availability_declaration(evidence, quantity)
    if declaration is not None and not isinstance(declaration, (str, Mapping)):
        return {"status": "invalid", "reason": "availability declaration must be an object or string"}
    state = (
        _normalize_availability_declaration(declaration)
        if declaration is not None
        else _availability_from_value(raw)
    )
    if state.get("status") == "invalid":
        return state
    # Packet-level identities are valid provenance when a metric declaration
    # does not repeat them. Validate them through the same narrow contract.
    try:
        for name in _PROVENANCE_FIELDS:
            if name != "units" and name in evidence and name not in state:
                state[name] = _validate_provenance_field(name, evidence[name])
    except EngineeringMarginError as exc:
        return {"status": "invalid", "reason": str(exc)}
    status = str(state.get("status", "evaluated"))
    # A screen run may retain a numeric diagnostic field at zero while the
    # physical quantity was never integrated.  Apply this to both old packets
    # (resources/config metadata) and newer callers that pass a candidate.
    disabled, disabled_reason = _legacy_thermal_disabled(evidence, resolved_quantity, candidate)
    if status == "evaluated" and disabled:
        state["status"] = "disabled"
        state["reason"] = disabled_reason or "thermal_model_not_integrated"
        state.setdefault("source", "configuration")
        status = "disabled"
    if not found:
        if declaration is None:
            state = {"status": "unavailable", "reason": "metric_missing"}
        elif status == "evaluated":
            # An evaluated declaration without a value is contradictory rather
            # than a pass based on an implicit zero.
            state["status"] = "invalid"
            state["reason"] = "evaluated_metric_missing"
            return state
        status = str(state.get("status", "unavailable"))
    if status != "evaluated":
        state.setdefault("reason", status)
        return state
    value = raw.get("value") if isinstance(raw, Mapping) and "value" in raw else raw
    try:
        value = _finite(value, f"metric {quantity}")
    except EngineeringMarginError:
        state["status"] = "invalid"
        state["reason"] = "metric_not_finite"
        return state
    state["status"] = "evaluated"
    state["value"] = value
    # A status wrapper may include metadata, but its control fields are not
    # part of the evidence provenance returned to callers.
    state.pop("availability", None)
    # Keep the legacy state shape stable.  Requirement evaluators obtain the
    # declared units from the declaration itself, while callers that only
    # inspect metric availability continue to see ``status`` and ``value``.
    state.pop("units", None)
    return state


def margin_for_comparison(actual: float, expected: float, operator: str, tolerance: float = 0.0) -> float | None:
    """Return signed remaining margin for a scalar requirement."""

    if operator in {"less_than", "less_than_or_equal"}:
        return expected - actual
    if operator in {"greater_than", "greater_than_or_equal"}:
        return actual - expected
    if operator == "equals":
        return tolerance - abs(actual - expected)
    return None


@dataclass(frozen=True)
class Requirement:
    requirement_id: str
    metric: str
    operator: str
    limit: float
    units: str
    tolerance: float = 0.0
    evidence: dict[str, str] | None = None

    @classmethod
    def from_mapping(cls, value: Mapping[str, Any], *, field: str = "requirement") -> Requirement:
        if not isinstance(value, Mapping):
            raise EngineeringMarginError(f"{field} must be an object.")
        raw = dict(value)
        if {"id", "requirement_id"} <= raw.keys() or {"limit", "expected"} <= raw.keys():
            raise EngineeringMarginError(f"{field} contains duplicate aliases.")
        allowed = {"requirement_id", "id", "metric", "operator", "limit", "expected", "units", "tolerance", "evidence"}
        extra = sorted(set(raw) - allowed)
        if extra:
            raise EngineeringMarginError(f"{field} contains unknown fields: {', '.join(extra)}.")
        requirement_id = str(raw.get("requirement_id", raw.get("id", ""))).strip()
        if _IDENTIFIER.fullmatch(requirement_id) is None:
            raise EngineeringMarginError(f"{field}.requirement_id must be a portable identifier.")
        metric = str(raw.get("metric", "")).strip()
        operator = str(raw.get("operator", "")).strip().lower()
        if not metric or operator not in {"less_than", "less_than_or_equal", "greater_than", "greater_than_or_equal", "equals"}:
            raise EngineeringMarginError(f"{field} requires metric and a supported comparison operator.")
        limit_raw = raw.get("limit", raw.get("expected"))
        limit = _finite(limit_raw, f"{field}.limit")
        units = canonical_unit(str(raw.get("units", "")))
        if not units or units not in _KNOWN_UNITS:
            raise EngineeringMarginError(f"{field}.units is required for numeric limits.")
        tolerance = _finite(raw.get("tolerance", 0.0), f"{field}.tolerance")
        if tolerance < 0:
            raise EngineeringMarginError(f"{field}.tolerance must be nonnegative.")
        evidence = raw.get("evidence")
        if evidence is not None:
            if not isinstance(evidence, Mapping) or set(evidence) != {"step_id", "json_pointer"}:
                raise EngineeringMarginError(f"{field}.evidence must contain step_id and json_pointer.")
            evidence = {"step_id": str(evidence["step_id"]), "json_pointer": str(evidence["json_pointer"])}
            if not evidence["step_id"] or not evidence["json_pointer"].startswith("/"):
                raise EngineeringMarginError(f"{field}.evidence has invalid step or pointer.")
        return cls(requirement_id, metric, operator, limit, units, tolerance, evidence)

    def to_mapping(self) -> dict[str, Any]:
        result: dict[str, Any] = {
            "requirement_id": self.requirement_id,
            "metric": self.metric,
            "operator": self.operator,
            "limit": self.limit,
            "units": self.units,
            "tolerance": self.tolerance,
        }
        if self.evidence is not None:
            result["evidence"] = dict(self.evidence)
        return result


def evaluate_requirement(
    requirement: Requirement | Mapping[str, Any],
    evidence: Mapping[str, Any],
    *,
    candidate: Mapping[str, Any] | None = None,
    availability: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Evaluate one requirement against retained evidence."""

    req = Requirement.from_mapping(requirement.to_mapping() if isinstance(requirement, Requirement) else requirement)
    source: Mapping[str, Any] = evidence
    pointer = req.metric
    if req.evidence is not None:
        selected = evidence.get(req.evidence["step_id"])
        source = selected if isinstance(selected, Mapping) else {}
        pointer = req.evidence["json_pointer"]
        # A pointer is a binding, never a second source allowed to override a metric.
        parts = tuple(x.replace("~1", "/").replace("~0", "~") for x in pointer[1:].split("/"))
        metric_parts = _path_parts(req.metric)
        if parts[-len(metric_parts):] != metric_parts:
            raise EngineeringMarginError("Evidence pointer does not identify the requested metric.")
        found, value = _resolve_pointer(source, pointer)
        state = metric_availability(source, ".".join(parts), candidate=candidate)
        if not found:
            state = {"status": "unavailable", "reason": "evidence_pointer_missing"}
        elif state.get("status") == "evaluated":
            try:
                measured = value.get("value") if isinstance(value, Mapping) else value
                pointer_value = _finite(measured, f"evidence pointer {pointer}")
            except EngineeringMarginError as exc:
                raise EngineeringMarginError("Evidence pointer and metric disagree.") from exc
            if pointer_value != state["value"]:
                raise EngineeringMarginError("Evidence pointer and metric disagree.")
    else:
        state = metric_availability(source, req.metric, candidate=candidate)
    if availability is not None and not isinstance(availability, Mapping):
        raise EngineeringMarginError("availability must be an object.")
    restriction_unit = None
    if availability is not None and req.metric in availability:
        # Restrict the selected measurement. A second lookup by the short name
        # could miss a bound case or select an unrelated measurement.
        restriction = _normalize_availability_declaration(availability[req.metric])
        restriction_unit = restriction.get("units")
        if restriction["status"] != "evaluated" and state["status"] != "invalid":
            restriction.setdefault("reason", restriction["status"])
            state = restriction
    # The path lookup already considers applicable packet and case declarations.
    # Looking up the short name again could borrow an unrelated root wrapper.
    declaration = _lookup_availability_declaration(source, pointer)
    declared_unit = declaration.get("units") if isinstance(declaration, Mapping) else None
    implied_unit = inferred_units(pointer)
    result: dict[str, Any] = {
        "requirement_id": req.requirement_id,
        "metric": req.metric,
        "operator": req.operator,
        "limit": req.limit,
        "units": req.units,
        "tolerance": req.tolerance,
        "availability": state,
    }
    provenance = {
        name: (state.get(name) if name in state else declaration.get(name))
        for name in _PROVENANCE_FIELDS
        if name != "units"
        and (name in state or (isinstance(declaration, Mapping) and name in declaration))
    }
    if provenance:
        result["provenance"] = provenance
    if state.get("status") == "invalid":
        result.update(status="error", reason=state.get("reason", "invalid_metric"))
        return result
    if state.get("status") != "evaluated":
        result.update(status="not_evaluated", reason=state.get("reason", state.get("status", "unavailable")))
        return result
    if not implied_unit and not declared_unit:
        result.update(status="unsupported", reason="units_unknown")
        return result
    if any(canonical_unit(unit) != req.units for unit in (declared_unit, implied_unit, restriction_unit) if unit):
        result.update(status="unsupported", reason="units_incompatible")
        return result
    actual = state["value"]
    result["observed"] = actual
    if req.operator in {"less_than", "less_than_or_equal", "greater_than", "greater_than_or_equal", "equals"}:
        result["margin"] = margin_for_comparison(actual, req.limit, req.operator, req.tolerance)
        result["margin_units"] = req.units
    if req.operator in {"less_than", "less_than_or_equal"}:
        passed = actual < req.limit + req.tolerance if req.operator == "less_than" else actual <= req.limit + req.tolerance
    elif req.operator in {"greater_than", "greater_than_or_equal"}:
        passed = actual > req.limit - req.tolerance if req.operator == "greater_than" else actual >= req.limit - req.tolerance
    else:
        passed = abs(actual - req.limit) <= req.tolerance
    result["status"] = "passed" if passed else "violated"
    if not passed:
        result["reason"] = "limit_exceeded"
    return result


def evaluate_margin_matrix(
    requirements: Sequence[Requirement | Mapping[str, Any]],
    evidence: Mapping[str, Any],
    *,
    candidate: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Evaluate a deterministic set of requirements and summarize statuses."""

    if isinstance(requirements, (str, bytes)) or not isinstance(requirements, Sequence):
        raise EngineeringMarginError("requirements must be a non-empty sequence.")
    if not requirements:
        raise EngineeringMarginError("requirements must not be empty.")
    if len(requirements) > 256:
        raise EngineeringMarginError("requirements exceeds the bounded matrix size of 256.")
    normalized = [
        item if isinstance(item, Requirement) else Requirement.from_mapping(item, field=f"requirements[{i}]")
        for i, item in enumerate(requirements)
    ]
    identifiers = [item.requirement_id for item in normalized]
    if len(identifiers) != len(set(identifiers)):
        raise EngineeringMarginError("requirements must have unique requirement_id values.")
    rows = [evaluate_requirement(item, evidence, candidate=candidate) for item in normalized]
    counts = {status: 0 for status in MARGIN_STATUSES}
    for row in rows:
        counts[str(row["status"])] = counts.get(str(row["status"]), 0) + 1
    if counts.get("error"):
        overall = "error"
    elif counts.get("not_evaluated"):
        overall = "not_evaluated"
    elif counts.get("violated"):
        overall = "violated"
    elif counts.get("unsupported"):
        overall = "unsupported"
    else:
        overall = "passed"
    result = {
        "schema_version": MARGIN_SCHEMA,
        "status": overall,
        "requirements": [item.to_mapping() for item in normalized],
        "results": rows,
        "status_counts": {key: value for key, value in counts.items() if value},
    }
    contradiction = summary_consistency(evidence)
    if contradiction is not None:
        result["summary_consistency"] = contradiction
    return result


__all__ = [
    "AVAILABILITY_STATUSES", "MARGIN_SCHEMA", "MARGIN_STATUSES", "EngineeringMarginError",
    "Requirement", "canonical_unit", "evaluate_margin_matrix", "evaluate_requirement",
    "margin_for_comparison", "metric_availability", "resolve_metric",
]
