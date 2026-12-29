"""Machine-checkable assertions over retained study evidence.

The study lifecycle owns provenance and citation integrity.  This module adds a
small, deliberately closed comparison language for claims that can be checked
against a retained JSON value.  It performs conservative field-name unit
inference for compatibility checks, but never converts units or re-runs a
domain model.  Assertions whose requested scope requires replay or independent
review are retained and reported as unsupported by lifecycle verification.
"""

from __future__ import annotations

import math
import re
from collections.abc import Mapping
from typing import Any, Callable

from sim.analysis.engineering_margins import (
    _availability_from_value,
    _legacy_thermal_disabled,
    _normalize_availability_declaration,
    margin_for_comparison,
    metric_availability,
    summary_consistency,
)
from sim.analysis.engineering_margins import inferred_units as _inferred_units

ASSERTION_SCOPES = (
    "retained_evidence",
    "authoritative_replay",
    "independent_validation",
    "human_review",
)
ASSERTION_STATUSES = (
    "passed",
    "failed",
    "missing",
    "unsupported",
    "error",
    "not_evaluated",
)
ASSERTION_OPERATORS = (
    "equals",
    "not_equals",
    "less_than",
    "less_than_or_equal",
    "greater_than",
    "greater_than_or_equal",
    "in",
    "not_in",
    "is_true",
    "is_false",
    "exists",
    "not_exists",
)
_ASSERTION_IDENTIFIER = re.compile(r"^[a-z][a-z0-9_-]{0,63}$")

_UNIT_ALIASES = {
    "1": "unitless",
    "unitless": "unitless",
    "fraction": "fraction",
    "frac": "fraction",
    "count": "count",
    "km": "km",
    "kilometer": "km",
    "kilometers": "km",
    "kilometre": "km",
    "kilometres": "km",
    "km/s": "km/s",
    "km s^-1": "km/s",
    "m": "m",
    "meter": "m",
    "meters": "m",
    "metre": "m",
    "metres": "m",
    "m/s": "m/s",
    "m s^-1": "m/s",
    "s": "s",
    "second": "s",
    "seconds": "s",
    "k": "K",
    "pa": "Pa",
    "j": "J",
    "j/m^2": "J/m^2",
    "w/m^2": "W/m^2",
    "j/kg/k": "J/kg/K",
    "w/m/k": "W/m/K",
    "j/k": "J/K",
    "m/s^2": "m/s^2",
    "km/s^2": "km/s^2",
    "deg": "deg",
    "rad": "rad",
    "kg": "kg",
    "hz": "Hz",
    "km^2": "km^2",
    "m^2": "m^2",
    "km^2/s": "km^2/s",
    "m^2/s": "m^2/s",
    "km^2/s^2": "km^2/s^2",
    "m^2/s^2": "m^2/s^2",
    "kg/m^3": "kg/m^3",
    "bytes": "bytes",
    "bits": "bits",
    "bytes/s": "bytes/s",
    "bits/s": "bits/s",
    "w": "W",
    "wh": "Wh",
    "n": "N",
    "n m": "N m",
    "n*m": "N m",
    "db": "dB",
}


class StudyAssertionError(ValueError):
    """Raised when an assertion is malformed."""


def _finite_number(value: Any, field: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise StudyAssertionError(f"{field} must be a finite number.")
    try:
        normalized = float(value)
    except OverflowError as exc:
        raise StudyAssertionError(f"{field} must be a finite number.") from exc
    if not math.isfinite(normalized):
        raise StudyAssertionError(f"{field} must be a finite number.")
    return normalized


def _scalar(value: Any, field: str) -> Any:
    if value is None or isinstance(value, (bool, str)):
        return value
    if isinstance(value, (int, float)):
        return _finite_number(value, field)
    if isinstance(value, list):
        return [_scalar(item, f"{field}[]") for item in value]
    raise StudyAssertionError(f"{field} must be a JSON scalar or array of scalars.")


def _has_invalid_number(value: Any) -> bool:
    if isinstance(value, list):
        return any(_has_invalid_number(item) for item in value)
    if isinstance(value, (int, float)):
        try:
            return not math.isfinite(value)
        except OverflowError:
            return True
    return False


def _contains_numeric(value: Any) -> bool:
    if isinstance(value, bool):
        return False
    if isinstance(value, (int, float)):
        return True
    if isinstance(value, list):
        return any(_contains_numeric(item) for item in value)
    return False


def _canonical_unit(value: str) -> str:
    normalized = value.strip().lower().replace("²", "^2")
    return _UNIT_ALIASES.get(normalized, normalized)


def normalize_assertion(
    value: Mapping[str, Any],
    *,
    field: str,
    step_ids: set[str],
    default_scope: str = "retained_evidence",
) -> dict[str, Any]:
    """Validate and canonicalize one authored assertion."""

    if not isinstance(value, Mapping):
        raise StudyAssertionError(f"{field} must be a JSON object.")
    raw = dict(value)
    allowed = {
        "assertion_id", "description", "evidence", "operator", "expected", "units", "tolerance", "scope",
    }
    unknown = sorted(set(raw) - allowed)
    if unknown:
        raise StudyAssertionError(f"{field} contains unknown fields: {', '.join(unknown)}.")
    for required in ("assertion_id", "evidence", "operator"):
        if required not in raw:
            raise StudyAssertionError(f"{field} is missing required field: {required}.")
    assertion_id = raw["assertion_id"]
    if not isinstance(assertion_id, str) or not assertion_id.strip():
        raise StudyAssertionError(f"{field}.assertion_id must be a non-empty string.")
    assertion_id = assertion_id.strip()
    if _ASSERTION_IDENTIFIER.fullmatch(assertion_id) is None:
        raise StudyAssertionError(f"{field}.assertion_id has an invalid portable identifier: {assertion_id!r}.")
    evidence = raw["evidence"]
    if not isinstance(evidence, Mapping):
        raise StudyAssertionError(f"{field}.evidence must be a JSON object.")
    if set(evidence) != {"step_id", "json_pointer"}:
        raise StudyAssertionError(f"{field}.evidence must contain only step_id and json_pointer.")
    step_id = evidence["step_id"]
    pointer = evidence["json_pointer"]
    if not isinstance(step_id, str) or step_id not in step_ids:
        raise StudyAssertionError(f"{field}.evidence.step_id must identify a known plan step.")
    if not isinstance(pointer, str) or not pointer.startswith("/"):
        raise StudyAssertionError(f"{field}.evidence.json_pointer must begin with '/'.")
    operator = raw["operator"]
    if not isinstance(operator, str) or operator not in ASSERTION_OPERATORS:
        raise StudyAssertionError(
            f"{field}.operator must be one of: {', '.join(ASSERTION_OPERATORS)}."
        )
    scope = raw.get("scope", default_scope)
    if not isinstance(scope, str) or scope not in ASSERTION_SCOPES:
        raise StudyAssertionError(f"{field}.scope must be one of: {', '.join(ASSERTION_SCOPES)}.")
    if "expected" not in raw and operator not in {"exists", "not_exists", "is_true", "is_false"}:
        raise StudyAssertionError(f"{field}.expected is required for operator {operator!r}.")
    expected = _scalar(raw.get("expected"), f"{field}.expected") if "expected" in raw else None
    units = raw.get("units")
    if units is not None:
        if not isinstance(units, str) or not units.strip():
            raise StudyAssertionError(f"{field}.units must be a non-empty string when supplied.")
        units = units.strip()
        units = _canonical_unit(units)
    if _contains_numeric(expected) and not units:
        raise StudyAssertionError(f"{field}.units is required for numeric assertions.")
    tolerance = raw.get("tolerance")
    if tolerance is not None:
        tolerance = _finite_number(tolerance, f"{field}.tolerance")
        if tolerance < 0.0:
            raise StudyAssertionError(f"{field}.tolerance must be nonnegative.")
    description = raw.get("description")
    if description is not None:
        if not isinstance(description, str) or not description.strip():
            raise StudyAssertionError(f"{field}.description must be a non-empty string when supplied.")
        description = description.strip()
    normalized = {
        "assertion_id": assertion_id,
        "evidence": {"step_id": step_id, "json_pointer": pointer},
        "operator": operator,
        "scope": scope,
    }
    if description is not None:
        normalized["description"] = description
    if "expected" in raw:
        normalized["expected"] = expected
    if units is not None:
        normalized["units"] = units
    if tolerance is not None:
        normalized["tolerance"] = tolerance
    return normalized


def _resolve_pointer(value: Any, pointer: str) -> Any:
    current = value
    if pointer == "/":
        return current
    for token in pointer.split("/")[1:]:
        decoded = token.replace("~1", "/").replace("~0", "~")
        if isinstance(current, Mapping):
            if decoded not in current:
                raise KeyError(decoded)
            current = current[decoded]
        elif isinstance(current, list):
            if not decoded.isdigit() or int(decoded) >= len(current):
                raise KeyError(decoded)
            current = current[int(decoded)]
        else:
            raise KeyError(decoded)
    return current


def _pointer_tokens(pointer: str) -> tuple[str, ...]:
    if not isinstance(pointer, str) or not pointer.startswith("/"):
        return ()
    return tuple(token.replace("~1", "/").replace("~0", "~") for token in pointer.split("/")[1:])


def _path_nodes(retained: Any, tokens: tuple[str, ...]) -> list[Any]:
    nodes: list[Any] = [retained]
    current = retained
    for token in tokens:
        if isinstance(current, Mapping) and token in current:
            current = current[token]
        elif isinstance(current, list) and token.isdigit() and int(token) < len(current):
            current = current[int(token)]
        else:
            break
        nodes.append(current)
    return nodes


def _availability_declaration(retained: Any, pointer: str) -> Any:
    """Find the most specific declaration on a nested comparison path."""

    tokens = _pointer_tokens(pointer)
    if not tokens:
        return None
    nodes = _path_nodes(retained, tokens)
    dotted = ".".join(tokens)
    encoded_tokens = pointer.split("/")[1:]
    declaration = None
    for depth, node in enumerate(nodes):
        if not isinstance(node, Mapping) or "metric_availability" not in node:
            continue
        availability = node["metric_availability"]
        if not isinstance(availability, Mapping):
            return {"status": "invalid", "reason": "invalid_metric_availability"}
        # Case-local declarations can use paths relative to the case root.
        # Resolve them before shorter suffixes, preserving JSON pointer escapes.
        candidates = [dotted, pointer]
        if 0 < depth < len(tokens):
            candidates.extend((".".join(tokens[depth:]), "/" + "/".join(encoded_tokens[depth:])))
        candidates.extend((".".join(tokens[-2:]), tokens[-1]))
        selected = None
        for key in candidates:
            if key in availability:
                selected = availability[key]
                if selected is None:
                    return {"status": "invalid", "reason": "invalid_metric_availability"}
                break
        if selected is None:
            # Comparison packets may mirror the pointer as nested objects.
            for start in range(len(tokens)):
                current_map: Any = availability
                found = True
                for token in tokens[start:]:
                    if isinstance(current_map, Mapping) and token in current_map:
                        current_map = current_map[token]
                    elif isinstance(current_map, list) and token.isdigit() and int(token) < len(current_map):
                        current_map = current_map[int(token)]
                    else:
                        found = False
                        break
                if found:
                    if current_map is None:
                        return {"status": "invalid", "reason": "invalid_metric_availability"}
                    selected = current_map
                    break
        if selected is not None:
            declaration = selected
    return declaration


def _measurement_declarations(retained: Any, pointer: str) -> tuple[str, list[Any]]:
    """Keep wrapper constraints when selecting a measured value or one of its elements."""

    declarations = [_availability_declaration(retained, pointer)]
    metric_pointer = pointer
    tokens = _pointer_tokens(pointer)
    if "value" in tokens:
        encoded = pointer.split("/")[1:]
        for depth, (node, token) in enumerate(zip(_path_nodes(retained, tokens), tokens)):
            if isinstance(node, list) and token.isdigit() and "value" in tokens[:depth]:
                # Check each array ancestor, even if a specific element
                # claims to be evaluated. Mirrored per-index declarations
                # are containers, not availability records for the array.
                array_state = _availability_declaration(retained, "/" + "/".join(encoded[:depth]))
                if isinstance(array_state, list) or (
                    isinstance(array_state, Mapping) and all(str(key).isdigit() for key in array_state)
                ):
                    continue
                declarations.append(array_state)
                continue
            if token != "value" or not isinstance(node, Mapping) or "value" not in node:
                continue
            if depth:
                parent = "/" + "/".join(encoded[:depth])
                declaration = _availability_declaration(retained, parent)
                # A mirrored path may continue through value to the member
                # declaration already selected above.
                if not isinstance(declaration, Mapping) or set(declaration) != {"value"}:
                    declarations.append(declaration)
                if all(part.isdigit() for part in tokens[depth + 1:]):
                    metric_pointer = parent
            if {"availability", "status", "units"}.intersection(node):
                declarations.append(_availability_from_value(node))
    return metric_pointer, declarations


def _path_summary_contradiction(retained: Any, pointer: str) -> dict[str, Any] | None:
    tokens = _pointer_tokens(pointer)
    nodes = _path_nodes(retained, tokens)
    for node in nodes:
        if isinstance(node, Mapping):
            contradiction = summary_consistency(node)
            if contradiction is not None:
                return contradiction
    return None


def _availability_provenance(state: Mapping[str, Any]) -> dict[str, Any]:
    fields = {
        "source", "component", "time_s", "time_utc", "input_semantic_sha256",
        "result_semantic_sha256", "input_identity", "result_identity", "evidence_pointer",
    }
    return {name: state[name] for name in fields if name in state}


def _packet_provenance(retained: Any) -> dict[str, Any] | None:
    if not isinstance(retained, Mapping):
        return None
    fields = {
        "source", "component", "time_s", "time_utc", "input_semantic_sha256",
        "result_semantic_sha256", "input_identity", "result_identity", "evidence_pointer",
    }
    supplied = {name: retained[name] for name in fields if name in retained}
    if not supplied:
        return None
    state = _normalize_availability_declaration({"status": "evaluated", **supplied})
    if state.get("status") == "invalid":
        return state
    return _availability_provenance(state)


def _numeric_pair(actual: Any, expected: Any) -> tuple[float, float] | None:
    if isinstance(actual, bool) or isinstance(expected, bool):
        return None
    if not isinstance(actual, (int, float)) or not isinstance(expected, (int, float)):
        return None
    actual_float = float(actual)
    expected_float = float(expected)
    if not math.isfinite(actual_float) or not math.isfinite(expected_float):
        return None
    return actual_float, expected_float


def _compare(actual: Any, operator: str, expected: Any, tolerance: float) -> tuple[bool, str | None]:
    numeric = _numeric_pair(actual, expected)
    if operator in {"is_true", "is_false"}:
        if not isinstance(actual, bool):
            return False, "type_mismatch"
        return actual is (operator == "is_true"), None
    if operator in {"exists", "not_exists"}:
        return True, None
    if operator in {"in", "not_in"}:
        if not isinstance(expected, list):
            return False, "expected_list_required"
        # A type mismatch does not establish non-membership. Mixed lists
        # may still contain a comparable candidate.
        comparable = False
        for item in expected:
            matches, reason = _compare(actual, "equals", item, tolerance)
            if matches:
                return operator == "in", None
            comparable |= reason is None
        if expected and not comparable:
            return False, "type_mismatch"
        return operator == "not_in", None
    if numeric is not None:
        left, right = numeric
        if operator == "equals":
            return abs(left - right) <= tolerance, None
        if operator == "not_equals":
            return abs(left - right) > tolerance, None
        if operator == "less_than":
            return left < right + tolerance, None
        if operator == "less_than_or_equal":
            return left <= right + tolerance, None
        if operator == "greater_than":
            return left > right - tolerance, None
        if operator == "greater_than_or_equal":
            return left >= right - tolerance, None
    elif operator in {"equals", "not_equals"} and type(actual) is type(expected):
        # Python's list equality silently equates True with 1 and ignores
        # comparison tolerance. Preserve the scalar rules at every depth.
        if isinstance(actual, list):
            result = len(actual) == len(expected)
            for left, right in zip(actual, expected):
                matches, reason = _compare(left, "equals", right, tolerance)
                if reason:
                    return False, reason
                result &= matches
        else:
            result = actual == expected
        return (result if operator == "equals" else not result), None
    else:
        return False, "type_mismatch"
    return False, "unsupported_comparison"


def evaluate_assertion(
    assertion: Mapping[str, Any],
    evidence_values: Mapping[str, Mapping[str, Any]],
    *,
    resolve_pointer: Callable[[Any, str], Any] | None = None,
) -> dict[str, Any]:
    """Evaluate one normalized assertion without mutating its evidence."""

    assertion_id = str(assertion["assertion_id"])
    scope = str(assertion["scope"])
    result: dict[str, Any] = {
        "assertion_id": assertion_id,
        "scope": scope,
        "operator": assertion["operator"],
        "evidence": dict(assertion["evidence"]),
    }
    if "units" in assertion:
        result["units"] = assertion["units"]
    if "expected" in assertion:
        result["expected"] = assertion["expected"]
    if "tolerance" in assertion:
        result["tolerance"] = assertion["tolerance"]
    if scope != "retained_evidence":
        result.update(status="unsupported", reason="scope_requires_authoritative_replay_or_review")
        return result
    step_id = str(assertion["evidence"]["step_id"])
    if step_id not in evidence_values:
        result.update(status="missing", reason="evidence_step_missing")
        return result
    pointer = str(assertion["evidence"]["json_pointer"])
    retained = evidence_values[step_id]
    if isinstance(retained, Mapping) and "metric_availability" in retained:
        if not isinstance(retained["metric_availability"], Mapping):
            result.update(status="error", reason="invalid_metric_availability")
            return result
    contradiction = _path_summary_contradiction(retained, pointer)
    if contradiction is not None:
        result.update(status="error", reason="contradicted_summary", summary_consistency=contradiction)
        return result
    packet_provenance = _packet_provenance(retained)
    if packet_provenance is not None and packet_provenance.get("status") == "invalid":
        result.update(status="error", reason=packet_provenance.get("reason", "invalid_provenance"))
        return result
    if packet_provenance:
        result["provenance"] = packet_provenance
    metric_pointer, declarations = _measurement_declarations(retained, pointer)
    availability_state: dict[str, Any] = {}
    for declaration in declarations:
        if declaration is None:
            continue
        state = _normalize_availability_declaration(declaration)
        if state.get("status") == "invalid":
            result.update(status="error", reason=state.get("reason", "invalid_metric_availability"))
            return result
        declared_status = str(state.get("status", "evaluated"))
        result["availability"] = declared_status
        provenance = _availability_provenance(state)
        if provenance:
            result.setdefault("provenance", {}).update(provenance)
        if declared_status != "evaluated":
            result.update(
                status="not_evaluated",
                reason=str(state.get("reason", declared_status)),
            )
            return result
        if "units" in state and "units" in availability_state:
            if _canonical_unit(state["units"]) != _canonical_unit(availability_state["units"]):
                result.update(status="unsupported", reason="units_incompatible")
                return result
        availability_state.update(state)
    # Before the explicit availability contract was added, atmospheric screen
    # packets retained a zero-valued temperature field.  Reuse the metric
    # resolver for those known thermal quantities so that legacy evidence is
    # classified as disabled instead of passing a numeric assertion.
    metric_tokens = _pointer_tokens(metric_pointer)
    pointer_leaf = metric_tokens[-1] if metric_tokens else ""
    if pointer_leaf in {"peak_temp_k", "peak_temperature_k", "temperature_k"}:
        quantity = ".".join(metric_tokens)
        if metric_pointer == pointer:
            legacy_state = metric_availability(retained, quantity)
        else:
            # Member declarations were checked above. Re-reading the parent
            # as a scalar would reject arrays and mirrored value metadata.
            disabled, reason = _legacy_thermal_disabled(retained, quantity, None)
            legacy_state = {"status": "disabled", "reason": reason} if disabled else {"status": "evaluated"}
        if legacy_state.get("status") == "invalid":
            result.update(status="error", reason=legacy_state.get("reason", "invalid_metric_availability"))
            return result
        if legacy_state.get("status") not in {"evaluated", "unavailable"}:
            result.update(
                status="not_evaluated",
                reason=str(legacy_state.get("reason", legacy_state.get("status", "unavailable"))),
                availability=legacy_state.get("status"),
            )
            return result
    try:
        actual = (resolve_pointer or _resolve_pointer)(retained, pointer)
    except (KeyError, IndexError, TypeError, ValueError):
        if assertion["operator"] == "not_exists":
            result.update(status="passed", reason="evidence_pointer_absent")
        else:
            result.update(status="missing", reason="evidence_pointer_missing")
        return result
    if isinstance(actual, Mapping) and "value" in actual and {"availability", "status", "units"}.intersection(actual):
        wrapper_state = _availability_from_value(actual)
        if wrapper_state.get("status") == "invalid":
            result.update(status="error", reason=wrapper_state.get("reason", "invalid_metric_availability"))
            return result
        result["availability"] = wrapper_state["status"]
        provenance = _availability_provenance(wrapper_state)
        if provenance:
            result.setdefault("provenance", {}).update(provenance)
        if wrapper_state.get("status") != "evaluated":
            result.update(
                status="not_evaluated",
                reason=str(wrapper_state.get("reason", wrapper_state["status"])),
            )
            return result
        if "units" in availability_state and "units" in wrapper_state:
            if _canonical_unit(availability_state["units"]) != _canonical_unit(wrapper_state["units"]):
                result.update(status="unsupported", reason="units_incompatible")
                return result
        availability_state.update(wrapper_state)
        actual = actual["value"]
    # Validate the entire measurement before negating comparisons or
    # retaining a non-finite number in the JSON outcome.
    if _has_invalid_number(actual):
        result.update(status="error", reason="metric_not_finite")
        return result
    result["actual"] = actual
    if assertion["operator"] == "exists":
        result.update(status="passed", reason="evidence_pointer_present")
        return result
    if assertion["operator"] == "not_exists":
        result.update(status="failed", reason="evidence_pointer_present")
        return result
    expected = assertion.get("expected")
    numeric_expected = _contains_numeric(expected)
    if _contains_numeric(actual) and numeric_expected:
        declared_units = _canonical_unit(str(assertion.get("units", "")))
        inferred_units = _inferred_units(metric_pointer)
        availability_units = availability_state.get("units")
        availability_units = _canonical_unit(str(availability_units)) if availability_units else None
        if availability_units and declared_units != availability_units:
            result.update(status="unsupported", reason="units_incompatible")
            return result
        if availability_units and inferred_units and availability_units != _canonical_unit(inferred_units):
            result.update(status="unsupported", reason="units_incompatible")
            return result
        actual_units = inferred_units or availability_units
        if actual_units is None:
            result.update(status="unsupported", reason="units_unknown")
            return result
        result["actual_units"] = actual_units
        if declared_units != _canonical_unit(actual_units):
            result.update(status="unsupported", reason="units_incompatible")
            return result
        # A margin is useful evidence for scalar limit assertions.  It uses
        # the declared comparison tolerance for equality and preserves the
        # raw signed difference for upper/lower limits.
        if isinstance(actual, (int, float)) and not isinstance(actual, bool) and isinstance(expected, (int, float)):
            margin = margin_for_comparison(
                float(actual),
                float(expected),
                str(assertion["operator"]),
                float(assertion.get("tolerance", 0.0)),
            )
            if margin is not None:
                if not math.isfinite(margin):
                    result.update(status="error", reason="margin_not_finite")
                    return result
                result["margin"] = margin
                result["margin_units"] = actual_units
    try:
        passed, reason = _compare(actual, str(assertion["operator"]), expected, float(assertion.get("tolerance", 0.0)))
    except (TypeError, ValueError):
        result.update(status="error", reason="comparison_error")
        return result
    result["status"] = "passed" if passed else "failed"
    if reason:
        result["reason"] = reason
    return result


def evaluate_claim_assertions(
    claims: Mapping[str, Any], evidence_values: Mapping[str, Mapping[str, Any]],
    *, resolve_pointer: Callable[[Any, str], Any] | None = None,
) -> list[dict[str, Any]]:
    """Return deterministic assertion outcomes for all claims with assertions."""

    outcomes: list[dict[str, Any]] = []
    for claim in claims.get("claims", []):
        assertions = claim.get("assertions", [])
        if not assertions:
            continue
        rows = [evaluate_assertion(item, evidence_values, resolve_pointer=resolve_pointer) for item in assertions]
        statuses = {str(row["status"]) for row in rows}
        status = "passed" if statuses == {"passed"} else "failed" if "failed" in statuses or "error" in statuses else "not_evaluated"
        outcomes.append({"claim_id": claim["claim_id"], "status": status, "assertions": rows})
    return outcomes


__all__ = [
    "ASSERTION_OPERATORS",
    "ASSERTION_SCOPES",
    "ASSERTION_STATUSES",
    "StudyAssertionError",
    "evaluate_assertion",
    "evaluate_claim_assertions",
    "normalize_assertion",
]
