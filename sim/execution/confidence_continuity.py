"""Content-bound state handoffs for linked engineering-confidence studies.

The phase runner owns physical state evolution.  This module owns the small,
serializable contract at a phase boundary.  It makes state that is carried,
converted, deliberately reset, unavailable, or incompatible explicit in the
evidence.  A consumer never receives a silent default for a required field.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from copy import deepcopy
from typing import Any

from sim.analysis.study_lifecycle import _semantic_sha256

SCHEMA = "oel.continuity.state.v1"
DISPOSITIONS = frozenset({"carry", "convert", "reset", "unavailable", "incompatible"})
_MISSING = object()


class ContinuityError(ValueError):
    """A state handoff cannot satisfy its declared contract."""


def _finite(value: Any, path: str = "value") -> None:
    if isinstance(value, bool) or value is None or isinstance(value, str):
        return
    if isinstance(value, (int, float)):
        if not math.isfinite(float(value)):
            raise ContinuityError(f"{path} contains a non-finite number")
        return
    if isinstance(value, Mapping):
        for key, item in value.items():
            if not isinstance(key, str):
                raise ContinuityError(f"{path} has a non-string key")
            _finite(item, f"{path}.{key}")
        return
    if isinstance(value, Sequence) and not isinstance(value, (bytes, bytearray)):
        for index, item in enumerate(value):
            _finite(item, f"{path}[{index}]")
        return
    raise ContinuityError(f"{path} is not JSON-compatible")


def _required_text(value: Any, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ContinuityError(f"{name} must be a non-empty string")
    return value


def _payload(bundle: Mapping[str, Any]) -> dict[str, Any]:
    payload = deepcopy(dict(bundle))
    payload.pop("bundle_sha256", None)
    return payload


def state_field(
    value: Any,
    *,
    units: str,
    frame: str | None = None,
    required: bool = True,
    status: str = "available",
    source: str | None = None,
) -> dict[str, Any]:
    """Describe one value crossing a phase boundary."""
    if status not in {"available", "unavailable", "incompatible"}:
        raise ContinuityError("field status must be available, unavailable, or incompatible")
    if status == "available":
        _finite(value)
    elif value is not None:
        raise ContinuityError("unavailable and incompatible fields must not carry a value")
    row = dict(value=deepcopy(value), units=_required_text(units, "units"), frame=frame, required=bool(required))
    row["status"] = status
    if source is not None:
        row["source"] = _required_text(source, "source")
    return row


def make_state_bundle(
    *,
    producer_id: str,
    producer_sha256: str,
    object_id: str,
    event_id: str,
    epoch_s: float,
    epoch_jd_utc: float,
    fields: Mapping[str, Mapping[str, Any]],
    metadata: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Create a versioned, content-bound state handoff record."""
    for name in ("producer_id", "producer_sha256", "object_id", "event_id"):
        _required_text(locals()[name], name)
    if not isinstance(epoch_s, (int, float)) or not math.isfinite(float(epoch_s)):
        raise ContinuityError("epoch_s must be finite")
    if not isinstance(epoch_jd_utc, (int, float)) or not math.isfinite(float(epoch_jd_utc)):
        raise ContinuityError("epoch_jd_utc must be finite")
    if not isinstance(fields, Mapping) or not fields:
        raise ContinuityError("fields must be a non-empty mapping")
    copied: dict[str, Any] = {}
    for name, spec in fields.items():
        _required_text(name, "field name")
        if not isinstance(spec, Mapping):
            raise ContinuityError(f"field {name!r} must be a mapping")
        row = dict(spec)
        for key in ("units", "required", "status"):
            if key not in row:
                raise ContinuityError(f"field {name!r} is missing {key}")
        if row["status"] == "available":
            _finite(row.get("value"), f"fields.{name}")
        elif row.get("value") is not None:
            raise ContinuityError(f"field {name!r} has a value despite status {row['status']!r}")
        copied[name] = row
    bundle = dict(
        schema=SCHEMA,
        schema_version=1,
        producer_id=producer_id,
        producer_sha256=producer_sha256,
        object_id=object_id,
        handoff=dict(event_id=event_id, epoch_s=float(epoch_s), epoch_jd_utc=float(epoch_jd_utc)),
        fields=copied,
        metadata=deepcopy(dict(metadata or {})),
    )
    _finite(bundle)
    bundle["bundle_sha256"] = _semantic_sha256(bundle)
    return bundle


def validate_state_bundle(
    bundle: Mapping[str, Any], *, required_fields: Sequence[str] = (), object_id: str | None = None
) -> dict[str, Any]:
    """Validate identity and required-field availability without changing input."""
    if not isinstance(bundle, Mapping) or bundle.get("schema") != SCHEMA or bundle.get("schema_version") != 1:
        raise ContinuityError("unsupported continuity state schema")
    if not isinstance(bundle.get("bundle_sha256"), str) or bundle["bundle_sha256"] != _semantic_sha256(_payload(bundle)):
        raise ContinuityError("continuity state digest mismatch")
    if object_id is not None and bundle.get("object_id") != object_id:
        raise ContinuityError("continuity object identity mismatch")
    handoff = bundle.get("handoff")
    if not isinstance(handoff, Mapping) or not isinstance(bundle.get("fields"), Mapping):
        raise ContinuityError("continuity state lacks handoff or fields")
    fields = bundle["fields"]
    missing = []
    for name in required_fields:
        row = fields.get(name)
        if not isinstance(row, Mapping) or row.get("status") != "available":
            missing.append(name)
    if missing:
        raise ContinuityError(f"required continuity fields unavailable: {sorted(missing)}")
    return deepcopy(dict(bundle))


def negotiate_state(
    bundle: Mapping[str, Any],
    requirements: Mapping[str, Mapping[str, Any]],
    *,
    object_id: str | None = None,
) -> dict[str, Any]:
    """Resolve a consumer's requirements into explicit field dispositions."""
    checked = validate_state_bundle(bundle, object_id=object_id)
    source = checked["fields"]
    decisions: dict[str, Any] = {}
    blockers: list[str] = []
    for name, req in requirements.items():
        if not isinstance(req, Mapping):
            raise ContinuityError(f"requirement {name!r} must be a mapping")
        required = bool(req.get("required", True))
        row = source.get(name)
        if req.get("disposition") == "reset":
            reason = req.get("reason")
            if not isinstance(reason, str) or not reason.strip():
                raise ContinuityError(f"reset requirement {name!r} needs a reason")
            decisions[name] = dict(disposition="reset", reason=reason)
            continue
        if not isinstance(row, Mapping) or row.get("status") != "available":
            disposition = "unavailable" if row is None or row.get("status") == "unavailable" else "incompatible"
            decisions[name] = dict(disposition=disposition, required=required)
            if required:
                blockers.append(name)
            continue
        if row.get("units") != req.get("units") or row.get("frame") != req.get("frame"):
            decisions[name] = dict(disposition="incompatible", required=required, reason="units_or_frame")
            if required:
                blockers.append(name)
            continue
        decisions[name] = dict(disposition="carry", required=required, value=deepcopy(row["value"]))
    return dict(
        schema=SCHEMA,
        producer_sha256=checked["bundle_sha256"],
        object_id=checked["object_id"],
        decisions=decisions,
        blockers=sorted(blockers),
        status="incompatible" if blockers else "compatible",
        decision_sha256=_semantic_sha256(dict(decisions=decisions, blockers=sorted(blockers))),
    )


def compare_states(
    expected: Mapping[str, Any],
    actual: Mapping[str, Any],
    tolerances: Mapping[str, float],
) -> dict[str, Any]:
    """Compare uninterrupted and split-run fields with declared tolerances."""
    exp = validate_state_bundle(expected)
    act = validate_state_bundle(actual, object_id=exp["object_id"])
    fields: dict[str, Any] = {}
    failures: list[str] = []
    for name, tolerance in tolerances.items():
        if not isinstance(tolerance, (int, float)) or tolerance < 0 or not math.isfinite(float(tolerance)):
            raise ContinuityError(f"invalid tolerance for {name!r}")
        left, right = exp["fields"].get(name), act["fields"].get(name)
        if not isinstance(left, Mapping) or not isinstance(right, Mapping):
            fields[name] = dict(status="unavailable")
            failures.append(name)
            continue
        if left.get("status") != "available" or right.get("status") != "available":
            fields[name] = dict(status="unavailable")
            failures.append(name)
            continue
        if left.get("units") != right.get("units") or left.get("frame") != right.get("frame"):
            fields[name] = dict(status="incompatible")
            failures.append(name)
            continue
        diffs = _differences(left["value"], right["value"])
        maximum = max(diffs, default=0.0)
        passed = maximum <= float(tolerance)
        fields[name] = dict(status="passed" if passed else "failed", max_abs=maximum, tolerance=float(tolerance))
        if not passed:
            failures.append(name)
    return dict(
        schema=SCHEMA,
        expected_sha256=exp["bundle_sha256"],
        actual_sha256=act["bundle_sha256"],
        fields=fields,
        status="passed" if not failures else "failed",
        failures=sorted(failures),
    )


def _differences(left: Any, right: Any) -> list[float]:
    if isinstance(left, bool) or isinstance(right, bool):
        return [0.0 if left == right else math.inf]
    if isinstance(left, (int, float)) and isinstance(right, (int, float)):
        return [abs(float(left) - float(right))]
    if isinstance(left, Mapping) and isinstance(right, Mapping):
        keys = set(left) | set(right)
        return [d for key in keys for d in _differences(left.get(key, _MISSING), right.get(key, _MISSING))]
    if isinstance(left, Sequence) and isinstance(right, Sequence) and not isinstance(left, (str, bytes)):
        if len(left) != len(right):
            return [math.inf]
        return [d for a, b in zip(left, right, strict=True) for d in _differences(a, b)]
    return [0.0 if left == right else math.inf]


__all__ = [
    "SCHEMA",
    "DISPOSITIONS",
    "ContinuityError",
    "state_field",
    "make_state_bundle",
    "validate_state_bundle",
    "negotiate_state",
    "compare_states",
]
