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

import numpy as np

from sim.analysis.study_lifecycle import _semantic_sha256

SCHEMA = "oel.continuity.state.v1"
DISPOSITIONS = frozenset({"carry", "convert", "reset", "unavailable", "incompatible"})
_MISSING = object()


class ContinuityError(ValueError):
    """A state handoff cannot satisfy its declared contract."""


class EstimateHandoffError(ContinuityError):
    """A filtered estimate cannot be initialized at a phase boundary."""


FILTERED_ESTIMATE_KIND = "oel.filtered_estimate.v1"
FILTERED_ESTIMATE_STATE_ORDER = ("x", "y", "z", "vx", "vy", "vz")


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


def _estimate_array(value: Any, *, name: str, shape: tuple[int, ...]) -> list[Any]:
    """Validate and return a finite JSON array for an estimate field."""

    array = np.asarray(value, dtype=float)
    if array.shape != shape or not np.all(np.isfinite(array)):
        raise EstimateHandoffError(f"{name} must be a finite array with shape {shape}")
    return array.tolist()


def _estimate_covariance(value: Any, dimension: int) -> list[list[float]]:
    covariance = np.asarray(value, dtype=float)
    if covariance.shape != (dimension, dimension) or not np.all(np.isfinite(covariance)):
        raise EstimateHandoffError("covariance must be a finite square matrix matching state_order")
    covariance = 0.5 * (covariance + covariance.T)
    if not np.allclose(covariance, covariance.T, rtol=0.0, atol=1.0e-12):  # pragma: no cover - symmetrized above
        raise EstimateHandoffError("covariance must be symmetric")
    eigenvalues = np.linalg.eigvalsh(covariance)
    if float(eigenvalues.min(initial=0.0)) < -1.0e-12:
        raise EstimateHandoffError("covariance must be positive semidefinite")
    return covariance.tolist()


def make_filtered_estimate_bundle(
    *,
    producer_id: str,
    producer_sha256: str,
    object_id: str,
    event_id: str,
    epoch_s: float,
    epoch_jd_utc: float,
    state: Sequence[float],
    covariance: Sequence[Sequence[float]],
    state_order: Sequence[str] = FILTERED_ESTIMATE_STATE_ORDER,
    frame: str = "ECI",
    parameter_names: Sequence[str] = (),
    parameter_correlations: Sequence[Sequence[float]] | None = None,
    estimator_memory: Any | None = None,
    last_incorporated_observation: float | None = None,
    measurement_timing: Mapping[str, Any] | None = None,
    random_stream_state: Any | None = None,
    exact_continuation_supported: bool = False,
    metadata: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Create a filtered-estimate product for a downstream mission phase.

    The product intentionally carries the filtered state that was available at
    ``epoch_s``.  A later smoother product is not accepted as a substitute.
    Every state and uncertainty field has explicit frame and ordering metadata;
    optional estimator, timing, and random-stream memory is marked unavailable
    instead of being silently replaced by a cold-start default.
    """

    normalized_order = tuple(str(name) for name in state_order)
    if not normalized_order or len(set(normalized_order)) != len(normalized_order):
        raise EstimateHandoffError("state_order must contain distinct non-empty names")
    if str(frame).strip().upper() != "ECI":
        raise EstimateHandoffError("filtered Earth estimates must use the canonical ECI frame")
    normalized_frame = "ECI"
    state_values = _estimate_array(state, name="state", shape=(len(normalized_order),))
    covariance_values = _estimate_covariance(covariance, len(normalized_order))
    names = tuple(str(name) for name in parameter_names)
    if any(not name.strip() for name in names) or len(set(names)) != len(names):
        raise EstimateHandoffError("parameter_names must contain distinct non-empty names")
    if parameter_correlations is None:
        correlation_values = None
    else:
        correlation_values = _estimate_array(
            parameter_correlations,
            name="parameter_correlations",
            shape=(len(names), len(names)),
        )
        if not np.allclose(correlation_values, np.asarray(correlation_values).T, rtol=0.0, atol=1.0e-12):
            raise EstimateHandoffError("parameter_correlations must be symmetric")
        if names and not np.allclose(np.diag(correlation_values), 1.0, rtol=0.0, atol=1.0e-12):
            raise EstimateHandoffError("parameter_correlations must have unit diagonal")
    if last_incorporated_observation is None:
        last_observation_field = state_field(
            None, units="s", frame="UTC elapsed", required=True, status="unavailable",
            source="estimator.ledger",
        )
    else:
        if isinstance(last_incorporated_observation, bool) or not isinstance(last_incorporated_observation, (int, float)):
            raise EstimateHandoffError("last_incorporated_observation must be a finite elapsed epoch")
        if not math.isfinite(float(last_incorporated_observation)):
            raise EstimateHandoffError("last_incorporated_observation must be a finite elapsed epoch")
        last_observation_field = state_field(
            float(last_incorporated_observation), units="s", frame="UTC elapsed", source="estimator.ledger",
        )
    timing_field = (
        state_field(
            dict(measurement_timing), units="s", frame="UTC", required=True, source="estimator.ledger",
        )
        if measurement_timing is not None
        else state_field(None, units="s", frame="UTC", required=True, status="unavailable", source="estimator.ledger")
    )
    memory_field = (
        state_field(estimator_memory, units="json", required=True, source="estimator.snapshot")
        if estimator_memory is not None
        else state_field(None, units="json", required=False, status="unavailable", source="estimator.snapshot")
    )
    random_field = (
        state_field(random_stream_state, units="json", required=True, source="measurement.rng")
        if random_stream_state is not None
        else state_field(None, units="json", required=False, status="unavailable", source="measurement.rng")
    )
    fields: dict[str, Any] = {
        "state": state_field(state_values, units="km|km/s", frame=normalized_frame, source="estimator.filtered"),
        "state_order": state_field(list(normalized_order), units="dimensionless", source="estimator.contract"),
        "covariance": state_field(
            covariance_values, units="(km|km/s)^2", frame=normalized_frame, source="estimator.filtered_covariance",
        ),
        "parameter_names": state_field(list(names), units="dimensionless", source="estimator.contract"),
        "parameter_correlations": (
            state_field(correlation_values, units="correlation", source="estimator.filtered_covariance")
            if correlation_values is not None
            else state_field(None, units="correlation", required=False, status="unavailable", source="estimator.filtered_covariance")
        ),
        "estimator_memory": memory_field,
        "last_incorporated_observation": last_observation_field,
        "measurement_timing": timing_field,
        "random_stream_state": random_field,
    }
    if exact_continuation_supported and any(fields[name]["status"] != "available" for name in (
        "estimator_memory", "last_incorporated_observation", "measurement_timing", "random_stream_state",
    )):
        raise EstimateHandoffError("exact continuation requires estimator memory, ledger timing, and random state")
    handoff_metadata = {
        "handoff_kind": FILTERED_ESTIMATE_KIND,
        "estimate_kind": "filtered",
        "frame": normalized_frame,
        "state_order": list(normalized_order),
        "parameter_names": list(names),
        "exact_continuation_supported": bool(exact_continuation_supported),
        **dict(metadata or {}),
    }
    return make_state_bundle(
        producer_id=producer_id,
        producer_sha256=producer_sha256,
        object_id=object_id,
        event_id=event_id,
        epoch_s=epoch_s,
        epoch_jd_utc=epoch_jd_utc,
        fields=fields,
        metadata=handoff_metadata,
    )


def validate_filtered_estimate_bundle(bundle: Mapping[str, Any]) -> dict[str, Any]:
    """Validate a filtered state product without changing or executing it."""

    try:
        checked = validate_state_bundle(bundle)
    except ContinuityError as exc:
        raise EstimateHandoffError(str(exc)) from exc
    if checked.get("metadata", {}).get("handoff_kind") != FILTERED_ESTIMATE_KIND:
        raise EstimateHandoffError("unsupported filtered-estimate handoff kind")
    fields = checked["fields"]
    required = ("state", "state_order", "covariance", "parameter_names", "last_incorporated_observation", "measurement_timing")
    missing = [name for name in required if not isinstance(fields.get(name), Mapping) or fields[name].get("status") != "available"]
    if missing:
        raise EstimateHandoffError(f"filtered-estimate fields unavailable: {sorted(missing)}")
    state_order = fields["state_order"]["value"]
    if tuple(state_order) != tuple(checked["metadata"].get("state_order", ())):
        raise EstimateHandoffError("filtered-estimate state ordering metadata mismatch")
    if fields["state"].get("frame") != "ECI" or fields["covariance"].get("frame") != "ECI":
        raise EstimateHandoffError("filtered-estimate state and covariance must both be ECI")
    _estimate_array(fields["state"]["value"], name="state", shape=(len(state_order),))
    _estimate_covariance(fields["covariance"]["value"], len(state_order))
    parameter_names = tuple(fields["parameter_names"]["value"])
    correlations = fields.get("parameter_correlations")
    if correlations is not None and correlations.get("status") == "available":
        _estimate_array(correlations["value"], name="parameter_correlations", shape=(len(parameter_names), len(parameter_names)))
    return checked


def consume_filtered_estimate_bundle(
    bundle: Mapping[str, Any],
    *,
    object_id: str | None = None,
    expected_frame: str = "ECI",
    target_state_order: Sequence[str] | None = None,
    continuation_mode: str = "new_estimator",
) -> dict[str, Any]:
    """Initialize a consumer from a filtered product with explicit loss accounting.

    Exact ordering is carried unchanged.  A smaller consumer state is allowed
    only as a named subset of the producer state; arbitrary transforms,
    reordered components, and missing required cross-covariance are blocked.
    The returned ``information_loss`` list is part of the evidence and prevents
    a reduced product from being described as an exact continuation.
    """

    checked = validate_filtered_estimate_bundle(bundle)
    if object_id is not None and checked["object_id"] != object_id:
        raise EstimateHandoffError("filtered-estimate object identity mismatch")
    if str(expected_frame).strip().upper() != checked["metadata"].get("frame"):
        raise EstimateHandoffError("filtered-estimate frame is incompatible with consumer")
    if continuation_mode not in {"new_estimator", "exact_continuation"}:
        raise EstimateHandoffError("continuation_mode must be new_estimator or exact_continuation")
    fields = checked["fields"]
    source_order = tuple(fields["state_order"]["value"])
    requested = source_order if target_state_order is None else tuple(str(name) for name in target_state_order)
    if not requested or len(set(requested)) != len(requested):
        raise EstimateHandoffError("target_state_order must contain distinct names")
    if any(name not in source_order for name in requested):
        raise EstimateHandoffError("consumer state ordering requests an unsupported mapping")
    if requested != source_order and continuation_mode == "exact_continuation":
        raise EstimateHandoffError("a reduced state cannot claim exact continuation")
    indices = [source_order.index(name) for name in requested]
    state = np.asarray(fields["state"]["value"], dtype=float)[indices]
    covariance = np.asarray(fields["covariance"]["value"], dtype=float)[np.ix_(indices, indices)]
    information_loss = [name for name in source_order if name not in requested]
    if continuation_mode == "exact_continuation":
        if not checked["metadata"].get("exact_continuation_supported", False):
            raise EstimateHandoffError("producer did not certify exact continuation")
        unavailable = [name for name in ("estimator_memory", "last_incorporated_observation", "measurement_timing", "random_stream_state")
                       if fields[name].get("status") != "available"]
        if unavailable:
            raise EstimateHandoffError(f"required exact-continuation state unavailable: {sorted(unavailable)}")
    return {
        "schema": FILTERED_ESTIMATE_KIND,
        "producer_bundle_sha256": checked["bundle_sha256"],
        "object_id": checked["object_id"],
        "epoch_s": checked["handoff"]["epoch_s"],
        "epoch_jd_utc": checked["handoff"]["epoch_jd_utc"],
        "frame": checked["metadata"]["frame"],
        "state_order": list(requested),
        "state": state.tolist(),
        "covariance": covariance.tolist(),
        "continuation_mode": continuation_mode,
        "information_loss": information_loss,
        "estimator_memory": deepcopy(fields["estimator_memory"].get("value")) if fields["estimator_memory"].get("status") == "available" else None,
        "last_incorporated_observation": deepcopy(fields["last_incorporated_observation"].get("value")),
        "measurement_timing": deepcopy(fields["measurement_timing"].get("value")),
        "random_stream_state": deepcopy(fields["random_stream_state"].get("value")) if fields["random_stream_state"].get("status") == "available" else None,
    }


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
    "EstimateHandoffError",
    "FILTERED_ESTIMATE_KIND",
    "FILTERED_ESTIMATE_STATE_ORDER",
    "state_field",
    "make_state_bundle",
    "validate_state_bundle",
    "negotiate_state",
    "compare_states",
    "make_filtered_estimate_bundle",
    "validate_filtered_estimate_bundle",
    "consume_filtered_estimate_bundle",
]
