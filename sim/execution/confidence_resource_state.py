"""Explicit resource-owner state capture and continuous split-run checks.

The mission-continuity contract in :mod:`sim.execution.confidence_continuity`
describes fields crossing a phase boundary.  This module is the execution
owner for the resource portion of that contract.  It deliberately delegates
resource evolution to ``SpacecraftResources.advance``; it does not duplicate
power, thermal, storage, or coupling physics.

``capture_resource_state`` stores the complete resource mapping, including
unknown fields added by a resource owner.  It also records the owner type,
thermal topology, and battery/storage capacities so a consumer cannot restore
a state into a silently different vehicle.  ``restore_resource_state``
validates that record before installing a deep copy on a ``StateTruth``.

``run_resource_owner_split`` is a small confidence harness.  It advances one
fresh owner across the whole interval and a second fresh owner through the
requested split times.  At every split it captures and restores the resource
state before proceeding.  The returned report compares every final resource
field and separately reconciles energy fields across the split boundaries.
The caller supplies the kinematic endpoint states (or a ``state_at``
function); only the resource owner is stepped here.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Callable, Mapping, Sequence
from copy import deepcopy
from dataclasses import dataclass
from typing import Any

import numpy as np

from sim.core.models import StateTruth

RESOURCE_STATE_SCHEMA = "oel.confidence.resource_state.v1"
RESOURCE_STATE_SCHEMA_VERSION = 1
_MISSING = object()
_DEFAULT_TOLERANCE = 1.0e-12
_SPARSE_RECORD_FIELDS = (
    "resource_loads",
    "resource_limits",
    "resource_activities",
    "resource_link_flows",
)


class ResourceStateError(ValueError):
    """A resource state cannot be captured, restored, or compared safely."""


@dataclass(frozen=True)
class ResourceStateSnapshot:
    """Immutable envelope around a captured resource state.

    ``state`` is copied when the snapshot is constructed and by
    :meth:`to_dict`; the envelope's digest is therefore independent of later
    mutation of a live ``StateTruth``.
    """

    schema: str
    schema_version: int
    owner: dict[str, Any]
    state: dict[str, Any]
    families: dict[str, list[str]]
    time_s: float
    object_id: str | None = None
    event_id: str | None = None
    sample_index: int | None = None
    bundle_sha256: str = ""

    def to_dict(self) -> dict[str, Any]:
        """Return a detached mapping suitable for a JSON evidence packet."""
        payload = {
            "schema": self.schema,
            "schema_version": self.schema_version,
            "owner": deepcopy(self.owner),
            "object_id": self.object_id,
            "event_id": self.event_id,
            "sample_index": self.sample_index,
            "time_s": self.time_s,
            "families": deepcopy(self.families),
            "state": deepcopy(self.state),
        }
        payload["bundle_sha256"] = self.bundle_sha256 or _digest(payload)
        return payload

    @classmethod
    def from_mapping(cls, snapshot: Mapping[str, Any]) -> ResourceStateSnapshot:
        """Build a detached snapshot after checking the envelope shape.

        Full owner compatibility and digest checks are performed by
        :func:`validate_resource_state_snapshot`, because those checks need an
        optional destination owner.
        """
        if not isinstance(snapshot, Mapping):
            raise ResourceStateError("resource state snapshot must be a mapping")
        try:
            return cls(
                schema=str(snapshot["schema"]),
                schema_version=int(snapshot["schema_version"]),
                owner=deepcopy(dict(snapshot["owner"])),
                state=deepcopy(dict(snapshot["state"])),
                families=deepcopy(dict(snapshot["families"])),
                time_s=float(snapshot["time_s"]),
                object_id=snapshot.get("object_id"),
                event_id=snapshot.get("event_id"),
                sample_index=(None if snapshot.get("sample_index") is None else int(snapshot["sample_index"])),
                bundle_sha256=str(snapshot.get("bundle_sha256", "")),
            )
        except (KeyError, TypeError, ValueError, OverflowError) as exc:
            raise ResourceStateError("malformed resource state snapshot") from exc


def _jsonable(value: Any) -> Any:
    """Convert NumPy scalars/arrays without changing the live state copy."""
    if isinstance(value, np.ndarray):
        return [_jsonable(item) for item in value.tolist()]
    if isinstance(value, np.generic):
        return _jsonable(value.item())
    if isinstance(value, Mapping):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_jsonable(item) for item in value]
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    raise ResourceStateError(f"resource state contains unsupported value type {type(value).__name__}")


def _check_finite(value: Any, path: str = "state") -> None:
    if isinstance(value, bool) or value is None or isinstance(value, str):
        return
    if isinstance(value, (int, float, np.integer, np.floating)):
        if not math.isfinite(float(value)):
            raise ResourceStateError(f"{path} contains a non-finite number")
        return
    if isinstance(value, np.ndarray):
        if not np.all(np.isfinite(value)):
            raise ResourceStateError(f"{path} contains a non-finite array value")
        for index, item in enumerate(value.tolist()):
            _check_finite(item, f"{path}[{index}]")
        return
    if isinstance(value, Mapping):
        for key, item in value.items():
            if not isinstance(key, str):
                raise ResourceStateError(f"{path} has a non-string key")
            _check_finite(item, f"{path}.{key}")
        return
    if isinstance(value, Sequence) and not isinstance(value, (bytes, bytearray)):
        for index, item in enumerate(value):
            _check_finite(item, f"{path}[{index}]")
        return
    raise ResourceStateError(f"{path} contains unsupported value type {type(value).__name__}")


def _digest(payload: Mapping[str, Any]) -> str:
    normalized = _jsonable(payload)
    encoded = json.dumps(normalized, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _payload(snapshot: Mapping[str, Any]) -> dict[str, Any]:
    payload = deepcopy(dict(snapshot))
    payload.pop("bundle_sha256", None)
    return payload


def _owner_type(owner: Any) -> str:
    cls = type(owner)
    return f"{cls.__module__}.{cls.__qualname__}"


def _safe_mapping(value: Any) -> Mapping[str, Any] | None:
    return value if isinstance(value, Mapping) else None


def _owner_contract(owner: Any) -> dict[str, Any]:
    """Describe compatibility-relevant identity without stepping the owner."""
    contract: dict[str, Any] = {"type": _owner_type(owner)}
    network = None
    try:
        network = getattr(owner, "network", None)
    except Exception:  # pragma: no cover - third-party owner property
        network = None
    node_ids: list[str] = []
    face_ids: list[str] = []
    if network is not None:
        node_index = getattr(network, "node_index_by_id", None)
        if isinstance(node_index, Mapping):
            node_ids = sorted(str(name) for name in node_index)
        if not node_ids:
            spec = _safe_mapping(getattr(network, "thermal_spec", None))
            if spec is not None:
                node_ids = sorted(
                    str(row["id"]) for row in spec.get("nodes", ()) if isinstance(row, Mapping) and "id" in row
                )
        face_map = getattr(network, "face_area_by_id", None)
        if isinstance(face_map, Mapping):
            face_ids = sorted(str(name) for name in face_map)
        if not face_ids:
            spec = _safe_mapping(getattr(network, "thermal_spec", None))
            if spec is not None:
                face_ids = sorted(
                    str(row["id"]) for row in spec.get("surfaces", ()) if isinstance(row, Mapping) and "id" in row
                )
    contract["thermal_node_ids"] = node_ids
    contract["thermal_face_ids"] = face_ids

    power = _safe_mapping(getattr(owner, "power", None))
    capacity = None if power is None else power.get("battery_capacity_wh")
    if capacity is not None:
        try:
            capacity = float(capacity)
        except (TypeError, ValueError) as exc:
            raise ResourceStateError("resource owner battery capacity is not numeric") from exc
        if not math.isfinite(capacity) or capacity <= 0.0:
            raise ResourceStateError("resource owner battery capacity must be positive and finite")
    contract["battery_capacity_wh"] = capacity

    storage: dict[str, Any] = {}
    for attribute in ("storage", "storage_model", "data_storage", "onboard_storage"):
        candidate = getattr(owner, attribute, None)
        if candidate is None:
            continue
        if isinstance(candidate, Mapping):
            storage[attribute] = deepcopy(dict(candidate))
        else:
            values = {}
            for name in ("capacity_bytes", "capacity_b", "capacity", "max_bytes", "max_data_bytes"):
                if hasattr(candidate, name):
                    values[name] = deepcopy(getattr(candidate, name))
            if values:
                storage[attribute] = values
    contract["storage"] = storage
    _check_finite(contract, "owner")
    return contract


def _state_mapping(state: Any) -> Mapping[str, Any]:
    if isinstance(state, Mapping):
        mapping = state
    else:
        mapping = getattr(state, "resource_state", None)
    if not isinstance(mapping, Mapping):
        raise ResourceStateError("resource state is unavailable; required fields cannot be defaulted")
    if any(not isinstance(key, str) for key in mapping):
        raise ResourceStateError("resource state keys must be strings")
    _check_finite(mapping)
    return mapping


def _families(state: Mapping[str, Any]) -> dict[str, list[str]]:
    keys = sorted(state)
    lower = {key: key.casefold() for key in keys}
    energy = [key for key in keys if "energy" in lower[key] or key.casefold() in {"battery_soc", "state_of_charge"}]
    thermal_nodes = [key for key in keys if key.startswith("thermal_node.") or key == "temperature_k"]
    thermal_faces = [key for key in keys if key.startswith("thermal_face.")]
    storage = [
        key
        for key in keys
        if any(marker in lower[key] for marker in ("storage", "data_bytes", "onboard_data", "buffer_bytes"))
    ]
    return {
        "all": keys,
        "energy": energy,
        "thermal_nodes": thermal_nodes,
        "thermal_faces": thermal_faces,
        "storage": storage,
    }


def capture_resource_state(
    owner: Any,
    state: StateTruth | Mapping[str, Any],
    *,
    object_id: str | None = None,
    event_id: str | None = None,
    sample_index: int | None = None,
    time_s: float | None = None,
) -> dict[str, Any]:
    """Capture the complete resource mapping and compatibility contract.

    ``state`` may be a ``StateTruth`` or the mapping itself.  No resource key
    is filtered: sparse records and owner-specific storage/controller fields
    are retained alongside battery and thermal state.
    """
    mapping = _state_mapping(state)
    if time_s is None:
        time_s = getattr(state, "t_s", mapping.get("time_s"))
    if not isinstance(time_s, (int, float, np.integer, np.floating)) or not math.isfinite(float(time_s)):
        raise ResourceStateError("resource state capture requires a finite time_s")
    for name, value in (("object_id", object_id), ("event_id", event_id)):
        if value is not None and (not isinstance(value, str) or not value.strip()):
            raise ResourceStateError(f"{name} must be a non-empty string when provided")
    if sample_index is not None and (
        isinstance(sample_index, bool) or int(sample_index) != sample_index or sample_index < 0
    ):
        raise ResourceStateError("sample_index must be a nonnegative integer")
    payload: dict[str, Any] = {
        "schema": RESOURCE_STATE_SCHEMA,
        "schema_version": RESOURCE_STATE_SCHEMA_VERSION,
        "owner": _owner_contract(owner),
        "object_id": object_id,
        "event_id": event_id,
        "sample_index": None if sample_index is None else int(sample_index),
        "time_s": float(time_s),
        "families": _families(mapping),
        "state": deepcopy(dict(mapping)),
    }
    _check_finite(payload)
    payload["bundle_sha256"] = _digest(payload)
    return payload


def _compare_owner_contract(saved: Mapping[str, Any], current: Mapping[str, Any]) -> None:
    if saved.get("type") != current.get("type"):
        raise ResourceStateError("resource owner implementation identity mismatch")
    for key in ("thermal_node_ids", "thermal_face_ids"):
        if list(saved.get(key, ())) != list(current.get(key, ())):
            raise ResourceStateError(f"resource owner {key} mismatch")
    saved_capacity = saved.get("battery_capacity_wh")
    current_capacity = current.get("battery_capacity_wh")
    if saved_capacity is None or current_capacity is None:
        if saved_capacity != current_capacity:
            raise ResourceStateError("resource owner battery capacity availability changed")
    elif not math.isclose(float(saved_capacity), float(current_capacity), rel_tol=0.0, abs_tol=1.0e-12):
        raise ResourceStateError("resource owner battery capacity mismatch")
    if saved.get("storage", {}) != current.get("storage", {}):
        raise ResourceStateError("resource owner storage contract mismatch")


def validate_resource_state_snapshot(
    snapshot: Mapping[str, Any],
    *,
    owner: Any | None = None,
    object_id: str | None = None,
    expected_time_s: float | None = None,
    required_keys: Sequence[str] = (),
) -> dict[str, Any]:
    """Validate a snapshot without changing it and return a detached copy."""
    if not isinstance(snapshot, Mapping):
        raise ResourceStateError("resource state snapshot must be a mapping")
    if (
        snapshot.get("schema") != RESOURCE_STATE_SCHEMA
        or snapshot.get("schema_version") != RESOURCE_STATE_SCHEMA_VERSION
    ):
        raise ResourceStateError("unsupported resource state snapshot schema")
    digest = snapshot.get("bundle_sha256")
    if not isinstance(digest, str) or digest != _digest(_payload(snapshot)):
        raise ResourceStateError("resource state snapshot digest mismatch")
    checked = deepcopy(dict(snapshot))
    mapping = checked.get("state")
    if not isinstance(mapping, Mapping):
        raise ResourceStateError("resource state snapshot has no state mapping")
    _state_mapping(mapping)
    if not isinstance(checked.get("owner"), Mapping):
        raise ResourceStateError("resource state snapshot has no owner contract")
    if not isinstance(checked.get("families"), Mapping):
        raise ResourceStateError("resource state snapshot has no field families")
    if object_id is not None and checked.get("object_id") != object_id:
        raise ResourceStateError("resource state object identity mismatch")
    snapshot_time = checked.get("time_s")
    if not isinstance(snapshot_time, (int, float)) or not math.isfinite(float(snapshot_time)):
        raise ResourceStateError("resource state snapshot time_s must be finite")
    if expected_time_s is not None and not math.isclose(
        float(snapshot_time),
        float(expected_time_s),
        rel_tol=0.0,
        abs_tol=max(math.ulp(float(snapshot_time)), math.ulp(float(expected_time_s))),
    ):
        raise ResourceStateError("resource state epoch mismatch")
    missing = sorted(set(required_keys) - set(mapping))
    if missing:
        raise ResourceStateError(f"resource state is missing required fields: {missing}")
    if owner is not None:
        _compare_owner_contract(checked["owner"], _owner_contract(owner))
        try:
            initial = owner.initial_state(float(snapshot_time))
        except (AttributeError, TypeError):
            initial = None
        if isinstance(initial, Mapping):
            missing_initial = sorted(set(initial) - set(mapping))
            if missing_initial:
                raise ResourceStateError(f"resource state is missing owner fields: {missing_initial}")
    return checked


def restore_resource_state(
    snapshot: Mapping[str, Any],
    target: StateTruth,
    *,
    owner: Any | None = None,
    object_id: str | None = None,
    strict_time: bool = True,
) -> StateTruth:
    """Validate and install a detached resource state on ``target``.

    Translational, attitude, mass, and clock fields on ``target`` are never
    replaced.  With ``strict_time=True`` the target must already be at the
    captured resource epoch, preventing an accidental stale handoff.
    """
    if not isinstance(target, StateTruth):
        raise ResourceStateError("resource state restore target must be a StateTruth")
    checked = validate_resource_state_snapshot(
        snapshot,
        owner=owner,
        object_id=object_id,
        expected_time_s=(target.t_s if strict_time else None),
    )
    target.resource_state = deepcopy(dict(checked["state"]))
    return target


def compare_resource_states(
    expected: Mapping[str, Any] | StateTruth,
    actual: Mapping[str, Any] | StateTruth,
    *,
    tolerances: Mapping[str, float] | None = None,
    default_tolerance: float = _DEFAULT_TOLERANCE,
) -> dict[str, Any]:
    """Compare every resource field, including nested ledgers and records."""
    left = dict(_state_mapping(expected))
    right = dict(_state_mapping(actual))
    if (
        not isinstance(default_tolerance, (int, float))
        or default_tolerance < 0
        or not math.isfinite(float(default_tolerance))
    ):
        raise ResourceStateError("default_tolerance must be finite and nonnegative")
    declared = dict(tolerances or {})
    for key, value in declared.items():
        if not isinstance(value, (int, float)) or value < 0 or not math.isfinite(float(value)):
            raise ResourceStateError(f"invalid tolerance for {key!r}")

    fields: dict[str, dict[str, Any]] = {}
    failures: list[str] = []

    def tolerance(path: str) -> float:
        leaf = path.rsplit(".", 1)[-1]
        return float(declared.get(path, declared.get(leaf, default_tolerance)))

    def visit(left_value: Any, right_value: Any, path: str) -> None:
        if left_value is _MISSING or right_value is _MISSING:
            status = "missing" if right_value is _MISSING else "extra"
            fields[path] = {"status": status}
            failures.append(path)
            return
        if isinstance(left_value, (bool, np.bool_)) or isinstance(right_value, (bool, np.bool_)):
            passed = bool(left_value) == bool(right_value) and type(left_value) is type(right_value)
            fields[path] = {"status": "passed" if passed else "failed", "tolerance": 0.0}
            if not passed:
                failures.append(path)
            return
        if isinstance(left_value, (int, float, np.integer, np.floating)) and isinstance(
            right_value, (int, float, np.integer, np.floating)
        ):
            diff = abs(float(left_value) - float(right_value))
            limit = tolerance(path)
            passed = diff <= limit
            fields[path] = {"status": "passed" if passed else "failed", "max_abs": diff, "tolerance": limit}
            if not passed:
                failures.append(path)
            return
        if isinstance(left_value, np.ndarray):
            left_value = left_value.tolist()
        if isinstance(right_value, np.ndarray):
            right_value = right_value.tolist()
        if isinstance(left_value, Mapping) and isinstance(right_value, Mapping):
            for key in sorted(set(left_value) | set(right_value), key=str):
                visit(
                    left_value.get(key, _MISSING), right_value.get(key, _MISSING), f"{path}.{key}" if path else str(key)
                )
            return
        if (
            isinstance(left_value, Sequence)
            and not isinstance(left_value, (str, bytes))
            and isinstance(right_value, Sequence)
            and not isinstance(right_value, (str, bytes))
        ):
            if len(left_value) != len(right_value):
                fields[path] = {
                    "status": "failed",
                    "reason": "length",
                    "expected": len(left_value),
                    "actual": len(right_value),
                }
                failures.append(path)
                return
            for index, (left_item, right_item) in enumerate(zip(left_value, right_value, strict=True)):
                visit(left_item, right_item, f"{path}[{index}]")
            return
        passed = left_value == right_value
        fields[path] = {"status": "passed" if passed else "failed", "tolerance": 0.0}
        if not passed:
            failures.append(path)

    visit(left, right, "")
    numeric_diffs = [row["max_abs"] for row in fields.values() if "max_abs" in row and math.isfinite(row["max_abs"])]
    return {
        "schema": RESOURCE_STATE_SCHEMA,
        "status": "passed" if not failures else "failed",
        "max_abs": max(numeric_diffs, default=0.0),
        "fields": fields,
        "failures": sorted(set(failures)),
    }


def advance_resource_owner(
    owner: Any,
    start: StateTruth,
    end: StateTruth,
    environment: Mapping[str, Any],
    dt_s: float | None = None,
    *,
    subdivide: bool = True,
    flow_at: Callable[..., Any] | None = None,
) -> StateTruth:
    """Advance one resource-owned interval using the native owner method."""
    if not isinstance(start, StateTruth) or not isinstance(end, StateTruth):
        raise ResourceStateError("resource owner intervals require StateTruth endpoints")
    _state_mapping(start)
    if dt_s is None:
        dt_s = float(end.t_s) - float(start.t_s)
    try:
        dt_s = float(dt_s)
    except (TypeError, ValueError) as exc:
        raise ResourceStateError("resource owner dt_s must be finite and positive") from exc
    if not math.isfinite(dt_s) or dt_s <= 0.0:
        raise ResourceStateError("resource owner dt_s must be finite and positive")
    span = float(end.t_s) - float(start.t_s)
    if not math.isclose(span, dt_s, rel_tol=0.0, abs_tol=max(math.ulp(float(start.t_s)), math.ulp(float(end.t_s)))):
        raise ResourceStateError("resource owner interval does not match endpoint times")
    start_copy = start.copy()
    end_copy = end.copy()
    try:
        result = owner.advance(
            start_copy, end_copy, dict(environment), dt_s, subdivide=bool(subdivide), flow_at=flow_at
        )
    except TypeError as exc:
        # The supported owner accepts both keywords.  Keep a clear failure if
        # a third-party owner silently exposes a different interface.
        raise ResourceStateError("resource owner must implement advance(..., subdivide=..., flow_at=...)") from exc
    if not isinstance(result, Mapping):
        raise ResourceStateError("resource owner advance must return a mapping")
    following = end.copy()
    following.resource_state = deepcopy(dict(result))
    return following


def _owner_factory(owner_or_factory: Any) -> Callable[[], Any]:
    if hasattr(owner_or_factory, "advance"):

        def clone() -> Any:
            try:
                return deepcopy(owner_or_factory)
            except Exception as exc:  # pragma: no cover - unusual plugin owner
                raise ResourceStateError("resource owner is not deepcopyable; provide an owner factory") from exc

        return clone
    if callable(owner_or_factory):
        return owner_or_factory
    raise ResourceStateError("resource owner must implement advance or be a factory")


def _state_at(
    start: StateTruth,
    end: StateTruth,
    time_s: float,
    state_at: Callable[[float], StateTruth] | Mapping[float, StateTruth] | None,
) -> StateTruth:
    if state_at is not None:
        if callable(state_at):
            state = state_at(float(time_s))
        else:
            state = next(
                (
                    value
                    for key, value in state_at.items()
                    if math.isclose(float(key), float(time_s), rel_tol=0.0, abs_tol=1.0e-12)
                ),
                None,
            )
        if not isinstance(state, StateTruth):
            raise ResourceStateError(f"state_at did not provide StateTruth at t={time_s:g}")
        if not math.isclose(
            float(state.t_s), float(time_s), rel_tol=0.0, abs_tol=max(math.ulp(float(time_s)), 1.0e-12)
        ):
            raise ResourceStateError("state_at returned a state at the wrong epoch")
        return state.copy()
    span = float(end.t_s) - float(start.t_s)
    fraction = (float(time_s) - float(start.t_s)) / span
    q0 = np.asarray(start.attitude_quat_bn, dtype=float)
    q1 = np.asarray(end.attitude_quat_bn, dtype=float)
    if float(np.dot(q0, q1)) < 0.0:
        q1 = -q1
    q = (1.0 - fraction) * q0 + fraction * q1
    norm = float(np.linalg.norm(q))
    if norm <= 0.0 or not math.isfinite(norm):
        raise ResourceStateError("cannot interpolate a zero attitude quaternion")
    return StateTruth(
        position_eci_km=(1.0 - fraction) * np.asarray(start.position_eci_km)
        + fraction * np.asarray(end.position_eci_km),
        velocity_eci_km_s=(1.0 - fraction) * np.asarray(start.velocity_eci_km_s)
        + fraction * np.asarray(end.velocity_eci_km_s),
        attitude_quat_bn=q / norm,
        angular_rate_body_rad_s=(1.0 - fraction) * np.asarray(start.angular_rate_body_rad_s)
        + fraction * np.asarray(end.angular_rate_body_rad_s),
        mass_kg=(1.0 - fraction) * float(start.mass_kg) + fraction * float(end.mass_kg),
        t_s=float(time_s),
        resource_state=deepcopy(start.resource_state),
    )


def _energy_reconciliation(
    initial: Mapping[str, Any],
    boundaries: Sequence[Mapping[str, Any]],
    final: Mapping[str, Any],
    *,
    tolerance: float,
) -> dict[str, Any]:
    keys = sorted(set(_families(initial)["energy"]) | set(_families(final)["energy"]))
    fields: dict[str, Any] = {}
    failures: list[str] = []
    for key in keys:
        start_value = initial.get(key, _MISSING)
        end_value = final.get(key, _MISSING)
        if not isinstance(start_value, (int, float, np.integer, np.floating)) or not isinstance(
            end_value, (int, float, np.integer, np.floating)
        ):
            fields[key] = {"status": "unavailable"}
            failures.append(key)
            continue
        values = [float(start_value)]
        for row in boundaries:
            value = row.get(key, _MISSING)
            if not isinstance(value, (int, float, np.integer, np.floating)):
                values = []
                break
            values.append(float(value))
        values.append(float(end_value))
        if not values:
            fields[key] = {"status": "unavailable"}
            failures.append(key)
            continue
        increments = [b - a for a, b in zip(values, values[1:])]
        total_delta = values[-1] - values[0]
        sum_delta = sum(increments)
        error = abs(total_delta - sum_delta)
        passed = error <= tolerance
        fields[key] = {
            "status": "passed" if passed else "failed",
            "initial": values[0],
            "final": values[-1],
            "increments": increments,
            "total_delta": total_delta,
            "sum_of_split_deltas": sum_delta,
            "closure_error": error,
            "tolerance": tolerance,
        }
        if not passed:
            failures.append(key)
    return {"status": "passed" if not failures else "failed", "fields": fields, "failures": sorted(failures)}


def run_resource_owner_split(
    owner_or_factory: Any,
    start: StateTruth,
    end: StateTruth,
    environment: Mapping[str, Any],
    split_times: Sequence[float] = (),
    *,
    state_at: Callable[[float], StateTruth] | Mapping[float, StateTruth] | None = None,
    object_id: str | None = None,
    subdivide: bool = True,
    flow_at: Callable[..., Any] | None = None,
    tolerances: Mapping[str, float] | None = None,
    energy_tolerance: float = 1.0e-10,
) -> dict[str, Any]:
    """Run and compare uninterrupted and explicitly restored split histories."""
    if not isinstance(start, StateTruth) or not isinstance(end, StateTruth):
        raise ResourceStateError("split parity requires StateTruth endpoints")
    if float(end.t_s) <= float(start.t_s):
        raise ResourceStateError("split parity requires an increasing interval")
    requested = []
    for value in split_times:
        try:
            value = float(value)
        except (TypeError, ValueError) as exc:
            raise ResourceStateError("split times must be finite numbers") from exc
        if not math.isfinite(value) or not float(start.t_s) < value < float(end.t_s):
            raise ResourceStateError("split times must lie strictly inside the owner interval")
        requested.append(value)
    if requested != sorted(set(requested)):
        raise ResourceStateError("split times must be strictly increasing and unique")
    if (
        not isinstance(energy_tolerance, (int, float))
        or energy_tolerance < 0
        or not math.isfinite(float(energy_tolerance))
    ):
        raise ResourceStateError("energy_tolerance must be finite and nonnegative")

    factory = _owner_factory(owner_or_factory)
    continuous_owner = factory()
    split_owner = factory()
    if not hasattr(continuous_owner, "advance") or not hasattr(split_owner, "advance"):
        raise ResourceStateError("resource owner factory must return an owner with advance")
    initial_snapshot = capture_resource_state(continuous_owner, start, object_id=object_id, event_id="split_start")
    continuous_start = start.copy()
    restore_resource_state(initial_snapshot, continuous_start, owner=continuous_owner, object_id=object_id)
    split_start = start.copy()
    restore_resource_state(initial_snapshot, split_start, owner=split_owner, object_id=object_id)

    continuous_end = advance_resource_owner(
        continuous_owner,
        continuous_start,
        end,
        environment,
        float(end.t_s) - float(start.t_s),
        subdivide=subdivide,
        flow_at=flow_at,
    )
    current = split_start
    boundary_states: list[dict[str, Any]] = []
    split_records: dict[str, list[dict[str, Any]]] = {name: [] for name in _SPARSE_RECORD_FIELDS}
    endpoints = list(requested) + [float(end.t_s)]
    for index, endpoint_time in enumerate(endpoints):
        endpoint = _state_at(start, end, endpoint_time, state_at)
        following = advance_resource_owner(
            split_owner,
            current,
            endpoint,
            environment,
            float(endpoint.t_s) - float(current.t_s),
            subdivide=subdivide,
            flow_at=flow_at,
        )
        # ``SpacecraftResources`` returns sparse evidence for the accepted
        # subintervals on each call.  A normal dynamics owner detaches those
        # rows into its run-level record store before the next call; retain
        # the same complete ledger here so final split parity compares the
        # full owner output rather than only the last segment's rows.
        for field in _SPARSE_RECORD_FIELDS:
            rows = following.resource_state.get(field, []) if following.resource_state is not None else []
            if isinstance(rows, list):
                split_records[field].extend(deepcopy(row) for row in rows if isinstance(row, Mapping))
        if index < len(requested):
            boundary_snapshot = capture_resource_state(
                split_owner,
                following,
                object_id=object_id,
                event_id=f"split_{index + 1}",
            )
            restored = endpoint.copy()
            restore_resource_state(boundary_snapshot, restored, owner=split_owner, object_id=object_id)
            boundary_compare = compare_resource_states(following, restored, tolerances=tolerances)
            boundary_states.append(
                {
                    "time_s": float(endpoint_time),
                    "snapshot": boundary_snapshot,
                    "restore_parity": boundary_compare,
                }
            )
            current = restored
        else:
            current = following

    if current.resource_state is None:  # pragma: no cover - advance validates this
        raise ResourceStateError("split owner produced no resource state")
    for field, rows in split_records.items():
        if rows:
            current.resource_state[field] = rows

    continuous_snapshot = capture_resource_state(
        continuous_owner,
        continuous_end,
        object_id=object_id,
        event_id="continuous_end",
    )
    split_snapshot = capture_resource_state(
        split_owner,
        current,
        object_id=object_id,
        event_id="split_end",
    )
    parity = compare_resource_states(
        continuous_snapshot["state"],
        split_snapshot["state"],
        tolerances=tolerances,
    )
    initial_state = initial_snapshot["state"]
    boundary_maps = [row["snapshot"]["state"] for row in boundary_states]
    energy = _energy_reconciliation(
        initial_state,
        boundary_maps,
        split_snapshot["state"],
        tolerance=float(energy_tolerance),
    )
    restore_failures = [row for row in boundary_states if row["restore_parity"]["status"] != "passed"]
    return {
        "schema": RESOURCE_STATE_SCHEMA,
        "schema_version": RESOURCE_STATE_SCHEMA_VERSION,
        "split_times": list(requested),
        "continuous": continuous_snapshot,
        "split": split_snapshot,
        "boundaries": boundary_states,
        "parity": parity,
        "energy_continuity": energy,
        "status": "passed"
        if parity["status"] == "passed" and energy["status"] == "passed" and not restore_failures
        else "failed",
    }


# Short aliases make the adapter easy to use beside confidence_continuity's
# similarly named state functions while retaining one documented owner.
capture_state = capture_resource_state
restore_state = restore_resource_state
validate_state = validate_resource_state_snapshot
compare_states = compare_resource_states
split_run_parity = run_resource_owner_split


__all__ = [
    "RESOURCE_STATE_SCHEMA",
    "RESOURCE_STATE_SCHEMA_VERSION",
    "ResourceStateError",
    "ResourceStateSnapshot",
    "capture_resource_state",
    "capture_state",
    "restore_resource_state",
    "restore_state",
    "validate_resource_state_snapshot",
    "validate_state",
    "compare_resource_states",
    "compare_states",
    "advance_resource_owner",
    "run_resource_owner_split",
    "split_run_parity",
]
