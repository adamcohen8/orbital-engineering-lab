"""Explicit software state for segmented engineering-confidence runs.

The physical state handoff in :mod:`confidence_continuity` is deliberately
small: it carries the state selected from a completed review row.  That is
not sufficient for a segmented run which has a stateful flight-software
stack.  Navigation filters, measurement random streams, and controller
release clocks all have memory which affects the next invocation.

This module owns the *software* half of that boundary.  It only accepts state
from an owner which exposes an explicit snapshot/restore contract (or one of
the three adapters below).  A new object with default state is therefore not
considered a continuation.  Missing, incompatible, and deliberate-reset
states remain visible in the record and required state fails closed.

The record is plain JSON-compatible data and is content bound.  It can be
embedded in a completed-run handoff, stored beside a phase receipt, or passed
as a flight-software runtime checkpoint.  The helper functions intentionally
do not change any native or flight-software implementation; they call the
existing deterministic owners.
"""

from __future__ import annotations

import base64
import dataclasses
import hashlib
import json
import math
from collections.abc import Mapping, MutableMapping, Sequence
from copy import deepcopy
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

import numpy as np

from sim.analysis.study_lifecycle import _semantic_sha256

SCHEMA = "oel.continuity.software_state.v1"
SCHEMA_VERSION = 1
COMPONENT_STATUSES = frozenset({"available", "unavailable", "incompatible", "reset"})
DISPOSITIONS = frozenset({"carry", "reset", "unavailable", "incompatible"})
COMPONENT_KINDS = frozenset(
    {
        "estimator",
        "navigation",
        "measurement_rng",
        "controller_clock",
        "flight_software_stack",
        "flight_software_runtime",
        "component",
    }
)


class SoftwareStateError(ValueError):
    """A segmented software-state handoff cannot satisfy its contract."""


class UnsupportedStateError(SoftwareStateError):
    """An owner has no explicit serialization/restore implementation."""


@dataclass(frozen=True, slots=True)
class SoftwareStateOwner:
    """Describe one deterministic owner crossing a phase boundary.

    ``owner`` is intentionally not serialized.  It is used only while making
    or restoring a record.  Supplying ``kind`` explicitly avoids guessing
    whether a generic object is an estimator, clock, or another owner.
    """

    owner: Any
    kind: str
    required: bool = True
    implementation: str | None = None
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        _required_text(self.kind, "owner kind")
        if self.kind not in COMPONENT_KINDS:
            raise SoftwareStateError(f"unsupported software-state owner kind {self.kind!r}")


# The shorter name is convenient for phase code and preserves a descriptive
# name for callers which want to distinguish this from a physical owner.
StateOwner = SoftwareStateOwner


def _required_text(value: Any, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise SoftwareStateError(f"{name} must be a non-empty string")
    return value


def _finite(value: Any, path: str = "value") -> None:
    """Check the JSON compatibility of an already normalized value."""

    if value is None or isinstance(value, (str, bool)):
        return
    if isinstance(value, (int, float)):
        if not math.isfinite(float(value)):
            raise SoftwareStateError(f"{path} contains a non-finite number")
        return
    if isinstance(value, Mapping):
        for key, item in value.items():
            if not isinstance(key, str):
                raise SoftwareStateError(f"{path} has a non-string key")
            _finite(item, f"{path}.{key}")
        return
    if isinstance(value, Sequence) and not isinstance(value, (bytes, bytearray)):
        for index, item in enumerate(value):
            _finite(item, f"{path}[{index}]")
        return
    raise SoftwareStateError(f"{path} is not JSON-compatible")


def _jsonable(value: Any, path: str = "value") -> Any:
    """Convert deterministic owner snapshots to finite JSON primitives.

    The public flight-software schema converter intentionally rejects numpy
    arrays and internal runtime objects.  Software owners such as numpy's RNG
    legitimately use numpy scalar values, so this local adapter handles those
    scalars and arrays while retaining the same finite-value and string-key
    guarantees.
    """

    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise SoftwareStateError(f"{path} contains a non-finite number")
        return value
    if isinstance(value, np.generic):
        return _jsonable(value.item(), path)
    if isinstance(value, np.ndarray):
        return [_jsonable(item, f"{path}[{index}]") for index, item in enumerate(value.tolist())]
    if isinstance(value, Enum):
        return _jsonable(value.value, path)
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return {
            item.name: _jsonable(getattr(value, item.name), f"{path}.{item.name}") for item in dataclasses.fields(value)
        }
    if isinstance(value, Mapping):
        result: dict[str, Any] = {}
        for key, item in value.items():
            if not isinstance(key, str):
                raise SoftwareStateError(f"{path} has a non-string key")
            result[key] = _jsonable(item, f"{path}.{key}")
        return result
    if isinstance(value, (tuple, list)):
        return [_jsonable(item, f"{path}[{index}]") for index, item in enumerate(value)]
    if isinstance(value, (bytes, bytearray)):
        return {"$bytes_base64": base64.b64encode(bytes(value)).decode("ascii")}
    raise SoftwareStateError(f"{path} contains unsupported state value {type(value).__name__}")


def _digest(value: Any) -> str:
    try:
        return _semantic_sha256(value)
    except Exception as exc:  # pragma: no cover - defensive wrapper
        raise SoftwareStateError(f"software state is not hashable JSON: {exc}") from exc


def _qualified_type(owner: Any) -> str:
    owner_type = type(owner)
    return f"{owner_type.__module__}.{owner_type.__qualname__}"


def _owner_identity(owner: Any) -> str:
    """Return a stable compatibility identity for one live owner."""

    explicit = getattr(owner, "implementation_id", None)
    if explicit is None:
        explicit = getattr(owner, "compatibility_id", None)
    if callable(explicit):
        explicit = explicit()
    if isinstance(explicit, str) and explicit.strip():
        return explicit

    identity = getattr(owner, "identity", None)
    if callable(identity):
        identity = identity()
    if identity is not None:
        try:
            return f"{_qualified_type(owner)}:{_digest(_jsonable(identity))}"
        except SoftwareStateError:
            pass
    return _qualified_type(owner)


def _snapshot_owner(owner: Any, *, name: str) -> Any:
    snapshot = getattr(owner, "snapshot_state", None)
    if callable(snapshot):
        return snapshot()
    snapshot = getattr(owner, "snapshot", None)
    if callable(snapshot):
        return snapshot()
    raise UnsupportedStateError(
        f"software-state owner {name!r} ({_qualified_type(owner)}) has no explicit snapshot_state/snapshot method"
    )


def _restore_owner(owner: Any, state: Any, *, name: str) -> None:
    restore = getattr(owner, "restore_state", None)
    if callable(restore):
        restore(deepcopy(state))
        return
    restore = getattr(owner, "restore", None)
    if callable(restore):
        restore(deepcopy(state))
        return
    if isinstance(owner, MutableMapping) and isinstance(state, Mapping):
        owner.clear()
        owner.update(deepcopy(dict(state)))
        return
    raise UnsupportedStateError(
        f"software-state owner {name!r} ({_qualified_type(owner)}) has no explicit restore_state/restore method"
    )


def _validate_kind(kind: Any) -> str:
    kind = _required_text(kind, "component kind")
    if kind not in COMPONENT_KINDS:
        raise SoftwareStateError(f"unsupported software-state component kind {kind!r}")
    return kind


def _component_record(
    *,
    name: str,
    kind: str,
    state: Any = None,
    status: str = "available",
    required: bool = True,
    implementation: str | None = None,
    reason: str | None = None,
    metadata: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    _required_text(name, "component name")
    kind = _validate_kind(kind)
    if status not in COMPONENT_STATUSES:
        raise SoftwareStateError(f"component {name!r} has unsupported status {status!r}")
    if status == "available":
        normalized = _jsonable(state, f"components.{name}.state")
        if implementation is None:
            raise SoftwareStateError(f"available component {name!r} requires implementation identity")
    else:
        normalized = None
        if not isinstance(reason, str) or not reason.strip():
            raise SoftwareStateError(f"component {name!r} status {status!r} requires a reason")
    if implementation is not None:
        implementation = _required_text(implementation, f"components.{name}.implementation")
    row: dict[str, Any] = {
        "kind": kind,
        "status": status,
        "required": bool(required),
        "implementation": implementation,
        "state": normalized,
        "metadata": _jsonable(dict(metadata or {}), f"components.{name}.metadata"),
    }
    if status == "available":
        row["state_sha256"] = _digest(normalized)
    else:
        row["reason"] = _required_text(reason, f"components.{name}.reason")
    return row


def unavailable_component(
    name: str,
    *,
    kind: str,
    reason: str,
    required: bool = True,
    implementation: str | None = None,
    metadata: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Create an explicit unavailable component; no default state is implied."""

    return _component_record(
        name=name,
        kind=kind,
        status="unavailable",
        required=required,
        implementation=implementation,
        reason=reason,
        metadata=metadata,
    )


def incompatible_component(
    name: str,
    *,
    kind: str,
    reason: str,
    required: bool = True,
    implementation: str | None = None,
    metadata: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Create an explicit incompatible component."""

    return _component_record(
        name=name,
        kind=kind,
        status="incompatible",
        required=required,
        implementation=implementation,
        reason=reason,
        metadata=metadata,
    )


def reset_component(
    name: str,
    *,
    kind: str,
    reason: str,
    required: bool = True,
    implementation: str | None = None,
    metadata: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Create an explicit deliberate-reset component.

    A reset is useful when a physical separation or mission mode intentionally
    starts a new owner.  It cannot substantiate a continuous-history claim
    when the component is required.
    """

    return _component_record(
        name=name,
        kind=kind,
        status="reset",
        required=required,
        implementation=implementation,
        reason=reason,
        metadata=metadata,
    )


def capture_component(
    name: str,
    owner: Any,
    *,
    kind: str,
    required: bool = True,
    implementation: str | None = None,
    metadata: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Snapshot one owner through an explicit deterministic interface."""

    kind = _validate_kind(kind)
    if kind == "measurement_rng":
        return capture_measurement_rng_state(
            owner,
            name=name,
            required=required,
            implementation=implementation,
            metadata=metadata,
        )
    if kind == "controller_clock":
        return capture_controller_clock_state(
            owner,
            name=name,
            required=required,
            implementation=implementation,
            metadata=metadata,
        )
    if kind == "flight_software_runtime":
        return capture_runtime_checkpoint(
            owner,
            name=name,
            required=required,
            implementation=implementation,
            metadata=metadata,
        )
    snapshot = _snapshot_owner(owner, name=name)
    return _component_record(
        name=name,
        kind=kind,
        state=snapshot,
        required=required,
        implementation=implementation or _owner_identity(owner),
        metadata=metadata,
    )


def capture_estimator_state(
    estimator: Any,
    *,
    name: str = "estimator",
    required: bool = True,
    implementation: str | None = None,
    metadata: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Capture an estimator with an explicit ``snapshot_state`` contract."""

    return capture_component(
        name,
        estimator,
        kind="estimator",
        required=required,
        implementation=implementation,
        metadata=metadata,
    )


def _rng_identity(rng: Any) -> str:
    bit_generator = getattr(rng, "bit_generator", None)
    if bit_generator is None:
        raise UnsupportedStateError("measurement RNG must expose numpy Generator.bit_generator")
    return f"{type(bit_generator).__module__}.{type(bit_generator).__qualname__}"


def capture_measurement_rng_state(
    rng: Any,
    *,
    name: str = "measurement_rng",
    required: bool = True,
    implementation: str | None = None,
    metadata: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Capture a measurement random stream, including its bit-generator state."""

    bit_generator = getattr(rng, "bit_generator", None)
    if bit_generator is None or not hasattr(bit_generator, "state"):
        raise UnsupportedStateError(f"measurement RNG {name!r} must expose a numpy Generator bit_generator state")
    state = {
        "bit_generator": _rng_identity(rng),
        "state": _jsonable(bit_generator.state, f"components.{name}.state"),
    }
    return _component_record(
        name=name,
        kind="measurement_rng",
        state=state,
        required=required,
        implementation=implementation or _rng_identity(rng),
        metadata=metadata,
    )


def _clock_payload(clock: Any, *, name: str) -> Any:
    if isinstance(clock, Mapping):
        return deepcopy(dict(clock))
    snapshot = getattr(clock, "snapshot_state", None)
    if callable(snapshot):
        return snapshot()
    snapshot = getattr(clock, "snapshot", None)
    if callable(snapshot):
        return snapshot()
    raise UnsupportedStateError(f"controller clock {name!r} must be a mapping or expose snapshot_state/snapshot")


def _validate_clock_payload(payload: Any, *, name: str) -> dict[str, Any]:
    if not isinstance(payload, Mapping):
        raise SoftwareStateError(f"controller clock {name!r} state must be a mapping")
    state = _jsonable(dict(payload), f"components.{name}.state")
    if not isinstance(state, dict):  # pragma: no cover - guarded above
        raise SoftwareStateError(f"controller clock {name!r} state must be a mapping")
    if "clock_id" not in state or not isinstance(state["clock_id"], str) or not state["clock_id"].strip():
        raise SoftwareStateError(f"controller clock {name!r} requires a non-empty clock_id")
    period = state.get("tick_period_ns")
    if isinstance(period, bool) or not isinstance(period, int) or period <= 0:
        raise SoftwareStateError(f"controller clock {name!r} requires positive integer tick_period_ns")
    for key in (
        "ticks",
        "reset_counter",
        "last_release_ns",
        "next_release_ns",
        "phase_elapsed_ns",
        "invocation_id",
        "last_invocation_ns",
    ):
        if (
            key in state
            and state[key] is not None
            and (isinstance(state[key], bool) or not isinstance(state[key], int))
        ):
            raise SoftwareStateError(f"controller clock {name!r}.{key} must be an integer or null")
    return state


def capture_controller_clock_state(
    clock: Any,
    *,
    name: str = "controller_clock",
    required: bool = True,
    implementation: str | None = None,
    metadata: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Capture controller release timing and its clock domain explicitly."""

    state = _validate_clock_payload(_clock_payload(clock, name=name), name=name)
    return _component_record(
        name=name,
        kind="controller_clock",
        state=state,
        required=required,
        implementation=implementation or _owner_identity(clock),
        metadata=metadata,
    )


def _runtime_identity(runtime: Any) -> tuple[Any, str]:
    stack = getattr(runtime, "stack", None)
    if stack is None:
        raise UnsupportedStateError("flight-software runtime must expose stack")
    identity = getattr(stack, "identity", None)
    if callable(identity):
        identity = identity()
    implementation_hash = getattr(identity, "implementation_hash", None)
    if not isinstance(implementation_hash, str) or not implementation_hash:
        raise UnsupportedStateError("flight-software runtime stack has no implementation identity")
    return identity, implementation_hash


def capture_runtime_checkpoint(
    runtime: Any,
    *,
    run_time_ns: int | None = None,
    name: str = "flight_software",
    required: bool = True,
    implementation: str | None = None,
    metadata: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Capture the existing runtime's stack, counters, queues, hardware, and RNG.

    ``SatelliteFlightSoftwareRuntime`` already owns this complete checkpoint
    contract internally.  This adapter packages the accepted constructor
    payload without duplicating or reimplementing that state machine.
    """

    identity, implementation_hash = _runtime_identity(runtime)
    checkpointable = getattr(identity, "checkpointable", False)
    if not checkpointable:
        raise UnsupportedStateError("flight-software runtime stack is not checkpointable")
    if run_time_ns is None:
        last_invocation = getattr(runtime, "_last_invocation_ns", None)
        run_time_ns = 0 if last_invocation is None else int(last_invocation)
    if isinstance(run_time_ns, bool) or not isinstance(run_time_ns, int) or run_time_ns < 0:
        raise SoftwareStateError("run_time_ns must be a nonnegative integer")
    tick_period_ns = getattr(runtime, "tick_period_ns", None)
    if isinstance(tick_period_ns, int) and tick_period_ns > 0 and run_time_ns % tick_period_ns:
        raise SoftwareStateError("run_time_ns must align with the runtime onboard clock quantum")
    snapshot_fn = getattr(getattr(runtime, "stack", None), "snapshot", None)
    runtime_state_fn = getattr(runtime, "_runtime_state", None)
    if not callable(snapshot_fn) or not callable(runtime_state_fn):
        raise UnsupportedStateError("flight-software runtime does not expose its deterministic checkpoint owners")
    snapshot = snapshot_fn()
    try:
        from sim.flight_software.schemas import to_primitive

        snapshot_primitive = to_primitive(snapshot)
    except Exception as exc:
        raise SoftwareStateError(f"flight-software stack snapshot is not serializable: {exc}") from exc
    runtime_state = _jsonable(runtime_state_fn(run_time_ns=int(run_time_ns)), "runtime_state")
    state_bytes = json.dumps(
        runtime_state,
        allow_nan=False,
        ensure_ascii=False,
        separators=(",", ":"),
        sort_keys=True,
    ).encode("utf-8")
    checkpoint = {
        "checkpoint_schema": "oel.satellite_runtime_checkpoint.v1",
        "fsw_snapshot": snapshot_primitive,
        "runtime_state_bytes_base64": base64.b64encode(state_bytes).decode("ascii"),
        "runtime_state_hash_sha256": hashlib.sha256(state_bytes).hexdigest(),
        "implementation_hash": implementation_hash,
    }
    return _component_record(
        name=name,
        kind="flight_software_runtime",
        state=checkpoint,
        required=required,
        implementation=implementation or implementation_hash,
        metadata={"runtime_state_schema": "oel.satellite_runtime_state.v1", **dict(metadata or {})},
    )


def _record_payload(record: Mapping[str, Any]) -> dict[str, Any]:
    payload = deepcopy(dict(record))
    payload.pop("state_sha256", None)
    return payload


def make_software_state(
    *,
    producer_id: str,
    producer_sha256: str,
    object_id: str,
    event_id: str,
    epoch_s: float,
    epoch_jd_utc: float,
    components: Mapping[str, Mapping[str, Any]],
    sample_index: int | None = None,
    clock: Mapping[str, Any] | None = None,
    metadata: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Create a versioned, content-bound software-state record."""

    for name, value in (
        ("producer_id", producer_id),
        ("producer_sha256", producer_sha256),
        ("object_id", object_id),
        ("event_id", event_id),
    ):
        _required_text(value, name)
    for name, value in (("epoch_s", epoch_s), ("epoch_jd_utc", epoch_jd_utc)):
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
            raise SoftwareStateError(f"{name} must be finite")
    if sample_index is not None and (
        isinstance(sample_index, bool) or not isinstance(sample_index, int) or sample_index < 0
    ):
        raise SoftwareStateError("sample_index must be a nonnegative integer or null")
    if not isinstance(components, Mapping) or not components:
        raise SoftwareStateError("components must be a non-empty mapping")
    copied: dict[str, Any] = {}
    for name, spec in sorted(components.items()):
        _required_text(name, "component name")
        if not isinstance(spec, Mapping):
            raise SoftwareStateError(f"component {name!r} must be a mapping")
        copied[name] = deepcopy(dict(spec))
    record = {
        "schema": SCHEMA,
        "schema_version": SCHEMA_VERSION,
        "producer_id": producer_id,
        "producer_sha256": producer_sha256,
        "object_id": object_id,
        "handoff": {
            "event_id": event_id,
            "sample_index": sample_index,
            "epoch_s": float(epoch_s),
            "epoch_jd_utc": float(epoch_jd_utc),
        },
        "clock": None if clock is None else _jsonable(dict(clock), "clock"),
        "components": copied,
        "metadata": _jsonable(dict(metadata or {}), "metadata"),
    }
    _validate_record_shape(record)
    record["state_sha256"] = _digest(record)
    return record


def capture_software_state(
    *,
    producer_id: str,
    producer_sha256: str,
    object_id: str,
    event_id: str,
    epoch_s: float,
    epoch_jd_utc: float,
    owners: Mapping[str, SoftwareStateOwner | Any],
    sample_index: int | None = None,
    clock: Mapping[str, Any] | None = None,
    metadata: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Capture a set of owners and create one segmented-run state record.

    Bare owners are accepted for convenience, but their kind is inferred only
    from a small, explicit name convention.  Production phase code should use
    :class:`SoftwareStateOwner` so a state family can never be misclassified.
    """

    captured: dict[str, Any] = {}
    for name, descriptor in sorted(owners.items()):
        if isinstance(descriptor, SoftwareStateOwner):
            captured[name] = capture_component(
                name,
                descriptor.owner,
                kind=descriptor.kind,
                required=descriptor.required,
                implementation=descriptor.implementation,
                metadata=descriptor.metadata,
            )
            continue
        kind = _infer_kind(name)
        captured[name] = capture_component(name, descriptor, kind=kind)
    return make_software_state(
        producer_id=producer_id,
        producer_sha256=producer_sha256,
        object_id=object_id,
        event_id=event_id,
        epoch_s=epoch_s,
        epoch_jd_utc=epoch_jd_utc,
        components=captured,
        sample_index=sample_index,
        clock=clock,
        metadata=metadata,
    )


def _infer_kind(name: str) -> str:
    normalized = name.lower()
    if "rng" in normalized or "random" in normalized:
        return "measurement_rng"
    if "clock" in normalized or "timing" in normalized:
        return "controller_clock"
    if "estimator" in normalized or "filter" in normalized or "navigation" in normalized:
        return "estimator"
    raise SoftwareStateError(f"owner {name!r} needs an explicit SoftwareStateOwner kind; generic state is not guessed")


def _validate_component(name: str, component: Mapping[str, Any]) -> None:
    _required_text(name, "component name")
    _validate_kind(component.get("kind"))
    status = component.get("status")
    if status not in COMPONENT_STATUSES:
        raise SoftwareStateError(f"component {name!r} has unsupported status {status!r}")
    if not isinstance(component.get("required"), bool):
        raise SoftwareStateError(f"component {name!r}.required must be boolean")
    implementation = component.get("implementation")
    if implementation is not None:
        _required_text(implementation, f"component {name!r}.implementation")
    if status == "available":
        if implementation is None:
            raise SoftwareStateError(f"available component {name!r} lacks implementation identity")
        if "state" not in component or "state_sha256" not in component:
            raise SoftwareStateError(f"available component {name!r} lacks state or state digest")
        normalized = _jsonable(component["state"], f"components.{name}.state")
        if normalized != component["state"]:
            raise SoftwareStateError(f"component {name!r}.state is not canonical JSON")
        if component["state_sha256"] != _digest(component["state"]):
            raise SoftwareStateError(f"component {name!r} state digest mismatch")
    else:
        if component.get("state") is not None:
            raise SoftwareStateError(f"component {name!r} status {status!r} cannot carry state")
        if not isinstance(component.get("reason"), str) or not component["reason"].strip():
            raise SoftwareStateError(f"component {name!r} status {status!r} requires reason")
    _finite(component.get("metadata", {}), f"components.{name}.metadata")


def _validate_record_shape(record: Mapping[str, Any]) -> None:
    if record.get("schema") != SCHEMA or record.get("schema_version") != SCHEMA_VERSION:
        raise SoftwareStateError("unsupported software-state schema")
    for name in ("producer_id", "producer_sha256", "object_id"):
        _required_text(record.get(name), name)
    handoff = record.get("handoff")
    if not isinstance(handoff, Mapping):
        raise SoftwareStateError("software state lacks handoff metadata")
    _required_text(handoff.get("event_id"), "handoff.event_id")
    for name in ("epoch_s", "epoch_jd_utc"):
        value = handoff.get(name)
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
            raise SoftwareStateError(f"handoff.{name} must be finite")
    sample = handoff.get("sample_index")
    if sample is not None and (isinstance(sample, bool) or not isinstance(sample, int) or sample < 0):
        raise SoftwareStateError("handoff.sample_index must be a nonnegative integer or null")
    components = record.get("components")
    if not isinstance(components, Mapping) or not components:
        raise SoftwareStateError("software state lacks components")
    for name, component in components.items():
        if not isinstance(name, str) or not isinstance(component, Mapping):
            raise SoftwareStateError("software state components must be string-keyed mappings")
        _validate_component(name, component)
    _finite(record.get("clock"), "clock")
    _finite(record.get("metadata", {}), "metadata")


def validate_software_state(
    record: Mapping[str, Any],
    *,
    required_components: Sequence[str] = (),
    object_id: str | None = None,
    event_id: str | None = None,
    epoch_s: float | None = None,
    epoch_jd_utc: float | None = None,
    sample_index: int | None = None,
) -> dict[str, Any]:
    """Validate digest, identity, boundary sample, and required availability."""

    if not isinstance(record, Mapping):
        raise SoftwareStateError("software state must be a mapping")
    if record.get("state_sha256") != _digest(_record_payload(record)):
        raise SoftwareStateError("software state digest mismatch")
    _validate_record_shape(record)
    if object_id is not None and record.get("object_id") != object_id:
        raise SoftwareStateError("software state object identity mismatch")
    handoff = record["handoff"]
    if event_id is not None and handoff.get("event_id") != event_id:
        raise SoftwareStateError("software state event identity mismatch")
    if epoch_s is not None and float(handoff["epoch_s"]) != float(epoch_s):
        raise SoftwareStateError("software state epoch_s mismatch")
    if epoch_jd_utc is not None and float(handoff["epoch_jd_utc"]) != float(epoch_jd_utc):
        raise SoftwareStateError("software state UTC epoch mismatch")
    if sample_index is not None and handoff.get("sample_index") != sample_index:
        raise SoftwareStateError("software state sample-index mismatch")
    missing = [
        name
        for name in required_components
        if name not in record["components"] or record["components"][name].get("status") != "available"
    ]
    if missing:
        raise SoftwareStateError(f"required software state unavailable: {sorted(missing)}")
    return deepcopy(dict(record))


def negotiate_software_state(
    record: Mapping[str, Any],
    requirements: Mapping[str, Mapping[str, Any]],
    *,
    object_id: str | None = None,
) -> dict[str, Any]:
    """Resolve consumer requirements into explicit carry/reset/block decisions."""

    checked = validate_software_state(record, object_id=object_id)
    components = checked["components"]
    decisions: dict[str, Any] = {}
    blockers: list[str] = []
    for name, requirement in sorted(requirements.items()):
        if not isinstance(requirement, Mapping):
            raise SoftwareStateError(f"requirement {name!r} must be a mapping")
        required = bool(requirement.get("required", True))
        if requirement.get("disposition") == "reset":
            reason = requirement.get("reason")
            if not isinstance(reason, str) or not reason.strip():
                raise SoftwareStateError(f"reset requirement {name!r} needs a reason")
            decisions[name] = {"disposition": "reset", "required": required, "reason": reason}
            continue
        component = components.get(name)
        if not isinstance(component, Mapping):
            decisions[name] = {"disposition": "unavailable", "required": required}
            if required:
                blockers.append(name)
            continue
        status = component.get("status")
        if status != "available":
            disposition = "unavailable" if status == "unavailable" else "incompatible"
            if status == "reset":
                disposition = "reset"
            decisions[name] = {"disposition": disposition, "required": required, "reason": component.get("reason")}
            if required:
                blockers.append(name)
            continue
        expected_kind = requirement.get("kind")
        expected_implementation = requirement.get("implementation")
        if expected_kind is not None and component.get("kind") != expected_kind:
            decisions[name] = {"disposition": "incompatible", "required": required, "reason": "kind"}
            if required:
                blockers.append(name)
            continue
        if expected_implementation is not None and component.get("implementation") != expected_implementation:
            decisions[name] = {
                "disposition": "incompatible",
                "required": required,
                "reason": "implementation",
            }
            if required:
                blockers.append(name)
            continue
        decisions[name] = {
            "disposition": "carry",
            "required": required,
            "kind": component["kind"],
            "implementation": component["implementation"],
            "state": deepcopy(component["state"]),
        }
    return {
        "schema": SCHEMA,
        "producer_sha256": checked["state_sha256"],
        "object_id": checked["object_id"],
        "decisions": decisions,
        "blockers": sorted(blockers),
        "status": "incompatible" if blockers else "compatible",
        "decision_sha256": _digest({"decisions": decisions, "blockers": sorted(blockers)}),
    }


def _owner_descriptor(
    value: SoftwareStateOwner | Any, name: str, component: Mapping[str, Any]
) -> tuple[Any, str | None]:
    if isinstance(value, SoftwareStateOwner):
        return value.owner, value.implementation
    return value, None


def _current_implementation(owner: Any, component: Mapping[str, Any]) -> str:
    kind = component["kind"]
    if kind == "measurement_rng":
        return _rng_identity(owner)
    if kind == "flight_software_runtime":
        _identity, implementation = _runtime_identity(owner)
        return implementation
    return _owner_identity(owner)


def restore_runtime_checkpoint(runtime: Any, checkpoint: Mapping[str, Any]) -> None:
    """Restore a runtime checkpoint through its existing deterministic owner."""

    decoder = getattr(runtime, "_decode_initial_checkpoint", None)
    validator = getattr(runtime, "_validate_checkpoint_identity_before_restore", None)
    restore_state = getattr(runtime, "_restore_runtime_state", None)
    if not callable(decoder) or not callable(validator) or not callable(restore_state):
        raise UnsupportedStateError("flight-software runtime does not expose checkpoint restoration")
    snapshot, state, implementation_hash = decoder(checkpoint)
    if snapshot is None:
        raise SoftwareStateError("flight-software checkpoint has no snapshot")
    runtime._clock_offset_ns = int(state["checkpoint_time_ns"])
    validator(snapshot, state, implementation_hash)
    runtime.stack.restore(snapshot)
    restore_state(state)


def _restore_component(owner: Any, component: Mapping[str, Any], *, name: str) -> None:
    kind = component["kind"]
    state = component["state"]
    if kind == "measurement_rng":
        bit_generator = getattr(owner, "bit_generator", None)
        if bit_generator is None:
            raise UnsupportedStateError(f"measurement RNG {name!r} has no bit_generator")
        expected = state.get("bit_generator") if isinstance(state, Mapping) else None
        actual = _rng_identity(owner)
        if expected != actual:
            raise SoftwareStateError(f"measurement RNG {name!r} bit-generator identity is incompatible")
        bit_generator.state = deepcopy(state["state"])
        return
    if kind == "flight_software_runtime":
        restore_runtime_checkpoint(owner, state)
        return
    if kind == "controller_clock":
        _validate_clock_payload(state, name=name)
    _restore_owner(owner, state, name=name)


def restore_software_state(
    record: Mapping[str, Any],
    owners: Mapping[str, SoftwareStateOwner | Any],
    *,
    object_id: str | None = None,
    required_components: Sequence[str] = (),
) -> dict[str, Any]:
    """Restore required components in deterministic name order.

    All identity and availability checks happen before the first owner is
    mutated.  This prevents a missing or incompatible later component from
    silently producing a partially restored continuation.
    """

    checked = validate_software_state(
        record,
        object_id=object_id,
        required_components=required_components,
    )
    components = checked["components"]
    required = set(required_components) | {
        name for name, component in components.items() if component.get("required", True)
    }
    plan: list[tuple[str, Any, Mapping[str, Any]]] = []
    outcomes: dict[str, Any] = {}
    for name in sorted(components):
        component = components[name]
        status = component["status"]
        owner_spec = owners.get(name)
        if status != "available":
            if name in required:
                raise SoftwareStateError(
                    f"required software component {name!r} is {status}: {component.get('reason', '')}"
                )
            outcomes[name] = {"disposition": status, "restored": False, "reason": component.get("reason")}
            continue
        if owner_spec is None:
            if name in required:
                raise SoftwareStateError(f"required software component {name!r} has no consumer owner")
            outcomes[name] = {"disposition": "unavailable", "restored": False, "reason": "consumer_owner_missing"}
            continue
        owner, declared_implementation = _owner_descriptor(owner_spec, name, component)
        actual_implementation = declared_implementation or _current_implementation(owner, component)
        if actual_implementation != component["implementation"]:
            raise SoftwareStateError(
                f"software component {name!r} implementation is incompatible: "
                f"expected {component['implementation']!r}, got {actual_implementation!r}"
            )
        # A restore hook is checked before any owner is mutated.  The actual
        # call may still reject malformed state, which is propagated.
        if component["kind"] == "measurement_rng":
            if getattr(owner, "bit_generator", None) is None:
                raise UnsupportedStateError(f"measurement RNG {name!r} has no bit_generator")
        elif component["kind"] == "flight_software_runtime":
            if not all(
                callable(getattr(owner, attr, None))
                for attr in (
                    "_decode_initial_checkpoint",
                    "_validate_checkpoint_identity_before_restore",
                    "_restore_runtime_state",
                )
            ):
                raise UnsupportedStateError(f"flight-software runtime {name!r} lacks checkpoint owners")
        elif not any(callable(getattr(owner, attr, None)) for attr in ("restore_state", "restore")) and not isinstance(
            owner, MutableMapping
        ):
            raise UnsupportedStateError(f"software component {name!r} has no explicit restore owner")
        plan.append((name, owner, component))

    for name, owner, component in plan:
        _restore_component(owner, component, name=name)
        outcomes[name] = {
            "disposition": "carry",
            "restored": True,
            "kind": component["kind"],
            "implementation": component["implementation"],
        }
    return {
        "schema": SCHEMA,
        "state_sha256": checked["state_sha256"],
        "status": "restored",
        "components": outcomes,
    }


def _differences(left: Any, right: Any) -> list[float]:
    if isinstance(left, bool) or isinstance(right, bool):
        return [0.0 if left == right else math.inf]
    if isinstance(left, (int, float)) and isinstance(right, (int, float)):
        return [abs(float(left) - float(right))]
    if isinstance(left, Mapping) and isinstance(right, Mapping):
        keys = set(left) | set(right)
        missing = object()
        return [
            difference for key in keys for difference in _differences(left.get(key, missing), right.get(key, missing))
        ]
    if isinstance(left, Sequence) and isinstance(right, Sequence) and not isinstance(left, (str, bytes)):
        if len(left) != len(right):
            return [math.inf]
        return [difference for a, b in zip(left, right, strict=True) for difference in _differences(a, b)]
    return [0.0 if left == right else math.inf]


def compare_software_states(
    expected: Mapping[str, Any],
    actual: Mapping[str, Any],
    tolerances: Mapping[str, float] | None = None,
) -> dict[str, Any]:
    """Compare uninterrupted and split-run software state by component.

    No tolerance means exact serialized parity.  A tolerance is scoped to a
    component and is applied to every numeric leaf in that component.
    """

    exp = validate_software_state(expected)
    act = validate_software_state(actual, object_id=exp["object_id"])
    tolerances = dict(tolerances or {})
    names = sorted(set(exp["components"]) | set(act["components"]))
    rows: dict[str, Any] = {}
    failures: list[str] = []
    expected_handoff = exp["handoff"]
    actual_handoff = act["handoff"]
    handoff_fields = ("event_id", "sample_index", "epoch_s", "epoch_jd_utc")
    handoff_mismatches = [name for name in handoff_fields if expected_handoff.get(name) != actual_handoff.get(name)]
    rows["handoff"] = {
        "status": "failed" if handoff_mismatches else "passed",
        "mismatches": handoff_mismatches,
    }
    if handoff_mismatches:
        failures.append("handoff")
    for name in names:
        left = exp["components"].get(name)
        right = act["components"].get(name)
        if not isinstance(left, Mapping) or not isinstance(right, Mapping):
            rows[name] = {"status": "unavailable", "reason": "component_missing"}
            failures.append(name)
            continue
        if left.get("status") != "available" or right.get("status") != "available":
            passed = left.get("status") == right.get("status") and left.get("reason") == right.get("reason")
            rows[name] = {"status": "passed" if passed else "failed", "reason": "component_status"}
            if not passed:
                failures.append(name)
            continue
        if left.get("kind") != right.get("kind") or left.get("implementation") != right.get("implementation"):
            rows[name] = {"status": "incompatible", "reason": "kind_or_implementation"}
            failures.append(name)
            continue
        tolerance = tolerances.get(name, 0.0)
        if (
            isinstance(tolerance, bool)
            or not isinstance(tolerance, (int, float))
            or tolerance < 0
            or not math.isfinite(float(tolerance))
        ):
            raise SoftwareStateError(f"invalid tolerance for component {name!r}")
        differences = _differences(left["state"], right["state"])
        maximum = max(differences, default=0.0)
        passed = maximum <= float(tolerance)
        rows[name] = {
            "status": "passed" if passed else "failed",
            "max_abs": maximum,
            "tolerance": float(tolerance),
        }
        if not passed:
            failures.append(name)
    return {
        "schema": SCHEMA,
        "expected_sha256": exp["state_sha256"],
        "actual_sha256": act["state_sha256"],
        "handoff": rows.pop("handoff"),
        "components": rows,
        "status": "passed" if not failures else "failed",
        "failures": sorted(failures),
    }


# Descriptive aliases used by phase implementations and external callers.
build_software_state = make_software_state
check_software_state = validate_software_state
compare_segmented_software_state = compare_software_states
capture_rng_state = capture_measurement_rng_state
capture_clock_state = capture_controller_clock_state


__all__ = [
    "SCHEMA",
    "SCHEMA_VERSION",
    "COMPONENT_STATUSES",
    "DISPOSITIONS",
    "COMPONENT_KINDS",
    "SoftwareStateError",
    "UnsupportedStateError",
    "SoftwareStateOwner",
    "StateOwner",
    "unavailable_component",
    "incompatible_component",
    "reset_component",
    "capture_component",
    "capture_estimator_state",
    "capture_measurement_rng_state",
    "capture_rng_state",
    "capture_controller_clock_state",
    "capture_clock_state",
    "capture_runtime_checkpoint",
    "capture_software_state",
    "make_software_state",
    "build_software_state",
    "validate_software_state",
    "check_software_state",
    "negotiate_software_state",
    "restore_runtime_checkpoint",
    "restore_software_state",
    "compare_software_states",
    "compare_segmented_software_state",
]
