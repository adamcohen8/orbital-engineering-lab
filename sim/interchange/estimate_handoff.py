"""Versioned estimate handoffs across changes of central body or axes.

The physical planetary handoff contract carries a Cartesian trajectory sample.
That is not enough to continue an orbit solution: a filter also needs its
covariance, parameter correlations, edit history, clocks and memory.  This
module keeps those concerns in a small, JSON-compatible contract.  It does
not propagate an orbit or choose a force model; the owning estimator and
propagator remain responsible for those operations.

The mapping convention is explicit:

    r_target = R @ r_source + position_offset
    v_target = R @ v_source + omega x (R @ r_source) + velocity_offset

where omega is the target-frame angular rate expressed in target axes.
The same six-by-six Jacobian maps the complete state covariance and
state/parameter cross-covariance.  Optional mapping uncertainty is added only
when its independence or cross-covariance is declared; a correlated but
incomplete mapping fails closed.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from copy import deepcopy
from dataclasses import dataclass, field, replace
from typing import Any

import numpy as np

from sim.dynamics.planetary.resources import semantic_digest
from sim.estimation.covariance import validate_covariance
from sim.numeric_backend import normalize_numeric_backend

SCHEMA = "oel.estimate_handoff.v1"
SCHEMA_VERSION = 1
STATE_ORDER = ("x", "y", "z", "vx", "vy", "vz")

_EVENT_STAGE = {
    "observation": 0,
    "observation_before_boundary": 0,
    "burn": 1,
    "burn_start": 1,
    "burn_end": 2,
    "coordinate_change": 3,
    "translation": 3,
    "next_force_model": 4,
    "observation_after_boundary": 5,
}


class EstimateHandoffError(ValueError):
    """A state-estimate handoff cannot satisfy its declared contract."""


class ContinuationRejected(EstimateHandoffError):
    """Exact continuation was requested but compatibility is not proven."""


def _jsonable(value: Any, path: str = "value") -> Any:
    """Return finite JSON primitives without silently changing semantics."""

    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise EstimateHandoffError(f"{path} contains a non-finite number")
        return value
    if isinstance(value, np.generic):
        return _jsonable(value.item(), path)
    if isinstance(value, np.ndarray):
        return _jsonable(value.tolist(), path)
    if isinstance(value, Mapping):
        result: dict[str, Any] = {}
        for key, item in value.items():
            if not isinstance(key, str):
                raise EstimateHandoffError(f"{path} has a non-string key")
            result[key] = _jsonable(item, f"{path}.{key}")
        return result
    if isinstance(value, (tuple, list)):
        return [_jsonable(item, f"{path}[{index}]") for index, item in enumerate(value)]
    raise EstimateHandoffError(f"{path} contains unsupported value {type(value).__name__}")


def _text(value: Any, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise EstimateHandoffError(f"{name} must be a non-empty string")
    return value


def _finite_scalar(value: Any, name: str) -> float:
    if isinstance(value, (bool, np.bool_)):
        raise EstimateHandoffError(f"{name} must be finite")
    try:
        value = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise EstimateHandoffError(f"{name} must be finite") from exc
    if not math.isfinite(value):
        raise EstimateHandoffError(f"{name} must be finite")
    return value


def _vector(value: Any, name: str = "state") -> np.ndarray:
    array = np.asarray(value, dtype=float)
    if array.shape != (6,) or not np.all(np.isfinite(array)):
        raise EstimateHandoffError(f"{name} must be a finite six-vector")
    return array


def _matrix(value: Any, shape: tuple[int, int], name: str) -> np.ndarray:
    array = np.asarray(value, dtype=float)
    if array.shape != shape or not np.all(np.isfinite(array)):
        raise EstimateHandoffError(f"{name} must be a finite {shape} matrix")
    return array


def _mapping(value: Mapping[str, Any] | None, name: str) -> dict[str, Any]:
    if value is None:
        return {}
    if not isinstance(value, Mapping):
        raise EstimateHandoffError(f"{name} must be a mapping")
    return _jsonable(dict(value), name)


def _readonly(array: np.ndarray) -> np.ndarray:
    array = np.asarray(array, dtype=float).copy()
    array.flags.writeable = False
    return array


def _cross_covariance(value: Any, columns: int, name: str) -> np.ndarray:
    array = np.asarray(value, dtype=float)
    if array.shape != (6, columns) or not np.all(np.isfinite(array)):
        raise EstimateHandoffError(f"{name} must have shape (6, {columns}) and be finite")
    return array


def _check_covariance(value: np.ndarray, name: str) -> None:
    try:
        validate_covariance(value, 6, name=name)
    except ValueError as exc:
        raise EstimateHandoffError(str(exc)) from exc


def _input_covariance(value: Any, name: str) -> np.ndarray:
    matrix = _matrix(value, (6, 6), name)
    _check_covariance(matrix, name)
    return _matrix(0.5 * (matrix + matrix.T), (6, 6), name)


def _symmetrize_covariance(value: np.ndarray, name: str) -> np.ndarray:
    result = 0.5 * (np.asarray(value, dtype=float) + np.asarray(value, dtype=float).T)
    _check_covariance(result, name)
    return result


def _skew(vector: np.ndarray) -> np.ndarray:
    x, y, z = vector
    return np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]])


@dataclass(frozen=True, slots=True)
class StateDistribution:
    """A filtered or predicted six-state distribution at the boundary."""

    state: np.ndarray
    covariance: np.ndarray
    parameter_cross_covariance: np.ndarray | None = None
    cross_time_covariance: np.ndarray | None = None
    transition: np.ndarray | None = None
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        state = _readonly(_vector(self.state))
        covariance = _readonly(_input_covariance(self.covariance, "covariance"))
        cross = None
        if self.parameter_cross_covariance is not None:
            array = np.asarray(self.parameter_cross_covariance, dtype=float)
            if array.ndim != 2 or array.shape[0] != 6 or not np.all(np.isfinite(array)):
                raise EstimateHandoffError("parameter_cross_covariance must be a finite (6, N) matrix")
            cross = _readonly(array)
        cross_time = None
        if self.cross_time_covariance is not None:
            cross_time = _readonly(_matrix(self.cross_time_covariance, (6, 6), "cross_time_covariance"))
        transition = None
        if self.transition is not None:
            transition = _readonly(_matrix(self.transition, (6, 6), "transition"))
        object.__setattr__(self, "state", state)
        object.__setattr__(self, "covariance", covariance)
        object.__setattr__(self, "parameter_cross_covariance", cross)
        object.__setattr__(self, "cross_time_covariance", cross_time)
        object.__setattr__(self, "transition", transition)
        object.__setattr__(self, "metadata", _mapping(self.metadata, "metadata"))

    def to_dict(self) -> dict[str, Any]:
        return {
            "state": self.state.tolist(),
            "covariance": self.covariance.tolist(),
            "parameter_cross_covariance": (
                None if self.parameter_cross_covariance is None else self.parameter_cross_covariance.tolist()
            ),
            "cross_time_covariance": (
                None if self.cross_time_covariance is None else self.cross_time_covariance.tolist()
            ),
            "transition": None if self.transition is None else self.transition.tolist(),
            "metadata": deepcopy(dict(self.metadata)),
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> StateDistribution:
        if not isinstance(payload, Mapping):
            raise EstimateHandoffError("distribution must be a mapping")
        return cls(
            state=payload["state"],
            covariance=payload["covariance"],
            parameter_cross_covariance=payload.get("parameter_cross_covariance"),
            cross_time_covariance=payload.get("cross_time_covariance"),
            transition=payload.get("transition"),
            metadata=payload.get("metadata", {}),
        )


@dataclass(frozen=True, slots=True)
class OriginMap:
    """An invertible fixed-epoch map between two Cartesian representations."""

    source_center_id: str
    target_center_id: str
    source_frame: str
    target_frame: str
    position_offset_km: Sequence[float] = field(default_factory=lambda: np.zeros(3))
    velocity_offset_km_s: Sequence[float] = field(default_factory=lambda: np.zeros(3))
    rotation: Sequence[Sequence[float]] = field(default_factory=lambda: np.eye(3))
    rotation_rate_rad_s: Sequence[float] = field(default_factory=lambda: np.zeros(3))
    mapping_covariance: np.ndarray | None = None
    mapping_cross_covariance: np.ndarray | None = None
    requires_cross_covariance: bool = False
    source_ephemeris_digest: str | None = None
    target_ephemeris_digest: str | None = None
    source_force_plan_digest: str | None = None
    target_force_plan_digest: str | None = None
    event_id: str | None = None
    invertible: bool = True
    epoch_tai_s: float | None = None

    def __post_init__(self) -> None:
        source_center = _text(self.source_center_id, "source_center_id")
        target_center = _text(self.target_center_id, "target_center_id")
        source_frame = _text(self.source_frame, "source_frame")
        target_frame = _text(self.target_frame, "target_frame")
        epoch = None if self.epoch_tai_s is None else _finite_scalar(self.epoch_tai_s, "epoch_tai_s")
        position = np.asarray(self.position_offset_km, dtype=float)
        velocity = np.asarray(self.velocity_offset_km_s, dtype=float)
        rate = np.asarray(self.rotation_rate_rad_s, dtype=float)
        rotation = np.asarray(self.rotation, dtype=float)
        if position.shape != (3,) or velocity.shape != (3,) or rate.shape != (3,):
            raise EstimateHandoffError("origin-map offsets and rotation rate must be three-vectors")
        if rotation.shape != (3, 3) or not np.all(np.isfinite(rotation)):
            raise EstimateHandoffError("origin-map rotation must be a finite 3x3 matrix")
        if not all(np.all(np.isfinite(item)) for item in (position, velocity, rate)):
            raise EstimateHandoffError("origin-map offsets and rotation rate must be finite")
        if not np.allclose(rotation.T @ rotation, np.eye(3), rtol=1e-10, atol=1e-12):
            raise EstimateHandoffError("origin-map rotation must be orthonormal")
        # Both inverse backends transform angular rates in right-handed axes.
        if np.linalg.det(rotation) <= 0.0:
            raise EstimateHandoffError("origin-map rotation must be right-handed")
        mapping_covariance = None
        if self.mapping_covariance is not None:
            mapping_covariance = _readonly(
                _input_covariance(self.mapping_covariance, "mapping_covariance")
            )
        mapping_cross = None
        if self.mapping_cross_covariance is not None:
            mapping_cross = _readonly(_matrix(self.mapping_cross_covariance, (6, 6), "mapping_cross_covariance"))
        if self.requires_cross_covariance and mapping_covariance is not None and mapping_cross is None:
            raise EstimateHandoffError("mapping uncertainty is correlated; mapping_cross_covariance is required")
        if mapping_cross is not None and mapping_covariance is None:
            raise EstimateHandoffError("mapping_cross_covariance requires mapping_covariance")
        for name in (
            "source_ephemeris_digest",
            "target_ephemeris_digest",
            "source_force_plan_digest",
            "target_force_plan_digest",
            "event_id",
        ):
            value = getattr(self, name)
            if value is not None:
                _text(value, name)
        object.__setattr__(self, "source_center_id", source_center)
        object.__setattr__(self, "target_center_id", target_center)
        object.__setattr__(self, "source_frame", source_frame)
        object.__setattr__(self, "target_frame", target_frame)
        object.__setattr__(self, "epoch_tai_s", epoch)
        object.__setattr__(self, "position_offset_km", tuple(float(item) for item in position))
        object.__setattr__(self, "velocity_offset_km_s", tuple(float(item) for item in velocity))
        object.__setattr__(self, "rotation_rate_rad_s", tuple(float(item) for item in rate))
        object.__setattr__(self, "rotation", tuple(tuple(float(item) for item in row) for row in rotation))
        object.__setattr__(self, "mapping_covariance", mapping_covariance)
        object.__setattr__(self, "mapping_cross_covariance", mapping_cross)

    @property
    def jacobian(self) -> np.ndarray:
        rotation = np.asarray(self.rotation, dtype=float)
        rate = np.asarray(self.rotation_rate_rad_s, dtype=float)
        return np.block(
            [
                [rotation, np.zeros((3, 3))],
                [_skew(rate) @ rotation, rotation],
            ]
        )

    @property
    def offset(self) -> np.ndarray:
        return np.concatenate(
            [
                np.asarray(self.position_offset_km, dtype=float),
                np.asarray(self.velocity_offset_km_s, dtype=float),
            ]
        )

    def inverse(self, *, numeric_backend: str = "rust") -> OriginMap:
        """Return the exact inverse for an affine rotating-axis map."""

        rotation = np.asarray(self.rotation, dtype=float)
        position = np.asarray(self.position_offset_km, dtype=float)
        velocity = np.asarray(self.velocity_offset_km_s, dtype=float)
        rate = np.asarray(self.rotation_rate_rad_s, dtype=float)
        covariance = None
        cross = None
        backend = normalize_numeric_backend(numeric_backend)
        if backend == "rust":
            from sim.rust_handoff_backend import inverse as native_inverse

            (
                inverse_rotation,
                inverse_position,
                inverse_velocity,
                inverse_rate,
                covariance,
                cross,
            ) = native_inverse(
                rotation,
                position,
                velocity,
                rate,
                self.mapping_covariance,
                self.mapping_cross_covariance,
            )
        else:
            inverse_rotation = rotation.T
            inverse_rate = -inverse_rotation @ rate
            inverse_position = -inverse_rotation @ position
            inverse_velocity = inverse_rotation @ (np.cross(rate, position) - velocity)
            if self.mapping_covariance is not None:
                inverse_jacobian = np.linalg.inv(self.jacobian)
                covariance = inverse_jacobian @ self.mapping_covariance @ inverse_jacobian.T
                # The mapped state and the inverse offset share the same error.
                target_cross = self.mapping_covariance
                if self.mapping_cross_covariance is not None:
                    target_cross = self.jacobian @ self.mapping_cross_covariance + target_cross
                cross = -target_cross @ inverse_jacobian.T
        return OriginMap(
            source_center_id=self.target_center_id,
            target_center_id=self.source_center_id,
            source_frame=self.target_frame,
            target_frame=self.source_frame,
            epoch_tai_s=self.epoch_tai_s,
            position_offset_km=inverse_position,
            velocity_offset_km_s=inverse_velocity,
            rotation=inverse_rotation,
            rotation_rate_rad_s=inverse_rate,
            mapping_covariance=None if covariance is None else _symmetrize_covariance(covariance, "mapping_covariance"),
            mapping_cross_covariance=cross,
            requires_cross_covariance=self.requires_cross_covariance,
            source_ephemeris_digest=self.target_ephemeris_digest,
            target_ephemeris_digest=self.source_ephemeris_digest,
            source_force_plan_digest=self.target_force_plan_digest,
            target_force_plan_digest=self.source_force_plan_digest,
            event_id=None if self.event_id is None else f"{self.event_id}:inverse",
            invertible=self.invertible,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "source_center_id": self.source_center_id,
            "target_center_id": self.target_center_id,
            "source_frame": self.source_frame,
            "target_frame": self.target_frame,
            "epoch_tai_s": self.epoch_tai_s,
            "position_offset_km": list(self.position_offset_km),
            "velocity_offset_km_s": list(self.velocity_offset_km_s),
            "rotation": [list(row) for row in self.rotation],
            "rotation_rate_rad_s": list(self.rotation_rate_rad_s),
            "mapping_covariance": (None if self.mapping_covariance is None else self.mapping_covariance.tolist()),
            "mapping_cross_covariance": (
                None if self.mapping_cross_covariance is None else self.mapping_cross_covariance.tolist()
            ),
            "requires_cross_covariance": self.requires_cross_covariance,
            "source_ephemeris_digest": self.source_ephemeris_digest,
            "target_ephemeris_digest": self.target_ephemeris_digest,
            "source_force_plan_digest": self.source_force_plan_digest,
            "target_force_plan_digest": self.target_force_plan_digest,
            "event_id": self.event_id,
            "invertible": self.invertible,
        }


@dataclass(frozen=True, slots=True)
class EstimateHandoff:
    """A content-bound orbit estimate at a central-body boundary."""

    object_id: str
    boundary_epoch_tai_s: float
    source_center_id: str
    target_center_id: str
    source_frame: str
    target_frame: str
    estimated_state: np.ndarray
    covariance: np.ndarray
    boundary_epoch_jd_utc: float | None = None
    physical_state: np.ndarray | None = None
    mass_kg: float | None = None
    state_order: Sequence[str] = STATE_ORDER
    parameter_ids: Sequence[str] = ()
    parameter_cross_covariance: np.ndarray | None = None
    predicted: StateDistribution | None = None
    filtered: StateDistribution | None = None
    cross_time_covariance: np.ndarray | None = None
    mapped_transition: np.ndarray | None = None
    event_history: Sequence[Mapping[str, Any]] = ()
    clocks: Mapping[str, Any] = field(default_factory=dict)
    process_model: Mapping[str, Any] = field(default_factory=dict)
    measurement_ledger: Sequence[Mapping[str, Any]] = ()
    filter_memory: Mapping[str, Any] | None = None
    reference_digests: Mapping[str, Any] = field(default_factory=dict)
    as_issued_forecasts: Mapping[str, Any] = field(default_factory=dict)
    trigger_timing: Mapping[str, Any] = field(default_factory=dict)
    information_loss: Sequence[str] = ()
    segment_status: str = "continuous"
    representation_center_id: str | None = None
    representation_frame: str | None = None

    def __post_init__(self) -> None:
        object_id = _text(self.object_id, "object_id")
        source_center = _text(self.source_center_id, "source_center_id")
        target_center = _text(self.target_center_id, "target_center_id")
        source_frame = _text(self.source_frame, "source_frame")
        target_frame = _text(self.target_frame, "target_frame")
        boundary_epoch = _finite_scalar(self.boundary_epoch_tai_s, "boundary_epoch_tai_s")
        epoch_jd = (
            None
            if self.boundary_epoch_jd_utc is None
            else _finite_scalar(self.boundary_epoch_jd_utc, "boundary_epoch_jd_utc")
        )
        state_order = tuple(_text(item, "state_order item") for item in self.state_order)
        if state_order != STATE_ORDER:
            raise EstimateHandoffError(f"state_order must be {STATE_ORDER!r}")
        state = _readonly(_vector(self.estimated_state, "estimated_state"))
        covariance = _readonly(_input_covariance(self.covariance, "covariance"))
        physical = None if self.physical_state is None else _readonly(_vector(self.physical_state, "physical_state"))
        mass = None if self.mass_kg is None else _finite_scalar(self.mass_kg, "mass_kg")
        if mass is not None and mass <= 0:
            raise EstimateHandoffError("mass_kg must be positive")
        parameter_ids = tuple(_text(item, "parameter id") for item in self.parameter_ids)
        parameter_cross = None
        if self.parameter_cross_covariance is not None:
            parameter_cross = _readonly(
                _cross_covariance(self.parameter_cross_covariance, len(parameter_ids), "parameter_cross_covariance")
            )
        for name in ("predicted", "filtered"):
            value = getattr(self, name)
            if value is not None and not isinstance(value, StateDistribution):
                raise EstimateHandoffError(f"{name} must be a StateDistribution")
        cross_time = None
        if self.cross_time_covariance is not None:
            cross_time = _readonly(_matrix(self.cross_time_covariance, (6, 6), "cross_time_covariance"))
        transition = None
        if self.mapped_transition is not None:
            transition = _readonly(_matrix(self.mapped_transition, (6, 6), "mapped_transition"))
        events = tuple(_jsonable(dict(event), "event_history item") for event in self.event_history)
        validate_event_order(events)
        ledger = tuple(_jsonable(dict(item), "measurement_ledger item") for item in self.measurement_ledger)
        memory = None if self.filter_memory is None else _mapping(self.filter_memory, "filter_memory")
        status = _text(self.segment_status, "segment_status")
        if status not in {"continuous", "segment_break"}:
            raise EstimateHandoffError("segment_status must be continuous or segment_break")
        info_loss = tuple(_text(item, "information_loss item") for item in self.information_loss)
        representation_center = (
            source_center
            if self.representation_center_id is None
            else _text(self.representation_center_id, "representation_center_id")
        )
        representation_frame = (
            source_frame
            if self.representation_frame is None
            else _text(self.representation_frame, "representation_frame")
        )
        object.__setattr__(self, "object_id", object_id)
        object.__setattr__(self, "boundary_epoch_tai_s", boundary_epoch)
        object.__setattr__(self, "boundary_epoch_jd_utc", epoch_jd)
        object.__setattr__(self, "source_center_id", source_center)
        object.__setattr__(self, "target_center_id", target_center)
        object.__setattr__(self, "source_frame", source_frame)
        object.__setattr__(self, "target_frame", target_frame)
        object.__setattr__(self, "state_order", state_order)
        object.__setattr__(self, "estimated_state", state)
        object.__setattr__(self, "covariance", covariance)
        object.__setattr__(self, "physical_state", physical)
        object.__setattr__(self, "mass_kg", mass)
        object.__setattr__(self, "parameter_ids", parameter_ids)
        object.__setattr__(self, "parameter_cross_covariance", parameter_cross)
        object.__setattr__(self, "cross_time_covariance", cross_time)
        object.__setattr__(self, "mapped_transition", transition)
        object.__setattr__(self, "event_history", events)
        object.__setattr__(self, "clocks", _mapping(self.clocks, "clocks"))
        object.__setattr__(self, "process_model", _mapping(self.process_model, "process_model"))
        object.__setattr__(self, "measurement_ledger", ledger)
        object.__setattr__(self, "filter_memory", memory)
        object.__setattr__(self, "reference_digests", _mapping(self.reference_digests, "reference_digests"))
        object.__setattr__(self, "as_issued_forecasts", _mapping(self.as_issued_forecasts, "as_issued_forecasts"))
        object.__setattr__(self, "trigger_timing", _mapping(self.trigger_timing, "trigger_timing"))
        object.__setattr__(self, "information_loss", info_loss)
        object.__setattr__(self, "segment_status", status)
        object.__setattr__(self, "representation_center_id", representation_center)
        object.__setattr__(self, "representation_frame", representation_frame)

    @property
    def digest(self) -> str:
        return semantic_digest(self._content_dict())

    def _content_dict(self) -> dict[str, Any]:
        state = {
            "order": list(self.state_order),
            "estimated": self.estimated_state.tolist(),
            "covariance": self.covariance.tolist(),
            "parameter_cross_covariance": (
                None if self.parameter_cross_covariance is None else self.parameter_cross_covariance.tolist()
            ),
        }
        return {
            "schema": SCHEMA,
            "schema_version": SCHEMA_VERSION,
            "object_id": self.object_id,
            "boundary": {
                "epoch_tai_s": self.boundary_epoch_tai_s,
                "epoch_jd_utc": self.boundary_epoch_jd_utc,
                "source_center_id": self.source_center_id,
                "target_center_id": self.target_center_id,
                "source_frame": self.source_frame,
                "target_frame": self.target_frame,
                "representation_center_id": self.representation_center_id,
                "representation_frame": self.representation_frame,
            },
            "physical": {
                "state": None if self.physical_state is None else self.physical_state.tolist(),
                "mass_kg": self.mass_kg,
            },
            "state": state,
            "parameters": {"ids": list(self.parameter_ids)},
            "predicted": None if self.predicted is None else self.predicted.to_dict(),
            "filtered": None if self.filtered is None else self.filtered.to_dict(),
            "cross_time_covariance": (
                None if self.cross_time_covariance is None else self.cross_time_covariance.tolist()
            ),
            "mapped_transition": None if self.mapped_transition is None else self.mapped_transition.tolist(),
            "event_history": deepcopy(list(self.event_history)),
            "clocks": deepcopy(dict(self.clocks)),
            "process_model": deepcopy(dict(self.process_model)),
            "measurement_ledger": deepcopy(list(self.measurement_ledger)),
            "filter_memory": None if self.filter_memory is None else deepcopy(dict(self.filter_memory)),
            "reference_digests": deepcopy(dict(self.reference_digests)),
            "as_issued_forecasts": deepcopy(dict(self.as_issued_forecasts)),
            "trigger_timing": deepcopy(dict(self.trigger_timing)),
            "continuity": {
                "segment_status": self.segment_status,
                "information_loss": list(self.information_loss),
            },
        }

    def to_dict(self) -> dict[str, Any]:
        content = self._content_dict()
        return {**content, "sha256": semantic_digest(content)}

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> EstimateHandoff:
        if not isinstance(payload, Mapping):
            raise EstimateHandoffError("estimate handoff must be a mapping")
        content = deepcopy(dict(payload))
        supplied = content.pop("sha256", None)
        if content.get("schema") != SCHEMA or content.get("schema_version") != SCHEMA_VERSION:
            raise EstimateHandoffError("unsupported estimate handoff schema")
        if supplied is not None and supplied != semantic_digest(content):
            raise EstimateHandoffError("estimate handoff sha256 does not match content")
        boundary = content["boundary"]
        state = content["state"]
        physical = content.get("physical", {})
        parameters = content.get("parameters", {})
        continuity = content.get("continuity", {})
        return cls(
            object_id=content["object_id"],
            boundary_epoch_tai_s=boundary["epoch_tai_s"],
            boundary_epoch_jd_utc=boundary.get("epoch_jd_utc"),
            source_center_id=boundary["source_center_id"],
            target_center_id=boundary["target_center_id"],
            source_frame=boundary["source_frame"],
            target_frame=boundary["target_frame"],
            representation_center_id=boundary.get("representation_center_id"),
            representation_frame=boundary.get("representation_frame"),
            estimated_state=state["estimated"],
            covariance=state["covariance"],
            physical_state=physical.get("state"),
            mass_kg=physical.get("mass_kg"),
            state_order=state.get("order", STATE_ORDER),
            parameter_ids=parameters.get("ids", ()),
            parameter_cross_covariance=state.get("parameter_cross_covariance"),
            predicted=None if content.get("predicted") is None else StateDistribution.from_dict(content["predicted"]),
            filtered=None if content.get("filtered") is None else StateDistribution.from_dict(content["filtered"]),
            cross_time_covariance=content.get("cross_time_covariance"),
            mapped_transition=content.get("mapped_transition"),
            event_history=content.get("event_history", ()),
            clocks=content.get("clocks", {}),
            process_model=content.get("process_model", {}),
            measurement_ledger=content.get("measurement_ledger", ()),
            filter_memory=content.get("filter_memory"),
            reference_digests=content.get("reference_digests", {}),
            as_issued_forecasts=content.get("as_issued_forecasts", {}),
            trigger_timing=content.get("trigger_timing", {}),
            information_loss=continuity.get("information_loss", ()),
            segment_status=continuity.get("segment_status", "continuous"),
        )


@dataclass(frozen=True, slots=True)
class ContinuationDecision:
    """Result of a restart compatibility check."""

    mode: str
    reasons: tuple[str, ...] = ()
    information_loss: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if self.mode not in {"exact", "initialized", "rejected"}:
            raise EstimateHandoffError("continuation mode must be exact, initialized, or rejected")
        object.__setattr__(self, "reasons", tuple(_text(item, "continuation reason") for item in self.reasons))
        object.__setattr__(
            self,
            "information_loss",
            tuple(_text(item, "continuation information-loss item") for item in self.information_loss),
        )

    @property
    def exact(self) -> bool:
        return self.mode == "exact"

    def to_dict(self) -> dict[str, Any]:
        return {
            "mode": self.mode,
            "exact": self.exact,
            "reasons": list(self.reasons),
            "information_loss": list(self.information_loss),
        }


def validate_event_order(events: Sequence[Mapping[str, Any]]) -> None:
    """Fail closed when a boundary sequence applies an event twice or out of order."""

    seen_ids: set[str] = set()
    previous_stage = -1
    for index, event in enumerate(events):
        if not isinstance(event, Mapping):
            raise EstimateHandoffError(f"event_history[{index}] must be a mapping")
        event_id = event.get("event_id")
        if event_id is not None:
            event_id = _text(event_id, f"event_history[{index}].event_id")
            if event_id in seen_ids:
                raise EstimateHandoffError(f"event {event_id!r} is applied more than once")
            seen_ids.add(event_id)
        kind = event.get("kind", event.get("type"))
        if kind is None:
            continue
        kind = _text(kind, f"event_history[{index}].kind")
        stage = _EVENT_STAGE.get(kind)
        if stage is None:
            continue
        if stage < previous_stage:
            raise EstimateHandoffError(f"event_history applies {kind!r} after a later boundary stage")
        previous_stage = stage


def record_boundary_event(
    handoff: EstimateHandoff,
    event: Mapping[str, Any],
) -> EstimateHandoff:
    """Record an observation, burn, or coordinate event without changing state."""

    if not isinstance(event, Mapping):
        raise EstimateHandoffError("boundary event must be a mapping")
    event = _jsonable(dict(event), "event")
    return replace(handoff, event_history=tuple(handoff.event_history) + (event,))


def _mapped_covariance(
    covariance: np.ndarray,
    origin_map: OriginMap,
) -> np.ndarray:
    jacobian = origin_map.jacobian
    result = jacobian @ covariance @ jacobian.T
    if origin_map.mapping_covariance is not None:
        result = result + origin_map.mapping_covariance
        if origin_map.mapping_cross_covariance is not None:
            cross = origin_map.mapping_cross_covariance
            result = result + jacobian @ cross + cross.T @ jacobian.T
    return _symmetrize_covariance(result, "mapped covariance")


def _handoff_jacobian(origin_map: OriginMap, numeric_backend: str) -> np.ndarray:
    if numeric_backend == "rust":
        from sim.rust_handoff_backend import jacobian

        return jacobian(origin_map.rotation, origin_map.rotation_rate_rad_s)
    return origin_map.jacobian


def map_distribution(
    distribution: StateDistribution,
    origin_map: OriginMap,
    *,
    numeric_backend: str = "rust",
) -> StateDistribution:
    """Map a prediction/filter distribution and all declared cross terms."""

    if not isinstance(distribution, StateDistribution) or not isinstance(origin_map, OriginMap):
        raise EstimateHandoffError("map_distribution requires a StateDistribution and OriginMap")
    backend = normalize_numeric_backend(numeric_backend)
    jacobian = _handoff_jacobian(origin_map, backend)
    if backend == "rust":
        from sim.rust_handoff_backend import covariance_map, cross_time_map, parameter_cross_map, state_map

        state = state_map(distribution.state, jacobian, origin_map.offset)
        covariance = covariance_map(
            distribution.covariance,
            jacobian,
            origin_map.mapping_covariance,
            origin_map.mapping_cross_covariance,
        )
        parameter_cross = (
            None
            if distribution.parameter_cross_covariance is None
            else parameter_cross_map(distribution.parameter_cross_covariance, jacobian)
        )
        cross_time = (
            None
            if distribution.cross_time_covariance is None
            else cross_time_map(distribution.cross_time_covariance, jacobian)
        )
    else:
        state = jacobian @ distribution.state + origin_map.offset
        parameter_cross = (
            None
            if distribution.parameter_cross_covariance is None
            else jacobian @ distribution.parameter_cross_covariance
        )
        cross_time = (
            None
            if distribution.cross_time_covariance is None
            else jacobian @ distribution.cross_time_covariance @ jacobian.T
        )
        covariance = _mapped_covariance(distribution.covariance, origin_map)
    transition = (
        None
        if distribution.transition is None or not origin_map.invertible
        else map_transition(distribution.transition, origin_map, numeric_backend=backend)
    )
    metadata = dict(distribution.metadata)
    metadata["coordinate_map"] = {
        "source_center_id": origin_map.source_center_id,
        "target_center_id": origin_map.target_center_id,
        "source_frame": origin_map.source_frame,
        "target_frame": origin_map.target_frame,
    }
    return StateDistribution(
        state=state,
        covariance=_symmetrize_covariance(covariance, "mapped covariance"),
        parameter_cross_covariance=parameter_cross,
        cross_time_covariance=cross_time,
        transition=transition,
        metadata=metadata,
    )


def map_transition(
    transition: np.ndarray,
    start_map: OriginMap,
    end_map: OriginMap | None = None,
    *,
    numeric_backend: str = "rust",
) -> np.ndarray:
    """Map a state transition with distinct start and end coordinate maps."""

    transition = _matrix(transition, (6, 6), "transition")
    end_map = start_map if end_map is None else end_map
    if not start_map.invertible or not end_map.invertible:
        raise EstimateHandoffError("smoother transition mapping requires invertible coordinate maps")
    backend = normalize_numeric_backend(numeric_backend)
    if backend == "rust":
        from sim.rust_handoff_backend import transition_map

        return transition_map(
            transition,
            _handoff_jacobian(start_map, backend),
            _handoff_jacobian(end_map, backend),
        )
    try:
        result = end_map.jacobian @ transition @ np.linalg.inv(start_map.jacobian)
    except np.linalg.LinAlgError as exc:
        raise EstimateHandoffError("coordinate map Jacobian is singular") from exc
    if not np.all(np.isfinite(result)):
        raise EstimateHandoffError("mapped transition is non-finite")
    return result


def map_filter_memory(
    filter_memory: Mapping[str, Any] | None,
    origin_map: OriginMap,
    *,
    numeric_backend: str = "rust",
) -> dict[str, Any] | None:
    """Map standard filter memory fields while retaining owner metadata.

    Unknown fields are copied, not guessed.  A consumer that requires an
    unknown field must reject the packet rather than treating a partial map as
    an exact continuation.
    """

    if filter_memory is None:
        return None
    if not isinstance(filter_memory, Mapping):
        raise EstimateHandoffError("filter_memory must be a mapping")
    result = deepcopy(_jsonable(dict(filter_memory), "filter_memory"))
    state_keys = ("state", "estimated_state", "predicted_state", "filtered_state", "reference_state")
    covariance_keys = ("covariance", "predicted_covariance", "filtered_covariance")
    backend = normalize_numeric_backend(numeric_backend)
    jacobian = _handoff_jacobian(origin_map, backend)
    if backend == "rust":
        from sim.rust_handoff_backend import covariance_map, cross_time_map, parameter_cross_map, state_map

        def map_state(value):
            return state_map(value, jacobian, origin_map.offset)

        def map_covariance(value):
            return covariance_map(
                value,
                jacobian,
                origin_map.mapping_covariance,
                origin_map.mapping_cross_covariance,
            )

        def map_parameter_cross(value):
            return parameter_cross_map(value, jacobian)

        def map_cross_time(value):
            return cross_time_map(value, jacobian)
    else:
        def map_state(value):
            return jacobian @ value + origin_map.offset

        def map_covariance(value):
            return _mapped_covariance(value, origin_map)

        def map_parameter_cross(value):
            return jacobian @ value

        def map_cross_time(value):
            return jacobian @ value @ jacobian.T
    for key in state_keys:
        if key in result:
            result[key] = map_state(_vector(result[key], f"filter_memory.{key}")).tolist()
    for key in covariance_keys:
        if key in result:
            result[key] = map_covariance(_matrix(result[key], (6, 6), f"filter_memory.{key}")).tolist()
    if "parameter_cross_covariance" in result:
        cross = np.asarray(result["parameter_cross_covariance"], dtype=float)
        if cross.ndim != 2 or cross.shape[0] != 6 or not np.all(np.isfinite(cross)):
            raise EstimateHandoffError("filter_memory.parameter_cross_covariance is invalid")
        result["parameter_cross_covariance"] = map_parameter_cross(cross).tolist()
    if "cross_time_covariance" in result:
        result["cross_time_covariance"] = map_cross_time(
            _matrix(result["cross_time_covariance"], (6, 6), "filter_memory.cross_time_covariance")
        ).tolist()
    if "transition" in result:
        if origin_map.invertible:
            result["transition"] = map_transition(
                _matrix(result["transition"], (6, 6), "filter_memory.transition"),
                origin_map,
                numeric_backend=backend,
            ).tolist()
        else:
            result.pop("transition")
            result["transition_mapping_loss"] = "irreversible coordinate map"
    result["coordinate_map"] = origin_map.to_dict()
    return result


def _check_reference(
    handoff: EstimateHandoff,
    origin_map: OriginMap,
) -> dict[str, Any]:
    references = dict(handoff.reference_digests)
    checks = (
        ("ephemeris", origin_map.source_ephemeris_digest),
        ("force_plan", origin_map.source_force_plan_digest),
    )
    for name, expected in checks:
        if expected is not None:
            current = references.get(name)
            if current != expected:
                raise EstimateHandoffError(f"stale or missing {name} digest at coordinate boundary")
    if origin_map.target_ephemeris_digest is not None:
        references["ephemeris"] = origin_map.target_ephemeris_digest
    if origin_map.target_force_plan_digest is not None:
        references["force_plan"] = origin_map.target_force_plan_digest
    return references


def map_estimate_handoff(
    handoff: EstimateHandoff,
    origin_map: OriginMap,
    *,
    event: Mapping[str, Any] | None = None,
    numeric_backend: str = "rust",
) -> EstimateHandoff:
    """Map an estimate at one epoch and preserve estimator continuity data."""

    if not isinstance(handoff, EstimateHandoff) or not isinstance(origin_map, OriginMap):
        raise EstimateHandoffError("map_estimate_handoff requires an EstimateHandoff and OriginMap")
    if handoff.representation_center_id != origin_map.source_center_id:
        raise EstimateHandoffError("origin-map source center differs from current estimate representation")
    if handoff.representation_frame != origin_map.source_frame:
        raise EstimateHandoffError("origin-map source frame differs from current estimate representation")
    if origin_map.epoch_tai_s is not None and origin_map.epoch_tai_s != handoff.boundary_epoch_tai_s:
        raise EstimateHandoffError("origin-map epoch differs from the estimate boundary epoch")
    backend = normalize_numeric_backend(numeric_backend)
    jacobian = _handoff_jacobian(origin_map, backend)
    if backend == "rust":
        from sim.rust_handoff_backend import covariance_map, cross_time_map, parameter_cross_map, state_map

        state = state_map(handoff.estimated_state, jacobian, origin_map.offset)
        covariance = covariance_map(
            handoff.covariance,
            jacobian,
            origin_map.mapping_covariance,
            origin_map.mapping_cross_covariance,
        )
    else:
        state = jacobian @ handoff.estimated_state + origin_map.offset
        covariance = _mapped_covariance(handoff.covariance, origin_map)
    physical = (
        None
        if handoff.physical_state is None
        else (
            state_map(handoff.physical_state, jacobian, origin_map.offset)
            if backend == "rust"
            else jacobian @ handoff.physical_state + origin_map.offset
        )
    )
    predicted = (
        None
        if handoff.predicted is None
        else map_distribution(handoff.predicted, origin_map, numeric_backend=backend)
    )
    filtered = (
        None
        if handoff.filtered is None
        else map_distribution(handoff.filtered, origin_map, numeric_backend=backend)
    )
    memory = map_filter_memory(handoff.filter_memory, origin_map, numeric_backend=backend)
    transition_source = handoff.mapped_transition
    if transition_source is None and handoff.filtered is not None:
        transition_source = handoff.filtered.transition
    if transition_source is None and handoff.predicted is not None:
        transition_source = handoff.predicted.transition
    transition = (
        None
        if transition_source is None or not origin_map.invertible
        else map_transition(transition_source, origin_map, numeric_backend=backend)
    )
    if event is None:
        event = {
            "event_id": origin_map.event_id
            or (
                f"coordinate-change:{origin_map.source_center_id}:{origin_map.target_center_id}:"
                f"{handoff.boundary_epoch_tai_s:.9f}"
            ),
            "kind": "coordinate_change",
            "coordinate_only": True,
            "burn_applied": False,
            "epoch_tai_s": handoff.boundary_epoch_tai_s,
            "source_center_id": origin_map.source_center_id,
            "target_center_id": origin_map.target_center_id,
            "invertible": origin_map.invertible,
        }
    event = _jsonable(dict(event), "coordinate-change event")
    events = tuple(handoff.event_history) + (event,)
    information_loss = tuple(handoff.information_loss)
    segment_status = handoff.segment_status
    if not origin_map.invertible:
        segment_status = "segment_break"
        reason = "irreversible coordinate map prevents uninterrupted smoothing"
        if reason not in information_loss:
            information_loss = information_loss + (reason,)
    return replace(
        handoff,
        source_center_id=origin_map.source_center_id,
        target_center_id=origin_map.target_center_id,
        source_frame=origin_map.source_frame,
        target_frame=origin_map.target_frame,
        estimated_state=state,
        covariance=_symmetrize_covariance(covariance, "mapped covariance"),
        physical_state=physical,
        parameter_cross_covariance=(
            None
            if handoff.parameter_cross_covariance is None
            else (
                parameter_cross_map(handoff.parameter_cross_covariance, jacobian)
                if backend == "rust"
                else jacobian @ handoff.parameter_cross_covariance
            )
        ),
        predicted=predicted,
        filtered=filtered,
        cross_time_covariance=(
            None
            if handoff.cross_time_covariance is None
            else (
                cross_time_map(handoff.cross_time_covariance, jacobian)
                if backend == "rust"
                else jacobian @ handoff.cross_time_covariance @ jacobian.T
            )
        ),
        mapped_transition=transition,
        event_history=events,
        filter_memory=memory,
        reference_digests=_check_reference(handoff, origin_map),
        representation_center_id=origin_map.target_center_id,
        representation_frame=origin_map.target_frame,
        information_loss=information_loss,
        segment_status=segment_status,
    )


def account_for_trigger_time_uncertainty(
    handoff: EstimateHandoff,
    *,
    sigma_s: float,
    state_rate: Sequence[float],
    state_time_cross_covariance: Sequence[float] | None = None,
) -> EstimateHandoff:
    """Add the first-order covariance contribution from an uncertain switch time."""

    sigma_s = _finite_scalar(sigma_s, "sigma_s")
    if sigma_s < 0:
        raise EstimateHandoffError("sigma_s must be nonnegative")
    rate = _vector(state_rate, "state_rate")
    cross = (
        None
        if state_time_cross_covariance is None
        else _vector(state_time_cross_covariance, "state_time_cross_covariance")
    )
    timing_covariance = np.outer(rate, rate) * sigma_s**2
    if cross is not None:
        timing_covariance = timing_covariance + np.outer(rate, cross) + np.outer(cross, rate)

    def augment(distribution: StateDistribution | None) -> StateDistribution | None:
        if distribution is None:
            return None
        metadata = dict(distribution.metadata)
        metadata["trigger_time_sigma_s"] = sigma_s
        return replace(
            distribution,
            covariance=_symmetrize_covariance(
                distribution.covariance + timing_covariance,
                "timing-augmented covariance",
            ),
            metadata=metadata,
        )

    timing = dict(handoff.trigger_timing)
    timing.update(
        {
            "sigma_s": sigma_s,
            "state_rate": rate.tolist(),
            "state_time_cross_covariance": None if cross is None else cross.tolist(),
            "covariance_contribution": timing_covariance.tolist(),
        }
    )
    return replace(
        handoff,
        covariance=_symmetrize_covariance(handoff.covariance + timing_covariance, "timing-augmented covariance"),
        filtered=augment(handoff.filtered),
        predicted=augment(handoff.predicted),
        trigger_timing=timing,
    )


def _missing_memory_paths(memory: Mapping[str, Any] | None, required: Sequence[str]) -> list[str]:
    missing: list[str] = []
    for path in required:
        current: Any = memory
        for item in path.split("."):
            if not isinstance(current, Mapping) or item not in current:
                missing.append(path)
                break
            current = current[item]
    return missing


def assess_continuation(
    handoff: EstimateHandoff,
    *,
    required_memory: Sequence[str] = (),
    required_parameter_ids: Sequence[str] = (),
    expected_ephemeris_digest: str | None = None,
    expected_force_plan_digest: str | None = None,
    require_cross_terms: bool = False,
    allow_initialization: bool = False,
    allow_segment_break: bool = False,
) -> ContinuationDecision:
    """Assess exact restart versus an explicit information-losing initialization."""

    if not isinstance(handoff, EstimateHandoff):
        raise EstimateHandoffError("assess_continuation requires an EstimateHandoff")
    fatal: list[str] = []
    recoverable: list[str] = []
    parameter_ids = set(handoff.parameter_ids)
    missing_parameters = [item for item in required_parameter_ids if item not in parameter_ids]
    if missing_parameters:
        fatal.append("required parameter identifiers absent: " + ", ".join(missing_parameters))
    if require_cross_terms and handoff.parameter_cross_covariance is None:
        fatal.append("required state/parameter cross-covariance is absent")
    references = handoff.reference_digests
    if expected_ephemeris_digest is not None and references.get("ephemeris") != expected_ephemeris_digest:
        fatal.append("ephemeris digest is stale or absent")
    if expected_force_plan_digest is not None and references.get("force_plan") != expected_force_plan_digest:
        fatal.append("force-plan digest is stale or absent")
    if handoff.segment_status == "segment_break" and not allow_segment_break:
        fatal.append("handoff declares an irreversible segment break")
    if handoff.filter_memory is None:
        recoverable.append("filter memory is absent; downstream estimator must initialize")
    elif handoff.filter_memory.get("complete") is not True:
        recoverable.append("filter memory is not marked complete")
    recoverable.extend(
        f"required filter memory is absent: {path}"
        for path in _missing_memory_paths(handoff.filter_memory, required_memory)
    )
    if fatal:
        return ContinuationDecision("rejected", tuple(fatal), tuple(recoverable))
    if recoverable:
        if allow_initialization:
            return ContinuationDecision("initialized", tuple(recoverable), tuple(recoverable))
        return ContinuationDecision("rejected", tuple(recoverable), tuple(recoverable))
    return ContinuationDecision("exact")


def continue_handoff(
    handoff: EstimateHandoff,
    *,
    required_memory: Sequence[str] = (),
    required_parameter_ids: Sequence[str] = (),
    expected_ephemeris_digest: str | None = None,
    expected_force_plan_digest: str | None = None,
    require_cross_terms: bool = False,
    initialize_if_incomplete: bool = False,
    allow_segment_break: bool = False,
) -> ContinuationDecision:
    """Return a restart decision, raising unless the requested path is declared."""

    decision = assess_continuation(
        handoff,
        required_memory=required_memory,
        required_parameter_ids=required_parameter_ids,
        expected_ephemeris_digest=expected_ephemeris_digest,
        expected_force_plan_digest=expected_force_plan_digest,
        require_cross_terms=require_cross_terms,
        allow_initialization=initialize_if_incomplete,
        allow_segment_break=allow_segment_break,
    )
    if decision.mode == "rejected":
        raise ContinuationRejected("; ".join(decision.reasons))
    return decision


def map_continuation_memory(
    handoff: EstimateHandoff,
    origin_map: OriginMap,
    *,
    numeric_backend: str = "rust",
    **continuation_kwargs: Any,
) -> ContinuationDecision:
    """Check continuation after applying the declared coordinate map to memory."""

    mapped = map_estimate_handoff(handoff, origin_map, numeric_backend=numeric_backend)
    return continue_handoff(mapped, **continuation_kwargs)


def _delta_metrics(left: Any, right: Any) -> tuple[float, float]:
    a = np.asarray(left, dtype=float)
    b = np.asarray(right, dtype=float)
    if a.shape != b.shape or not np.all(np.isfinite(a)) or not np.all(np.isfinite(b)):
        raise EstimateHandoffError("overlap quantities must have equal finite shapes")
    delta = np.abs(a - b)
    return float(np.max(delta)) if delta.size else 0.0, float(np.linalg.norm(delta))


def compare_overlap(
    left: EstimateHandoff,
    right: EstimateHandoff,
    *,
    observables_left: Sequence[float] | None = None,
    observables_right: Sequence[float] | None = None,
    process_increment_left: Sequence[float] | None = None,
    process_increment_right: Sequence[float] | None = None,
    state_tolerance: float = 1e-9,
    covariance_tolerance: float = 1e-9,
    observable_tolerance: float = 1e-9,
    process_tolerance: float = 1e-9,
    require_matching_models: bool = True,
) -> dict[str, Any]:
    """Compare two representations over an overlap without hiding model changes."""

    if left.object_id != right.object_id:
        raise EstimateHandoffError("overlap objects differ")
    if left.boundary_epoch_tai_s != right.boundary_epoch_tai_s:
        raise EstimateHandoffError("overlap epochs differ")
    state_max, state_norm = _delta_metrics(left.estimated_state, right.estimated_state)
    covariance_max, covariance_norm = _delta_metrics(left.covariance, right.covariance)
    result: dict[str, Any] = {
        "object_id": left.object_id,
        "epoch_tai_s": left.boundary_epoch_tai_s,
        "state_max_abs": state_max,
        "state_l2": state_norm,
        "covariance_max_abs": covariance_max,
        "covariance_l2": covariance_norm,
        "models_match": (
            left.process_model == right.process_model and left.reference_digests == right.reference_digests
        ),
    }
    if (observables_left is None) != (observables_right is None):
        raise EstimateHandoffError("both overlap observable arrays are required")
    if observables_left is not None:
        result["observable_max_abs"], result["observable_l2"] = _delta_metrics(observables_left, observables_right)
    if (process_increment_left is None) != (process_increment_right is None):
        raise EstimateHandoffError("both process-increment arrays are required")
    if process_increment_left is not None:
        result["process_increment_max_abs"], result["process_increment_l2"] = _delta_metrics(
            process_increment_left, process_increment_right
        )
    result["equivalent"] = bool(
        (not require_matching_models or result["models_match"])
        and result["state_max_abs"] <= _finite_scalar(state_tolerance, "state_tolerance")
        and result["covariance_max_abs"] <= _finite_scalar(covariance_tolerance, "covariance_tolerance")
        and (
            "observable_max_abs" not in result
            or result["observable_max_abs"] <= _finite_scalar(observable_tolerance, "observable_tolerance")
        )
        and (
            "process_increment_max_abs" not in result
            or result["process_increment_max_abs"] <= _finite_scalar(process_tolerance, "process_tolerance")
        )
    )
    return result


# Descriptive aliases for callers which use transform terminology.
transform_estimate_handoff = map_estimate_handoff
transform_distribution = map_distribution
evaluate_continuation = assess_continuation
compare_handoff_overlap = compare_overlap

__all__ = [
    "SCHEMA",
    "SCHEMA_VERSION",
    "STATE_ORDER",
    "EstimateHandoffError",
    "ContinuationRejected",
    "StateDistribution",
    "OriginMap",
    "EstimateHandoff",
    "ContinuationDecision",
    "validate_event_order",
    "record_boundary_event",
    "map_distribution",
    "map_transition",
    "map_filter_memory",
    "map_estimate_handoff",
    "transform_distribution",
    "transform_estimate_handoff",
    "account_for_trigger_time_uncertainty",
    "assess_continuation",
    "evaluate_continuation",
    "continue_handoff",
    "map_continuation_memory",
    "compare_overlap",
    "compare_handoff_overlap",
]
