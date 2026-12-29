"""Validated interchange values, independent of file syntax and simulation."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from sim.frame_time import Epoch
from sim.trajectory import TrajectoryEvent, TrajectoryHistoryError

MAX_BYTES = 64 * 1024 * 1024
MAX_SAMPLES = 200_000
MAX_OBJECTS = 10_000


class DataIOError(ValueError):
    """Invalid data, unsupported profile, or an unsafe/lossy conversion."""


def reject_booleans(value):
    if isinstance(value, (bool, np.bool_)):
        raise DataIOError("Numeric data must not contain booleans.")
    if isinstance(value, (list, tuple)):
        for item in value:
            reject_booleans(item)
    elif isinstance(value, np.ndarray) and value.dtype.kind in {"b", "O"}:
        for item in value.flat:
            reject_booleans(item)


def finite_array(value: Any, shape: tuple[int, ...], label: str) -> np.ndarray:
    reject_booleans(value)
    try:
        result = np.array(value, dtype=float, copy=True)
    except (ValueError, TypeError, OverflowError) as exc:
        raise DataIOError(f"{label} must be numeric.") from exc
    if result.shape != shape or not np.all(np.isfinite(result)):
        raise DataIOError(f"{label} requires finite values with shape {shape}.")
    result.flags.writeable = False
    return result


def text(value: str, label: str) -> str:
    if not isinstance(value, str) or not value.strip() or any(ord(c) < 32 for c in value):
        raise DataIOError(f"{label} must be nonempty text without control characters.")
    return value.strip()


def validated_times(value: Any) -> np.ndarray:
    reject_booleans(value)
    try:
        result = np.array(value, dtype=float, copy=True)
    except (ValueError, TypeError, OverflowError) as exc:
        raise DataIOError("Sample times must be numeric.") from exc
    if result.ndim != 1 or not 1 <= len(result) <= MAX_SAMPLES:
        raise DataIOError(f"Expected 1..{MAX_SAMPLES} sample times.")
    if not np.all(np.isfinite(result)) or np.any(np.diff(result) <= 0):
        raise DataIOError("Sample times must be finite and strictly increasing.")
    result.flags.writeable = False
    return result


def _check_covariance_block(matrices: np.ndarray) -> None:
    scale = np.maximum(np.max(np.abs(matrices), axis=(-2, -1)), 1e-30)
    tolerance = scale * 1e-12
    if not np.allclose(matrices, matrices.swapaxes(-2, -1), atol=tolerance[..., None, None], rtol=1e-12):
        raise DataIOError("Covariance must be symmetric.")
    if np.any(np.linalg.eigvalsh(matrices).min(axis=-1) < -tolerance):
        raise DataIOError("Covariance must be positive semidefinite.")


def _validate_covariances(matrices: np.ndarray) -> None:
    # Bound temporary arrays while dispatching the same 6x6 checks in batches.
    for start in range(0, len(matrices), 1024):
        block = matrices[start : start + 1024]
        if len(block) > 1:
            try:
                with np.errstate(all="raise"):
                    _check_covariance_block(block)
                continue
            except (DataIOError, FloatingPointError, np.linalg.LinAlgError):
                # Replay in source order so a later symmetry failure cannot
                # hide an earlier PSD error or change NumPy warning behavior.
                pass
        for matrix in block:
            _check_covariance_block(matrix)


@dataclass(frozen=True)
class Trajectory:
    """One object's PV history; km, km/s, SI elapsed seconds from epoch.

    The frame is named explicitly. No generic ECI/ECEF aliases are inferred.
    Covariance samples can have their own epochs; they are never fabricated.
    """

    object_id: str
    center: str
    frame: str
    epoch: Epoch
    times_s: np.ndarray
    states: np.ndarray
    object_name: str = ""
    covariance_times_s: np.ndarray | None = None
    covariances: np.ndarray | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        for name in ("object_id", "center", "frame"):
            object.__setattr__(self, name, text(getattr(self, name), name))
        if self.frame.upper() in {"ECI", "ECEF", "J2000"}:
            raise DataIOError("Use a named frame (EME2000, GCRF, TEME, ITRF, or SPICE:<name>).")
        if not isinstance(self.epoch, Epoch):
            raise DataIOError("Trajectory epoch must be a physical Epoch.")
        times = validated_times(self.times_s)
        object.__setattr__(self, "times_s", times)
        object.__setattr__(self, "states", finite_array(self.states, (len(times), 6), "PV states"))
        if (self.covariances is None) != (self.covariance_times_s is None):
            raise DataIOError("Covariance requires both epochs and full matrices.")
        if self.covariances is not None:
            ct = validated_times(self.covariance_times_s)
            cv = finite_array(self.covariances, (len(ct), 6, 6), "Cartesian covariance")
            _validate_covariances(cv)
            if ct[0] < times[0] or ct[-1] > times[-1]:
                raise DataIOError("Covariance epochs must lie within trajectory coverage.")
            object.__setattr__(self, "covariance_times_s", ct)
            object.__setattr__(self, "covariances", cv)
        if not isinstance(self.metadata, dict):
            raise DataIOError("Trajectory metadata must be a mapping.")
        breaks = self.metadata.get("discontinuity_sample_indices", ())
        if not isinstance(breaks, (list, tuple)) or any(
            type(index) is not int or not 0 <= index < len(times) for index in breaks
        ):
            raise DataIOError("Trajectory discontinuity indices must be integers within the sampled trajectory.")
        if "trajectory_events" in self.metadata:
            self._validate_events(set(breaks))
        json.dumps(self.metadata, allow_nan=False)

    def _validate_events(self, breaks: set[int]) -> None:
        events = self.metadata["trajectory_events"]
        if not isinstance(events, (list, tuple)):
            raise DataIOError("Trajectory events must be a sequence.")
        indices, ids = set(), set()
        for raw in events:
            try:
                event = TrajectoryEvent.from_mapping(raw)
            except TrajectoryHistoryError as exc:
                raise DataIOError(f"Invalid trajectory event: {exc}") from exc
            index = event.sample_index
            if event.object_id != self.object_id or event.frame.lower() != "eci":
                raise DataIOError("Trajectory event must identify the same object and use canonical ECI.")
            if index in indices or event.event_id in ids:
                raise DataIOError("Trajectory event identifiers and sample indices must be unique.")
            indices.add(index)
            ids.add(event.event_id)
            if index >= len(self.times_s) or abs(event.time_s - self.times_s[index]) > 1e-9:
                raise DataIOError("Trajectory event time does not match its retained sample.")
            if index and index not in breaks:
                raise DataIOError("Missing discontinuity for a retained trajectory event.")
            # Events retain the original ECI evidence across frame transforms.
            if self.center.upper() == "EARTH" and self.frame.upper() == "EME2000" and not np.allclose(
                event.post_state_eci, self.states[index], rtol=0, atol=1e-9
            ):
                raise DataIOError("Trajectory event differs from the saved post-event state.")


@dataclass(frozen=True)
class AttitudeHistory:
    """Hamilton scalar-first quaternions rotating reference vectors to body.

    Angular rates, when present, are body angular velocity relative to the
    reference, expressed in body coordinates in rad/s.
    """

    object_id: str
    reference_frame: str
    body_frame: str
    epoch: Epoch
    times_s: np.ndarray
    quaternions: np.ndarray
    rates_rad_s: np.ndarray | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        for name in ("object_id", "reference_frame", "body_frame"):
            object.__setattr__(self, name, text(getattr(self, name), name))
        if not isinstance(self.epoch, Epoch):
            raise DataIOError("Attitude epoch must be a physical Epoch.")
        times = validated_times(self.times_s)
        q = finite_array(self.quaternions, (len(times), 4), "quaternions")
        if not np.allclose(np.linalg.norm(q, axis=1), 1.0, atol=1e-8, rtol=0):
            raise DataIOError("Attitude quaternions must be unit length; no silent normalization.")
        object.__setattr__(self, "times_s", times)
        object.__setattr__(self, "quaternions", q)
        if self.rates_rad_s is not None:
            object.__setattr__(self, "rates_rad_s", finite_array(self.rates_rad_s, (len(times), 3), "angular rates"))
        json.dumps(self.metadata, allow_nan=False)
