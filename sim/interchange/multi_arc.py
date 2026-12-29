"""Versioned multi-arc estimate continuity and fixed-interval smoothing.

The central-body handoff contract describes one boundary.  This module adds
the small amount of state needed when a solution is processed as several
arcs.  It keeps a joint Cartesian state and estimated parameters together,
maps them through an :class:`~sim.interchange.estimate_handoff.OriginMap`,
retains process noise and events, and serializes a content-bound checkpoint.

The numerical smoother is the standard Rauch--Tung--Striebel recursion.  The
caller supplies the transition and predicted distribution owned by its
estimator.  No propagator or measurement model is hidden here.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from copy import deepcopy
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import numpy as np

from sim.dynamics.planetary.resources import semantic_digest
from sim.numeric_backend import normalize_numeric_backend

from .estimate_handoff import (
    ContinuationRejected,
    EstimateHandoffError,
    OriginMap,
    StateDistribution,
    _jsonable,
    _matrix,
    _text,
    validate_event_order,
)

SCHEMA = "oel.multi_arc_continuity.v1"
SCHEMA_VERSION = 1


def _finite_epoch(value: Any, name: str) -> float:
    try:
        value = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise EstimateHandoffError(f"{name} must be finite") from exc
    if not np.isfinite(value):
        raise EstimateHandoffError(f"{name} must be finite")
    return value


def _covariance(value: Any, dimension: int, name: str = "covariance") -> np.ndarray:
    matrix = np.asarray(value, dtype=float)
    if matrix.shape != (dimension, dimension) or not np.all(np.isfinite(matrix)):
        raise EstimateHandoffError(f"{name} must be a finite {dimension}x{dimension} matrix")
    if not np.allclose(matrix, matrix.T, atol=1e-12, rtol=1e-10):
        raise EstimateHandoffError(f"{name} must be symmetric")
    matrix = 0.5 * (matrix + matrix.T)
    eigenvalues = np.linalg.eigvalsh(matrix)
    if np.min(eigenvalues) < -1.0e-10 * max(1.0, float(np.max(np.abs(eigenvalues)))):
        raise EstimateHandoffError(f"{name} must be positive semidefinite")
    return matrix


@dataclass(frozen=True, slots=True)
class JointDistribution:
    """A six-state distribution with explicitly named nuisance parameters."""

    vector: np.ndarray
    covariance: np.ndarray
    parameter_ids: Sequence[str] = ()
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        vector = np.asarray(self.vector, dtype=float).reshape(-1)
        if vector.size < 6 or not np.all(np.isfinite(vector)):
            raise EstimateHandoffError("joint distribution vector must contain six finite state values")
        parameters = tuple(_text(item, "parameter id") for item in self.parameter_ids)
        if len(set(parameters)) != len(parameters):
            raise EstimateHandoffError("duplicate parameter id")
        if vector.size != 6 + len(parameters):
            raise EstimateHandoffError("joint vector length must equal six plus parameter count")
        covariance = _covariance(self.covariance, vector.size)
        object.__setattr__(self, "vector", np.asarray(vector, dtype=float).copy())
        object.__setattr__(self, "covariance", covariance)
        object.__setattr__(self, "parameter_ids", parameters)
        object.__setattr__(self, "metadata", _jsonable(dict(self.metadata), "metadata"))
        self.vector.flags.writeable = False
        self.covariance.flags.writeable = False

    @property
    def state(self) -> np.ndarray:
        return self.vector[:6]

    @property
    def parameters(self) -> np.ndarray:
        return self.vector[6:]

    @property
    def state_parameter_cross_covariance(self) -> np.ndarray:
        return self.covariance[:6, 6:]

    def to_dict(self) -> dict[str, Any]:
        return {
            "vector": self.vector.tolist(),
            "covariance": self.covariance.tolist(),
            "parameter_ids": list(self.parameter_ids),
            "metadata": deepcopy(dict(self.metadata)),
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> JointDistribution:
        return cls(
            payload["vector"],
            payload["covariance"],
            payload.get("parameter_ids", ()),
            payload.get("metadata", {}),
        )


def joint_from_distribution(
    distribution: StateDistribution,
    parameter_values: Sequence[float] = (),
    parameter_covariance: Sequence[Sequence[float]] | None = None,
    parameter_ids: Sequence[str] = (),
) -> JointDistribution:
    """Build a joint state/parameter distribution from an existing handoff."""

    if not isinstance(distribution, StateDistribution):
        raise EstimateHandoffError("distribution must be a StateDistribution")
    values = np.asarray(parameter_values, dtype=float).reshape(-1)
    ids = tuple(parameter_ids)
    if values.size != len(ids):
        raise EstimateHandoffError("parameter values and ids have different lengths")
    if parameter_covariance is None:
        parameter_covariance = np.zeros((values.size, values.size))
    parameter_covariance = _covariance(parameter_covariance, values.size) if values.size else np.zeros((0, 0))
    covariance = np.zeros((6 + values.size, 6 + values.size))
    covariance[:6, :6] = distribution.covariance
    covariance[6:, 6:] = parameter_covariance
    if values.size and distribution.parameter_cross_covariance is not None:
        cross = np.asarray(distribution.parameter_cross_covariance, dtype=float)
        if cross.shape != (6, values.size):
            raise EstimateHandoffError("state/parameter cross-covariance has the wrong shape")
        covariance[:6, 6:] = cross
        covariance[6:, :6] = cross.T
    return JointDistribution(np.r_[distribution.state, values], covariance, ids, distribution.metadata)


def map_joint_distribution(distribution: JointDistribution, origin_map: OriginMap) -> JointDistribution:
    """Map state rows and preserve parameter covariance and cross terms."""

    if not isinstance(distribution, JointDistribution) or not isinstance(origin_map, OriginMap):
        raise EstimateHandoffError("map_joint_distribution requires a JointDistribution and OriginMap")
    jacobian = np.eye(distribution.vector.size)
    jacobian[:6, :6] = origin_map.jacobian
    vector = jacobian @ distribution.vector
    vector[:6] += origin_map.offset
    covariance = jacobian @ distribution.covariance @ jacobian.T
    if origin_map.mapping_covariance is not None:
        covariance[:6, :6] += origin_map.mapping_covariance
        if origin_map.mapping_cross_covariance is not None:
            cross = origin_map.mapping_cross_covariance
            covariance[:6, :6] += origin_map.jacobian @ cross + cross.T @ origin_map.jacobian.T
    return JointDistribution(vector, covariance, distribution.parameter_ids, distribution.metadata)


@dataclass(frozen=True, slots=True)
class ArcNode:
    """One filtered node and the prediction entering it."""

    epoch_tai_s: float
    center_id: str
    frame: str
    filtered: JointDistribution
    predicted: JointDistribution | None = None
    transition_from_previous: np.ndarray | None = None
    process_noise_from_previous: np.ndarray | None = None
    events: Sequence[Mapping[str, Any]] = ()
    measurement_ids: Sequence[str] = ()
    force_plan_digest: str | None = None
    ephemeris_digest: str | None = None

    def __post_init__(self) -> None:
        epoch = _finite_epoch(self.epoch_tai_s, "epoch_tai_s")
        center, frame = _text(self.center_id, "center_id"), _text(self.frame, "frame")
        if not isinstance(self.filtered, JointDistribution):
            raise EstimateHandoffError("filtered must be a JointDistribution")
        if self.predicted is not None:
            if not isinstance(self.predicted, JointDistribution):
                raise EstimateHandoffError("predicted must be a JointDistribution")
            if self.predicted.parameter_ids != self.filtered.parameter_ids:
                raise EstimateHandoffError("predicted and filtered parameter identifiers differ")
        dimension = self.filtered.vector.size
        transition = (
            None
            if self.transition_from_previous is None
            else _matrix(self.transition_from_previous, (dimension, dimension), "transition_from_previous")
        )
        process = (
            None
            if self.process_noise_from_previous is None
            else _covariance(self.process_noise_from_previous, dimension, "process_noise_from_previous")
        )
        events = tuple(_jsonable(dict(event), "events item") for event in self.events)
        validate_event_order(events)
        object.__setattr__(self, "epoch_tai_s", epoch)
        object.__setattr__(self, "center_id", center)
        object.__setattr__(self, "frame", frame)
        object.__setattr__(self, "transition_from_previous", transition)
        object.__setattr__(self, "process_noise_from_previous", process)
        object.__setattr__(self, "events", events)
        object.__setattr__(
            self, "measurement_ids", tuple(_text(item, "measurement id") for item in self.measurement_ids)
        )
        for name in ("force_plan_digest", "ephemeris_digest"):
            value = getattr(self, name)
            if value is not None:
                _text(value, name)

    def to_dict(self) -> dict[str, Any]:
        return {
            "epoch_tai_s": self.epoch_tai_s,
            "center_id": self.center_id,
            "frame": self.frame,
            "filtered": self.filtered.to_dict(),
            "predicted": None if self.predicted is None else self.predicted.to_dict(),
            "transition_from_previous": None
            if self.transition_from_previous is None
            else self.transition_from_previous.tolist(),
            "process_noise_from_previous": None
            if self.process_noise_from_previous is None
            else self.process_noise_from_previous.tolist(),
            "events": deepcopy(list(self.events)),
            "measurement_ids": list(self.measurement_ids),
            "force_plan_digest": self.force_plan_digest,
            "ephemeris_digest": self.ephemeris_digest,
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> ArcNode:
        return cls(
            payload["epoch_tai_s"],
            payload["center_id"],
            payload["frame"],
            JointDistribution.from_dict(payload["filtered"]),
            None if payload.get("predicted") is None else JointDistribution.from_dict(payload["predicted"]),
            payload.get("transition_from_previous"),
            payload.get("process_noise_from_previous"),
            payload.get("events", ()),
            payload.get("measurement_ids", ()),
            payload.get("force_plan_digest"),
            payload.get("ephemeris_digest"),
        )


def _map_transition_joint(transition: np.ndarray, origin_map: OriginMap, dimension: int) -> np.ndarray:
    if dimension == 6:
        return origin_map.jacobian @ transition
    result = np.eye(dimension)
    result[:6, :6] = origin_map.jacobian
    return result @ transition


def apply_origin_change(node: ArcNode, origin_map: OriginMap, *, event: Mapping[str, Any] | None = None) -> ArcNode:
    """Map a node at its common epoch and append a coordinate-change event."""

    for source, actual in (
        (origin_map.source_force_plan_digest, node.force_plan_digest),
        (origin_map.source_ephemeris_digest, node.ephemeris_digest),
    ):
        if source is not None and source != actual:
            raise ContinuationRejected("origin map is bound to a different source model")
    if origin_map.mapping_cross_covariance is not None:
        raise ContinuationRejected("correlated map errors require a conditional cross-time transition")
    if not origin_map.invertible:
        raise ContinuationRejected("multi-arc smoothing requires an invertible origin change")
    if node.center_id != origin_map.source_center_id or node.frame != origin_map.source_frame:
        raise EstimateHandoffError("origin change does not match current arc representation")
    if origin_map.epoch_tai_s is not None and origin_map.epoch_tai_s != node.epoch_tai_s:
        raise EstimateHandoffError("origin change epoch differs from arc node")
    mapped = map_joint_distribution(node.filtered, origin_map)
    predicted = None if node.predicted is None else map_joint_distribution(node.predicted, origin_map)
    transition = None
    if node.transition_from_previous is not None:
        transition = _map_transition_joint(node.transition_from_previous, origin_map, mapped.vector.size)
    process_noise = node.process_noise_from_previous
    if process_noise is not None:
        jacobian = np.eye(mapped.vector.size)
        jacobian[:6, :6] = origin_map.jacobian
        process_noise = jacobian @ process_noise @ jacobian.T
    if origin_map.mapping_covariance is not None:
        if process_noise is None:
            process_noise = np.zeros((mapped.vector.size,) * 2)
        process_noise[:6, :6] += origin_map.mapping_covariance
    entry = dict(event or {})
    entry.setdefault("event_id", origin_map.event_id or f"origin-change:{node.epoch_tai_s:.9f}")
    entry.update(
        kind="coordinate_change",
        epoch_tai_s=node.epoch_tai_s,
        source_center_id=node.center_id,
        target_center_id=origin_map.target_center_id,
        source_frame=node.frame,
        target_frame=origin_map.target_frame,
        source_force_plan_digest=node.force_plan_digest,
        source_ephemeris_digest=node.ephemeris_digest,
        target_force_plan_digest=origin_map.target_force_plan_digest or node.force_plan_digest,
        target_ephemeris_digest=origin_map.target_ephemeris_digest or node.ephemeris_digest,
        coordinate_only=True,
        burn_applied=False,
    )
    return ArcNode(
        node.epoch_tai_s,
        origin_map.target_center_id,
        origin_map.target_frame,
        mapped,
        predicted,
        transition,
        process_noise,
        (*node.events, entry),
        node.measurement_ids,
        node.force_plan_digest if origin_map.target_force_plan_digest is None else origin_map.target_force_plan_digest,
        node.ephemeris_digest if origin_map.target_ephemeris_digest is None else origin_map.target_ephemeris_digest,
    )


def _check_history(nodes):
    seen = set()
    event_ids = set()
    for i, node in enumerate(nodes):
        if node.filtered.parameter_ids != nodes[0].filtered.parameter_ids:
            raise ContinuationRejected("parameter order changed across arcs")
        if node.filtered.metadata.get("smoothed"):
            raise ContinuationRejected("expected filtered history, received smoothed nodes")
        for mid in node.measurement_ids:
            if mid in seen:
                raise EstimateHandoffError("measurement applied more than once")
            seen.add(mid)
        for event in node.events:
            if "event_id" in event:
                if event["event_id"] in event_ids:
                    raise EstimateHandoffError("event applied more than once")
                event_ids.add(event["event_id"])
        if not i:
            continue
        prev = nodes[i - 1]
        if node.transition_from_previous is None or node.predicted is None or node.process_noise_from_previous is None:
            raise ContinuationRejected("incomplete prediction, transition or process noise at arc boundary")
        events = [e for e in node.events if e.get("kind") == "coordinate_change"]
        fields = ("center_id", "frame", "force_plan_digest", "ephemeris_digest")
        if events or any(getattr(node, field) != getattr(prev, field) for field in fields):
            if (
                len(events) != 1
                or events[0].get("epoch_tai_s") != node.epoch_tai_s
                or any(
                    events[0].get(f"{side}_{field}") != getattr(boundary, field)
                    for field in fields
                    for side, boundary in (("source", prev), ("target", node))
                )
            ):
                raise ContinuationRejected("unaccounted representation or model change")
    return seen


def fixed_interval_smooth(nodes: Sequence[ArcNode], *, numeric_backend: str = "rust") -> tuple[ArcNode, ...]:
    """Run RTS smoothing and retain cross-time covariance in each node."""

    backend = normalize_numeric_backend(numeric_backend)

    values = tuple(nodes)
    if len(values) < 2:
        return values
    if any(not isinstance(item, ArcNode) for item in values):
        raise EstimateHandoffError("smoother requires ArcNode values")
    if any(values[i].epoch_tai_s >= values[i + 1].epoch_tai_s for i in range(len(values) - 1)):
        raise EstimateHandoffError("arc nodes must be strictly chronological")
    _check_history(values)
    dimensions = {item.filtered.vector.size for item in values}
    if len(dimensions) != 1:
        raise EstimateHandoffError("all smoothing nodes must have the same joint dimension")
    smooth_states = [np.array(item.filtered.vector, copy=True) for item in values]
    smooth_covariances = [np.array(item.filtered.covariance, copy=True) for item in values]
    cross_terms: list[np.ndarray | None] = [None] * len(values)
    if backend == "rust":
        from sim.rust_estimation_backend import rts_rows, rts_smooth

        following_nodes = values[1:]
        if any(r.predicted is None or r.transition_from_previous is None for r in following_nodes):
            raise EstimateHandoffError("smoothing requires transition and predicted distribution at every boundary")

        def reject_singular(left, right):
            raise EstimateHandoffError("predicted covariance is singular")

        smooth_states, smooth_covariances, cross = rts_smooth(
            rts_rows(smooth_states, smooth_covariances),
            rts_rows([r.predicted.vector for r in following_nodes], [r.predicted.covariance for r in following_nodes]),
            np.stack([r.transition_from_previous for r in following_nodes]),
            [1] * len(following_nodes), lag=None, normalize=False, stabilize=lambda p: 0.5 * (p + p.T),
            singular=reject_singular, with_cross=True,
        )
        cross_terms[:-1] = cross
    else:
        _reference_smooth(values, smooth_states, smooth_covariances, cross_terms)
    return _smoothed_nodes(values, smooth_states, smooth_covariances, cross_terms)


def _reference_smooth(values, smooth_states, smooth_covariances, cross_terms):
    for index in range(len(values) - 2, -1, -1):
        current, following = values[index], values[index + 1]
        transition = following.transition_from_previous
        predicted = following.predicted
        if transition is None or predicted is None:
            raise EstimateHandoffError("smoothing requires transition and predicted distribution at every boundary")
        try:
            gain = np.linalg.solve(predicted.covariance, transition @ current.filtered.covariance).T
        except np.linalg.LinAlgError as exc:
            raise EstimateHandoffError("predicted covariance is singular") from exc
        smooth_states[index] = current.filtered.vector + gain @ (smooth_states[index + 1] - predicted.vector)
        smooth_covariances[index] = (
            current.filtered.covariance + gain @ (smooth_covariances[index + 1] - predicted.covariance) @ gain.T
        )
        smooth_covariances[index] = 0.5 * (smooth_covariances[index] + smooth_covariances[index].T)
        cross_terms[index] = gain @ smooth_covariances[index + 1]


def _smoothed_nodes(values, smooth_states, smooth_covariances, cross_terms):
    result = []
    for index, node in enumerate(values):
        metadata = dict(node.filtered.metadata, smoother="rts", smoothed=True)
        if cross_terms[index] is not None:
            metadata["cross_time_covariance_to_next"] = cross_terms[index].tolist()
        smoothed = JointDistribution(
            smooth_states[index], smooth_covariances[index], node.filtered.parameter_ids, metadata
        )
        event = {"event_id": f"smooth:{node.epoch_tai_s:.9f}", "kind": "smoothing", "epoch_tai_s": node.epoch_tai_s}
        result.append(replace(node, filtered=smoothed, events=(*node.events, event)))
    return tuple(result)


@dataclass(frozen=True, slots=True)
class MultiArcCheckpoint:
    """Content-bound checkpoint for replaying a multi-arc solution."""

    revision_id: str
    nodes: tuple[ArcNode, ...]
    as_issued_forecasts: Mapping[str, Any] = field(default_factory=dict)
    measurement_ids: tuple[str, ...] = ()
    events: tuple[Mapping[str, Any], ...] = ()
    force_plan_digest: str | None = None
    ephemeris_digest: str | None = None
    status: str = "complete"

    def __post_init__(self) -> None:
        revision = _text(self.revision_id, "revision_id")
        nodes = tuple(self.nodes)
        if not nodes:
            raise EstimateHandoffError("checkpoint requires at least one arc node")
        if any(not isinstance(node, ArcNode) for node in nodes):
            raise EstimateHandoffError("checkpoint nodes must be ArcNode values")
        if any(nodes[i].epoch_tai_s >= nodes[i + 1].epoch_tai_s for i in range(len(nodes) - 1)):
            raise EstimateHandoffError("checkpoint nodes must be chronological")
        parameter_ids = nodes[0].filtered.parameter_ids
        if any(node.filtered.parameter_ids != parameter_ids for node in nodes[1:]):
            raise EstimateHandoffError("checkpoint parameter identifier order changed between arcs")
        events = tuple(_jsonable(dict(item), "checkpoint event") for item in self.events)
        validate_event_order(events)
        status = _text(self.status, "status")
        if status not in {"complete", "partial", "replay_required"}:
            raise EstimateHandoffError("unsupported checkpoint status")
        object.__setattr__(self, "revision_id", revision)
        object.__setattr__(self, "nodes", nodes)
        object.__setattr__(
            self, "as_issued_forecasts", _jsonable(dict(self.as_issued_forecasts), "as_issued_forecasts")
        )
        object.__setattr__(
            self, "measurement_ids", tuple(_text(item, "measurement id") for item in self.measurement_ids)
        )
        object.__setattr__(self, "events", events)
        object.__setattr__(self, "status", status)

    def to_dict(self) -> dict[str, Any]:
        content = {
            "schema": SCHEMA,
            "schema_version": SCHEMA_VERSION,
            "revision_id": self.revision_id,
            "nodes": [node.to_dict() for node in self.nodes],
            "as_issued_forecasts": deepcopy(dict(self.as_issued_forecasts)),
            "measurement_ids": list(self.measurement_ids),
            "events": deepcopy(list(self.events)),
            "force_plan_digest": self.force_plan_digest,
            "ephemeris_digest": self.ephemeris_digest,
            "status": self.status,
        }
        return {**content, "sha256": semantic_digest(content)}

    @property
    def digest(self) -> str:
        return self.to_dict()["sha256"]

    def write(self, path: str | Path) -> Path:
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(json.dumps(self.to_dict(), indent=2, sort_keys=True) + "\n", encoding="utf-8")
        return destination

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> MultiArcCheckpoint:
        if payload.get("schema") != SCHEMA or payload.get("schema_version") != SCHEMA_VERSION:
            raise EstimateHandoffError("unsupported multi-arc checkpoint schema")
        supplied = payload.get("sha256")
        content = deepcopy(dict(payload))
        content.pop("sha256", None)
        if supplied is None:
            raise EstimateHandoffError("multi-arc checkpoint sha256 is required")
        if supplied != semantic_digest(content):
            raise EstimateHandoffError("multi-arc checkpoint sha256 does not match content")
        return cls(
            content["revision_id"],
            tuple(ArcNode.from_dict(item) for item in content["nodes"]),
            content.get("as_issued_forecasts", {}),
            tuple(content.get("measurement_ids", ())),
            tuple(content.get("events", ())),
            content.get("force_plan_digest"),
            content.get("ephemeris_digest"),
            content.get("status", "complete"),
        )

    @classmethod
    def read(cls, path: str | Path) -> MultiArcCheckpoint:
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))

    def resume(
        self,
        *,
        expected_force_plan_digest: str | None = None,
        expected_ephemeris_digest: str | None = None,
        required_status: str = "complete",
    ) -> MultiArcCheckpoint:
        """Validate identity before a consumer resumes the arc."""

        if self.status != required_status:
            raise ContinuationRejected(f"checkpoint status is {self.status!r}, expected {required_status!r}")
        if expected_force_plan_digest is not None and self.force_plan_digest != expected_force_plan_digest:
            raise ContinuationRejected("checkpoint force-plan digest is stale or absent")
        if expected_ephemeris_digest is not None and self.ephemeris_digest != expected_ephemeris_digest:
            raise ContinuationRejected("checkpoint ephemeris digest is stale or absent")
        ids = _check_history(self.nodes)
        if set(self.measurement_ids) != ids or len(self.measurement_ids) != len(ids):
            raise ContinuationRejected("measurement ledger differs from filtered history")
        if self.nodes[-1].force_plan_digest != self.force_plan_digest:
            raise ContinuationRejected("checkpoint force-plan digest differs from final node")
        if self.nodes[-1].ephemeris_digest != self.ephemeris_digest:
            raise ContinuationRejected("checkpoint ephemeris digest differs from final node")
        return self


def replay_with_late_observation(
    checkpoint: MultiArcCheckpoint,
    late_epoch_tai_s: float,
    late_measurement_id: str,
    *,
    as_issued_forecast: Mapping[str, Any] | None = None,
    recompute: Any | None = None,
) -> MultiArcCheckpoint:
    """Create a child revision while preserving the prior issued forecast.

    When ``recompute`` is supplied it receives ``(nodes, epoch, id)`` and must
    return the recomputed chronological node sequence with existing
    measurements at their original epochs.  The callback is the
    estimator owner, so a late observation causes real forward replay while
    this contract preserves the as-issued packet and revision ledger.
    """

    checkpoint.resume()
    epoch = _finite_epoch(late_epoch_tai_s, "late_epoch_tai_s")
    measurement_id = _text(late_measurement_id, "late_measurement_id")
    if measurement_id in checkpoint.measurement_ids:
        raise EstimateHandoffError("late measurement is already present in checkpoint")
    if not checkpoint.nodes[0].epoch_tai_s <= epoch <= checkpoint.nodes[-1].epoch_tai_s:
        raise EstimateHandoffError("late observation is outside the checkpoint arc")
    nodes = checkpoint.nodes
    if recompute is not None:
        nodes = tuple(recompute(checkpoint.nodes, epoch, measurement_id))
        if not nodes:
            raise EstimateHandoffError("late-observation replay returned no arc nodes")
        if any(not isinstance(node, ArcNode) for node in nodes):
            raise EstimateHandoffError("late-observation replay must return ArcNode values")
        if any(nodes[i].epoch_tai_s >= nodes[i + 1].epoch_tai_s for i in range(len(nodes) - 1)):
            raise EstimateHandoffError("late-observation replay returned non-chronological nodes")
        earlier = [n.to_dict() for n in checkpoint.nodes if n.epoch_tai_s < epoch]
        if earlier != [n.to_dict() for n in nodes if n.epoch_tai_s < epoch]:
            raise ContinuationRejected("late correction changed earlier filtered nodes")
        if nodes[-1].epoch_tai_s != checkpoint.nodes[-1].epoch_tai_s:
            raise ContinuationRejected("replay changed the terminal epoch")
        if not any(n.epoch_tai_s == epoch and measurement_id in n.measurement_ids for n in nodes):
            raise ContinuationRejected("replay omitted the late measurement at its epoch")
        original_epochs = {mid: n.epoch_tai_s for n in checkpoint.nodes for mid in n.measurement_ids}
        for node in nodes:
            for mid in node.measurement_ids:
                if mid in original_epochs and original_epochs[mid] != node.epoch_tai_s:
                    raise ContinuationRejected("replay changed an existing measurement epoch")
    forecasts = dict(checkpoint.as_issued_forecasts)
    if as_issued_forecast is not None:
        if measurement_id in forecasts:
            raise ContinuationRejected("late correction would overwrite an issued forecast")
        forecasts[measurement_id] = _jsonable(dict(as_issued_forecast), "as_issued_forecast")
    event = {
        "event_id": f"late-observation:{measurement_id}",
        # This is a revision ledger event.  Its chronological place in
        # the recomputed measurement sequence is carried by epoch_tai_s,
        # while the append-only checkpoint event list remains valid.
        "kind": "late_data_revision",
        "epoch_tai_s": epoch,
        "measurement_id": measurement_id,
        "replay_required": recompute is None,
        "as_issued_preserved": True,
    }
    child = MultiArcCheckpoint(
        revision_id=f"{checkpoint.revision_id}:late:{measurement_id}",
        nodes=nodes,
        as_issued_forecasts=forecasts,
        measurement_ids=(*checkpoint.measurement_ids, measurement_id),
        events=(*checkpoint.events, event),
        force_plan_digest=checkpoint.force_plan_digest,
        ephemeris_digest=checkpoint.ephemeris_digest,
        status="replay_required" if recompute is None else "complete",
    )
    return child if recompute is None else child.resume()


def resume_forward(
    checkpoint: MultiArcCheckpoint,
    epochs_tai_s: Sequence[float],
    propagate: Any,
    *,
    expected_force_plan_digest: str | None = None,
    expected_ephemeris_digest: str | None = None,
) -> MultiArcCheckpoint:
    """Execute a forward continuation from the final checkpoint node.

    ``propagate`` owns dynamics and filtering.  It receives the current node
    and requested epoch and must return the next :class:`ArcNode`, including
    its predicted distribution, transition and process noise.  This makes a
    restart an actual computation while keeping force and measurement owners
    outside the interchange layer.
    """

    checkpoint.resume(
        expected_force_plan_digest=expected_force_plan_digest,
        expected_ephemeris_digest=expected_ephemeris_digest,
    )
    current = checkpoint.nodes[-1]
    appended: list[ArcNode] = []
    for epoch in epochs_tai_s:
        epoch = _finite_epoch(epoch, "resume epoch")
        if epoch <= current.epoch_tai_s:
            raise ContinuationRejected("resume epochs must be after the checkpoint boundary")
        candidate = propagate(current, epoch)
        if not isinstance(candidate, ArcNode):
            raise EstimateHandoffError("forward continuation callback must return an ArcNode")
        if candidate.epoch_tai_s != epoch:
            raise EstimateHandoffError("forward continuation returned the wrong epoch")
        if (candidate.force_plan_digest, candidate.ephemeris_digest) != (
            current.force_plan_digest,
            current.ephemeris_digest,
        ):
            raise ContinuationRejected("unexpected model change during forward continuation")
        appended.append(candidate)
        current = candidate
    if not appended:
        return checkpoint
    return MultiArcCheckpoint(
        revision_id=f"{checkpoint.revision_id}:resume:{current.epoch_tai_s:.9f}",
        nodes=(*checkpoint.nodes, *appended),
        as_issued_forecasts=checkpoint.as_issued_forecasts,
        measurement_ids=(*checkpoint.measurement_ids, *(mid for n in appended for mid in n.measurement_ids)),
        events=(*checkpoint.events, {"event_id": f"resume:{current.epoch_tai_s:.9f}", "kind": "forward_resume"}),
        force_plan_digest=checkpoint.force_plan_digest,
        ephemeris_digest=checkpoint.ephemeris_digest,
        status="complete",
    ).resume()


__all__ = [
    "SCHEMA",
    "SCHEMA_VERSION",
    "JointDistribution",
    "joint_from_distribution",
    "map_joint_distribution",
    "ArcNode",
    "apply_origin_change",
    "fixed_interval_smooth",
    "MultiArcCheckpoint",
    "replay_with_late_observation",
    "resume_forward",
]
