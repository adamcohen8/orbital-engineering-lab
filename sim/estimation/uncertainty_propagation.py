"""Typed uncertainty assembly, transport, and predictive scoring.

This module is a deliberately small adapter around the maintained uncertainty
owners in :mod:`forecast_verification`, :mod:`nonlinear_covariance`,
:mod:`predictive_distribution`, and :mod:`process_noise_calibration`.

The adapter has two jobs which are easy to get wrong in an investigation:

* give every uncertainty source an identity and provenance, and
* make it impossible to apply the same source twice while constructing a
  covariance budget.

It does not implement a second propagator or estimator.  Linear transport is
delegated to the joint innovation covariance owner.  Nonlinear transport is
delegated to the maintained STM, unscented, and seeded Monte Carlo paths.
Large arrays remain ordinary NumPy arrays for callers that need to operate on
them; packet and digest helpers provide a compact immutable binding for saved
evidence.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any

import numpy as np

from .covariance import validate_covariance
from .forecast_verification import (
    joint_innovation_covariance,
    joint_innovation_covariance_from_initial_partials,
)
from .nonlinear_covariance import (
    ForecastDynamics,
    NonlinearCovarianceComparison,
    NonlinearCovarianceForecast,
    compare_nonlinear_covariance,
    forecast_monte_carlo,
    forecast_stm,
    forecast_unscented,
)
from .predictive_distribution import StudentTPrediction, score_prediction
from .process_noise_calibration import (
    CalibrationArc,
    PhysicalNoiseComponent,
    ProcessNoiseCalibrationResult,
    ProcessNoiseModel,
    calibrate_process_noise,
    process_noise_profile_digest,
)

UNCERTAINTY_PROPAGATION_SCHEMA_VERSION = "oel.uncertainty_propagation.v1"
_TREATMENTS = {"estimated", "assumed", "alternative", "numerical"}


def _json_value(value: Any) -> Any:
    """Convert NumPy containers and reject non-finite packet values."""

    if isinstance(value, np.ndarray):
        return _json_value(value.tolist())
    if isinstance(value, (np.floating, np.integer, np.bool_)):
        return value.item()
    if isinstance(value, Mapping):
        return {str(key): _json_value(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_json_value(item) for item in value]
    if isinstance(value, float) and not np.isfinite(value):
        raise ValueError("uncertainty packets cannot contain non-finite values")
    return value


def _digest(value: Any) -> str:
    payload = json.dumps(_json_value(value), sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _ids(values: Sequence[Any] | None, name: str) -> tuple[str, ...]:
    if values is None:
        return ()
    if isinstance(values, (str, bytes)):
        raise ValueError(f"{name} must be a sequence of source IDs")
    raw = tuple(values)
    if any(value is None or isinstance(value, (bool, np.bool_)) for value in raw):
        raise ValueError(f"{name} must contain unique non-empty source IDs")
    result = tuple(str(value).strip() for value in raw)
    if any(not value for value in result) or len(set(result)) != len(result):
        raise ValueError(f"{name} must contain unique non-empty source IDs")
    return result


def _covariance_array(value: Any, name: str, *, allow_stack: bool = True) -> np.ndarray:
    result = np.asarray(value, dtype=float)
    if result.ndim not in ({2, 3} if allow_stack else {2}) or result.size == 0 or not np.all(np.isfinite(result)):
        suffix = "2-D or 3-D" if allow_stack else "2-D"
        raise ValueError(f"{name} must be a finite non-empty {suffix} covariance")
    if result.shape[-1] != result.shape[-2] or result.shape[-1] == 0:
        raise ValueError(f"{name} must contain square covariance matrices")
    matrices = result if result.ndim == 3 else result[None, ...]
    for index, matrix in enumerate(matrices):
        validate_covariance(matrix, matrix.shape[0], name=f"{name}[{index}]" if result.ndim == 3 else name)
    copied = result.copy()
    copied.flags.writeable = False
    return copied


def _normalize_units(value: Any) -> str | tuple[str, ...]:
    if isinstance(value, str):
        return value
    if isinstance(value, Sequence) and not isinstance(value, (bytes, str)):
        return tuple(str(item) for item in value)
    return str(value)


@dataclass(frozen=True, slots=True)
class UncertaintySource:
    """One named uncertainty source and its declared treatment.

    ``covariance`` may be one covariance matrix or a stack of one matrix per
    epoch.  A three-dimensional stack is useful for process noise; state and
    measurement sources normally use a two-dimensional matrix.  ``scope`` is
    descriptive and is retained in packets so a caller can distinguish an
    initial state, measurement, process, parameter, environment, model,
    behavior, or numerical contribution.
    """

    source_id: str
    kind: str
    covariance: np.ndarray
    scope: str = "state"
    treatment: str = "assumed"
    units: str | tuple[str, ...] = ""
    provenance: str = ""
    correlation_group: str | None = None
    dependencies: tuple[str, ...] = ()
    distribution: str = "gaussian"
    metadata: Mapping[str, Any] | None = None

    def __post_init__(self) -> None:
        if self.source_id is None or isinstance(self.source_id, (bool, np.bool_)):
            raise ValueError("uncertainty source_id must be non-empty")
        source_id = str(self.source_id).strip()
        kind = str(self.kind).strip().lower().replace("-", "_")
        scope = str(self.scope).strip().lower().replace("-", "_")
        treatment = str(self.treatment).strip().lower().replace("-", "_")
        distribution = str(self.distribution).strip().lower().replace("-", "_")
        if not source_id:
            raise ValueError("uncertainty source_id must be non-empty")
        if not kind or not scope:
            raise ValueError("uncertainty source kind and scope must be non-empty")
        if treatment not in _TREATMENTS:
            raise ValueError(f"uncertainty treatment must be one of {sorted(_TREATMENTS)}")
        if not distribution:
            raise ValueError("uncertainty distribution must be non-empty")
        dependencies = _ids(self.dependencies, "dependencies")
        if source_id in dependencies:
            raise ValueError("uncertainty source cannot depend on itself")
        covariance = _covariance_array(self.covariance, "source covariance")
        object.__setattr__(self, "source_id", source_id)
        object.__setattr__(self, "kind", kind)
        object.__setattr__(self, "scope", scope)
        object.__setattr__(self, "treatment", treatment)
        object.__setattr__(self, "units", _normalize_units(self.units))
        object.__setattr__(self, "provenance", str(self.provenance))
        object.__setattr__(
            self, "correlation_group", None if self.correlation_group is None else str(self.correlation_group)
        )
        object.__setattr__(self, "dependencies", dependencies)
        object.__setattr__(self, "distribution", distribution)
        object.__setattr__(self, "covariance", covariance)
        object.__setattr__(self, "metadata", dict(self.metadata or {}))

    @property
    def id(self) -> str:
        """Short alias used by evidence and CLI adapters."""

        return self.source_id

    @property
    def digest(self) -> str:
        return _digest(self.to_dict())

    def to_dict(self) -> dict[str, Any]:
        return {
            "source_id": self.source_id,
            "kind": self.kind,
            "scope": self.scope,
            "treatment": self.treatment,
            "units": _json_value(self.units),
            "provenance": self.provenance,
            "correlation_group": self.correlation_group,
            "dependencies": list(self.dependencies),
            "distribution": self.distribution,
            "covariance": self.covariance.tolist(),
            "metadata": dict(self.metadata or {}),
        }


@dataclass(frozen=True, slots=True)
class CrossCovariance:
    """A declared cross-covariance between two source blocks."""

    left_id: str
    right_id: str
    covariance: np.ndarray

    def __post_init__(self) -> None:
        if any(value is None or isinstance(value, (bool, np.bool_)) for value in (self.left_id, self.right_id)):
            raise ValueError("cross covariance requires two distinct source IDs")
        left, right = str(self.left_id).strip(), str(self.right_id).strip()
        if not left or not right or left == right:
            raise ValueError("cross covariance requires two distinct source IDs")
        matrix = np.asarray(self.covariance, dtype=float)
        if matrix.ndim not in {2, 3} or matrix.size == 0 or not np.all(np.isfinite(matrix)):
            raise ValueError("cross covariance must be a finite non-empty 2-D or 3-D array")
        if matrix.shape[-2] == 0 or matrix.shape[-1] == 0:
            raise ValueError("cross covariance dimensions must be positive")
        if left > right:
            left, right = right, left
            matrix = np.swapaxes(matrix, -1, -2)
        copied = matrix.copy()
        copied.flags.writeable = False
        object.__setattr__(self, "left_id", left)
        object.__setattr__(self, "right_id", right)
        object.__setattr__(self, "covariance", copied)

    def to_dict(self) -> dict[str, Any]:
        return {"left_id": self.left_id, "right_id": self.right_id, "covariance": self.covariance.tolist()}


def _cross_value(value: Any) -> CrossCovariance:
    if isinstance(value, CrossCovariance):
        return value
    if isinstance(value, Mapping):
        try:
            return CrossCovariance(value["left_id"], value["right_id"], value["covariance"])
        except KeyError as exc:
            raise ValueError("cross covariance mappings require left_id, right_id and covariance") from exc
    if isinstance(value, Sequence) and len(value) == 3:
        return CrossCovariance(value[0], value[1], value[2])
    raise ValueError("cross covariances must be CrossCovariance objects or triples")


@dataclass(frozen=True, slots=True)
class UncertaintyLedger:
    """Source ledger that assembles covariance blocks exactly once."""

    sources: tuple[UncertaintySource, ...]
    cross_covariances: tuple[CrossCovariance, ...] | Mapping[Any, Any] = ()
    metadata: Mapping[str, Any] | None = None

    def __post_init__(self) -> None:
        sources = tuple(self.sources)
        if not sources or any(not isinstance(item, UncertaintySource) for item in sources):
            raise ValueError("uncertainty ledger requires at least one UncertaintySource")
        source_ids = tuple(item.source_id for item in sources)
        if len(set(source_ids)) != len(source_ids):
            raise ValueError("uncertainty source IDs must be unique in a ledger")
        source_map = {item.source_id: item for item in sources}
        for source in sources:
            unknown = sorted({dep for dep in source.dependencies if dep not in source_map})
            if unknown:
                raise ValueError(f"source {source.source_id!r} has unknown dependencies: {unknown}")
        # A dependency is provenance, not a second covariance contribution,
        # but cycles make that provenance ambiguous and can hide accidental
        # recursive assembly.  Reject them at ledger construction time.
        visiting: set[str] = set()
        visited: set[str] = set()

        def visit(source_id: str) -> None:
            if source_id in visiting:
                raise ValueError("uncertainty source dependencies must be acyclic")
            if source_id in visited:
                return
            visiting.add(source_id)
            for dependency in source_map[source_id].dependencies:
                visit(dependency)
            visiting.remove(source_id)
            visited.add(source_id)

        for source_id in source_ids:
            visit(source_id)
        raw_cross = self.cross_covariances
        if raw_cross is None:
            values = []
        elif isinstance(raw_cross, Mapping):
            values = []
            for pair, covariance in raw_cross.items():
                if not isinstance(pair, Sequence) or isinstance(pair, (str, bytes)) or len(pair) != 2:
                    raise ValueError("cross covariance mapping keys must be source-ID pairs")
                values.append(CrossCovariance(pair[0], pair[1], covariance))
        else:
            values = [_cross_value(value) for value in raw_cross]
        cross: list[CrossCovariance] = []
        pairs: set[tuple[str, str]] = set()
        for item in values:
            pair = (item.left_id, item.right_id)
            if pair in pairs:
                raise ValueError("each unordered source pair may have only one cross covariance")
            if item.left_id not in source_map or item.right_id not in source_map:
                raise ValueError("cross covariance references an unknown source")
            left, right = source_map[item.left_id], source_map[item.right_id]
            if left.covariance.ndim != right.covariance.ndim:
                raise ValueError("cross covariance sources must have the same covariance rank")
            if left.covariance.ndim == 3 and left.covariance.shape[0] != right.covariance.shape[0]:
                raise ValueError("stacked cross covariance sources must have the same epoch count")
            expected = left.covariance.shape[-2], right.covariance.shape[-1]
            if item.covariance.shape[-2:] != expected:
                raise ValueError("cross covariance shape does not match source dimensions")
            if left.covariance.ndim == 3 and item.covariance.ndim != 3:
                raise ValueError("stacked source cross covariance must be stacked per epoch")
            if left.covariance.ndim == 2 and item.covariance.ndim != 2:
                raise ValueError("2-D source cross covariance must be 2-D")
            for index in range(left.covariance.shape[0] if left.covariance.ndim == 3 else 1):
                left_cov = left.covariance[index] if left.covariance.ndim == 3 else left.covariance
                right_cov = right.covariance[index] if right.covariance.ndim == 3 else right.covariance
                cross_cov = item.covariance[index] if item.covariance.ndim == 3 else item.covariance
                validate_covariance(
                    np.block([[left_cov, cross_cov], [cross_cov.T, right_cov]]),
                    left_cov.shape[0] + right_cov.shape[0],
                    name=f"joint covariance for {item.left_id}/{item.right_id}",
                )
            pairs.add(pair)
            cross.append(item)
        object.__setattr__(self, "sources", sources)
        object.__setattr__(self, "cross_covariances", tuple(cross))
        object.__setattr__(self, "metadata", dict(self.metadata or {}))

    @property
    def source_ids(self) -> tuple[str, ...]:
        return tuple(item.source_id for item in self.sources)

    @property
    def digest(self) -> str:
        return _digest(self.to_dict())

    def source(self, source_id: str) -> UncertaintySource:
        key = str(source_id).strip()
        for source in self.sources:
            if source.source_id == key:
                return source
        raise ValueError(f"unknown uncertainty source: {key!r}")

    def _selected(self, source_ids: Sequence[Any] | None) -> tuple[UncertaintySource, ...]:
        ids = self.source_ids if source_ids is None else _ids(source_ids, "source_ids")
        if not ids:
            raise ValueError("at least one uncertainty source is required")
        return tuple(self.source(value) for value in ids)

    def assert_single_use(self, assignments: Mapping[str, Sequence[Any]]) -> dict[str, tuple[str, ...]]:
        """Reject a source assigned to more than one propagation role."""

        if not isinstance(assignments, Mapping):
            raise ValueError("source assignments must be a mapping from role to IDs")
        normalized: dict[str, tuple[str, ...]] = {}
        seen: dict[str, str] = {}
        for raw_role, raw_values in assignments.items():
            role = str(raw_role).strip()
            if not role:
                raise ValueError("source assignment roles must be non-empty")
            values = _ids(raw_values, f"{role} source IDs")
            for source_id in values:
                self.source(source_id)
                previous = seen.get(source_id)
                if previous is not None:
                    raise ValueError(f"uncertainty source {source_id!r} is double-counted in {previous!r} and {role!r}")
                seen[source_id] = role
            normalized[role] = values
        # The maintained linear owner assumes initial/process errors are
        # independent of measurement noise and cannot consume a cross-role
        # block.  Same-role blocks are retained by ``covariance()``.  Reject a
        # cross-role term instead of silently dropping it.
        for cross in self.cross_covariances:
            left_role, right_role = seen.get(cross.left_id), seen.get(cross.right_id)
            if left_role is not None and right_role is not None and left_role != right_role:
                raise ValueError(f"cross covariance between roles {left_role!r} and {right_role!r} is unsupported")
        # A dependency is part of the uncertainty contract.  If its source is
        # omitted, the caller has not declared whether that shared input is
        # fixed, independent, or correlated with the selected source.
        assigned = set(seen)
        for source_id in assigned:
            missing = sorted(set(self.source(source_id).dependencies) - assigned)
            if missing:
                raise ValueError(f"uncertainty source {source_id!r} omits dependencies: {missing}")
        # Sources with one correlation group are not independent draws.  A
        # declared cross term is required even when the sources share a role.
        groups: dict[str, list[str]] = {}
        for source_id in assigned:
            group = self.source(source_id).correlation_group
            if group:
                groups.setdefault(group, []).append(source_id)
        declared_pairs = {(item.left_id, item.right_id) for item in self.cross_covariances}
        for group, members in groups.items():
            for index, left in enumerate(members):
                for right in members[index + 1 :]:
                    pair = tuple(sorted((left, right)))
                    if pair not in declared_pairs:
                        raise ValueError(
                            f"correlation group {group!r} requires a declared cross covariance for {pair[0]!r}/{pair[1]!r}"
                        )
        return normalized

    # More explicit aliases make this contract convenient for CLI and callers.
    validate_assignments = assert_single_use
    check_no_double_counting = assert_single_use

    def covariance(self, source_ids: Sequence[Any] | None = None) -> np.ndarray:
        """Sum same-shaped sources, retaining declared cross-covariance terms."""

        selected = self._selected(source_ids)
        self._validate_selected_sources(selected)
        shape = selected[0].covariance.shape
        if any(item.covariance.shape != shape for item in selected):
            raise ValueError("covariance() requires sources with identical covariance shapes; use block_covariance()")
        result = np.sum(np.asarray([item.covariance for item in selected], dtype=float), axis=0)
        selected_ids = {item.source_id for item in selected}
        for cross in self.cross_covariances:
            if cross.left_id not in selected_ids or cross.right_id not in selected_ids:
                continue
            if cross.covariance.shape != shape:
                raise ValueError("same-shaped covariance assembly requires same-shaped cross covariance")
            result = result + cross.covariance + np.swapaxes(cross.covariance, -1, -2)
        matrices = result if result.ndim == 3 else result[None, ...]
        for index, matrix in enumerate(matrices):
            validate_covariance(matrix, matrix.shape[0], name=f"assembled covariance[{index}]")
        return result

    def block_covariance(self, source_ids: Sequence[Any] | None = None) -> np.ndarray:
        """Assemble a block covariance for sources with different dimensions."""

        selected = self._selected(source_ids)
        self._validate_selected_sources(selected)
        if any(item.covariance.ndim != 2 for item in selected):
            raise ValueError("block_covariance() supports 2-D source covariances only")
        sizes = [item.covariance.shape[0] for item in selected]
        offsets = np.cumsum([0, *sizes])
        result = np.zeros((int(offsets[-1]), int(offsets[-1])), dtype=float)
        selected_ids = {item.source_id for item in selected}
        index_by_id = {item.source_id: index for index, item in enumerate(selected)}
        for index, source in enumerate(selected):
            start, end = int(offsets[index]), int(offsets[index + 1])
            result[start:end, start:end] = source.covariance
        for cross in self.cross_covariances:
            if cross.left_id not in selected_ids or cross.right_id not in selected_ids:
                continue
            left_index, right_index = index_by_id[cross.left_id], index_by_id[cross.right_id]
            left_start, left_end = int(offsets[left_index]), int(offsets[left_index + 1])
            right_start, right_end = int(offsets[right_index]), int(offsets[right_index + 1])
            result[left_start:left_end, right_start:right_end] = cross.covariance
            result[right_start:right_end, left_start:left_end] = cross.covariance.T
        return validate_covariance(result, result.shape[0], name="assembled block covariance")

    def _validate_selected_sources(self, selected: Sequence[UncertaintySource]) -> None:
        selected_ids = {item.source_id for item in selected}
        alternatives = [item.source_id for item in selected if item.treatment == "alternative"]
        if alternatives:
            raise ValueError(
                "unweighted alternative sources cannot be treated as probability covariance: "
                + ", ".join(sorted(alternatives))
            )
        for source in selected:
            missing = sorted(set(source.dependencies) - selected_ids)
            if missing:
                raise ValueError(f"uncertainty source {source.source_id!r} omits dependencies: {missing}")
        groups: dict[str, list[str]] = {}
        for source in selected:
            if source.correlation_group:
                groups.setdefault(source.correlation_group, []).append(source.source_id)
        declared_pairs = {(item.left_id, item.right_id) for item in self.cross_covariances}
        for group, members in groups.items():
            for index, left in enumerate(members):
                for right in members[index + 1 :]:
                    pair = tuple(sorted((left, right)))
                    if pair not in declared_pairs:
                        raise ValueError(
                            f"correlation group {group!r} requires a declared cross covariance for {pair[0]!r}/{pair[1]!r}"
                        )

    def covariance_for_scope(self, scope: str) -> np.ndarray:
        value = str(scope).strip().lower().replace("-", "_")
        ids = [item.source_id for item in self.sources if item.scope == value]
        if not ids:
            raise ValueError(f"ledger has no sources with scope {value!r}")
        return self.covariance(ids)

    def process_covariance(self, count: int, source_ids: Sequence[Any]) -> np.ndarray:
        if not isinstance(count, int) or count <= 0:
            raise ValueError("process covariance count must be a positive integer")
        value = self.covariance(source_ids)
        if value.ndim == 2:
            return np.broadcast_to(value, (count, *value.shape)).copy()
        if value.shape[0] != count:
            raise ValueError("stacked process covariance count does not match forecast epochs")
        return value.copy()

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": UNCERTAINTY_PROPAGATION_SCHEMA_VERSION,
            "sources": [item.to_dict() for item in self.sources],
            "cross_covariances": [item.to_dict() for item in self.cross_covariances],
            "metadata": dict(self.metadata or {}),
        }


@dataclass(frozen=True, slots=True)
class JointUncertaintyForecast:
    """Digest-bound result of one linear joint covariance projection."""

    covariance: np.ndarray
    method: str
    source_ids: tuple[str, ...] = ()
    source_roles: Mapping[str, Sequence[str]] | None = None
    metadata: Mapping[str, Any] | None = None

    def __post_init__(self) -> None:
        covariance = _covariance_array(self.covariance, "joint forecast covariance", allow_stack=False)
        source_ids = _ids(self.source_ids, "source_ids")
        roles = {str(role): _ids(values, f"{role} source IDs") for role, values in (self.source_roles or {}).items()}
        role_ids = sum((list(values) for values in roles.values()), [])
        if set(role_ids) - set(source_ids):
            raise ValueError("source_roles may only refer to source_ids")
        if len(role_ids) != len(set(role_ids)):
            raise ValueError("source_roles double-count an uncertainty source")
        method = str(self.method).strip().lower().replace("-", "_")
        if not method:
            raise ValueError("forecast method must be non-empty")
        object.__setattr__(self, "covariance", covariance)
        object.__setattr__(self, "method", method)
        object.__setattr__(self, "source_ids", source_ids)
        object.__setattr__(self, "source_roles", roles)
        object.__setattr__(self, "metadata", dict(self.metadata or {}))

    @property
    def joint_covariance(self) -> np.ndarray:
        return self.covariance

    @property
    def dimension(self) -> int:
        return self.covariance.shape[0]

    @property
    def digest(self) -> str:
        return _digest(self.to_dict())

    def to_dict(self, *, include_covariance: bool = True) -> dict[str, Any]:
        result: dict[str, Any] = {
            "schema": UNCERTAINTY_PROPAGATION_SCHEMA_VERSION,
            "method": self.method,
            "source_ids": list(self.source_ids),
            "source_roles": {key: list(value) for key, value in self.source_roles.items()},
            "metadata": dict(self.metadata or {}),
        }
        if include_covariance:
            result["covariance"] = self.covariance.tolist()
        return result


def _roles_and_sources(
    ledger: UncertaintyLedger | None,
    *,
    initial_source_ids: Sequence[Any] | None,
    process_source_ids: Sequence[Any] | None,
    measurement_source_ids: Sequence[Any] | None,
) -> tuple[dict[str, tuple[str, ...]], tuple[str, ...]]:
    roles = {
        "initial_state": _ids(initial_source_ids, "initial_source_ids"),
        "process": _ids(process_source_ids, "process_source_ids"),
        "measurement": _ids(measurement_source_ids, "measurement_source_ids"),
    }
    roles = {key: value for key, value in roles.items() if value}
    if ledger is not None:
        normalized = ledger.assert_single_use(roles)
        source_ids = tuple(source_id for values in normalized.values() for source_id in values)
    else:
        source_ids = tuple(source_id for values in roles.values() for source_id in values)
        if len(set(source_ids)) != len(source_ids):
            raise ValueError("uncertainty source IDs are double-counted")
    return roles, source_ids


def propagate_linear_uncertainty(
    initial_covariance: Sequence[Sequence[float]] | np.ndarray | None = None,
    transitions: Sequence[Sequence[Sequence[float]]] | np.ndarray = (),
    process_covariances: Sequence[Sequence[Sequence[float]]] | np.ndarray | None = None,
    measurement_partials: Sequence[Sequence[Sequence[float]]] = (),
    measurement_covariance: Sequence[Sequence[float]] | np.ndarray | None = None,
    *,
    ledger: UncertaintyLedger | None = None,
    initial_source_ids: Sequence[Any] | None = None,
    process_source_ids: Sequence[Any] | None = None,
    measurement_source_ids: Sequence[Any] | None = None,
    metadata: Mapping[str, Any] | None = None,
) -> JointUncertaintyForecast:
    """Propagate a full linear joint measurement covariance.

    If source IDs are supplied, the corresponding raw covariance argument must
    be omitted.  This is the anti-double-counting boundary: a source is either
    assembled from the ledger or supplied as an already assembled block, never
    both.  The actual projection is performed by
    :func:`forecast_verification.joint_innovation_covariance`.
    """

    if ledger is not None and not isinstance(ledger, UncertaintyLedger):
        raise ValueError("ledger must be an UncertaintyLedger")
    roles, source_ids = _roles_and_sources(
        ledger,
        initial_source_ids=initial_source_ids,
        process_source_ids=process_source_ids,
        measurement_source_ids=measurement_source_ids,
    )
    transforms = np.asarray(transitions, dtype=float)
    if transforms.ndim != 3 or transforms.shape[0] == 0 or transforms.shape[1] != transforms.shape[2]:
        raise ValueError("transitions must be a non-empty stack of square matrices")
    count, dimension = transforms.shape[0], transforms.shape[1]
    if not np.all(np.isfinite(transforms)):
        raise ValueError("transitions must be finite")
    partials = tuple(np.asarray(item, dtype=float) for item in measurement_partials)
    if len(partials) != count or any(item.ndim != 2 or item.shape[1] != dimension for item in partials):
        raise ValueError("one measurement partial block matching each transition is required")
    if any(item.shape[0] == 0 or not np.all(np.isfinite(item)) for item in partials):
        raise ValueError("measurement partial blocks must be finite and non-empty")
    if initial_source_ids:
        if initial_covariance is not None:
            raise ValueError("initial covariance and initial source IDs would double-count the initial state")
        if ledger is None:
            raise ValueError("initial source IDs require a ledger")
        initial = ledger.covariance(initial_source_ids)
    elif initial_covariance is None:
        raise ValueError("initial covariance is required when initial source IDs are absent")
    else:
        initial = initial_covariance
    if process_source_ids:
        if process_covariances is not None:
            raise ValueError("process covariance and process source IDs would double-count process uncertainty")
        if ledger is None:
            raise ValueError("process source IDs require a ledger")
        process = ledger.process_covariance(count, process_source_ids)
    elif process_covariances is None:
        process = np.zeros((count, dimension, dimension), dtype=float)
    else:
        process = process_covariances
    if measurement_source_ids:
        if measurement_covariance is not None:
            raise ValueError("measurement covariance and measurement source IDs would double-count noise")
        if ledger is None:
            raise ValueError("measurement source IDs require a ledger")
        measurement = ledger.covariance(measurement_source_ids)
    elif measurement_covariance is None:
        total = sum(len(item) for item in partials)
        measurement = np.zeros((total, total), dtype=float)
    else:
        measurement = measurement_covariance
    covariance = joint_innovation_covariance(initial, transforms, process, partials, measurement)
    details = dict(metadata or {})
    details.update(
        {
            "schema": UNCERTAINTY_PROPAGATION_SCHEMA_VERSION,
            "method": "linear_joint",
            "source_ids": list(source_ids),
            "source_roles": {key: list(value) for key, value in roles.items()},
            "ledger_digest": None if ledger is None else ledger.digest,
            "measurement_row_count": int(sum(len(item) for item in partials)),
            "state_dimension": int(dimension),
        }
    )
    return JointUncertaintyForecast(covariance, "linear_joint", source_ids, roles, details)


def propagate_from_initial_partials(
    initial_covariance: Sequence[Sequence[float]] | np.ndarray | None = None,
    prediction_partials: Sequence[Sequence[float]] | np.ndarray = (),
    measurement_covariance: Sequence[Sequence[float]] | np.ndarray | None = None,
    *,
    ledger: UncertaintyLedger | None = None,
    initial_source_ids: Sequence[Any] | None = None,
    measurement_source_ids: Sequence[Any] | None = None,
    metadata: Mapping[str, Any] | None = None,
) -> JointUncertaintyForecast:
    """Project derivatives already taken at the fit epoch.

    This explicit entry point prevents applying a state transition to
    prediction partials that already include propagation.
    """

    if ledger is not None and not isinstance(ledger, UncertaintyLedger):
        raise ValueError("ledger must be an UncertaintyLedger")
    roles, source_ids = _roles_and_sources(
        ledger,
        initial_source_ids=initial_source_ids,
        process_source_ids=(),
        measurement_source_ids=measurement_source_ids,
    )
    partials = np.asarray(prediction_partials, dtype=float)
    if partials.ndim != 2 or partials.shape[0] == 0 or partials.shape[1] == 0 or not np.all(np.isfinite(partials)):
        raise ValueError("prediction_partials must be a finite non-empty 2-D array")
    if initial_source_ids:
        if initial_covariance is not None:
            raise ValueError("initial covariance and initial source IDs would double-count the initial state")
        if ledger is None:
            raise ValueError("initial source IDs require a ledger")
        initial = ledger.covariance(initial_source_ids)
    elif initial_covariance is None:
        raise ValueError("initial covariance is required when initial source IDs are absent")
    else:
        initial = initial_covariance
    if measurement_source_ids:
        if measurement_covariance is not None:
            raise ValueError("measurement covariance and measurement source IDs would double-count noise")
        if ledger is None:
            raise ValueError("measurement source IDs require a ledger")
        measurement = ledger.covariance(measurement_source_ids)
    elif measurement_covariance is None:
        measurement = np.zeros((len(partials), len(partials)), dtype=float)
    else:
        measurement = measurement_covariance
    covariance = joint_innovation_covariance_from_initial_partials(initial, partials, measurement)
    details = dict(metadata or {})
    details.update(
        {
            "schema": UNCERTAINTY_PROPAGATION_SCHEMA_VERSION,
            "method": "initial_partials",
            "source_ids": list(source_ids),
            "source_roles": {key: list(value) for key, value in roles.items()},
            "ledger_digest": None if ledger is None else ledger.digest,
            "transport_already_in_partials": True,
        }
    )
    return JointUncertaintyForecast(covariance, "initial_partials", source_ids, roles, details)


def _state_covariance_from_ledger(
    initial_covariance: Sequence[Sequence[float]] | np.ndarray | None,
    ledger: UncertaintyLedger | None,
    source_ids: Sequence[Any] | None,
) -> tuple[Any, tuple[str, ...]]:
    ids = _ids(source_ids, "initial_source_ids")
    if ids:
        if initial_covariance is not None:
            raise ValueError("initial covariance and initial source IDs would double-count the initial state")
        if ledger is None:
            raise ValueError("initial source IDs require a ledger")
        return ledger.covariance(ids), ids
    if initial_covariance is None:
        raise ValueError("initial covariance is required when initial source IDs are absent")
    return initial_covariance, ()


def forecast_nonlinear_uncertainty(
    model: ForecastDynamics,
    initial_state: Sequence[float] | np.ndarray,
    initial_covariance: Sequence[Sequence[float]] | np.ndarray | None,
    times_s: Sequence[float],
    *,
    method: str = "stm",
    process_noise: Sequence[Sequence[float]] | np.ndarray | None = None,
    ledger: UncertaintyLedger | None = None,
    initial_source_ids: Sequence[Any] | None = None,
    process_source_ids: Sequence[Any] | None = None,
    failure_policy: str = "raise",
    sample_count: int = 1000,
    seed: int = 0,
    unscented_alpha: float = 0.3,
    unscented_beta: float = 2.0,
    unscented_kappa: float = 0.0,
    metadata: Mapping[str, Any] | None = None,
) -> NonlinearCovarianceForecast:
    """Run one maintained linear, sigma-point, or seeded ensemble forecast."""

    if ledger is not None and not isinstance(ledger, UncertaintyLedger):
        raise ValueError("ledger must be an UncertaintyLedger")
    state_covariance, initial_ids = _state_covariance_from_ledger(initial_covariance, ledger, initial_source_ids)
    process_ids = _ids(process_source_ids, "process_source_ids")
    if process_ids:
        if process_noise is not None:
            raise ValueError("process noise and process source IDs would double-count process uncertainty")
        if ledger is None:
            raise ValueError("process source IDs require a ledger")
        count = len(np.asarray(times_s, dtype=float).reshape(-1))
        process_noise = ledger.process_covariance(count, process_ids)
    roles = {"initial_state": initial_ids, "process": process_ids}
    roles = {key: value for key, value in roles.items() if value}
    if ledger is not None:
        ledger.assert_single_use(roles)
    method_name = str(method).strip().lower().replace("-", "_")
    if method_name in {"monte_carlo", "mc", "ensemble"} and process_noise is not None:
        # The maintained MC owner currently samples the initial state only.
        # Reject before doing any propagation rather than silently dropping a
        # declared process source.
        raise ValueError("Monte Carlo nonlinear forecast does not accept process_noise in its maintained owner")
    if method_name == "stm":
        result = forecast_stm(
            model, initial_state, state_covariance, times_s, process_noise=process_noise, failure_policy=failure_policy
        )
    elif method_name in {"unscented", "ukf", "ut"}:
        result = forecast_unscented(
            model,
            initial_state,
            state_covariance,
            times_s,
            alpha=unscented_alpha,
            beta=unscented_beta,
            kappa=unscented_kappa,
            process_noise=process_noise,
            failure_policy=failure_policy,
        )
    elif method_name in {"monte_carlo", "mc", "ensemble"}:
        result = forecast_monte_carlo(
            model,
            initial_state,
            state_covariance,
            times_s,
            sample_count=sample_count,
            seed=seed,
            failure_policy=failure_policy,
        )
    else:
        raise ValueError("method must be stm, unscented, or monte_carlo")
    details = dict(result.metadata or {})
    details.update(dict(metadata or {}))
    details.update(
        {
            "uncertainty_schema": UNCERTAINTY_PROPAGATION_SCHEMA_VERSION,
            "source_ids": list(initial_ids + process_ids),
            "source_roles": {key: list(value) for key, value in roles.items()},
            "ledger_digest": None if ledger is None else ledger.digest,
        }
    )
    return replace(result, metadata=details)


def compare_nonlinear_uncertainty(
    model: ForecastDynamics,
    initial_state: Sequence[float] | np.ndarray,
    initial_covariance: Sequence[Sequence[float]] | np.ndarray | None,
    times_s: Sequence[float],
    *,
    ledger: UncertaintyLedger | None = None,
    initial_source_ids: Sequence[Any] | None = None,
    **kwargs: Any,
) -> NonlinearCovarianceComparison:
    """Compare STM/UT/MC using the maintained independent-seed comparison."""

    state_covariance, initial_ids = _state_covariance_from_ledger(initial_covariance, ledger, initial_source_ids)
    if ledger is not None:
        ledger.assert_single_use({"initial_state": initial_ids} if initial_ids else {})
    result = compare_nonlinear_covariance(model, initial_state, state_covariance, times_s, **kwargs)
    details = dict(result.metadata)
    details.update(
        {
            "uncertainty_schema": UNCERTAINTY_PROPAGATION_SCHEMA_VERSION,
            "source_ids": list(initial_ids),
            "source_roles": {"initial_state": list(initial_ids)} if initial_ids else {},
            "ledger_digest": None if ledger is None else ledger.digest,
        }
    )
    return replace(result, metadata=details)


def score_uncertainty_prediction(
    innovations: Sequence[float] | np.ndarray,
    joint_covariance: Sequence[Sequence[float]] | np.ndarray | JointUncertaintyForecast | None = None,
    *,
    sample_ids: Sequence[Any],
    arc_id: str,
    model: StudentTPrediction | Mapping[str, Any] | str | None = None,
    forecast: JointUncertaintyForecast | None = None,
) -> dict[str, Any]:
    """Score one withheld correlated prediction under Gaussian or Student-t law."""

    if forecast is not None:
        if joint_covariance is not None:
            raise ValueError("provide either forecast or joint_covariance, not both")
        joint_covariance = forecast
    if isinstance(joint_covariance, JointUncertaintyForecast):
        forecast_digest = joint_covariance.digest
        joint_covariance = joint_covariance.covariance
    else:
        forecast_digest = None
    if joint_covariance is None:
        raise ValueError("joint_covariance or forecast is required")
    distribution: StudentTPrediction | None
    if model is None or (isinstance(model, str) and model.strip().lower() in {"", "gaussian", "normal"}):
        distribution = None
    elif isinstance(model, StudentTPrediction):
        distribution = model
    elif isinstance(model, Mapping):
        family = str(model.get("family", model.get("distribution", ""))).strip().lower().replace("-", "_")
        if family not in {"student_t", "studentt", "t"}:
            raise ValueError("only gaussian or student_t predictive distributions are supported")
        distribution = StudentTPrediction(float(model["nu"]), float(model.get("shape_multiplier", 1.0)))
    else:
        raise ValueError("model must be gaussian, StudentTPrediction, or a student_t mapping")
    result = score_prediction(
        innovations=innovations,
        joint_covariance=joint_covariance,
        sample_ids=sample_ids,
        arc_id=arc_id,
        model=distribution,
    )
    result["uncertainty_schema"] = UNCERTAINTY_PROPAGATION_SCHEMA_VERSION
    result["forecast_digest"] = forecast_digest
    result["score_digest"] = _digest(
        {
            "innovations": np.asarray(innovations, dtype=float),
            "joint_covariance": np.asarray(joint_covariance, dtype=float),
            "sample_ids": list(sample_ids),
            "arc_id": arc_id,
            "distribution": None
            if distribution is None
            else {
                "nu": distribution.nu,
                "shape_multiplier": distribution.shape_multiplier,
            },
        }
    )
    return result


def build_uncertainty_packet(
    *,
    ledger: UncertaintyLedger | None = None,
    forecast: JointUncertaintyForecast | None = None,
    predictive_score: Mapping[str, Any] | None = None,
    metadata: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Build a digest-bound JSON-safe evidence packet."""

    if ledger is None and forecast is None and predictive_score is None:
        raise ValueError("an uncertainty packet needs a ledger, forecast, or predictive score")
    packet: dict[str, Any] = {
        "schema": UNCERTAINTY_PROPAGATION_SCHEMA_VERSION,
        "ledger": None if ledger is None else ledger.to_dict(),
        "forecast": None if forecast is None else forecast.to_dict(),
        "predictive_score": None if predictive_score is None else dict(predictive_score),
        "metadata": dict(metadata or {}),
    }
    packet["digest"] = _digest(packet)
    return packet


def verify_uncertainty_packet(packet: Mapping[str, Any]) -> bool:
    """Verify the top-level digest without executing or re-estimating anything."""

    if not isinstance(packet, Mapping) or packet.get("schema") != UNCERTAINTY_PROPAGATION_SCHEMA_VERSION:
        raise ValueError("unsupported uncertainty packet schema")
    supplied = packet.get("digest")
    if not isinstance(supplied, str) or not supplied:
        raise ValueError("uncertainty packet digest is required")
    return supplied == uncertainty_packet_digest(packet)


def uncertainty_packet_digest(packet: Mapping[str, Any]) -> str:
    """Return the digest of a packet body, excluding its stored digest."""

    if not isinstance(packet, Mapping):
        raise ValueError("uncertainty packet must be a mapping")
    return _digest({key: value for key, value in packet.items() if key != "digest"})


# Intentionally descriptive aliases for callers that use the owner vocabulary.
propagate_joint_uncertainty = propagate_linear_uncertainty
propagate_joint_covariance = propagate_linear_uncertainty
score_joint_prediction = score_uncertainty_prediction
uncertainty_digest = _digest


__all__ = [
    "UNCERTAINTY_PROPAGATION_SCHEMA_VERSION",
    "CalibrationArc",
    "CrossCovariance",
    "JointUncertaintyForecast",
    "PhysicalNoiseComponent",
    "ProcessNoiseCalibrationResult",
    "ProcessNoiseModel",
    "StudentTPrediction",
    "UncertaintyLedger",
    "UncertaintySource",
    "build_uncertainty_packet",
    "calibrate_process_noise",
    "compare_nonlinear_uncertainty",
    "forecast_nonlinear_uncertainty",
    "process_noise_profile_digest",
    "propagate_from_initial_partials",
    "propagate_joint_covariance",
    "propagate_joint_uncertainty",
    "propagate_linear_uncertainty",
    "score_joint_prediction",
    "score_uncertainty_prediction",
    "uncertainty_digest",
    "uncertainty_packet_digest",
    "verify_uncertainty_packet",
]
