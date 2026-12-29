"""Shared multi-environment orbit-determination estimation primitives.

This module is the statistical seam between an OEL dynamics owner and an OEL
measurement owner.  It deliberately does not integrate an orbit itself.  A
``DynamicsAdapter`` supplies a state, a state-transition matrix, event
boundaries and process noise; a ``MeasurementModel`` supplies a prediction and
optionally its Jacobian.  The same contracts are used by batch least squares,
EKF, UKF, fixed-interval smoothing and multiple-arc estimation.

The public adapters in :mod:`sim.estimation.od_dynamics` can be wrapped
without changing their physics.  In particular, a result with ``state``,
``stm``, ``partials`` and ``boundaries_s`` attributes (the native OEL
``ODTransition`` shape) is accepted directly.

The implementation keeps the complete covariance in native coordinates.  A
shared parameter is a scalar block in ``ODLayout`` and is never silently
decorrelated from spacecraft states.  Frame transforms operate on complete
joint covariance matrices, including untouched-parameter cross terms.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable

import numpy as np
from scipy import sparse

from sim.numeric_backend import normalize_numeric_backend

from .batch_least_squares import BatchLeastSquaresResult, solve_batch_least_squares
from .cartesian_od import ODLayout
from .covariance import validate_covariance
from .parameters import EstimatedParameter, ParameterSet
from .weighting import prepare_covariance_whitener, whiten_residual_with_factor

TRACKING_ESTIMATOR_SCHEMA_VERSION = "oel.tracking_estimator.v1"


def _scalar(value: Any, name: str) -> float:
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{name} must be a finite scalar")
    try:
        result = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{name} must be a finite scalar") from exc
    if not np.isfinite(result):
        raise ValueError(f"{name} must be a finite scalar")
    return result


def _vector(value: Any, dimension: int, name: str) -> np.ndarray:
    result = np.asarray(value, dtype=float).reshape(-1)
    if result.size != int(dimension) or not np.all(np.isfinite(result)):
        raise ValueError(f"{name} must contain {dimension} finite values")
    return result


def _symmetrize_psd(value: np.ndarray, dimension: int, *, name: str) -> np.ndarray:
    result = np.asarray(value, dtype=float)
    if result.shape != (dimension, dimension) or not np.all(np.isfinite(result)):
        raise ValueError(f"{name} must be a finite ({dimension}, {dimension}) matrix")
    result = 0.5 * (result + result.T)
    # ``validate_covariance`` intentionally accepts semidefinite matrices.
    # Filtering can start with a semidefinite state, so do not add hidden
    # jitter here.  UKF sigma points handle the zero eigenvalues explicitly.
    return validate_covariance(result, dimension, name=name).copy()


@dataclass(frozen=True, kw_only=True)
class FrameContract:
    """Versioned physical meaning of an estimate vector.

    ``epoch`` is an absolute epoch label, not an elapsed integration time.
    ``component_order`` and ``units`` are required so six-state assumptions
    cannot leak between Earth, planetary and CR3BP owners.
    """

    origin: str
    axes: str
    epoch: str | float
    time_scale: str
    units: tuple[str, ...]
    component_order: tuple[str, ...]
    normalization: str = "dimensional"
    provenance: str = ""
    version: str = TRACKING_ESTIMATOR_SCHEMA_VERSION

    def __post_init__(self) -> None:
        for name in ("origin", "axes", "time_scale", "normalization", "version"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"frame {name} must be a non-empty string")
        if not isinstance(self.provenance, str):
            raise ValueError("frame provenance must be a string")
        if isinstance(self.epoch, (bool, np.bool_)):
            raise ValueError("frame epoch must be an absolute label or finite scalar")
        if not isinstance(self.epoch, str):
            _scalar(self.epoch, "frame epoch")
        units = tuple(self.units)
        components = tuple(self.component_order)
        if not units or len(units) != len(components):
            raise ValueError("frame units and component_order must have the same nonzero length")
        if any(not isinstance(item, str) or not item.strip() for item in (*units, *components)):
            raise ValueError("frame units and component_order must contain non-empty strings")
        if len(set(components)) != len(components):
            raise ValueError("frame component_order must be unique")
        object.__setattr__(self, "units", units)
        object.__setattr__(self, "component_order", components)

    def compatible_with(self, other: FrameContract, *, require_epoch: bool = True) -> bool:
        if not isinstance(other, FrameContract):
            return False
        same = (
            self.origin == other.origin
            and self.axes == other.axes
            and self.time_scale == other.time_scale
            and self.units == other.units
            and self.component_order == other.component_order
            and self.normalization == other.normalization
        )
        if require_epoch:
            same = same and self.epoch == other.epoch
        return bool(same)

    def assert_compatible(self, other: FrameContract, *, require_epoch: bool = True) -> None:
        if not self.compatible_with(other, require_epoch=require_epoch):
            raise ValueError("estimate frame/origin/epoch/units are incompatible")


@dataclass(frozen=True)
class JointStateLayout:
    """Sparse ordered state layout backed by the existing :class:`ODLayout`.

    Every spacecraft occupies one Cartesian six-state block.  Shared values
    such as receiver clock offsets, range biases or radiation-pressure scales
    occupy one scalar block each.  Full covariance matrices are still accepted
    and retained, while transitions are assembled as sparse block matrices.
    """

    spacecraft: tuple[str, ...]
    shared: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        delegate = ODLayout(tuple(self.spacecraft), tuple(self.shared))
        object.__setattr__(self, "spacecraft", delegate.spacecraft)
        object.__setattr__(self, "shared", delegate.shared)

    @property
    def _delegate(self) -> ODLayout:
        return ODLayout(self.spacecraft, self.shared)

    @property
    def dimension(self) -> int:
        return len(self.spacecraft) * 6 + len(self.shared)

    @property
    def names(self) -> tuple[str, ...]:
        names: list[str] = []
        for object_id in self.spacecraft:
            names.extend(f"{object_id}:{component}" for component in ("x", "y", "z", "vx", "vy", "vz"))
        names.extend(self.shared)
        return tuple(names)

    def block(self, name: str) -> slice:
        return self._delegate.block(name)

    def state_block(self, object_id: str) -> slice:
        if object_id not in self.spacecraft:
            raise ValueError(f"unknown spacecraft block {object_id!r}")
        return self.block(object_id)

    def shared_block(self, name: str) -> slice:
        if name not in self.shared:
            raise ValueError(f"unknown shared block {name!r}")
        return self.block(name)

    def transition(self, transitions: Mapping[str, Any]) -> sparse.csr_matrix:
        """Assemble spacecraft transitions and shared-parameter partials."""

        if set(transitions) != set(self.spacecraft):
            raise ValueError("supply one transition for every spacecraft block")
        n = self.dimension
        # Subclasses may override block positions or strides. Retain virtual
        # slice lookups and LIL assignment semantics for custom layouts.
        custom = None if type(self) is JointStateLayout else sparse.lil_matrix((n, n), dtype=float)

        # Standard blocks contribute disjoint coordinates. Collect six-element
        # columns once instead of revalidating the layout and assigning
        # through SciPy's sparse slice machinery for every sensitivity.
        shared_start = 6 * len(self.spacecraft)
        shared_columns = {name: shared_start + i for i, name in enumerate(self.shared)}
        row_starts: list[int] = []
        columns: list[int] = []
        values: list[np.ndarray] = []
        for i, object_id in enumerate(self.spacecraft):
            row = transitions[object_id]
            phi = np.asarray(getattr(row, "transition", getattr(row, "stm", None)), dtype=float)
            if phi.shape != (6, 6) or not np.isfinite(phi).all():
                raise ValueError("spacecraft transition must be a finite 6x6 matrix")
            start = 6 * i
            if custom is None:
                row_starts.extend([start] * 6)
                columns.extend(range(start, start + 6))
                values.extend(phi.T.copy())
            else:
                sl = self.state_block(object_id)
                custom[sl, sl] = phi
            partials = getattr(row, "parameter_sensitivities", getattr(row, "partials", {})) or {}
            # An adapter's items() may repeat a key. Validate each entry in order
            # and replace its previous column, since CSR would sum duplicates.
            assigned = {} if custom is None and type(partials) is not dict else None
            known_names = shared_columns if custom is None and assigned is None else self.shared
            for name, value in partials.items():
                if name not in known_names:
                    raise ValueError(f"transition returned unknown shared parameter {name!r}")
                column = np.asarray(value, dtype=float).reshape(-1)
                if column.size != 6 or not np.isfinite(column).all():
                    raise ValueError("shared parameter sensitivity must contain six finite values")
                if custom is None:
                    if assigned is None:
                        index = shared_columns[name]
                    else:
                        index = shared_start + self.shared.index(name)
                        if index in assigned:
                            values[assigned[index]] = column.copy()
                            continue
                        assigned[index] = len(values)
                    row_starts.append(start)
                    columns.append(index)
                    values.append(column.copy())
                else:
                    custom[sl, self.shared_block(name)] = column[:, None]
        if custom is not None:
            for name in self.shared:
                custom[self.shared_block(name), self.shared_block(name)] = 1.0
            return custom.tocsr()

        # As with LIL slice assignments, omit both signs of zero. Shared
        # parameters contribute a sparse identity, even without sensitivities.
        blocks = np.asarray(values)
        block, offset = np.nonzero(blocks)
        shared = np.arange(shared_start, n)
        rows = np.concatenate((np.asarray(row_starts)[block] + offset, shared))
        cols = np.concatenate((np.asarray(columns)[block], shared))
        data = np.concatenate((blocks[block, offset], np.ones(len(shared))))
        return sparse.csr_matrix((data, (rows, cols)), shape=(n, n))

    def sparse_transition(self, transitions: Mapping[str, Any]) -> sparse.csr_matrix:
        return self.transition(transitions)

    def cross_covariance(self, covariance: np.ndarray, first: str, second: str) -> np.ndarray:
        p = _symmetrize_psd(covariance, self.dimension, name="joint covariance")
        return p[self.block(first), self.block(second)].copy()


def _coerce_layout(
    layout: JointStateLayout | ODLayout | None, *, spacecraft: Sequence[str] | None = None
) -> JointStateLayout:
    if isinstance(layout, JointStateLayout):
        return layout
    if isinstance(layout, ODLayout):
        return JointStateLayout(layout.spacecraft, layout.shared)
    if layout is not None:
        if not hasattr(layout, "spacecraft") or not hasattr(layout, "shared"):
            raise ValueError("layout must be a JointStateLayout or ODLayout")
        return JointStateLayout(tuple(layout.spacecraft), tuple(layout.shared))
    names = tuple(spacecraft or ("spacecraft",))
    return JointStateLayout(names)


@dataclass(frozen=True)
class DynamicsStep:
    """One adapter propagation, including local validity and sensitivities."""

    state: np.ndarray
    transition: np.ndarray
    process_noise: np.ndarray | None = None
    event_boundaries: tuple[float, ...] = ()
    parameter_sensitivities: Mapping[str, np.ndarray] = field(default_factory=dict)
    valid_until_s: float | None = None
    frame: FrameContract | None = None
    validity: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        x = np.asarray(self.state, dtype=float).reshape(-1)
        if x.size == 0 or not np.all(np.isfinite(x)):
            raise ValueError("dynamics state must contain finite values")
        phi = np.asarray(self.transition, dtype=float)
        if phi.shape != (x.size, x.size) or not np.all(np.isfinite(phi)):
            raise ValueError("dynamics transition must be a finite square matrix matching state")
        if self.process_noise is None:
            q = np.zeros((x.size, x.size), dtype=float)
        else:
            q = _symmetrize_psd(self.process_noise, x.size, name="dynamics process_noise")
        boundaries = tuple(_scalar(t, "dynamics event boundary") for t in self.event_boundaries)
        if any(a >= b for a, b in zip(boundaries, boundaries[1:])):
            raise ValueError("dynamics event boundaries must be strictly increasing")
        if self.valid_until_s is not None:
            _scalar(self.valid_until_s, "dynamics valid_until_s")
        if not isinstance(self.validity, Mapping):
            raise ValueError("dynamics validity must be a mapping")
        partials: dict[str, np.ndarray] = {}
        for name, value in (self.parameter_sensitivities or {}).items():
            column = np.asarray(value, dtype=float).reshape(-1)
            if column.size != x.size or not np.all(np.isfinite(column)):
                raise ValueError("parameter sensitivities must match the propagated state")
            partials[str(name)] = column.copy()
        object.__setattr__(self, "state", x.copy())
        object.__setattr__(self, "transition", phi.copy())
        object.__setattr__(self, "process_noise", q)
        object.__setattr__(self, "event_boundaries", boundaries)
        object.__setattr__(self, "parameter_sensitivities", partials)
        object.__setattr__(self, "validity", dict(self.validity))

    # Native OEL ODTransition spellings.  Keeping these read-only aliases
    # means an adapter can pass a DynamicsStep to existing Cartesian owners
    # without a wrapper and lets ODLayout remain the single block owner.
    @property
    def stm(self) -> np.ndarray:
        return self.transition

    @property
    def partials(self) -> Mapping[str, np.ndarray]:
        return self.parameter_sensitivities

    @property
    def boundaries_s(self) -> tuple[float, ...]:
        return self.event_boundaries


@dataclass(frozen=True)
class ObservationRecord:
    """A normalized measurement row consumed by all estimator modes."""

    epoch_s: float
    value: np.ndarray
    covariance: np.ndarray
    object_id: str | None = None
    arc_id: str | None = None
    measurement_id: str = ""
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        epoch = _scalar(self.epoch_s, "observation epoch_s")
        value = np.asarray(self.value, dtype=float).reshape(-1)
        if value.size == 0 or not np.all(np.isfinite(value)):
            raise ValueError("observation value must contain finite values")
        covariance = np.asarray(self.covariance, dtype=float)
        if covariance.shape != (value.size, value.size) or not np.all(np.isfinite(covariance)):
            raise ValueError("observation covariance must match the value dimension")
        covariance = 0.5 * (covariance + covariance.T)
        try:
            np.linalg.cholesky(covariance)
        except np.linalg.LinAlgError as exc:
            raise ValueError("observation covariance must be positive definite") from exc
        if self.object_id is not None and (not isinstance(self.object_id, str) or not self.object_id.strip()):
            raise ValueError("observation object_id must be non-empty when supplied")
        if self.arc_id is not None and (not isinstance(self.arc_id, str) or not self.arc_id.strip()):
            raise ValueError("observation arc_id must be non-empty when supplied")
        object.__setattr__(self, "epoch_s", epoch)
        object.__setattr__(self, "value", value.copy())
        object.__setattr__(self, "covariance", covariance)
        object.__setattr__(self, "metadata", dict(self.metadata or {}))

    @property
    def time_s(self) -> float:
        """Legacy observation spelling used by tracking packet owners."""

        return self.epoch_s

    @property
    def measurement(self) -> np.ndarray:
        return self.value


@dataclass(frozen=True)
class MeasurementPrediction:
    value: np.ndarray
    jacobian: np.ndarray | None = None
    valid: bool = True
    diagnostic: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        value = np.asarray(self.value, dtype=float).reshape(-1)
        if value.size == 0 or not np.all(np.isfinite(value)):
            raise ValueError("measurement prediction must contain finite values")
        jacobian = None if self.jacobian is None else np.asarray(self.jacobian, dtype=float)
        if jacobian is not None and (
            jacobian.ndim != 2 or jacobian.shape[0] != value.size or not np.all(np.isfinite(jacobian))
        ):
            raise ValueError("measurement Jacobian must be finite with one row per predicted component")
        object.__setattr__(self, "value", value.copy())
        object.__setattr__(self, "jacobian", None if jacobian is None else jacobian.copy())
        object.__setattr__(self, "diagnostic", dict(self.diagnostic or {}))


@dataclass(frozen=True)
class ObservationCovarianceBlock:
    """A full covariance block for correlated observation rows.

    ``indices`` refer to positions in ``JointODProblem.observations``.  A
    block may contain rows from different epochs for batch estimation.  The
    sequential EKF/UKF accepts a block only when all rows share one epoch,
    because splitting a cross-epoch covariance would add information that the
    filter does not represent.
    """

    indices: tuple[int, ...]
    covariance: np.ndarray
    source: str = "provided"

    def __post_init__(self) -> None:
        raw_indices = tuple(self.indices)
        if any(
            isinstance(index, (bool, np.bool_)) or not isinstance(index, (int, np.integer)) for index in raw_indices
        ):
            raise ValueError("observation covariance block indices must be integers")
        indices = tuple(int(index) for index in raw_indices)
        if not indices or len(set(indices)) != len(indices) or any(index < 0 for index in indices):
            raise ValueError("observation covariance block indices must be unique nonnegative integers")
        covariance = np.asarray(self.covariance, dtype=float)
        if covariance.ndim != 2 or covariance.shape[0] != covariance.shape[1] or not np.all(np.isfinite(covariance)):
            raise ValueError("observation covariance block must be a finite square matrix")
        covariance = 0.5 * (covariance + covariance.T)
        try:
            np.linalg.cholesky(covariance)
        except np.linalg.LinAlgError as exc:
            raise ValueError("observation covariance block must be positive definite") from exc
        if not isinstance(self.source, str) or not self.source.strip():
            raise ValueError("observation covariance block source must be non-empty")
        object.__setattr__(self, "indices", indices)
        object.__setattr__(self, "covariance", covariance)
        object.__setattr__(self, "source", self.source.strip())


@runtime_checkable
class DynamicsAdapter(Protocol):
    """Preferred adapter signature supplied by Earth, planetary or CR3BP owners."""

    def transition(self, state: np.ndarray, from_epoch_s: float, to_epoch_s: float, **kwargs: Any) -> Any:
        """Return a DynamicsStep or an ODTransition-shaped result."""


@runtime_checkable
class MeasurementModel(Protocol):
    """Preferred measurement signature shared by all environments."""

    def predict(self, state: np.ndarray, epoch_s: float, observation: ObservationRecord, **kwargs: Any) -> Any:
        """Return MeasurementPrediction, ``(value, jacobian)`` or a value."""


def _call_with_optional_kwargs(function: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
    """Call an adapter while accepting legacy owners without keyword context."""

    try:
        return function(*args, **kwargs)
    except TypeError as exc:
        message = str(exc)
        if (
            "unexpected keyword" not in message
            and "positional argument" not in message
            and "keyword-only" not in message
        ):
            raise
    reduced = dict(kwargs)
    reduced.pop("parameters", None)
    reduced.pop("context", None)
    reduced.pop("layout", None)
    try:
        return function(*args, **reduced)
    except TypeError:
        return function(*args)


def _finite_difference_transition(
    function: Callable[..., Any], state: np.ndarray, start: float, end: float, kwargs: Mapping[str, Any]
) -> np.ndarray:
    x = np.asarray(state, dtype=float).reshape(-1)
    steps = np.maximum(np.abs(x) * 1.0e-7, 1.0e-8)
    columns = []
    for index, step in enumerate(steps):
        delta = np.zeros_like(x)
        delta[index] = step
        plus = np.asarray(_call_with_optional_kwargs(function, x + delta, start, end, **kwargs), dtype=float).reshape(
            -1
        )
        minus = np.asarray(_call_with_optional_kwargs(function, x - delta, start, end, **kwargs), dtype=float).reshape(
            -1
        )
        columns.append((plus - minus) / (2.0 * step))
    result = np.column_stack(columns)
    if result.shape != (x.size, x.size) or not np.all(np.isfinite(result)):
        raise ValueError("finite-difference dynamics transition is invalid")
    return result


def _coerce_dynamics_step(
    result: Any, state: np.ndarray, start: float, end: float, adapter: Any, kwargs: Mapping[str, Any]
) -> DynamicsStep:
    x0 = np.asarray(state, dtype=float).reshape(-1)
    if isinstance(result, DynamicsStep):
        return result
    if hasattr(result, "state"):
        x1 = np.asarray(result.state, dtype=float).reshape(-1)
        raw_phi = getattr(result, "transition", getattr(result, "stm", None))
        phi = None if raw_phi is None else np.asarray(raw_phi, dtype=float)
        q = getattr(result, "process_noise", getattr(result, "noise", None))
        boundaries = getattr(result, "event_boundaries", getattr(result, "boundaries_s", ()))
        partials = getattr(result, "parameter_sensitivities", getattr(result, "partials", {}))
        valid_until = getattr(result, "valid_until_s", None)
        frame = getattr(result, "frame", getattr(result, "end", None))
        if phi is None:
            source = getattr(adapter, "propagate", None)
            if source is None:
                source = getattr(adapter, "step", None)
            if source is None:
                source = adapter if callable(adapter) else None
            if source is None:
                raise ValueError("dynamics result omitted a transition and adapter has no propagate callable")
            phi = _finite_difference_transition(source, x0, start, end, kwargs)
        return DynamicsStep(
            x1,
            phi,
            q,
            tuple(boundaries or ()),
            partials or {},
            valid_until,
            frame if isinstance(frame, FrameContract) else None,
            getattr(result, "validity", {}),
        )
    if isinstance(result, tuple) and len(result) == 2:
        x1 = np.asarray(result[0], dtype=float).reshape(-1)
        phi = np.asarray(result[1], dtype=float)
        return DynamicsStep(x1, phi)
    x1 = np.asarray(result, dtype=float).reshape(-1)
    source = getattr(adapter, "propagate", None)
    if source is None:
        source = getattr(adapter, "step", None)
    if source is None:
        source = adapter if callable(adapter) else None
    if source is None:
        raise ValueError("dynamics adapter must return a transition or expose propagate")
    return DynamicsStep(x1, _finite_difference_transition(source, x0, start, end, kwargs))


def _adapter_step(
    adapter: Any,
    state: np.ndarray,
    start: float,
    end: float,
    *,
    parameters: Mapping[str, float] | None = None,
    context: Any = None,
) -> DynamicsStep:
    if end < start:
        raise ValueError("dynamics epochs must be nondecreasing")
    if end == start:
        x = np.asarray(state, dtype=float).reshape(-1)
        return DynamicsStep(x, np.eye(x.size))
    if hasattr(adapter, "transition"):
        fn = adapter.transition
    elif hasattr(adapter, "step"):
        fn = adapter.step
    elif hasattr(adapter, "propagate"):
        fn = adapter.propagate
    elif callable(adapter):
        fn = adapter
    else:
        raise ValueError("dynamics adapter must be callable or expose transition/step/propagate")
    kwargs = {"parameters": dict(parameters or {}), "context": context}
    result = _call_with_optional_kwargs(fn, np.asarray(state, dtype=float), float(start), float(end), **kwargs)
    return _coerce_dynamics_step(result, np.asarray(state, dtype=float), float(start), float(end), adapter, kwargs)


class JointDynamics:
    """Adapter that assembles per-spacecraft dynamics into one sparse transition."""

    def __init__(self, layout: JointStateLayout, adapters: Mapping[str, Any], *, context: Any = None):
        self.layout = layout
        self.adapters = dict(adapters)
        self.context = context
        if set(self.adapters) != set(layout.spacecraft):
            raise ValueError("JointDynamics requires one adapter per layout spacecraft")

    def transition(
        self,
        state: np.ndarray,
        from_epoch_s: float,
        to_epoch_s: float,
        *,
        parameters: Mapping[str, float] | None = None,
        context: Any = None,
    ) -> DynamicsStep:
        x = _vector(state, self.layout.dimension, "joint dynamics state")
        values = dict(parameters or {})
        result = np.zeros_like(x)
        steps: dict[str, DynamicsStep] = {}
        boundaries: set[float] = set()
        q = np.zeros((self.layout.dimension, self.layout.dimension), dtype=float)
        for object_id in self.layout.spacecraft:
            sl = self.layout.state_block(object_id)
            step = _adapter_step(
                self.adapters[object_id],
                x[sl],
                from_epoch_s,
                to_epoch_s,
                parameters=values,
                context=context if context is not None else self.context,
            )
            if step.state.size != 6:
                raise ValueError("per-spacecraft dynamics adapters must return six-state vectors")
            result[sl] = step.state
            steps[object_id] = step
            q[sl, sl] = step.process_noise
            boundaries.update(step.event_boundaries)
        for name in self.layout.shared:
            result[self.layout.shared_block(name)] = x[self.layout.shared_block(name)]
        phi = self.layout.transition(steps).toarray()
        return DynamicsStep(result, phi, q, tuple(sorted(boundaries)))

    def propagate(self, state: np.ndarray, from_epoch_s: float, to_epoch_s: float, **kwargs: Any) -> np.ndarray:
        return self.transition(state, from_epoch_s, to_epoch_s, **kwargs).state


def _coerce_measurement_prediction(result: Any, dimension: int) -> MeasurementPrediction:
    if isinstance(result, MeasurementPrediction):
        prediction = result
    elif isinstance(result, Mapping):
        value = result.get("value", result.get("prediction", result.get("measurement")))
        if value is None:
            raise ValueError("measurement prediction mapping requires value/prediction")
        prediction = MeasurementPrediction(
            value,
            result.get("jacobian", result.get("H")),
            bool(result.get("valid", True)),
            result.get("diagnostic", {}),
        )
    elif isinstance(result, tuple) and len(result) == 2:
        prediction = MeasurementPrediction(result[0], result[1])
    else:
        prediction = MeasurementPrediction(result)
    if prediction.jacobian is not None and prediction.jacobian.shape[1] != dimension:
        raise ValueError("measurement Jacobian column count must match joint state dimension")
    return prediction


def _measurement_call(
    model: Any, state: np.ndarray, observation: ObservationRecord, *, layout: JointStateLayout, context: Any
) -> MeasurementPrediction:
    fn = model.predict if hasattr(model, "predict") else model
    result = _call_with_optional_kwargs(
        fn, np.asarray(state, dtype=float), float(observation.epoch_s), observation, layout=layout, context=context
    )
    prediction = _coerce_measurement_prediction(result, len(state))
    # Check every row before stacking, including finite differences and sigma points.
    if not prediction.valid:
        raise ValueError(
            f"measurement {observation.measurement_id or observation.epoch_s} is not valid for the supplied trajectory"
        )
    if prediction.value.size != observation.value.size:
        raise ValueError("measurement prediction dimension does not match observation")
    return prediction


def _measurement_value(
    model: Any, state: np.ndarray, observation: ObservationRecord, *, layout: JointStateLayout, context: Any
) -> np.ndarray:
    return _measurement_call(model, state, observation, layout=layout, context=context).value


def _measurement_jacobian(
    model: Any, state: np.ndarray, observation: ObservationRecord, *, layout: JointStateLayout, context: Any
) -> tuple[np.ndarray, np.ndarray]:
    prediction = _measurement_call(model, state, observation, layout=layout, context=context)
    if prediction.jacobian is not None:
        return prediction.value, prediction.jacobian
    x = np.asarray(state, dtype=float).reshape(-1)
    steps = np.maximum(np.abs(x) * 1.0e-7, 1.0e-8)
    columns = []
    for index, step in enumerate(steps):
        delta = np.zeros_like(x)
        delta[index] = step
        plus = _measurement_value(model, x + delta, observation, layout=layout, context=context)
        minus = _measurement_value(model, x - delta, observation, layout=layout, context=context)
        columns.append((plus - minus) / (2.0 * step))
    jacobian = np.column_stack(columns)
    if jacobian.shape != (observation.value.size, x.size) or not np.all(np.isfinite(jacobian)):
        raise ValueError("finite-difference measurement Jacobian is invalid")
    return prediction.value, jacobian


@dataclass(frozen=True)
class JointODProblem:
    """Common input contract for batch and sequential joint estimation."""

    initial_epoch_s: float
    initial_state: np.ndarray
    initial_covariance: np.ndarray
    observations: tuple[ObservationRecord, ...]
    layout: JointStateLayout | ODLayout
    dynamics: JointDynamics | Mapping[str, Any] | Any
    measurement_model: MeasurementModel | Callable[..., Any]
    frame: FrameContract
    context: Any = None
    observation_covariance_blocks: tuple[ObservationCovarianceBlock, ...] = ()

    def __post_init__(self) -> None:
        epoch = _scalar(self.initial_epoch_s, "initial_epoch_s")
        layout = _coerce_layout(self.layout)
        state = _vector(self.initial_state, layout.dimension, "initial_state")
        covariance = _symmetrize_psd(self.initial_covariance, layout.dimension, name="initial_covariance")
        observations = tuple(self.observations)
        if not observations:
            raise ValueError("at least one observation is required")
        if any(not isinstance(row, ObservationRecord) for row in observations):
            raise ValueError("observations must be ObservationRecord instances")
        if any(row.epoch_s < epoch for row in observations):
            raise ValueError("observations cannot precede the initial epoch")
        if any(a.epoch_s > b.epoch_s for a, b in zip(observations, observations[1:])):
            raise ValueError("observations must be chronological")
        blocks = tuple(self.observation_covariance_blocks)
        covered: set[int] = set()
        for block in blocks:
            if not isinstance(block, ObservationCovarianceBlock):
                raise ValueError("observation_covariance_blocks must contain ObservationCovarianceBlock values")
            if any(index >= len(observations) for index in block.indices):
                raise ValueError("observation covariance block index is outside the observation list")
            if covered.intersection(block.indices):
                raise ValueError("observation covariance blocks may not overlap")
            covered.update(block.indices)
            dimension = sum(observations[index].value.size for index in block.indices)
            if block.covariance.shape != (dimension, dimension):
                raise ValueError("observation covariance block dimension does not match its rows")
        if isinstance(self.dynamics, JointDynamics):
            dynamics = self.dynamics
            if dynamics.layout != layout:
                raise ValueError("JointDynamics layout does not match the problem layout")
        elif isinstance(self.dynamics, Mapping):
            dynamics = JointDynamics(layout, self.dynamics, context=self.context)
        else:
            dynamics = self.dynamics
        if not callable(getattr(self.measurement_model, "predict", None)) and not callable(self.measurement_model):
            raise ValueError("measurement_model must be callable or expose predict")
        object.__setattr__(self, "initial_epoch_s", epoch)
        object.__setattr__(self, "initial_state", state.copy())
        object.__setattr__(self, "initial_covariance", covariance.copy())
        object.__setattr__(self, "observations", observations)
        object.__setattr__(self, "layout", layout)
        object.__setattr__(self, "dynamics", dynamics)
        object.__setattr__(self, "observation_covariance_blocks", blocks)

    @property
    def covariance_blocks(self) -> tuple[ObservationCovarianceBlock, ...]:
        """Short alias retained for callers building a covariance ledger."""

        return self.observation_covariance_blocks


def _joint_step(problem: JointODProblem, state: np.ndarray, start: float, end: float) -> DynamicsStep:
    if end == start:
        x = np.asarray(state, dtype=float).reshape(-1)
        return DynamicsStep(x, np.eye(x.size))
    dynamic = problem.dynamics
    if isinstance(dynamic, JointDynamics):
        parameters = {name: float(state[problem.layout.shared_block(name)][0]) for name in problem.layout.shared}
        return dynamic.transition(state, start, end, parameters=parameters, context=problem.context)
    step = _adapter_step(dynamic, state, start, end, context=problem.context)
    if step.state.size != problem.layout.dimension:
        raise ValueError("joint dynamics adapter state dimension does not match the problem layout")
    return step


def _state_at(problem: JointODProblem, initial: np.ndarray, epoch_s: float) -> np.ndarray:
    if epoch_s == problem.initial_epoch_s:
        return np.asarray(initial, dtype=float).copy()
    return _joint_step(problem, initial, problem.initial_epoch_s, epoch_s).state


def _observation_groups(problem: JointODProblem) -> tuple[tuple[tuple[int, ...], np.ndarray], ...]:
    """Return ordered observation groups and their validated whitening factors."""

    grouped: dict[int, ObservationCovarianceBlock] = {}
    for block in problem.observation_covariance_blocks:
        for index in block.indices:
            grouped[index] = block
    groups: list[tuple[tuple[int, ...], np.ndarray]] = []
    used: set[int] = set()
    for index, row in enumerate(problem.observations):
        if index in used:
            continue
        block = grouped.get(index)
        indices = block.indices if block is not None else (index,)
        used.update(indices)
        if block is None:
            covariance = row.covariance
        else:
            covariance = block.covariance
        dimension = sum(problem.observations[item].value.size for item in indices)
        factor = prepare_covariance_whitener(covariance, dimension=dimension, field_name="observation covariance block")
        groups.append((indices, factor))
    return tuple(groups)


@dataclass(frozen=True)
class JointEstimate:
    state: np.ndarray
    covariance: np.ndarray
    frame: FrameContract
    layout: JointStateLayout
    data_covariance: np.ndarray | None = None
    diagnostics: Mapping[str, Any] = field(default_factory=dict)
    batch_result: BatchLeastSquaresResult | None = None

    def __post_init__(self) -> None:
        x = _vector(self.state, self.layout.dimension, "estimate state")
        p = _symmetrize_psd(self.covariance, self.layout.dimension, name="estimate covariance")
        data = (
            None
            if self.data_covariance is None
            else _symmetrize_psd(self.data_covariance, self.layout.dimension, name="estimate data covariance")
        )
        x.flags.writeable = False
        p.flags.writeable = False
        if data is not None:
            data.flags.writeable = False
        object.__setattr__(self, "state", x)
        object.__setattr__(self, "covariance", p)
        object.__setattr__(self, "data_covariance", data)
        object.__setattr__(self, "diagnostics", dict(self.diagnostics or {}))

    def block(self, name: str) -> np.ndarray:
        return self.state[self.layout.block(name)].copy()

    def covariance_block(self, first: str, second: str) -> np.ndarray:
        return self.covariance[self.layout.block(first), self.layout.block(second)].copy()

    @property
    def cross_covariance(self) -> np.ndarray:
        return self.covariance.copy()

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": TRACKING_ESTIMATOR_SCHEMA_VERSION,
            "frame": {
                "origin": self.frame.origin,
                "axes": self.frame.axes,
                "epoch": self.frame.epoch,
                "time_scale": self.frame.time_scale,
                "units": list(self.frame.units),
                "component_order": list(self.frame.component_order),
                "normalization": self.frame.normalization,
                "provenance": self.frame.provenance,
                "version": self.frame.version,
            },
            "state_names": list(self.layout.names),
            "state": self.state.tolist(),
            "covariance": self.covariance.tolist(),
            "diagnostics": dict(self.diagnostics),
        }


def batch_estimate(
    problem: JointODProblem, *, max_nfev: int = 40, robust_loss: str = "linear", rank_rtol: float = 0.0,
    numeric_backend: str = "rust",
) -> JointEstimate:
    """Fit one complete multi-spacecraft arc with full covariance weighting."""

    backend = normalize_numeric_backend(numeric_backend, field_name="numeric_backend")
    x0 = problem.initial_state
    p0 = problem.initial_covariance
    if np.min(np.linalg.eigvalsh(p0)) <= 0.0:
        raise ValueError("batch estimation requires a positive-definite initial covariance")
    groups = _observation_groups(problem)
    parameters = ParameterSet(
        EstimatedParameter(name, float(value), max(float(np.sqrt(p0[index, index])), np.finfo(float).eps))
        for index, (name, value) in enumerate(zip(problem.layout.names, x0, strict=True))
    )

    def residual(state: np.ndarray) -> np.ndarray:
        pieces = []
        for indices, factor in groups:
            raw: list[np.ndarray] = []
            for index in indices:
                row = problem.observations[index]
                predicted_state = _state_at(problem, state, row.epoch_s)
                prediction = _measurement_call(
                    problem.measurement_model, predicted_state, row, layout=problem.layout, context=problem.context
                )
                raw.append(prediction.value - row.value)
            values = np.concatenate(raw)
            if backend == "rust":
                from sim.rust_joint_backend import whiten_joint_blocks

                pieces.append(whiten_joint_blocks([values], [factor]))
            else:
                pieces.append(whiten_residual_with_factor(values, factor, field_name="observation covariance"))
        return np.concatenate(pieces)

    result = solve_batch_least_squares(
        parameters,
        residual,
        max_nfev=int(max_nfev),
        robust_loss=robust_loss,
        prior_mean_native=x0,
        prior_covariance_native=p0,
        prior_parameter_names=problem.layout.names,
        covariance_scale_policy="absolute",
        rank_rtol=rank_rtol,
    )
    covariance = result.covariance_native
    if covariance is None:
        raise ValueError(f"batch estimator did not produce a finite covariance: {result.message}")
    diagnostics = dict(result.diagnostics)
    diagnostics.update(
        {
            "estimator": "batch",
            "observation_count": len(problem.observations),
            "success": result.success,
            "numeric_backend": backend,
        }
    )
    return JointEstimate(
        result.x_native, covariance, problem.frame, problem.layout, result.data_covariance_native, diagnostics, result
    )


joint_batch_estimate = batch_estimate
estimate_batch = batch_estimate
run_joint_batch = batch_estimate


@dataclass(frozen=True)
class FilterRecord:
    epoch_s: float
    filtered_state: np.ndarray
    filtered_covariance: np.ndarray
    predicted_state: np.ndarray | None = None
    predicted_covariance: np.ndarray | None = None
    transition_from_previous: np.ndarray | None = None
    cross_covariance_from_previous: np.ndarray | None = None
    innovation: np.ndarray | None = None
    innovation_covariance: np.ndarray | None = None
    measurement_id: str = ""
    event_boundaries: tuple[float, ...] = ()
    smoothing_boundary: bool = False


@dataclass(frozen=True)
class FilterResult:
    records: tuple[FilterRecord, ...]
    smoothed_states: tuple[np.ndarray, ...]
    smoothed_covariances: tuple[np.ndarray, ...]
    estimator: str
    frame: FrameContract
    layout: JointStateLayout

    @property
    def filtered_state(self) -> np.ndarray:
        return self.records[-1].filtered_state.copy()

    @property
    def filtered_covariance(self) -> np.ndarray:
        return self.records[-1].filtered_covariance.copy()

    @property
    def smoothed_state(self) -> np.ndarray:
        return self.smoothed_states[0].copy()

    @property
    def smoothed_covariance(self) -> np.ndarray:
        return self.smoothed_covariances[0].copy()

    @property
    def filtered_states(self) -> tuple[np.ndarray, ...]:
        return tuple(record.filtered_state.copy() for record in self.records)

    @property
    def filtered_covariances(self) -> tuple[np.ndarray, ...]:
        return tuple(record.filtered_covariance.copy() for record in self.records)


def _sigma_points(
    state: np.ndarray, covariance: np.ndarray, alpha: float, beta: float, kappa: float,
    *, numeric_backend: str = "rust",
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    x = np.asarray(state, dtype=float).reshape(-1)
    p = _symmetrize_psd(covariance, x.size, name="filter covariance")
    backend = normalize_numeric_backend(numeric_backend, field_name="numeric_backend")
    if backend == "rust":
        from sim.rust_joint_backend import ukf_sigma_points

        return ukf_sigma_points(x, p, alpha=alpha, beta=beta, kappa=kappa)
    n = x.size
    lam = alpha * alpha * (n + kappa) - n
    scale = n + lam
    if not np.isfinite(scale) or scale <= 0.0:
        raise ValueError("invalid UKF alpha/kappa combination")
    weights_mean = np.full(2 * n + 1, 1.0 / (2.0 * scale))
    weights_cov = weights_mean.copy()
    weights_mean[0] = lam / scale
    weights_cov[0] = weights_mean[0] + (1.0 - alpha * alpha + beta)
    eigenvalues, eigenvectors = np.linalg.eigh(p)
    eigenvalues = np.maximum(eigenvalues, 0.0)
    root = eigenvectors @ np.diag(np.sqrt(scale * eigenvalues))
    points = np.empty((2 * n + 1, n), dtype=float)
    points[0] = x
    points[1 : n + 1] = x + root.T
    points[n + 1 :] = x - root.T
    return points, weights_mean, weights_cov


def _solve_gain(cross: np.ndarray, innovation_covariance: np.ndarray) -> np.ndarray:
    try:
        return np.linalg.solve(innovation_covariance.T, cross.T).T
    except np.linalg.LinAlgError:
        return cross @ np.linalg.pinv(innovation_covariance)


def _joseph_update(
    state: np.ndarray,
    covariance: np.ndarray,
    innovation: np.ndarray,
    jacobian: np.ndarray,
    measurement_covariance: np.ndarray,
    *, numeric_backend: str = "rust",
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    backend = normalize_numeric_backend(numeric_backend, field_name="numeric_backend")
    if backend == "rust":
        from sim.rust_joint_backend import ekf_update_innovation

        updated, posterior, _innovation, innovation_covariance, _nis = ekf_update_innovation(
            state, covariance, innovation, jacobian, measurement_covariance
        )
        return updated, _symmetrize_psd(posterior, len(state), name="posterior covariance"), innovation_covariance
    s = jacobian @ covariance @ jacobian.T + measurement_covariance
    cross = covariance @ jacobian.T
    gain = _solve_gain(cross, s)
    updated = state + gain @ innovation
    identity = np.eye(len(state))
    left = identity - gain @ jacobian
    posterior = left @ covariance @ left.T + gain @ measurement_covariance @ gain.T
    posterior = 0.5 * (posterior + posterior.T)
    return updated, _symmetrize_psd(posterior, len(state), name="posterior covariance"), s


def filter_estimate(
    problem: JointODProblem,
    *,
    estimator: str = "ekf",
    ukf_alpha: float = 0.1,
    ukf_beta: float = 2.0,
    ukf_kappa: float = 0.0,
    smooth: bool = True,
    break_on_events: bool = False,
    smoothing_backend: str = "rust",
    numeric_backend: str = "rust",
) -> FilterResult:
    """Run a joint EKF or UKF with independently selectable forward and RTS backends."""

    backend = normalize_numeric_backend(smoothing_backend, field_name="smoothing_backend")
    forward_backend = normalize_numeric_backend(numeric_backend, field_name="numeric_backend")

    mode = str(estimator).strip().lower()
    if mode not in {"ekf", "ukf"}:
        raise ValueError("estimator must be 'ekf' or 'ukf'")
    if (
        not np.isfinite(ukf_alpha)
        or ukf_alpha <= 0.0
        or not np.isfinite(ukf_beta)
        or ukf_beta < 0.0
        or not np.isfinite(ukf_kappa)
    ):
        raise ValueError("invalid UKF parameters")
    x = problem.initial_state.copy()
    p = problem.initial_covariance.copy()
    previous_epoch = problem.initial_epoch_s
    records = [FilterRecord(previous_epoch, x.copy(), p.copy())]
    for indices, covariance_factor in _observation_groups(problem):
        rows = tuple(problem.observations[index] for index in indices)
        if len({row.epoch_s for row in rows}) != 1:
            raise ValueError("sequential EKF/UKF requires correlated observation rows at one common epoch")
        row = rows[0]
        measurement_covariance = covariance_factor @ covariance_factor.T
        step = _joint_step(problem, x, previous_epoch, row.epoch_s)
        if mode == "ekf":
            predicted = step.state
            phi = step.transition
            predicted_covariance = _symmetrize_psd(
                phi @ p @ phi.T + step.process_noise, len(x), name="predicted covariance"
            )
            cross = p @ phi.T
            predictions = []
            jacobians = []
            for grouped_row in rows:
                predicted_row, jacobian_row = _measurement_jacobian(
                    problem.measurement_model,
                    predicted,
                    grouped_row,
                    layout=problem.layout,
                    context=problem.context,
                )
                predictions.append(predicted_row)
                jacobians.append(jacobian_row)
            predicted_measurement = np.concatenate(predictions)
            jacobian = np.vstack(jacobians)
            innovation = np.concatenate([grouped_row.value for grouped_row in rows]) - predicted_measurement
            updated, posterior, innovation_covariance = _joseph_update(
                predicted,
                predicted_covariance,
                innovation,
                jacobian,
                measurement_covariance,
                numeric_backend=forward_backend,
            )
        else:
            sigma, weights_mean, weights_cov = _sigma_points(
                x, p, ukf_alpha, ukf_beta, ukf_kappa, numeric_backend=forward_backend
            )
            predicted_sigma = np.array(
                [_joint_step(problem, point, previous_epoch, row.epoch_s).state for point in sigma]
            )
            from sim.estimation.orbit_ukf import _recombine_sigma_points, _symmetric_sigma_points

            predicted, predicted_covariance = _recombine_sigma_points(
                predicted_sigma, weights_mean, weights_cov, step.process_noise, numeric_backend=forward_backend,
            )
            offsets = predicted_sigma - predicted
            cross = np.zeros_like(p)
            for index in range(len(sigma)):
                cross += weights_cov[index] * np.outer(sigma[index] - x, offsets[index])
            predicted_covariance = _symmetrize_psd(predicted_covariance, len(x), name="predicted covariance")
            # The independent increment contributes to the current sensor
            # distribution, but not the previous/current lag covariance above.
            if np.any(step.process_noise):
                # Keep the displacements before adding the mean. Rounding the
                # absolute sigma points can erase a small unobserved increment.
                offsets, weights_mean, weights_cov = _sigma_points(
                    np.zeros_like(predicted), predicted_covariance, ukf_alpha, ukf_beta, ukf_kappa,
                    numeric_backend=forward_backend,
                )
                if forward_backend == "rust":
                    # Native points follow the center in interleaved positive/negative pairs.
                    predicted_sigma = _symmetric_sigma_points(predicted, offsets[1::2])
                else:
                    # Native-unit eigenvectors can lose a small correlated
                    # variance. Retry in correlation coordinates only when
                    # the redraw fails to preserve the supplied moments.
                    scales = np.sqrt(np.diag(predicted_covariance))
                    scales[scales == 0.0] = 1.0
                    units = np.outer(scales, scales)
                    represented = (offsets.T * weights_cov) @ offsets
                    if np.any(np.abs(represented - predicted_covariance) > 1.0e-10 * units):
                        offsets, weights_mean, weights_cov = _sigma_points(
                            np.zeros_like(predicted), predicted_covariance / units,
                            ukf_alpha, ukf_beta, ukf_kappa, numeric_backend=forward_backend,
                        )
                        offsets *= scales
                    # Eigensolver roundoff cannot excite a deterministic axis.
                    offsets[:, np.diag(predicted_covariance) == 0.0] = 0.0
                    # Keep the Python callback order (all positive, then
                    # all negative) with the native symmetric rounding rule.
                    paired = _symmetric_sigma_points(predicted, offsets[1:len(x) + 1])
                    predicted_sigma = np.vstack((paired[:1], paired[1::2], paired[2::2]))
            measurement_sigma = np.array(
                [
                    np.concatenate(
                        [
                            _measurement_value(
                                problem.measurement_model,
                                point,
                                grouped_row,
                                layout=problem.layout,
                                context=problem.context,
                            )
                            for grouped_row in rows
                        ]
                    )
                    for point in predicted_sigma
                ]
            )
            predicted_measurement, innovation_covariance = _recombine_sigma_points(
                measurement_sigma, weights_mean, weights_cov, measurement_covariance,
                numeric_backend=forward_backend,
            )
            measurement_offsets = measurement_sigma - predicted_measurement
            state_measurement_cross = np.zeros((len(x), predicted_measurement.size), dtype=float)
            for index in range(len(sigma)):
                state_measurement_cross += weights_cov[index] * np.outer(offsets[index], measurement_offsets[index])
            gain = _solve_gain(state_measurement_cross, innovation_covariance)
            innovation = np.concatenate([grouped_row.value for grouped_row in rows]) - predicted_measurement
            updated = predicted + gain @ innovation
            # Recombine corrected deviations and independent sensor noise.
            # Subtracting K S K.T from the prior loses precise observations
            # when their variance is below the prior's floating-point spacing.
            _, posterior = _recombine_sigma_points(
                offsets - measurement_offsets @ gain.T,
                weights_mean, weights_cov, gain @ measurement_covariance @ gain.T,
                numeric_backend=forward_backend,
            )
            posterior = _symmetrize_psd(posterior, len(x), name="posterior covariance")
        boundaries = tuple(step.event_boundaries)
        records.append(
            FilterRecord(
                row.epoch_s,
                updated.copy(),
                posterior.copy(),
                predicted.copy(),
                predicted_covariance.copy(),
                step.transition.copy(),
                cross.copy(),
                innovation.copy(),
                innovation_covariance.copy(),
                ",".join(grouped_row.measurement_id or str(grouped_row.epoch_s) for grouped_row in rows),
                boundaries,
                bool(break_on_events and boundaries),
            )
        )
        x, p, previous_epoch = updated, posterior, row.epoch_s

    filtered_states = [record.filtered_state.copy() for record in records]
    filtered_covariances = [record.filtered_covariance.copy() for record in records]
    smoothed_states = filtered_states.copy()
    smoothed_covariances = filtered_covariances.copy()
    if smooth and len(records) > 1 and backend == "rust":
        from sim.rust_estimation_backend import rts_rows, rts_smooth

        # Both forward filters save the actual cross covariance. UKF must
        # retain the sigma-point cross term instead of rebuilding an EKF STM.
        following = records[1:]
        smoothed_states, smoothed_covariances = rts_smooth(
            rts_rows(filtered_states, filtered_covariances),
            rts_rows([r.predicted_state for r in following], [r.predicted_covariance for r in following]),
            np.stack([r.cross_covariance_from_previous for r in following]),
            [0 if r.smoothing_boundary else 2 for r in following], lag=None, normalize=False,
            stabilize=lambda p: _symmetrize_psd(p, len(x), name="smoothed covariance"),
            singular=_solve_gain,
        )
    elif smooth and len(records) > 1:
        for index in range(len(records) - 2, -1, -1):
            next_record = records[index + 1]
            if (
                next_record.smoothing_boundary
                or next_record.predicted_covariance is None
                or next_record.transition_from_previous is None
            ):
                continue
            cross = next_record.cross_covariance_from_previous
            if cross is None:
                cross = filtered_covariances[index] @ next_record.transition_from_previous.T
            gain = _solve_gain(cross, next_record.predicted_covariance)
            smoothed_states[index] = filtered_states[index] + gain @ (
                smoothed_states[index + 1] - next_record.predicted_state
            )
            smoothed_covariances[index] = _symmetrize_psd(
                filtered_covariances[index]
                + gain @ (smoothed_covariances[index + 1] - next_record.predicted_covariance) @ gain.T,
                len(x),
                name="smoothed covariance",
            )
    return FilterResult(
        tuple(records), tuple(smoothed_states), tuple(smoothed_covariances), mode, problem.frame, problem.layout
    )


joint_filter_estimate = filter_estimate
estimate_filter = filter_estimate
run_joint_filter = filter_estimate


@dataclass(frozen=True)
class FrameMap:
    """State map and full Jacobian for one six-state Cartesian block."""

    source: FrameContract
    target: FrameContract
    state_function: Callable[[np.ndarray, float], np.ndarray]
    jacobian_function: Callable[[float], np.ndarray]

    def state(self, state: np.ndarray, epoch_s: float) -> np.ndarray:
        value = np.asarray(self.state_function(np.asarray(state, dtype=float), float(epoch_s)), dtype=float).reshape(-1)
        if value.size != 6 or not np.all(np.isfinite(value)):
            raise ValueError("frame map must return a finite six-state vector")
        return value

    def jacobian(self, epoch_s: float) -> np.ndarray:
        value = np.asarray(self.jacobian_function(float(epoch_s)), dtype=float)
        if value.shape != (6, 6) or not np.all(np.isfinite(value)):
            raise ValueError("frame map Jacobian must be a finite 6x6 matrix")
        if np.linalg.matrix_rank(value) < 6:
            raise ValueError("frame map Jacobian must be invertible")
        return value

    @classmethod
    def from_linear(
        cls,
        source: FrameContract,
        target: FrameContract,
        jacobian: np.ndarray,
        offset: Sequence[float] | np.ndarray | None = None,
    ) -> FrameMap:
        matrix = np.asarray(jacobian, dtype=float)
        if matrix.shape != (6, 6) or not np.all(np.isfinite(matrix)):
            raise ValueError("linear frame map Jacobian must be a finite 6x6 matrix")
        if np.linalg.matrix_rank(matrix) < 6:
            raise ValueError("linear frame map Jacobian must be invertible")
        shift = np.zeros(6) if offset is None else _vector(offset, 6, "frame map offset")
        return cls(source, target, lambda state, _epoch: matrix @ state + shift, lambda _epoch: matrix)


def transform_covariance(
    covariance: np.ndarray,
    jacobian: np.ndarray,
    cross_covariance: np.ndarray | None = None,
) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
    """Transform covariance and, when supplied, a cross-covariance block.

    ``cross_covariance`` is shaped ``(source_dimension, untouched_dimension)``
    and the returned second item is ``(transformed_dimension,
    untouched_dimension)``.  Returning the block separately avoids inventing
    a covariance for the untouched variables and makes it safe to use with a
    larger joint state.
    """

    p = np.asarray(covariance, dtype=float)
    j = np.asarray(jacobian, dtype=float)
    if p.ndim != 2 or p.shape[0] != p.shape[1] or j.ndim != 2 or j.shape[1] != p.shape[0]:
        raise ValueError("covariance and Jacobian dimensions are incompatible")
    transformed = 0.5 * (j @ p @ j.T + (j @ p @ j.T).T)
    if cross_covariance is None:
        return transformed
    cross = np.asarray(cross_covariance, dtype=float)
    if cross.ndim != 2 or cross.shape[0] != p.shape[0] or not np.all(np.isfinite(cross)):
        raise ValueError("cross_covariance must have one row per source state component")
    return transformed, j @ cross


def transform_joint_estimate(
    estimate: JointEstimate,
    frame_map: FrameMap,
    *,
    epoch_s: float | None = None,
    cartesian_objects: Sequence[str] | None = None,
) -> JointEstimate:
    """Apply a frame map to selected Cartesian blocks and preserve all cross terms."""

    estimate.frame.assert_compatible(frame_map.source)
    epoch = _scalar(epoch_s if epoch_s is not None else 0.0, "transform epoch_s")
    objects = tuple(cartesian_objects or estimate.layout.spacecraft)
    global_jacobian = np.eye(estimate.layout.dimension)
    state = estimate.state.copy()
    for object_id in objects:
        sl = estimate.layout.state_block(object_id)
        state[sl] = frame_map.state(state[sl], epoch)
        global_jacobian[sl, :] = 0.0
        global_jacobian[sl, sl] = frame_map.jacobian(epoch)
    covariance = global_jacobian @ estimate.covariance @ global_jacobian.T
    covariance = _symmetrize_psd(covariance, estimate.layout.dimension, name="transformed estimate covariance")
    data_covariance = None
    if estimate.data_covariance is not None:
        data_covariance = _symmetrize_psd(
            global_jacobian @ estimate.data_covariance @ global_jacobian.T,
            estimate.layout.dimension,
            name="transformed data covariance",
        )
    return JointEstimate(
        state,
        covariance,
        frame_map.target,
        estimate.layout,
        data_covariance,
        {
            **estimate.diagnostics,
            "frame_transform": {"source": frame_map.source.origin, "target": frame_map.target.origin},
        },
        estimate.batch_result,
    )


def transform_transition(transition: np.ndarray, start_jacobian: np.ndarray, end_jacobian: np.ndarray) -> np.ndarray:
    """Compose a transition under a time-varying invertible state map."""

    phi = np.asarray(transition, dtype=float)
    start = np.asarray(start_jacobian, dtype=float)
    end = np.asarray(end_jacobian, dtype=float)
    if phi.ndim != 2 or phi.shape[0] != phi.shape[1] or start.shape != phi.shape or end.shape != phi.shape:
        raise ValueError("transition and frame Jacobians must have matching square dimensions")
    try:
        result = np.linalg.solve(start.T, (end @ phi).T).T
    except np.linalg.LinAlgError as exc:
        raise ValueError("start frame Jacobian is not invertible") from exc
    if not np.all(np.isfinite(result)):
        raise ValueError("transformed transition is non-finite")
    return result


@dataclass(frozen=True)
class ArcDefinition:
    arc_id: str
    start_epoch_s: float
    end_epoch_s: float
    initial_state: np.ndarray
    initial_covariance: np.ndarray
    dynamics: Any

    def __post_init__(self) -> None:
        if not isinstance(self.arc_id, str) or not self.arc_id.strip():
            raise ValueError("arc_id must be non-empty")
        start = _scalar(self.start_epoch_s, "arc start_epoch_s")
        end = _scalar(self.end_epoch_s, "arc end_epoch_s")
        if end <= start:
            raise ValueError("arc end epoch must follow its start epoch")
        x = np.asarray(self.initial_state, dtype=float).reshape(-1)
        if x.size == 0 or not np.all(np.isfinite(x)):
            raise ValueError("arc initial_state must be finite")
        p = _symmetrize_psd(self.initial_covariance, x.size, name="arc initial_covariance")
        object.__setattr__(self, "arc_id", self.arc_id.strip())
        object.__setattr__(self, "start_epoch_s", start)
        object.__setattr__(self, "end_epoch_s", end)
        object.__setattr__(self, "initial_state", x.copy())
        object.__setattr__(self, "initial_covariance", p.copy())


@dataclass(frozen=True)
class MultiArcLayout:
    arc_ids: tuple[str, ...]
    state_dimension: int

    def __post_init__(self) -> None:
        ids = tuple(self.arc_ids)
        if (
            not ids
            or len(set(ids)) != len(ids)
            or any(not isinstance(value, str) or not value.strip() for value in ids)
        ):
            raise ValueError("multi-arc IDs must be unique and non-empty")
        if type(self.state_dimension) is not int or self.state_dimension <= 0:
            raise ValueError("multi-arc state_dimension must be a positive integer")
        object.__setattr__(self, "arc_ids", ids)

    @property
    def dimension(self) -> int:
        return len(self.arc_ids) * self.state_dimension

    def block(self, arc_id: str) -> slice:
        if arc_id not in self.arc_ids:
            raise ValueError(f"unknown arc {arc_id!r}")
        start = self.arc_ids.index(arc_id) * self.state_dimension
        return slice(start, start + self.state_dimension)


@dataclass(frozen=True)
class MultiArcEstimate:
    state: np.ndarray
    covariance: np.ndarray
    layout: MultiArcLayout
    diagnostics: Mapping[str, Any] = field(default_factory=dict)
    batch_result: BatchLeastSquaresResult | None = None

    def __post_init__(self) -> None:
        x = _vector(self.state, self.layout.dimension, "multi-arc state")
        p = _symmetrize_psd(self.covariance, self.layout.dimension, name="multi-arc covariance")
        object.__setattr__(self, "state", x)
        object.__setattr__(self, "covariance", p)
        object.__setattr__(self, "diagnostics", dict(self.diagnostics or {}))

    def arc_state(self, arc_id: str) -> np.ndarray:
        return self.state[self.layout.block(arc_id)].copy()


@dataclass(frozen=True)
class MultiArcFilterResult:
    """Forward filtering result for separately initialized arcs.

    The per-arc filters intentionally do not manufacture cross-arc
    information.  ``joint_covariance`` is block diagonal and the diagnostic
    states that continuity has not been estimated.  Use
    :func:`multi_arc_batch_estimate` when continuity rows and induced
    cross-arc covariance are required.
    """

    per_arc: Mapping[str, FilterResult]
    layout: MultiArcLayout
    joint_state: np.ndarray
    joint_covariance: np.ndarray
    diagnostics: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if set(self.per_arc) != set(self.layout.arc_ids):
            raise ValueError("multi-arc filter result must contain one result per arc")
        state = _vector(self.joint_state, self.layout.dimension, "multi-arc filtered state")
        covariance = _symmetrize_psd(self.joint_covariance, self.layout.dimension, name="multi-arc filtered covariance")
        object.__setattr__(self, "per_arc", dict(self.per_arc))
        object.__setattr__(self, "joint_state", state)
        object.__setattr__(self, "joint_covariance", covariance)
        object.__setattr__(self, "diagnostics", dict(self.diagnostics or {}))

    def arc(self, arc_id: str) -> FilterResult:
        try:
            return self.per_arc[arc_id]
        except KeyError as exc:
            raise ValueError(f"unknown arc {arc_id!r}") from exc


def multi_arc_filter_estimate(
    arcs: Sequence[ArcDefinition],
    observations: Sequence[ObservationRecord],
    measurement_model: MeasurementModel | Callable[..., Any],
    *,
    frame: FrameContract,
    layout: JointStateLayout | ODLayout,
    estimator: str = "ekf",
    smooth: bool = True,
    break_on_events: bool = False,
    smoothing_backend: str = "rust",
    numeric_backend: str = "rust",
) -> MultiArcFilterResult:
    """Run chronological filters independently on each declared arc.

    This is an explicit forward product, not a continuity solve.  A caller
    needing continuity constraints or cross-arc covariance must use
    :func:`multi_arc_batch_estimate`; refusing a continuity argument here
    prevents an apparently joint product from hiding information loss.
    """

    arc_values = tuple(arcs)
    if not arc_values:
        raise ValueError("at least one arc is required")
    backend = normalize_numeric_backend(numeric_backend, field_name="numeric_backend")
    object_layout = _coerce_layout(layout)
    arc_ids = tuple(arc.arc_id for arc in arc_values)
    if len(set(arc_ids)) != len(arc_ids):
        raise ValueError("arc IDs must be unique")
    if any(len(arc.initial_state) != object_layout.dimension for arc in arc_values):
        raise ValueError("each arc state must match the joint layout dimension")
    rows_by_arc: dict[str, list[ObservationRecord]] = {arc_id: [] for arc_id in arc_ids}
    for row in observations:
        if row.arc_id not in rows_by_arc:
            raise ValueError("each multi-arc observation must identify an existing arc")
        rows_by_arc[row.arc_id].append(row)
    results: dict[str, FilterResult] = {}
    state_blocks: list[np.ndarray] = []
    covariance = np.zeros((len(arc_values) * object_layout.dimension, len(arc_values) * object_layout.dimension))
    for arc_index, arc in enumerate(arc_values):
        rows = tuple(rows_by_arc[arc.arc_id])
        if not rows:
            raise ValueError(f"arc {arc.arc_id!r} has no observations for filtering")
        problem = JointODProblem(
            initial_epoch_s=arc.start_epoch_s,
            initial_state=arc.initial_state,
            initial_covariance=arc.initial_covariance,
            observations=rows,
            layout=object_layout,
            dynamics=arc.dynamics,
            measurement_model=measurement_model,
            frame=frame,
        )
        result = filter_estimate(
            problem,
            estimator=estimator,
            smooth=smooth,
            break_on_events=break_on_events,
            smoothing_backend=smoothing_backend,
            numeric_backend=backend,
        )
        results[arc.arc_id] = result
        state_blocks.append(result.filtered_state)
        sl = slice(arc_index * object_layout.dimension, (arc_index + 1) * object_layout.dimension)
        covariance[sl, sl] = result.filtered_covariance
    multi_layout = MultiArcLayout(arc_ids, object_layout.dimension)
    return MultiArcFilterResult(
        results,
        multi_layout,
        np.concatenate(state_blocks),
        covariance,
        {
            "estimator": str(estimator).strip().lower(),
            "continuity": "not_estimated",
            "arc_count": len(arc_values),
            "numeric_backend": backend,
        },
    )


def multi_arc_batch_estimate(
    arcs: Sequence[ArcDefinition],
    observations: Sequence[ObservationRecord],
    measurement_model: MeasurementModel | Callable[..., Any],
    *,
    frame: FrameContract,
    layout: JointStateLayout | ODLayout,
    continuity_covariance: np.ndarray | None = None,
    max_nfev: int = 40,
    numeric_backend: str = "rust",
) -> MultiArcEstimate:
    """Estimate independent arc starts with optional continuity constraints.

    The global prior is block diagonal only when each arc declares an
    independent prior.  The solver keeps the complete posterior, including
    cross-arc covariance induced by observations and continuity rows.
    """

    arc_values = tuple(arcs)
    if not arc_values:
        raise ValueError("at least one arc is required")
    backend = normalize_numeric_backend(numeric_backend, field_name="numeric_backend")
    object_layout = _coerce_layout(layout)
    dimension = object_layout.dimension
    if any(len(arc.initial_state) != dimension for arc in arc_values):
        raise ValueError("each arc state must match the joint layout dimension")
    ids = tuple(arc.arc_id for arc in arc_values)
    if len(set(ids)) != len(ids):
        raise ValueError("arc IDs must be unique")
    arc_layout = MultiArcLayout(ids, dimension)
    observations = tuple(observations)
    if any(row.arc_id not in ids for row in observations):
        raise ValueError("each multi-arc observation must identify an existing arc")
    x0 = np.concatenate([arc.initial_state for arc in arc_values])
    p0 = np.zeros((arc_layout.dimension, arc_layout.dimension), dtype=float)
    for arc in arc_values:
        p0[arc_layout.block(arc.arc_id), arc_layout.block(arc.arc_id)] = arc.initial_covariance
    if np.min(np.linalg.eigvalsh(p0)) <= 0.0:
        raise ValueError("multi-arc batch estimation requires positive-definite arc priors")
    factors = tuple(
        prepare_covariance_whitener(row.covariance, dimension=row.value.size, field_name="observation covariance")
        for row in observations
    )
    continuity_factor = None
    if continuity_covariance is not None:
        continuity_factor = prepare_covariance_whitener(
            continuity_covariance, dimension=dimension, field_name="continuity covariance"
        )
    params = ParameterSet(
        EstimatedParameter(
            f"{arc.arc_id}:{index}",
            float(value),
            max(float(np.sqrt(p0[offset + index, offset + index])), np.finfo(float).eps),
        )
        for arc in arc_values
        for offset in [arc_layout.block(arc.arc_id).start]
        for index, value in enumerate(arc.initial_state)
    )
    by_id = {arc.arc_id: arc for arc in arc_values}

    def residual(state: np.ndarray) -> np.ndarray:
        pieces: list[np.ndarray] = []
        for row, factor in zip(observations, factors, strict=True):
            arc = by_id[row.arc_id]
            local = state[arc_layout.block(arc.arc_id)]
            if row.epoch_s < arc.start_epoch_s or row.epoch_s > arc.end_epoch_s:
                raise ValueError("observation lies outside its arc")
            local_state = (
                local
                if row.epoch_s == arc.start_epoch_s
                else _adapter_step(arc.dynamics, local, arc.start_epoch_s, row.epoch_s).state
            )
            prediction = _measurement_call(measurement_model, local_state, row, layout=object_layout, context=None)
            values = prediction.value - row.value
            if backend == "rust":
                from sim.rust_joint_backend import whiten_joint_blocks

                pieces.append(whiten_joint_blocks([values], [factor]))
            else:
                pieces.append(
                    whiten_residual_with_factor(values, factor, field_name="observation covariance")
                )
        if continuity_factor is not None:
            ordered = sorted(arc_values, key=lambda arc: arc.start_epoch_s)
            for left, right in zip(ordered, ordered[1:]):
                left_start = state[arc_layout.block(left.arc_id)]
                left_end = _adapter_step(left.dynamics, left_start, left.start_epoch_s, left.end_epoch_s).state
                right_start = state[arc_layout.block(right.arc_id)]
                values = left_end - right_start
                if backend == "rust":
                    from sim.rust_joint_backend import whiten_joint_blocks

                    pieces.append(whiten_joint_blocks([values], [continuity_factor]))
                else:
                    pieces.append(
                        whiten_residual_with_factor(
                            values, continuity_factor, field_name="continuity covariance"
                        )
                    )
        return np.concatenate(pieces) if pieces else np.empty(0)

    result = solve_batch_least_squares(
        params,
        residual,
        max_nfev=max_nfev,
        prior_mean_native=x0,
        prior_covariance_native=p0,
        covariance_scale_policy="absolute",
    )
    if result.covariance_native is None:
        raise ValueError(f"multi-arc estimator did not produce a finite covariance: {result.message}")
    return MultiArcEstimate(
        result.x_native,
        result.covariance_native,
        arc_layout,
        {
            "estimator": "multi_arc_batch",
            "arc_count": len(arc_values),
            "observation_count": len(observations),
            "numeric_backend": backend,
        },
        result,
    )


__all__ = [
    "TRACKING_ESTIMATOR_SCHEMA_VERSION",
    "FrameContract",
    "JointStateLayout",
    "DynamicsAdapter",
    "DynamicsStep",
    "JointDynamics",
    "ObservationRecord",
    "ObservationCovarianceBlock",
    "MeasurementModel",
    "MeasurementPrediction",
    "JointODProblem",
    "JointEstimate",
    "batch_estimate",
    "joint_batch_estimate",
    "estimate_batch",
    "run_joint_batch",
    "FilterRecord",
    "FilterResult",
    "filter_estimate",
    "joint_filter_estimate",
    "estimate_filter",
    "run_joint_filter",
    "FrameMap",
    "transform_covariance",
    "transform_joint_estimate",
    "transform_transition",
    "ArcDefinition",
    "MultiArcLayout",
    "MultiArcEstimate",
    "MultiArcFilterResult",
    "multi_arc_filter_estimate",
    "multi_arc_batch_estimate",
]
