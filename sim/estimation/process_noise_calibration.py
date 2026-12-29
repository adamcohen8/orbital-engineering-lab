"""Physically named process-noise models and disjoint calibration.

This module owns the statistical calibration boundary, not a second orbit
propagator.  ``ProcessNoiseModel.discrete_covariance`` delegates continuous to
discrete covariance integration to the maintained
``augmented_dynamics.discrete_noise`` integration owner.  A caller that wants a
filter-based calibration supplies an evaluator which constructs the existing
OEL augmented/sequential dynamics and returns innovation records.

Calibration data are independent arcs/trials.  A timestamp count inside one
arc is never treated as an independent qualification population.  The fitted
profile is evaluated on an explicitly disjoint confirmation set and cannot be
applied to a development arc.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass, field, replace
from typing import Any

import numpy as np
from scipy.optimize import minimize

from sim.numeric_backend import normalize_numeric_backend

from .augmented_dynamics import discrete_noise
from .covariance import validate_covariance

PROCESS_NOISE_CALIBRATION_SCHEMA_VERSION = "oel.process_noise_calibration.v1"
_KINDS = {"drag", "srp", "clock_offset", "clock_drift", "bias", "empirical_acceleration"}
_MODELS = {"white", "random_walk", "gauss_markov"}


def _finite(value: Any, name: str) -> float:
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{name} must be finite")
    try:
        result = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{name} must be finite") from exc
    if not np.isfinite(result):
        raise ValueError(f"{name} must be finite")
    return result


def _finite_vector(value: Any, name: str) -> np.ndarray:
    result = np.asarray(value, dtype=float).reshape(-1)
    if result.size == 0 or not np.all(np.isfinite(result)):
        raise ValueError(f"{name} must contain finite values")
    return result


def _validate_psd(value: Any, dimension: int, name: str, *, positive: bool = False) -> np.ndarray:
    result = np.asarray(value, dtype=float)
    if result.shape != (dimension, dimension) or not np.all(np.isfinite(result)):
        raise ValueError(f"{name} must be a finite ({dimension}, {dimension}) matrix")
    validate_covariance(result, dimension, name=name)
    result = 0.5 * (result + result.T)
    if positive:
        try:
            np.linalg.cholesky(result)
        except np.linalg.LinAlgError as exc:
            raise ValueError(f"{name} must be positive definite") from exc
    return result.copy()


@dataclass(frozen=True)
class PhysicalNoiseComponent:
    """One named continuous stochastic source.

    ``injection_state_names`` are state-derivative channels.  For example,
    drag, SRP and empirical acceleration normally inject into
    ``("vx_km_s", "vy_km_s", "vz_km_s")``.  Clock and measurement bias
    sources inject into their corresponding scalar state.  A scalar spectral
    density with a direction creates a rank-one force covariance; without a
    direction it creates an isotropic block.  A matrix supplies full local
    cross terms directly.
    """

    name: str
    kind: str
    injection_state_names: tuple[str, ...]
    spectral_density: float | Sequence[float] | Sequence[Sequence[float]]
    model: str = "random_walk"
    correlation_time_s: float | None = None
    direction: tuple[float, ...] | None = None
    unit: str = ""
    description: str = ""

    def __post_init__(self) -> None:
        name = str(self.name).strip()
        kind = str(self.kind).strip().lower().replace("-", "_")
        model = str(self.model).strip().lower().replace("-", "_")
        names = tuple(str(value).strip() for value in self.injection_state_names)
        if not name or not kind or kind not in _KINDS:
            raise ValueError(f"physical noise kind must be one of {sorted(_KINDS)}")
        if not names or len(set(names)) != len(names) or any(not value for value in names):
            raise ValueError("noise injection_state_names must be unique non-empty names")
        if model not in _MODELS:
            raise ValueError(f"noise model must be one of {sorted(_MODELS)}")
        if model == "gauss_markov":
            if self.correlation_time_s is None or _finite(self.correlation_time_s, "correlation_time_s") <= 0.0:
                raise ValueError("Gauss-Markov noise requires positive correlation_time_s")
        elif self.correlation_time_s is not None:
            raise ValueError("correlation_time_s is valid only for Gauss-Markov noise")
        if kind in {"drag", "srp", "empirical_acceleration"} and len(names) != 3:
            raise ValueError(f"{kind} noise must inject into exactly three acceleration channels")
        if kind in {"clock_offset", "clock_drift", "bias"} and len(names) != 1:
            raise ValueError(f"{kind} noise must inject into exactly one scalar channel")
        raw = np.asarray(self.spectral_density, dtype=float)
        if raw.ndim == 0:
            if not np.isfinite(float(raw)) or float(raw) < 0.0:
                raise ValueError("spectral_density must be finite and nonnegative")
        elif raw.ndim == 1 and (not np.all(np.isfinite(raw)) or np.any(raw < 0.0)):
            raise ValueError("spectral_density vector entries must be finite and nonnegative")
        elif raw.ndim == 2 and not np.all(np.isfinite(raw)):
            raise ValueError("spectral_density matrix entries must be finite")
        elif raw.ndim > 2:
            raise ValueError("spectral_density must be scalar, vector or square matrix")
        if raw.ndim == 1 and raw.size != len(names):
            raise ValueError("spectral_density vector must match injection channels")
        if raw.ndim == 2 and raw.shape != (len(names), len(names)):
            raise ValueError("spectral_density matrix must match injection channels")
        if raw.ndim == 2:
            _validate_psd(raw, len(names), "spectral_density")
        if self.direction is not None:
            direction = _finite_vector(self.direction, "noise direction")
            if direction.size != len(names) or np.linalg.norm(direction) <= 0.0:
                raise ValueError("noise direction must match injection channels and be nonzero")
            direction = direction / np.linalg.norm(direction)
            object.__setattr__(self, "direction", tuple(float(value) for value in direction))
        object.__setattr__(self, "name", name)
        object.__setattr__(self, "kind", kind)
        object.__setattr__(self, "model", model)
        object.__setattr__(self, "injection_state_names", names)
        object.__setattr__(self, "spectral_density", raw.item() if raw.ndim == 0 else raw.copy())
        object.__setattr__(self, "unit", str(self.unit))
        object.__setattr__(self, "description", str(self.description))

    @property
    def rate(self) -> float:
        return 0.0 if self.model != "gauss_markov" else 1.0 / float(self.correlation_time_s)

    def local_spectral_density(self) -> np.ndarray:
        count = len(self.injection_state_names)
        raw = np.asarray(self.spectral_density, dtype=float)
        if raw.ndim == 0:
            scalar = float(raw)
            if self.direction is None:
                return np.eye(count) * scalar
            direction = np.asarray(self.direction, dtype=float)
            return scalar * np.outer(direction, direction)
        if raw.ndim == 1:
            return np.diag(raw)
        return _validate_psd(raw, count, f"{self.name} spectral_density")

    def scaled(self, multiplier: float) -> PhysicalNoiseComponent:
        scale = _finite(multiplier, f"{self.name} scale")
        if scale < 0.0:
            raise ValueError("noise scale must be nonnegative")
        raw = np.asarray(self.spectral_density, dtype=float)
        return replace(self, spectral_density=raw * scale)


@dataclass(frozen=True)
class ProcessNoiseModel:
    """Physical stochastic model with a full continuous covariance matrix."""

    state_names: tuple[str, ...]
    components: tuple[PhysicalNoiseComponent, ...]
    cross_terms: Mapping[tuple[str, str], float] = field(default_factory=dict)
    provenance: str = ""
    unsupported_cases: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        names = tuple(str(value).strip() for value in self.state_names)
        if not names or len(set(names)) != len(names) or any(not value for value in names):
            raise ValueError("state_names must be unique non-empty names")
        components = tuple(self.components)
        if not components or any(not isinstance(value, PhysicalNoiseComponent) for value in components):
            raise ValueError("at least one PhysicalNoiseComponent is required")
        component_names = [value.name for value in components]
        if len(set(component_names)) != len(component_names):
            raise ValueError("noise component names must be unique")
        for component in components:
            missing = set(component.injection_state_names) - set(names)
            if missing:
                raise ValueError(f"{component.name} references unknown state channels {sorted(missing)}")
        cross: dict[tuple[str, str], float] = {}
        for pair, value in self.cross_terms.items():
            if len(pair) != 2:
                raise ValueError("cross_terms keys must contain two state-channel names")
            left, right = str(pair[0]).strip(), str(pair[1]).strip()
            if left not in names or right not in names or left == right:
                raise ValueError("cross_terms must reference distinct known state channels")
            if (right, left) in cross:
                raise ValueError("cross_terms must declare each unordered channel pair once")
            magnitude = _finite(value, "cross spectral density")
            cross[(left, right)] = magnitude
            cross[(right, left)] = magnitude
        object.__setattr__(self, "state_names", names)
        object.__setattr__(self, "components", components)
        object.__setattr__(self, "cross_terms", cross)
        object.__setattr__(self, "unsupported_cases", tuple(str(item) for item in self.unsupported_cases))

    @property
    def dimension(self) -> int:
        return len(self.state_names)

    def continuous_matrices(
        self,
        *,
        state: Sequence[float] | np.ndarray | None = None,
        epoch_s: float = 0.0,
        context: Any = None,
        dynamics_jacobian: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return the maintained-state generator and full spectral density."""

        if state is not None and len(np.asarray(state).reshape(-1)) != self.dimension:
            raise ValueError("noise model state dimension does not match state_names")
        _finite(epoch_s, "epoch_s")
        del context  # Direction callbacks are intentionally not implicit.
        generator = np.zeros((self.dimension, self.dimension), dtype=float)
        if dynamics_jacobian is not None:
            linear = np.asarray(dynamics_jacobian, dtype=float)
            if linear.shape != generator.shape or not np.all(np.isfinite(linear)):
                raise ValueError("dynamics_jacobian must be a finite square matrix in the declared state order")
            generator[:] = linear
        spectral = np.zeros_like(generator)
        for component in self.components:
            indices = [self.state_names.index(name) for name in component.injection_state_names]
            local = component.local_spectral_density()
            for row, target in enumerate(indices):
                spectral[target, indices] += local[row]
                if component.rate:
                    generator[target, target] -= component.rate
        for (left, right), value in self.cross_terms.items():
            spectral[self.state_names.index(left), self.state_names.index(right)] += value
        spectral = 0.5 * (spectral + spectral.T)
        validate_covariance(spectral, self.dimension, name="continuous process spectral density")
        return generator, spectral

    def discrete_covariance(
        self,
        dt_s: float,
        *,
        state: Sequence[float] | np.ndarray | None = None,
        epoch_s: float = 0.0,
        context: Any = None,
        dynamics_jacobian: np.ndarray | None = None,
        numeric_backend: str = "rust",
    ) -> np.ndarray:
        """Integrate the active process channels on the frozen dynamics."""

        backend = normalize_numeric_backend(numeric_backend)

        dt = _finite(dt_s, "dt_s")
        if dt < 0.0:
            raise ValueError("dt_s must be nonnegative")
        generator, spectral = self.continuous_matrices(
            state=state, epoch_s=epoch_s, context=context, dynamics_jacobian=dynamics_jacobian
        )
        # Only coordinates reachable from a driven channel can acquire
        # variance. Evaluate the exponential on that invariant subspace.
        # A full mixed-unit exponential may leak roundoff into exact zeros.
        active = np.diag(spectral) > 0
        while True:
            reached = active | np.any(generator[:, active] != 0, axis=1)
            if np.array_equal(active, reached):
                break
            active = reached
        result = np.zeros_like(spectral)
        if np.any(active):
            block = np.ix_(active, active)
            result[block] = discrete_noise(generator[block], spectral[block], dt, numeric_backend=backend)
        return validate_covariance(result, self.dimension, name="discrete process noise")

    def with_scales(self, scales: Mapping[str, float]) -> ProcessNoiseModel:
        unknown = set(scales) - {component.name for component in self.components}
        if unknown:
            raise ValueError(f"unknown process-noise components {sorted(unknown)}")
        # __post_init__ expands each declared pair to both matrix directions;
        # pass one canonical direction back through replace so that a fitted
        # model with cross terms does not look like a duplicate declaration.
        cross_terms = {(left, right): value for (left, right), value in self.cross_terms.items() if left < right}
        return replace(
            self,
            components=tuple(component.scaled(scales.get(component.name, 1.0)) for component in self.components),
            cross_terms=cross_terms,
        )

    def identity(self) -> dict[str, Any]:
        components = []
        for component in self.components:
            value = asdict(component)
            spectral_density = np.asarray(component.spectral_density, dtype=float)
            value["spectral_density"] = (
                float(spectral_density) if spectral_density.ndim == 0 else spectral_density.tolist()
            )
            value["injection_state_names"] = list(component.injection_state_names)
            value["direction"] = None if component.direction is None else list(component.direction)
            components.append(value)
        return {
            "schema": PROCESS_NOISE_CALIBRATION_SCHEMA_VERSION,
            "state_names": list(self.state_names),
            "components": components,
            "cross_terms": {
                f"{left}|{right}": value for (left, right), value in self.cross_terms.items() if left < right
            },
            "provenance": self.provenance,
            "unsupported_cases": list(self.unsupported_cases),
        }


@dataclass(frozen=True)
class CalibrationArc:
    """Independent innovation samples and covariance contributions for one arc."""

    arc_id: str
    epochs_s: np.ndarray
    residuals: np.ndarray
    baseline_covariances: np.ndarray
    component_covariances: Mapping[str, np.ndarray]
    cross_covariances: Mapping[tuple[str, str], np.ndarray] = field(default_factory=dict)

    def __post_init__(self) -> None:
        arc_id = str(self.arc_id).strip()
        epochs = np.asarray(self.epochs_s, dtype=float).reshape(-1)
        residuals = np.asarray(self.residuals, dtype=float)
        baseline = np.asarray(self.baseline_covariances, dtype=float)
        if not arc_id or epochs.size == 0 or residuals.ndim != 2 or residuals.shape[0] != epochs.size:
            raise ValueError("calibration arc requires ID, epochs and matching residual rows")
        if not np.all(np.isfinite(epochs)) or np.any(np.diff(epochs) <= 0.0) or not np.all(np.isfinite(residuals)):
            raise ValueError("calibration arc epochs/residuals must be finite and chronological")
        dimension = residuals.shape[1]
        if baseline.shape != (len(epochs), dimension, dimension):
            raise ValueError("baseline_covariances must be (samples, dimension, dimension)")
        for covariance in baseline:
            _validate_psd(covariance, dimension, "baseline covariance", positive=True)
        components: dict[str, np.ndarray] = {}
        for name, values in self.component_covariances.items():
            matrix = np.array(values, dtype=float, copy=True)
            if matrix.shape != baseline.shape:
                raise ValueError(f"component covariance {name!r} shape must match baseline_covariances")
            # Keep the symmetric block used by the likelihood. Even accepted
            # roundoff in its skew part can add a spurious design direction.
            for index, covariance in enumerate(matrix):
                matrix[index] = _validate_psd(covariance, dimension, f"component covariance {name}")
            components[str(name)] = matrix
        cross: dict[tuple[str, str], np.ndarray] = {}
        for pair, values in self.cross_covariances.items():
            if len(pair) != 2 or pair[0] == pair[1]:
                raise ValueError("cross covariance keys must contain two distinct component names")
            canonical = (str(pair[0]), str(pair[1]))
            if (canonical[1], canonical[0]) in cross:
                raise ValueError("cross_covariances must declare each unordered component pair once")
            matrix = np.asarray(values, dtype=float)
            if matrix.shape != baseline.shape or not np.all(np.isfinite(matrix)):
                raise ValueError("cross covariance arrays must match baseline_covariances and be finite")
            cross[canonical] = matrix.copy()
        object.__setattr__(self, "arc_id", arc_id)
        object.__setattr__(self, "epochs_s", epochs)
        object.__setattr__(self, "residuals", residuals)
        object.__setattr__(self, "baseline_covariances", baseline)
        object.__setattr__(self, "component_covariances", components)
        object.__setattr__(self, "cross_covariances", cross)

    @property
    def sample_count(self) -> int:
        return int(self.residuals.shape[0])

    @property
    def dimension(self) -> int:
        return int(self.residuals.shape[1])


def _ids(arcs: Sequence[CalibrationArc], name: str) -> tuple[str, ...]:
    values = tuple(arc.arc_id for arc in arcs)
    if not values or len(values) != len(set(values)):
        raise ValueError(f"{name} requires distinct non-empty arc IDs")
    return values


def _validate_split(
    train: Sequence[CalibrationArc], confirmation: Sequence[CalibrationArc], components: Sequence[str]
) -> None:
    train_ids, confirmation_ids = set(_ids(train, "training")), set(_ids(confirmation, "confirmation"))
    if train_ids & confirmation_ids:
        raise ValueError("training and confirmation arc IDs must be disjoint")
    for arc in (*train, *confirmation):
        missing = set(components) - set(arc.component_covariances)
        if missing:
            raise ValueError(f"arc {arc.arc_id!r} is missing process-noise contributions {sorted(missing)}")
        unknown = set(arc.component_covariances) - set(components)
        if unknown:
            raise ValueError(f"arc {arc.arc_id!r} has unknown process-noise contributions {sorted(unknown)}")


def _covariance_for(arc: CalibrationArc, scales: Mapping[str, float], components: Sequence[str]) -> np.ndarray:
    output = arc.baseline_covariances.copy()
    for name in components:
        # Components not being fitted remain at their declared nominal scale.
        # Their contribution must still be retained in the predictive covariance.
        output += float(scales.get(name, 1.0)) * arc.component_covariances[name]
    for (left, right), values in arc.cross_covariances.items():
        if left not in components or right not in components:
            raise ValueError(f"cross covariance references an unfit process-noise component: {left}, {right}")
        term = np.sqrt(max(float(scales.get(left, 1.0)), 0.0) * max(float(scales.get(right, 1.0)), 0.0)) * values
        output += term + np.swapaxes(term, -1, -2)
    return 0.5 * (output + np.swapaxes(output, -1, -2))


def _score(arcs: Sequence[CalibrationArc], scales: Mapping[str, float], components: Sequence[str]) -> dict[str, Any]:
    arc_scores: dict[str, float] = {}
    whitened = []
    for arc in arcs:
        total = 0.0
        for residual, covariance in zip(arc.residuals, _covariance_for(arc, scales, components), strict=True):
            try:
                factor = np.linalg.cholesky(covariance)
            except np.linalg.LinAlgError as exc:
                raise ValueError("calibrated covariance is not positive definite") from exc
            white = np.linalg.solve(factor, residual)
            total += 0.5 * float(
                white @ white + 2.0 * np.log(np.diag(factor)).sum() + arc.dimension * np.log(2 * np.pi)
            )
            whitened.append(white)
        arc_scores[arc.arc_id] = total / arc.sample_count
    values = np.asarray(list(arc_scores.values()), dtype=float)
    mixed = len({len(row) for row in whitened}) > 1
    whitened_values = np.concatenate(whitened) if mixed else np.asarray(whitened, dtype=float)
    return {
        "nll": float(values.mean()),
        "arc_scores": arc_scores,
        "sample_count": int(sum(arc.sample_count for arc in arcs)),
        "arc_count": len(arcs),
        "whitened_rms": float(np.sqrt(np.mean(whitened_values * whitened_values))),
        # Coordinate means are undefined for differently sized joint blocks.
        "whitened_mean": None if mixed else whitened_values.mean(axis=0).tolist(),
    }


def _design_diagnostics(arcs: Sequence[CalibrationArc], components: Sequence[str]) -> dict[str, Any]:
    # At unit scales, form the covariance derivatives of the actual
    # likelihood, including both sides of a scaled cross block. Trace alone
    # discards directional information (two orthogonal sources can have
    # identical trace). Whiten both axes before comparing mixed units.
    rows = []
    for arc in arcs:
        nominal = _covariance_for(arc, {}, tuple(arc.component_covariances))
        try:
            lower = np.linalg.cholesky(nominal)
        except np.linalg.LinAlgError as exc:
            raise ValueError("nominal calibration covariance must be positive definite") from exc
        columns = []
        for name in components:
            derivative = arc.component_covariances[name].copy()
            for pair, cross in arc.cross_covariances.items():
                if name in pair:
                    derivative += 0.5 * (cross + cross.swapaxes(-1, -2))
            left = np.linalg.solve(lower, derivative)
            columns.append(np.linalg.solve(lower, left.swapaxes(-1, -2)).reshape(-1))
        rows.append(np.column_stack(columns))
    design = np.vstack(rows)
    singular = np.linalg.svd(design, compute_uv=False) if design.size else np.empty(0)
    threshold = (max(design.shape) * np.finfo(float).eps * singular[0]) if singular.size else 0.0
    rank = int(np.count_nonzero(singular > threshold)) if singular.size else 0
    return {
        "design_rank": rank,
        "component_count": len(components),
        "design_condition_number": float(singular[0] / singular[-1]) if singular.size and singular[-1] > 0 else None,
        "singular_values": singular.tolist(),
        "identifiable": bool(rank == len(components)),
    }


@dataclass(frozen=True)
class ProcessNoiseCalibrationResult:
    model: ProcessNoiseModel
    scales: Mapping[str, float]
    training: Mapping[str, Any]
    confirmation: Mapping[str, Any]
    diagnostics: Mapping[str, Any]
    status: str
    unsupported_cases: tuple[str, ...] = ()
    parameter_covariance: np.ndarray | None = None

    def __post_init__(self) -> None:
        scales = {str(name): float(value) for name, value in self.scales.items()}
        if any(not np.isfinite(value) or value < 0.0 for value in scales.values()):
            raise ValueError("calibration scales must be finite and nonnegative")
        parameter_covariance = None
        if self.parameter_covariance is not None:
            matrix = np.asarray(self.parameter_covariance, dtype=float)
            parameter_covariance = _validate_psd(matrix, len(scales), "parameter covariance")
        object.__setattr__(self, "scales", scales)
        object.__setattr__(self, "training", dict(self.training))
        object.__setattr__(self, "confirmation", dict(self.confirmation))
        object.__setattr__(self, "diagnostics", dict(self.diagnostics))
        object.__setattr__(self, "unsupported_cases", tuple(str(value) for value in self.unsupported_cases))
        object.__setattr__(self, "parameter_covariance", parameter_covariance)

    @property
    def calibrated_model(self) -> ProcessNoiseModel:
        return self.model.with_scales(self.scales)

    def model_for_evaluation(self, arc_id: str) -> ProcessNoiseModel:
        """Require a fresh ID for any evaluation of a fitted profile."""
        if not isinstance(arc_id, str) or not arc_id.strip():
            raise ValueError("evaluation requires an independent arc ID")
        if any(arc_id.strip() in summary["arc_scores"] for summary in (self.training, self.confirmation)):
            raise ValueError("evaluation overlaps a training or confirmation arc")
        return self.calibrated_model

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": PROCESS_NOISE_CALIBRATION_SCHEMA_VERSION,
            "status": self.status,
            "model": self.model.identity(),
            "scales": dict(self.scales),
            "training": dict(self.training),
            "confirmation": dict(self.confirmation),
            "diagnostics": dict(self.diagnostics),
            "unsupported_cases": list(self.unsupported_cases),
            "parameter_covariance": None if self.parameter_covariance is None else self.parameter_covariance.tolist(),
        }


def calibrate_process_noise(
    model: ProcessNoiseModel,
    training_arcs: Sequence[CalibrationArc],
    confirmation_arcs: Sequence[CalibrationArc],
    *,
    fit_components: Sequence[str] | None = None,
    bounds: Mapping[str, tuple[float, float]] | None = None,
    minimum_training_arcs: int = 5,
    minimum_confirmation_arcs: int = 2,
    variable_joint_blocks: bool = False,
    evaluator: Callable[[ProcessNoiseModel], Mapping[str, Any]] | None = None,
) -> ProcessNoiseCalibrationResult:
    """Fit nonnegative physically named covariance scales on disjoint arcs.

    With variable_joint_blocks, each arc supplies one correlated vector.
    Its dimension may vary across dates, for example when a laser station
    has no usable pass in a forecast window. Each likelihood retains the
    full joint covariance. The whitened coordinate mean is omitted for
    mixed dimensions.
    """

    training, confirmation = tuple(training_arcs), tuple(confirmation_arcs)
    if len(training) < int(minimum_training_arcs) or len(confirmation) < int(minimum_confirmation_arcs):
        raise ValueError(
            "process-noise calibration requires the declared minimum independent training and confirmation arcs"
        )
    names = tuple(component.name for component in model.components)
    if bounds is not None and set(bounds) - set(names):
        raise ValueError("unknown noise component in bounds")
    selected = names if fit_components is None else tuple(fit_components)
    if not selected or len(set(selected)) != len(selected) or any(name not in names for name in selected):
        raise ValueError("fit_components must name unique model components")
    # Every model component is represented in the arc packet. This makes a
    # subset fit explicit: unselected components remain at scale one rather
    # than silently disappearing from the predictive covariance.
    _validate_split(training, confirmation, names)
    for arc in (*training, *confirmation):
        for left, right in arc.cross_covariances:
            if left not in names or right not in names:
                raise ValueError("cross covariance references an unknown model component")
    dimensions = {arc.dimension for arc in (*training, *confirmation)}
    if type(variable_joint_blocks) is not bool:
        raise ValueError("variable_joint_blocks must be boolean")
    if variable_joint_blocks and any(arc.sample_count != 1 or arc.dimension < 1 for arc in (*training, *confirmation)):
        raise ValueError("variable joint blocks require one nonempty vector per arc")
    if not variable_joint_blocks and len(dimensions) != 1:
        raise ValueError("all calibration arcs must use one residual dimension")
    design = _design_diagnostics(training, selected)
    if not design["identifiable"]:
        raise ValueError("process-noise scales are unidentifiable on the training arcs")
    limits: dict[str, tuple[float, float]] = {}
    for name in selected:
        lower, upper = (1.0e-6, 1.0e6) if bounds is None or name not in bounds else bounds[name]
        lower, upper = _finite(lower, f"{name} lower bound"), _finite(upper, f"{name} upper bound")
        if lower < 0.0 or upper <= lower:
            raise ValueError(f"invalid bounds for process-noise component {name!r}")
        limits[name] = (lower, upper)

    def unpack(values: Sequence[float]) -> dict[str, float]:
        return {name: float(value) for name, value in zip(selected, values, strict=True)}

    def objective(values: np.ndarray) -> float:
        try:
            return _score(training, unpack(values), names)["nll"]
        except ValueError:
            return float("inf")

    initial = np.array([min(max(1.0, limits[name][0]), limits[name][1]) for name in selected])
    result = minimize(
        objective,
        initial,
        method="L-BFGS-B",
        bounds=[limits[name] for name in selected],
        options={"maxiter": 500, "ftol": 1.0e-12},
    )
    if not result.success or not np.all(np.isfinite(result.x)):
        raise ValueError(f"process-noise calibration did not converge: {result.message}")
    scales = unpack(result.x)
    training_score = _score(training, scales, names)
    confirmation_score = _score(confirmation, scales, names)
    nominal = _score(confirmation, {name: 1.0 for name in names}, names)
    confirmation_score["nominal_nll"] = nominal["nll"]
    confirmation_score["improved_over_nominal"] = bool(confirmation_score["nll"] < nominal["nll"])
    if variable_joint_blocks:
        for summary, arcs in ((training_score, training), (confirmation_score, confirmation)):
            summary["block_dimensions"] = {arc.arc_id: arc.dimension for arc in arcs}
    fitted_model = model.with_scales(scales)
    fitted_model.continuous_matrices()
    evaluator_report = None
    if evaluator is not None:
        if not callable(evaluator):
            raise ValueError("evaluator must be callable")
        evaluator_report = dict(evaluator(fitted_model))
    diagnostics = {
        **design,
        "optimizer": {"success": bool(result.success), "message": str(result.message), "iterations": int(result.nit)},
        "fitted_components": list(selected),
        "nominal_confirmation_nll": nominal["nll"],
        "evaluator": evaluator_report,
    }
    return ProcessNoiseCalibrationResult(
        model,
        scales,
        training_score,
        confirmation_score,
        diagnostics,
        "calibrated_with_confirmation"
        if confirmation_score["improved_over_nominal"]
        else "calibrated_confirmation_not_improved",
        model.unsupported_cases,
    )


def process_noise_profile_digest(result: ProcessNoiseCalibrationResult) -> str:
    """Stable digest for binding a fitted profile to its model and diagnostics."""

    payload = result.to_dict()
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()


__all__ = [
    "PROCESS_NOISE_CALIBRATION_SCHEMA_VERSION",
    "PhysicalNoiseComponent",
    "ProcessNoiseModel",
    "CalibrationArc",
    "ProcessNoiseCalibrationResult",
    "calibrate_process_noise",
    "process_noise_profile_digest",
]
