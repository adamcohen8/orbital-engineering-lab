"""Reusable covariance transport and empirical-acceleration estimation.

This module owns solver-independent uncertainty mathematics for long-arc and
deep-space OD.  Propagation and measurement models remain the responsibility
of OEL's maintained dynamics and observation owners.  A caller supplies the
state transition matrices, local process covariances, event covariances and
measurement sensitivities produced by those owners.

The functions deliberately keep three kinds of uncertainty separate.  Formal
state covariance comes from the estimator, consider-parameter covariance comes
from fixed uncertain inputs, and empirical acceleration estimates come from a
declared residual/design packet.  None of these functions infer a force model
or silently calibrate flight data.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from sim.numeric_backend import normalize_numeric_backend

from .covariance import singular_threshold, validate_covariance
from .process_noise_calibration import ProcessNoiseModel


def _finite_array(value: Any, shape: tuple[int, ...], name: str) -> np.ndarray:
    array = np.asarray(value, dtype=float)
    if array.shape != shape or not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must have shape {shape} and contain finite values")
    return array


def _psd(value: Any, dimension: int, name: str, *, positive: bool = False) -> np.ndarray:
    array = np.asarray(value, dtype=float)
    if array.shape != (dimension, dimension) or not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must be a finite ({dimension}, {dimension}) matrix")
    validate_covariance(array, dimension, name=name)
    array = 0.5 * (array + array.T)
    if positive:
        try:
            np.linalg.cholesky(array)
        except np.linalg.LinAlgError as exc:
            raise ValueError(f"{name} must be positive definite") from exc
    return array


@dataclass(frozen=True)
class IntersatelliteObservation:
    """Same-epoch separation and separation rate, ordered in km and km/s."""

    values: np.ndarray
    jacobian: np.ndarray
    covariance: np.ndarray


@dataclass(frozen=True)
class JointTrackingUpdate:
    """Stable linearized update for a joint tracking measurement block.

    ``correction`` is the estimated state correction for the supplied
    innovation.  ``covariance`` is the posterior covariance after applying
    the retained information modes.  ``directions`` contains the complete
    prior-whitened right-singular-vector basis mapped back into physical
    coordinates.  Consequently, the columns after the measured subspace are
    explicit null-space or rejected-information directions and retain their
    prior variance.  ``gain`` maps the original, unwhitened innovation to the
    correction.
    """

    correction: np.ndarray
    covariance: np.ndarray
    singular_values: np.ndarray
    directions: np.ndarray
    retained: np.ndarray
    gain: np.ndarray

    def __post_init__(self) -> None:
        correction = np.asarray(self.correction, dtype=float).reshape(-1)
        dimension = correction.size
        covariance = np.asarray(self.covariance, dtype=float)
        singular_values = np.asarray(self.singular_values, dtype=float).reshape(-1)
        directions = np.asarray(self.directions, dtype=float)
        retained = np.asarray(self.retained, dtype=bool).reshape(-1)
        gain = np.asarray(self.gain, dtype=float)
        if dimension == 0 or not np.all(np.isfinite(correction)):
            raise ValueError("joint update correction must be finite and nonempty")
        if covariance.shape != (dimension, dimension):
            raise ValueError("joint update covariance must match correction dimension")
        covariance = _psd(covariance, dimension, "joint update covariance", positive=True)
        if singular_values.shape != (dimension,) or not np.all(np.isfinite(singular_values)):
            raise ValueError("joint update singular_values must match correction dimension")
        if np.any(singular_values < 0.0):
            raise ValueError("joint update singular_values must be nonnegative")
        if directions.shape != (dimension, dimension) or not np.all(np.isfinite(directions)):
            raise ValueError("joint update directions must be a finite square basis")
        if retained.shape != (dimension,):
            raise ValueError("joint update retained must match singular_values")
        if gain.ndim != 2 or gain.shape[0] != dimension or not np.all(np.isfinite(gain)):
            raise ValueError("joint update gain must have one row per correction component")
        for value in (correction, covariance, singular_values, directions, retained, gain):
            value.setflags(write=False)
        object.__setattr__(self, "correction", correction)
        object.__setattr__(self, "covariance", covariance)
        object.__setattr__(self, "singular_values", singular_values)
        object.__setattr__(self, "directions", directions)
        object.__setattr__(self, "retained", retained)
        object.__setattr__(self, "gain", gain)


def _tracking_noise_factor(value: Any, dimension: int, name: str) -> np.ndarray:
    raw = validate_covariance(value, dimension, name=name)
    try:
        return np.linalg.cholesky(0.5 * (raw + raw.T))
    except np.linalg.LinAlgError as exc:
        raise ValueError(f"{name} must be positive definite") from exc


def solve_joint_tracking_update(
    innovation: Sequence[float],
    design: Sequence[Sequence[float]],
    prior_covariance: np.ndarray,
    measurement_covariance: np.ndarray,
    *,
    minimum_information: float = 0.0,
) -> JointTrackingUpdate:
    """Solve one linearized joint tracking update with full covariances.

    The model is ``innovation = design @ correction + noise`` with a zero
    prior mean for the correction.  Both covariance matrices must be finite
    positive-definite matrices.  The prior and measurement factors are used
    to whiten the problem before an SVD, which keeps position, velocity and
    force parameters with very different native scales numerically stable.

    ``minimum_information`` is a threshold on the squared whitened singular
    values.  Modes below the threshold are reported in ``retained`` as false,
    receive zero correction gain, and retain unit variance in prior-whitened
    coordinates.  A zero singular value is always rejected, even when the
    threshold is zero, so an underdetermined design exposes its nullspace
    instead of manufacturing information there.
    """

    residual = np.asarray(innovation, dtype=float)
    matrix = np.asarray(design, dtype=float)
    if residual.ndim != 1 or residual.size == 0 or not np.all(np.isfinite(residual)):
        raise ValueError("innovation must be a finite nonempty vector")
    if matrix.ndim != 2 or matrix.shape[0] != residual.size or matrix.shape[1] == 0 or not np.all(np.isfinite(matrix)):
        raise ValueError("design must be a finite 2D matrix with one row per innovation")
    measurement_count, dimension = matrix.shape
    try:
        information_floor = float(minimum_information)
    except (TypeError, ValueError) as exc:
        raise ValueError("minimum_information must be a finite nonnegative scalar") from exc
    if not np.isfinite(information_floor) or information_floor < 0.0:
        raise ValueError("minimum_information must be a finite nonnegative scalar")

    prior_factor = _tracking_noise_factor(prior_covariance, dimension, "prior covariance")
    measurement_factor = _tracking_noise_factor(measurement_covariance, measurement_count, "measurement covariance")

    # In x = L_p z coordinates, z has unit prior covariance.  Whitening the
    # measurement with its lower Cholesky factor gives the dimensionless
    # matrix whose SVD separates observable and null directions.
    whitened_design = np.linalg.solve(measurement_factor, matrix @ prior_factor)
    whitened_innovation = np.linalg.solve(measurement_factor, residual)
    # The tall case only needs an economy SVD.  The full right-singular basis
    # is needed for an underdetermined design so that its physical nullspace
    # is returned explicitly in ``directions``.
    left, singular, right_transpose = np.linalg.svd(
        whitened_design,
        full_matrices=measurement_count < dimension,
    )
    measured_dimension = min(measurement_count, dimension)
    singular_values = np.zeros(dimension, dtype=float)
    singular_values[:measured_dimension] = singular
    numerical_threshold = singular_threshold(whitened_design.shape, singular[0])
    retained = (singular_values > numerical_threshold) & (singular_values >= np.sqrt(information_floor))
    directions = prior_factor @ right_transpose.T

    # The scalar Bayesian update in each prior-whitened SVD coordinate is
    # z_post = s/(1+s^2) * u^T R^{-1/2} innovation and
    # var_post = 1/(1+s^2).  Rejected coordinates retain their prior values.
    weights = np.zeros(dimension, dtype=float)
    posterior_variance = np.ones(dimension, dtype=float)
    normalizer = np.hypot(1.0, singular_values[retained])
    weights[retained] = (singular_values[retained] / normalizer) / normalizer
    posterior_variance[retained] = np.square(1.0 / normalizer)
    projected_innovation = left[:, :measured_dimension].T @ whitened_innovation
    prior_coordinates = np.zeros(dimension, dtype=float)
    prior_coordinates[:measured_dimension] = weights[:measured_dimension] * projected_innovation
    correction = directions @ prior_coordinates
    covariance = (directions * posterior_variance[None, :]) @ directions.T

    # Keep the gain in the caller's original measurement coordinates while
    # avoiding an explicit inverse of the full measurement covariance.
    gain_whitened = (directions[:, :measured_dimension] * weights[:measured_dimension][None, :]) @ left[:, :measured_dimension].T
    gain = np.linalg.solve(measurement_factor.T, gain_whitened.T).T
    covariance = 0.5 * (covariance + covariance.T)
    return JointTrackingUpdate(correction, covariance, singular_values, directions, retained, gain)


def project_intersatellite_observation(
    state_a,
    state_b,
    joint_covariance,
    *,
    measurement_covariance=None,
) -> IntersatelliteObservation:
    """Project a joint Cartesian estimate onto simultaneous range and range rate.

    States must share epoch, origin and inertial axes. Use position then
    velocity (km, km/s) and order the joint 12 by 12 covariance as A then B.
    Cross-covariances carry any common tracking, clock and force errors.
    An optional independent 2 by 2 measurement covariance is added once.
    Process raw light time, clock, antenna and range ambiguity effects before
    comparing against this geometric observable. No retarded link is implied.
    """
    a = _finite_array(state_a, (6,), "state_a")
    b = _finite_array(state_b, (6,), "state_b")
    joint = validate_covariance(joint_covariance, 12, name="joint state covariance")
    delta = b - a
    distance = float(np.linalg.norm(delta[:3]))
    if not np.isfinite(distance) or distance == 0:
        raise ValueError("Intersatellite separation must be finite and nonzero")
    line = delta[:3] / distance
    rate = float(line @ delta[3:])
    gradient = np.zeros((2, 6))
    gradient[0, :3] = line
    gradient[1, :3] = (delta[3:] - rate * line) / distance
    gradient[1, 3:] = line
    jacobian = np.hstack((-gradient, gradient))
    # Difference common-mode errors before multiplying by the line-of-sight
    # derivatives, so perfectly shared errors cancel even at small separation.
    relative = (joint[:6, :6] - joint[:6, 6:]) + (joint[6:, 6:] - joint[6:, :6])
    projected = gradient @ relative @ gradient.T
    if measurement_covariance is not None:
        projected += validate_covariance(measurement_covariance, 2, name="measurement covariance")
    covariance = validate_covariance(0.5 * (projected + projected.T), 2, name="projected covariance")
    values = _finite_array([distance, rate], (2,), "intersatellite observation")
    for array in (values, jacobian, covariance):
        array.setflags(write=False)
    return IntersatelliteObservation(values, jacobian, covariance)


def discretize_process_noise_history(
    model: ProcessNoiseModel,
    durations_s: Sequence[float],
    *,
    states: Sequence[Sequence[float]] | None = None,
    epochs_s: Sequence[float] | None = None,
    dynamics_jacobians: Sequence[Sequence[Sequence[float]]] | None = None,
    context: Any = None,
    numeric_backend: str = "rust",
) -> np.ndarray:
    """Discretize one maintained physical process model over an arc.

    ``states`` and ``dynamics_jacobians`` are optional samples at the end of
    each interval.  Supplying them allows a caller to use the local force
    linearization from the maintained ONP or augmented dynamics owner.  The
    result contains one full state covariance per interval and is suitable for
    :func:`propagate_multi_arc_covariance`.
    """

    if not isinstance(model, ProcessNoiseModel):
        raise TypeError("model must be a ProcessNoiseModel")
    durations = np.asarray(durations_s, dtype=float).reshape(-1)
    if not durations.size or not np.all(np.isfinite(durations)) or np.any(durations < 0.0):
        raise ValueError("durations_s must contain finite nonnegative intervals")
    count, dimension = len(durations), model.dimension
    state_values = None if states is None else np.asarray(states, dtype=float)
    if state_values is not None and (state_values.shape != (count, dimension) or not np.all(np.isfinite(state_values))):
        raise ValueError("states must have one finite state per process interval")
    epoch_values = np.zeros(count) if epochs_s is None else np.asarray(epochs_s, dtype=float).reshape(-1)
    if epoch_values.shape != (count,) or not np.all(np.isfinite(epoch_values)):
        raise ValueError("epochs_s must have one finite epoch per process interval")
    if epochs_s is not None and np.any(np.diff(epoch_values) <= 0.0):
        raise ValueError("epochs_s must be strictly increasing when supplied")
    jacobians = None if dynamics_jacobians is None else np.asarray(dynamics_jacobians, dtype=float)
    if jacobians is not None and (
        jacobians.shape != (count, dimension, dimension) or not np.all(np.isfinite(jacobians))
    ):
        raise ValueError("dynamics_jacobians must contain one finite square matrix per interval")
    output = np.empty((count, dimension, dimension), dtype=float)
    for index, duration in enumerate(durations):
        output[index] = model.discrete_covariance(
            float(duration),
            state=None if state_values is None else state_values[index],
            epoch_s=float(epoch_values[index]),
            context=context,
            dynamics_jacobian=None if jacobians is None else jacobians[index],
            numeric_backend=numeric_backend,
        )
    return output


@dataclass(frozen=True)
class ONPTransitionHistory:
    """Transitions, states and process covariance returned by one ONP replay."""

    epochs_s: np.ndarray
    states: np.ndarray
    transitions: np.ndarray
    process_covariances: np.ndarray

    def __post_init__(self) -> None:
        epochs = np.asarray(self.epochs_s, dtype=float).reshape(-1)
        states = np.asarray(self.states, dtype=float)
        transitions = np.asarray(self.transitions, dtype=float)
        process = np.asarray(self.process_covariances, dtype=float)
        if epochs.size < 2 or not np.all(np.isfinite(epochs)) or np.any(np.diff(epochs) <= 0.0):
            raise ValueError("ONP history requires at least two strictly increasing epochs")
        dimension = states.shape[1] if states.ndim == 2 else 0
        if states.shape != (len(epochs), dimension) or not np.all(np.isfinite(states)):
            raise ValueError("ONP history states must be finite and match epochs")
        if transitions.shape != (len(epochs) - 1, dimension, dimension) or not np.all(np.isfinite(transitions)):
            raise ValueError("ONP history transitions must map each interval")
        if process.shape != transitions.shape or not np.all(np.isfinite(process)):
            raise ValueError("ONP history process covariances must match transitions")
        for matrix in process:
            validate_covariance(matrix, dimension, name="ONP process covariance")
        object.__setattr__(self, "epochs_s", epochs)
        object.__setattr__(self, "states", states)
        object.__setattr__(self, "transitions", transitions)
        object.__setattr__(self, "process_covariances", process)


def onp_transition_history(
    dynamics: Any, initial_state: Sequence[float], epochs_s: Sequence[float], *, start_epoch_s: float = 0.0
) -> ONPTransitionHistory:
    """Replay a maintained ``AugmentedONPDynamics`` and retain its transitions.

    The object must expose the existing ``predict(state, time, duration)``
    owner.  ``epochs_s`` are absolute elapsed times for that owner and must
    begin at ``start_epoch_s``.  This function does not finite-difference a
    substitute dynamics model, and it retains the process covariance returned
    by the ONP itself at every interval.
    """

    if not callable(getattr(dynamics, "predict", None)):
        raise TypeError("dynamics must expose the maintained ONP predict method")
    epochs = np.asarray(epochs_s, dtype=float).reshape(-1)
    state = np.asarray(initial_state, dtype=float).reshape(-1)
    start = float(start_epoch_s)
    if epochs.size < 2 or not np.all(np.isfinite(epochs)) or np.any(np.diff(epochs) <= 0.0):
        raise ValueError("epochs_s must contain at least two strictly increasing values")
    if not np.isfinite(start) or abs(float(epochs[0]) - start) > 1.0e-12:
        raise ValueError("the first ONP epoch must equal start_epoch_s")
    if state.size == 0 or not np.all(np.isfinite(state)):
        raise ValueError("initial_state must be finite and nonempty")
    states = [state.copy()]
    transitions, process = [], []
    previous = start
    for epoch in epochs[1:]:
        next_state, transition, local_process = dynamics.predict(state, previous, float(epoch - previous))
        next_state = np.asarray(next_state, dtype=float).reshape(-1)
        transition = np.asarray(transition, dtype=float)
        local_process = np.asarray(local_process, dtype=float)
        dimension = state.size
        if next_state.shape != (dimension,) or transition.shape != (dimension, dimension):
            raise ValueError("ONP predict returned an incompatible state or transition")
        _psd(local_process, dimension, "ONP process covariance")
        states.append(next_state.copy())
        transitions.append(transition.copy())
        process.append(local_process.copy())
        state, previous = next_state, float(epoch)
    return ONPTransitionHistory(epochs, np.asarray(states), np.asarray(transitions), np.asarray(process))


def estimate_empirical_acceleration_from_onp(
    dynamics: Any,
    initial_state: Sequence[float],
    epochs_s: Sequence[float],
    observed_states: Sequence[Sequence[float]],
    covariances: np.ndarray,
    *,
    start_epoch_s: float = 0.0,
    arc_ids: Sequence[str] | None = None,
    measurement_matrix: np.ndarray | Sequence[Sequence[Sequence[float]]] | None = None,
    parameter_names: Sequence[str] = ("empirical_rtn_r", "empirical_rtn_t", "empirical_rtn_n"),
) -> EmpiricalAccelerationEstimate:
    """Estimate a constant empirical RTN acceleration through maintained ONP.

    The existing ``AugmentedONPDynamics.predict_rtn_response`` supplies the
    state sensitivity to a constant RTN acceleration.  Measurements are
    ``observed - nominal`` and the supplied sensitivity maps a positive force
    correction to the corresponding positive model-state correction.  Thus the
    estimator solves ``sensitivity @ delta_acceleration ~= observed - nominal``.
    ``covariances`` may be supplied in the resulting measurement space (one
    ``p x p`` matrix for a ``p x 6`` measurement matrix), or as six-state
    covariance blocks when ``p != 6``; six-state blocks are transformed with
    the measurement matrix.  A square 6 x 6 covariance is interpreted as
    already being in measurement space for backward compatibility.  No truth
    state is read or generated here.
    """

    response = getattr(dynamics, "predict_rtn_response", None)
    if not callable(response):
        raise TypeError("dynamics must expose predict_rtn_response for empirical RTN estimation")
    epochs = np.asarray(epochs_s, dtype=float).reshape(-1)
    observed = np.asarray(observed_states, dtype=float)
    initial = np.asarray(initial_state, dtype=float).reshape(-1)
    start = float(start_epoch_s)
    if epochs.size < 2 or not np.all(np.isfinite(epochs)) or np.any(np.diff(epochs) <= 0.0):
        raise ValueError("epochs_s must contain at least two strictly increasing values")
    if not np.isfinite(start) or abs(float(epochs[0]) - start) > 1.0e-12:
        raise ValueError("the first epoch must equal start_epoch_s")
    if observed.shape != (len(epochs), 6) or not np.all(np.isfinite(observed)) or initial.shape != (6,):
        raise ValueError("ONP empirical estimation requires six-state observations and initial state")
    if measurement_matrix is None:
        matrices = np.broadcast_to(np.eye(6), (len(epochs), 6, 6)).copy()
    else:
        raw = np.asarray(measurement_matrix, dtype=float)
        if raw.ndim == 2:
            matrices = np.broadcast_to(raw, (len(epochs), *raw.shape)).copy()
        elif raw.ndim == 3 and raw.shape[0] == len(epochs):
            matrices = raw.copy()
        else:
            raise ValueError("measurement_matrix must be (measurement dimension, 6) or one per epoch")
        if matrices.shape[1] == 0 or matrices.shape[2] != 6 or not np.all(np.isfinite(matrices)):
            raise ValueError("measurement_matrix must have six state columns")
    measurement_dimension = matrices.shape[1]
    raw_covariances = np.asarray(covariances, dtype=float)
    measurement_space = (measurement_dimension, measurement_dimension)
    state_space = (6, 6)
    if raw_covariances.ndim == 2:
        if raw_covariances.shape == measurement_space:
            covariance_blocks = np.broadcast_to(raw_covariances, (len(epochs), *measurement_space))
            transform_covariance = False
        elif raw_covariances.shape == state_space and measurement_dimension != 6:
            covariance_blocks = np.broadcast_to(raw_covariances, (len(epochs), *state_space))
            transform_covariance = True
        else:
            raise ValueError("covariances must be in measurement space or six-state space")
    elif raw_covariances.ndim == 3 and raw_covariances.shape == (len(epochs), *measurement_space):
        covariance_blocks = raw_covariances
        transform_covariance = False
    elif raw_covariances.ndim == 3 and raw_covariances.shape == (len(epochs), *state_space) and measurement_dimension != 6:
        covariance_blocks = raw_covariances
        transform_covariance = True
    else:
        raise ValueError("covariances must be in measurement space or six-state space")
    if not np.all(np.isfinite(covariance_blocks)):
        raise ValueError("covariances must contain finite values")
    if transform_covariance:
        covariance_blocks = np.stack(
            [_psd(block, 6, f"six-state covariance block {index}") for index, block in enumerate(covariance_blocks)]
        )
    # The residual and design are expressed in the transformed measurement
    # coordinates below.  Carry a supplied six-state covariance through the
    # same linear transformation; a p x p covariance is already in that
    # coordinate system and must remain untouched.
    transformed_covariances = (
        np.einsum("bij,bjk,bkl->bil", matrices, covariance_blocks, np.swapaxes(matrices, 1, 2))
        if transform_covariance
        else covariance_blocks
    )
    residuals, sensitivities = [], []
    for index, epoch in enumerate(epochs):
        nominal, _, sensitivity, _ = response(initial, start, float(epoch - start))
        nominal = np.asarray(nominal, dtype=float)
        sensitivity = np.asarray(sensitivity, dtype=float)
        if nominal.shape != (6,) or sensitivity.shape != (6, 3) or not np.all(np.isfinite(nominal)):
            raise ValueError("ONP predict_rtn_response returned incompatible values")
        matrix = matrices[index]
        residuals.append(matrix @ (observed[index] - nominal))
        sensitivities.append(matrix @ sensitivity)
    return estimate_empirical_acceleration(
        residuals,
        sensitivities,
        transformed_covariances,
        arc_ids=("arc-0",) if arc_ids is None else arc_ids,
        parameter_names=parameter_names,
    )


def build_onp_process_noise_arc(
    arc_id: str,
    dynamics: Any,
    initial_state: Sequence[float],
    epochs_s: Sequence[float],
    residuals: Sequence[Sequence[float]],
    baseline_covariances: np.ndarray,
    *,
    component_name: str = "onp_process",
    start_epoch_s: float = 0.0,
):
    """Build one ``CalibrationArc`` from an ONP process-noise replay.

    Residual rows correspond to the states at ``epochs_s[1:]``.  The returned
    component covariance is the exact local covariance returned by ONP for
    each interval.  Use separate arc IDs for development and confirmation.
    """

    from .process_noise_calibration import CalibrationArc

    history = onp_transition_history(dynamics, initial_state, epochs_s, start_epoch_s=start_epoch_s)
    values = np.asarray(residuals, dtype=float)
    baseline = np.asarray(baseline_covariances, dtype=float)
    expected = (len(history.epochs_s) - 1, history.states.shape[1])
    if values.shape != expected:
        raise ValueError(f"residuals must have shape {expected}")
    if baseline.shape != (expected[0], expected[1], expected[1]):
        raise ValueError("baseline_covariances must have one state covariance per ONP interval")
    return CalibrationArc(
        str(arc_id),
        history.epochs_s[1:],
        values,
        baseline,
        {str(component_name): history.process_covariances},
    )


def calibrate_onp_process_noise(
    model: ProcessNoiseModel,
    training_specs: Sequence[Mapping[str, Any]],
    confirmation_specs: Sequence[Mapping[str, Any]],
    *,
    component_name: str = "onp_process",
    fit_components: Sequence[str] | None = None,
    bounds: Mapping[str, tuple[float, float]] | None = None,
    minimum_training_arcs: int = 5,
    minimum_confirmation_arcs: int = 2,
):
    """Calibrate a named ONP process contribution on disjoint physical arcs."""

    from .process_noise_calibration import calibrate_process_noise

    def build(specs: Sequence[Mapping[str, Any]]):
        result = []
        for spec in specs:
            if not isinstance(spec, Mapping):
                raise ValueError("each ONP calibration specification must be a mapping")
            required = {"arc_id", "dynamics", "initial_state", "epochs_s", "residuals", "baseline_covariances"}
            missing = required - set(spec)
            if missing:
                raise ValueError(f"ONP calibration specification is missing {sorted(missing)}")
            result.append(
                build_onp_process_noise_arc(
                    spec["arc_id"],
                    spec["dynamics"],
                    spec["initial_state"],
                    spec["epochs_s"],
                    spec["residuals"],
                    spec["baseline_covariances"],
                    component_name=component_name,
                    start_epoch_s=float(spec.get("start_epoch_s", 0.0)),
                )
            )
        return tuple(result)

    if component_name not in {component.name for component in model.components}:
        raise ValueError(f"process-noise model is missing component {component_name!r}")
    return calibrate_process_noise(
        model,
        build(training_specs),
        build(confirmation_specs),
        fit_components=fit_components or (component_name,),
        bounds=bounds,
        minimum_training_arcs=minimum_training_arcs,
        minimum_confirmation_arcs=minimum_confirmation_arcs,
    )


def _arc_ranges(ids: tuple[str, ...]) -> dict[str, tuple[int, int]]:
    ranges: dict[str, tuple[int, int]] = {}
    start = 0
    for index in range(1, len(ids) + 1):
        if index == len(ids) or ids[index] != ids[start]:
            if ids[start] in ranges:
                raise ValueError("arc IDs must form contiguous, non-repeating segments")
            ranges[ids[start]] = (start, index)
            start = index
    return ranges


@dataclass(frozen=True)
class MultiArcCovariance:
    """Covariance history with explicit arc boundaries and cross-time blocks."""

    covariances: np.ndarray
    transitions_from_initial: np.ndarray
    arc_ids: tuple[str, ...]
    arc_ranges: Mapping[str, tuple[int, int]]
    cross_covariances: np.ndarray | None = None
    event_covariances: np.ndarray | None = None

    def __post_init__(self) -> None:
        covariance = np.asarray(self.covariances, dtype=float)
        transitions = np.asarray(self.transitions_from_initial, dtype=float)
        if covariance.ndim != 3 or covariance.shape[1] != covariance.shape[2] or not np.all(np.isfinite(covariance)):
            raise ValueError("covariances must be finite (epochs, dimension, dimension) matrices")
        n, dimension, _ = covariance.shape
        if n == 0 or dimension == 0:
            raise ValueError("covariances must contain at least one nonempty state")
        if transitions.shape != covariance.shape or not np.all(np.isfinite(transitions)):
            raise ValueError("transitions_from_initial must match covariances")
        for value in covariance:
            validate_covariance(value, dimension, name="multi-arc covariance")
        ids = tuple(str(value) for value in self.arc_ids)
        if len(ids) != n or any(not value for value in ids):
            raise ValueError("arc_ids must contain one non-empty value per epoch")
        expected_ranges = _arc_ranges(ids)
        try:
            ranges = dict(self.arc_ranges)
        except (TypeError, ValueError) as exc:
            raise ValueError("arc_ranges must map each arc ID to its epoch slice") from exc
        if ranges != expected_ranges:
            raise ValueError("arc_ranges must match contiguous arc_ids")
        cross = None if self.cross_covariances is None else np.asarray(self.cross_covariances, dtype=float)
        if cross is not None:
            if cross.shape != (n, n, dimension, dimension) or not np.all(np.isfinite(cross)):
                raise ValueError("cross_covariances must have shape (epochs, epochs, dimension, dimension)")
            for i in range(n):
                if not np.allclose(cross[i, i], covariance[i], rtol=0.0, atol=1e-12):
                    raise ValueError("cross_covariances diagonal blocks must equal covariances")
                # Both propagators copy transposed blocks exactly. Check a whole
                # finite row at once, keeping the original per-block tolerance
                # and error order for independently supplied, inexact histories.
                if np.array_equal(cross[i], cross[:, i].swapaxes(-1, -2)):
                    continue
                for j in range(n):
                    if not np.allclose(cross[i, j], cross[j, i].T, rtol=0.0, atol=1e-10):
                        raise ValueError("cross_covariances must be block symmetric")
        events = None if self.event_covariances is None else np.asarray(self.event_covariances, dtype=float)
        if events is not None and (events.shape != covariance.shape or not np.all(np.isfinite(events))):
            raise ValueError("event_covariances must match covariances")
        if events is not None:
            events = np.stack([_psd(matrix, dimension, "event covariance") for matrix in events])
        object.__setattr__(self, "covariances", covariance)
        object.__setattr__(self, "transitions_from_initial", transitions)
        object.__setattr__(self, "arc_ids", ids)
        object.__setattr__(self, "arc_ranges", ranges)
        object.__setattr__(self, "cross_covariances", cross)
        object.__setattr__(self, "event_covariances", events)

    @property
    def dimension(self) -> int:
        return int(self.covariances.shape[1])

    @property
    def epoch_count(self) -> int:
        return int(self.covariances.shape[0])

    def arc_covariance(self, arc_id: str) -> np.ndarray:
        """Return the covariance history for one contiguous named arc."""

        try:
            start, stop = self.arc_ranges[str(arc_id)]
        except KeyError as exc:
            raise ValueError(f"unknown arc {arc_id!r}") from exc
        return self.covariances[start:stop].copy()


def propagate_multi_arc_covariance(
    initial_covariance: np.ndarray,
    transition_matrices: Sequence[Sequence[Sequence[float]]],
    process_covariances: Sequence[Sequence[Sequence[float]]] | None = None,
    *,
    arc_ids: Sequence[str] | None = None,
    event_covariances: Sequence[Sequence[Sequence[float]]] | None = None,
    boundary_process_covariances: Mapping[int, np.ndarray] | None = None,
    include_cross_covariances: bool = True,
    numeric_backend: str = "rust",
) -> MultiArcCovariance:
    """Propagate covariance through a chronological multi-arc transition chain.

    The transition at index ``k`` maps state ``k`` to state ``k+1``.  A local
    process covariance at that transition and an optional event covariance at
    the destination are added once.  A boundary covariance is an explicit
    extra contribution at a transition whose arc ID changes.  This covers
    maneuver execution uncertainty, reset uncertainty and correlated arc
    handoff without manufacturing independence at a boundary.
    """

    initial = np.asarray(initial_covariance, dtype=float)
    if initial.ndim != 2 or initial.shape[0] != initial.shape[1]:
        raise ValueError("initial_covariance must be square")
    dimension = initial.shape[0]
    initial = _psd(initial, dimension, "initial covariance", positive=True)
    transitions = np.asarray(transition_matrices, dtype=float)
    if transitions.ndim != 3 or transitions.shape[1:] != (dimension, dimension) or not np.all(np.isfinite(transitions)):
        raise ValueError("transition_matrices must have shape (epochs-1, dimension, dimension)")
    state_count = transitions.shape[0] + 1
    if process_covariances is None:
        process = np.zeros((state_count - 1, dimension, dimension))
    else:
        process = np.asarray(process_covariances, dtype=float)
        if process.shape != (state_count - 1, dimension, dimension):
            raise ValueError("process_covariances must have one matrix per transition")
        process = (
            np.stack([_psd(matrix, dimension, "process covariance") for matrix in process])
            if process.shape[0]
            else process.copy()
        )
    if event_covariances is None:
        events = np.zeros((state_count, dimension, dimension))
    else:
        events = np.asarray(event_covariances, dtype=float)
        if events.shape != (state_count, dimension, dimension):
            raise ValueError("event_covariances must have one matrix per state")
        events = np.stack([_psd(matrix, dimension, "event covariance") for matrix in events])
    ids = tuple("arc-0" for _ in range(state_count)) if arc_ids is None else tuple(str(value) for value in arc_ids)
    if len(ids) != state_count or any(not value for value in ids):
        raise ValueError("arc_ids must have one non-empty ID per state")
    boundary = {} if boundary_process_covariances is None else dict(boundary_process_covariances)
    for index, matrix in boundary.items():
        if not isinstance(index, (int, np.integer)) or index <= 0 or index >= state_count:
            raise ValueError("boundary covariance index must identify a destination state")
        boundary[index] = _psd(matrix, dimension, "boundary process covariance")
    if normalize_numeric_backend(numeric_backend) == "rust":
        from sim.rust_estimation_backend import multi_arc_covariance

        contributions = process + events[1:]
        for index, matrix in boundary.items():
            if ids[index] != ids[index - 1]:
                contributions[int(index) - 1] += matrix
        covariances, cumulative, cross = multi_arc_covariance(
            _psd(initial + events[0], dimension, "initial event covariance"),
            transitions, contributions, with_cross=include_cross_covariances,
        )
        return MultiArcCovariance(covariances, cumulative, ids, _arc_ranges(ids), cross, events)

    covariances = np.empty((state_count, dimension, dimension))
    transition_from_initial = np.empty_like(covariances)
    covariances[0] = _psd(initial + events[0], dimension, "initial event covariance")
    transition_from_initial[0] = np.eye(dimension)
    for index, phi in enumerate(transitions, 1):
        transition_from_initial[index] = phi @ transition_from_initial[index - 1]
        contribution = process[index - 1].copy() + events[index]
        if ids[index] != ids[index - 1]:
            contribution += boundary.get(index, np.zeros((dimension, dimension)))
        covariances[index] = _psd(
            phi @ covariances[index - 1] @ phi.T + contribution,
            dimension,
            "propagated covariance",
        )
    cross = None
    if include_cross_covariances:
        cross = np.zeros((state_count, state_count, dimension, dimension))
        for left in range(state_count):
            cross[left, left] = covariances[left]
            product = np.eye(dimension)
            for right in range(left + 1, state_count):
                product = transitions[right - 1] @ product
                cross[left, right] = covariances[left] @ product.T
                cross[right, left] = cross[left, right].T
    ranges = _arc_ranges(ids)
    return MultiArcCovariance(covariances, transition_from_initial, ids, ranges, cross, events)


def smooth_covariance_chain(
    filtered_covariances: Sequence[Sequence[Sequence[float]]],
    predicted_covariances: Sequence[Sequence[Sequence[float]]],
    transition_matrices: Sequence[Sequence[Sequence[float]]],
    *,
    arc_ids: Sequence[str] | None = None,
    smooth_across_arc_boundaries: bool = False,
    numeric_backend: str = "rust",
) -> np.ndarray:
    """Run a covariance-only fixed-interval RTS smoother.

    The caller supplies the predicted covariance at each state and the
    transition from each state to the next.  At a multi-arc boundary the
    default is to stop smoothing, preserving the estimator's explicit arc
    independence.  Set ``smooth_across_arc_boundaries`` only when the
    transition and cross-arc process covariance are physically defined.
    """

    filtered = np.asarray(filtered_covariances, dtype=float)
    predicted = np.asarray(predicted_covariances, dtype=float)
    transitions = np.asarray(transition_matrices, dtype=float)
    if filtered.ndim != 3 or filtered.shape[1] != filtered.shape[2]:
        raise ValueError("filtered_covariances must be square matrices")
    count, dimension, _ = filtered.shape
    if predicted.shape != filtered.shape or transitions.shape != (count - 1, dimension, dimension):
        raise ValueError("predicted and transition covariance shapes do not match")
    for matrix in np.concatenate((filtered, predicted)):
        _psd(matrix, dimension, "smoother covariance", positive=True)
    if not np.all(np.isfinite(transitions)):
        raise ValueError("transition matrices must be finite")
    ids = tuple("arc-0" for _ in range(count)) if arc_ids is None else tuple(str(value) for value in arc_ids)
    if len(ids) != count or any(not value for value in ids):
        raise ValueError("arc_ids must have one non-empty ID per state")
    if normalize_numeric_backend(numeric_backend) == "rust":
        from sim.rust_estimation_backend import rts_smooth

        # A zero state row leaves only the covariance recursion active.
        history = np.zeros((count, dimension + 1, dimension))
        history[:, 1:] = filtered
        forecasts = np.zeros_like(history[1:])
        forecasts[:, 1:] = predicted[1:]
        modes = [int(smooth_across_arc_boundaries or left == right) for left, right in zip(ids, ids[1:])]
        _, result = rts_smooth(
            history, forecasts, transitions, modes, lag=None, normalize=False,
            stabilize=lambda p: _psd(p, dimension, "smoothed covariance"),
        )
        return result
    smoothed = filtered.copy()
    for index in range(count - 2, -1, -1):
        if ids[index] != ids[index + 1] and not smooth_across_arc_boundaries:
            continue
        try:
            gain = np.linalg.solve(predicted[index + 1].T, (filtered[index] @ transitions[index].T).T).T
        except np.linalg.LinAlgError as exc:
            raise ValueError("smoothing requires positive-definite predicted covariances") from exc
        smoothed[index] = _psd(
            filtered[index] + gain @ (smoothed[index + 1] - predicted[index + 1]) @ gain.T,
            dimension,
            "smoothed covariance",
        )
    return smoothed


def combine_uncertainty_budget(
    state_covariance: np.ndarray,
    *,
    consider_sensitivity: np.ndarray | None = None,
    consider_covariance: np.ndarray | None = None,
    state_consider_cross_covariance: np.ndarray | None = None,
    process_covariance: np.ndarray | None = None,
    maneuver_covariance: np.ndarray | None = None,
    parameter_names: Sequence[str] = (),
) -> dict[str, Any]:
    """Combine formal, consider, process and maneuver covariance once each."""

    base = np.asarray(state_covariance, dtype=float)
    if base.ndim != 2 or base.shape[0] != base.shape[1]:
        raise ValueError("state_covariance must be square")
    dimension = base.shape[0]
    base = _psd(base, dimension, "state covariance")
    total = base.copy()
    contributions: dict[str, np.ndarray] = {"formal_state": base.copy()}
    sensitivity = None
    consider = None
    cross = None
    if consider_sensitivity is not None or consider_covariance is not None:
        if consider_sensitivity is None or consider_covariance is None:
            raise ValueError("consider sensitivity and covariance must be supplied together")
        sensitivity = np.asarray(consider_sensitivity, dtype=float)
        if sensitivity.ndim != 2 or sensitivity.shape[0] != dimension or not np.all(np.isfinite(sensitivity)):
            raise ValueError("consider_sensitivity must have shape (state dimension, parameter count)")
        count = sensitivity.shape[1]
        consider = _psd(consider_covariance, count, "consider covariance")
        if state_consider_cross_covariance is None:
            cross = np.zeros((dimension, count))
        else:
            cross = _finite_array(
                state_consider_cross_covariance, (dimension, count), "state/consider cross covariance"
            )
        # The cross block is part of the joint state/consider covariance.  Its
        # propagated contribution need not be PSD on its own (a valid negative
        # correlation can make the cross term negative), so validate the joint
        # covariance rather than rejecting that valid case as an invalid
        # standalone covariance.
        joint = np.block([[base, cross], [cross.T, consider]])
        _psd(joint, dimension + count, "state/consider joint covariance")
        contribution = sensitivity @ consider @ sensitivity.T + cross @ sensitivity.T + sensitivity @ cross.T
        contributions["consider"] = 0.5 * (contribution + contribution.T)
        total += contribution
    elif state_consider_cross_covariance is not None:
        raise ValueError("state/consider cross covariance requires consider terms")
    for name, value in (("process", process_covariance), ("maneuver", maneuver_covariance)):
        if value is None:
            continue
        contribution = _psd(value, dimension, f"{name} covariance")
        contributions[name] = contribution
        total += contribution
    total = _psd(total, dimension, "total uncertainty budget")
    names = tuple(str(value) for value in parameter_names)
    if sensitivity is not None and (len(names) != sensitivity.shape[1] or len(set(names)) != len(names)):
        raise ValueError("parameter_names must uniquely name consider parameters")
    return {
        "schema_version": 1,
        "status": "formal_composite_covariance",
        "total_covariance": total,
        "contributions": contributions,
        "parameter_names": names,
        "consider_cross_covariance_included": bool(cross is not None and np.any(cross)),
        "empirically_calibrated": False,
    }


@dataclass(frozen=True)
class EmpiricalAccelerationEstimate:
    """Weighted empirical acceleration estimate from an OD residual packet."""

    parameter_names: tuple[str, ...]
    acceleration_km_s2: np.ndarray
    covariance_km2_s4: np.ndarray
    residual_rms: float
    degrees_of_freedom: int
    rank: int
    condition_number: float | None
    arc_ids: tuple[str, ...]
    status: str

    def __post_init__(self) -> None:
        values = np.asarray(self.acceleration_km_s2, dtype=float).reshape(-1)
        covariance = _psd(self.covariance_km2_s4, len(values), "empirical acceleration covariance", positive=True)
        names = tuple(str(value) for value in self.parameter_names)
        arcs = tuple(str(value) for value in self.arc_ids)
        if len(names) != len(values) or len(set(names)) != len(names) or any(not value for value in names):
            raise ValueError("empirical acceleration parameter names must be unique")
        if not arcs or len(set(arcs)) != len(arcs):
            raise ValueError("empirical acceleration arc IDs must be unique")
        if not np.isfinite(values).all() or not np.isfinite(self.residual_rms) or self.residual_rms < 0:
            raise ValueError("empirical acceleration result must be finite")
        object.__setattr__(self, "acceleration_km_s2", values)
        object.__setattr__(self, "covariance_km2_s4", covariance)
        object.__setattr__(self, "parameter_names", names)
        object.__setattr__(self, "arc_ids", arcs)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": 1,
            "status": self.status,
            "parameter_names": list(self.parameter_names),
            "acceleration_km_s2": self.acceleration_km_s2.tolist(),
            "covariance_km2_s4": self.covariance_km2_s4.tolist(),
            "residual_rms": float(self.residual_rms),
            "degrees_of_freedom": int(self.degrees_of_freedom),
            "rank": int(self.rank),
            "condition_number": self.condition_number,
            "arc_ids": list(self.arc_ids),
        }


def estimate_empirical_acceleration(
    residuals: Sequence[Sequence[float]],
    sensitivities: Sequence[Sequence[Sequence[float]]],
    covariances: np.ndarray,
    *,
    arc_ids: Sequence[str],
    parameter_names: Sequence[str] = ("empirical_ax", "empirical_ay", "empirical_az"),
    prior_mean: Sequence[float] | None = None,
    prior_covariance: np.ndarray | None = None,
) -> EmpiricalAccelerationEstimate:
    """Estimate acceleration parameters from declared observation sensitivities.

    ``residuals`` are ``observed - nominal`` values and
    ``sensitivities[i]`` is the derivative of the model prediction (not the
    residual sign convention) with respect to the named acceleration
    parameters.  The solve is therefore ``S @ delta ~= observed - nominal``.
    Sensitivities must come from a maintained dynamics/measurement
    linearization.  Covariances may be one shared matrix or one matrix per
    residual block.  A Gaussian prior is an explicit regularizer and is
    reported in the result through the status.
    """

    residual = np.asarray(residuals, dtype=float)
    design = np.asarray(sensitivities, dtype=float)
    if residual.ndim != 2 or not residual.shape[0] or not np.all(np.isfinite(residual)):
        raise ValueError("residuals must be a finite nonempty (blocks, components) array")
    blocks, observed_dimension = residual.shape
    if (
        design.ndim != 3
        or design.shape[0] != blocks
        or design.shape[1] != observed_dimension
        or not np.all(np.isfinite(design))
    ):
        raise ValueError("sensitivities must have shape (blocks, components, parameters)")
    parameters = design.shape[2]
    names = tuple(str(value) for value in parameter_names)
    if len(names) != parameters or len(set(names)) != parameters or any(not value for value in names):
        raise ValueError("parameter_names must uniquely match sensitivity columns")
    covariance = np.asarray(covariances, dtype=float)
    if covariance.ndim == 2:
        covariance = np.broadcast_to(covariance, (blocks, observed_dimension, observed_dimension)).copy()
    if covariance.shape != (blocks, observed_dimension, observed_dimension):
        raise ValueError("covariances must be one matrix or one matrix per residual block")
    rows, values, residual_lowers = [], [], []
    for block, (row, matrix) in enumerate(zip(residual, covariance, strict=True)):
        matrix = _psd(matrix, observed_dimension, f"residual covariance block {block}", positive=True)
        lower = np.linalg.cholesky(matrix)
        rows.append(np.linalg.solve(lower, design[block]))
        values.append(np.linalg.solve(lower, row))
        residual_lowers.append(lower)
    status = "estimated"
    if prior_mean is not None or prior_covariance is not None:
        if prior_mean is None or prior_covariance is None:
            raise ValueError("prior_mean and prior_covariance must be supplied together")
        mean = np.asarray(prior_mean, dtype=float).reshape(-1)
        if mean.shape != (parameters,) or not np.all(np.isfinite(mean)):
            raise ValueError("prior_mean must match parameter count")
        prior = _psd(prior_covariance, parameters, "prior covariance", positive=True)
        lower = np.linalg.cholesky(prior)
        # Treat the prior as additional whitened observations.  This keeps
        # the solve stable for correlated or very weak priors and avoids
        # explicitly forming a normal-equation inverse.
        rows.append(np.linalg.solve(lower, np.eye(parameters)))
        values.append(np.linalg.solve(lower, mean))
        status = "estimated_with_prior"
    whitened_design = np.vstack(rows)
    whitened_values = np.concatenate(values)
    _, singular_design, right_singular_vectors = np.linalg.svd(whitened_design, full_matrices=False)
    relative_threshold = max(whitened_design.shape) * np.finfo(float).eps
    threshold = singular_design[0] * relative_threshold
    rank = int(np.count_nonzero(singular_design > threshold))
    if rank != parameters:
        raise ValueError("empirical acceleration sensitivities are rank deficient")
    estimate = np.linalg.lstsq(whitened_design, whitened_values, rcond=relative_threshold)[0]
    # The posterior covariance is the SVD pseudoinverse of the information
    # matrix.  Forming it from the singular factors is well behaved even when
    # the information matrix spans the very different units of a deep-space
    # state and an acceleration parameter.
    covariance_estimate = right_singular_vectors.T @ np.diag(1.0 / np.square(singular_design)) @ right_singular_vectors
    whitened_residuals = []
    for row, matrix, lower in zip(residual, design, residual_lowers, strict=True):
        whitened_residuals.append(np.linalg.solve(lower, row - matrix @ estimate))
    whitened = np.concatenate(whitened_residuals)
    dof = int(blocks * observed_dimension - parameters)
    residual_rms = float(np.sqrt(np.mean(whitened * whitened)))
    return EmpiricalAccelerationEstimate(
        names,
        estimate,
        covariance_estimate,
        residual_rms,
        dof,
        rank,
        # Preserve the historical information-matrix condition-number
        # semantics while computing it from the stable whitened SVD.
        float((singular_design[0] / singular_design[-1]) ** 2),
        tuple(dict.fromkeys(str(value) for value in arc_ids)),
        status,
    )


@dataclass(frozen=True)
class JointTrackingForecast:
    """Linear state update and predicted changes from the nominal observables."""

    update: JointTrackingUpdate
    correction: np.ndarray
    noise_correction: np.ndarray
    covariance: np.ndarray


def forecast_joint_tracking(
    innovation,
    design,
    prediction_partials,
    prior_covariance,
    measurement_covariance,
    *,
    minimum_information: float = 0.0,
) -> JointTrackingForecast:
    """Condition a future tracking block on a training innovation only.

    Both designs differentiate the computed observables at the prior state.
    Concatenate training then prediction errors in measurement_covariance.
    They may share timing, instrument or propagation errors but must be
    independent of the prior state error. Supply a positive definite noise
    model. Never supply future measured values here.

    Add correction to the nominal forecast, or add only noise_correction
    when recomputing observables at the updated nonlinear trajectory. The
    covariance is first order, with discarded state modes left at prior
    uncertainty. With all modes included this is Gaussian conditioning.
    """
    h = np.asarray(design, dtype=float)
    g = np.asarray(prediction_partials, dtype=float)
    if h.ndim != 2 or g.ndim != 2 or not h.size or not g.size or h.shape[1] != g.shape[1]:
        raise ValueError("tracking designs must be nonempty matrices with matching state dimensions")
    if not np.all(np.isfinite(g)):
        raise ValueError("prediction_partials must be finite")
    n = h.shape[0]
    noise = np.asarray(measurement_covariance, dtype=float)
    factor = _tracking_noise_factor(noise, n + g.shape[0], "joint measurement covariance")
    update = solve_joint_tracking_update(
        innovation, h, prior_covariance, noise[:n, :n], minimum_information=minimum_information
    )
    # Block Cholesky gives e_future = B e_train + independent error.
    # Substitute e_train = innovation - H dx before projecting uncertainty.
    regression = np.linalg.solve(factor[:n, :n].T, factor[n:, :n].T).T
    noise_change = regression @ (np.asarray(innovation, dtype=float) - h @ update.correction)
    change = g @ update.correction + noise_change
    if not np.all(np.isfinite(change)) or not np.all(np.isfinite(noise_change)):
        raise ValueError("joint tracking forecast must be finite")
    root = (g - regression @ h) @ np.linalg.cholesky(update.covariance)
    remaining = factor[n:, n:]
    projected = root @ root.T + remaining @ remaining.T
    covariance = validate_covariance(projected, len(g), name="joint tracking forecast covariance")
    for value in (change, noise_change, covariance):
        value.setflags(write=False)
    return JointTrackingForecast(update, change, noise_change, covariance)


__all__ = [
    "EmpiricalAccelerationEstimate",
    "IntersatelliteObservation",
    "JointTrackingForecast",
    "JointTrackingUpdate",
    "forecast_joint_tracking",
    "MultiArcCovariance",
    "project_intersatellite_observation",
    "solve_joint_tracking_update",
    "ONPTransitionHistory",
    "build_onp_process_noise_arc",
    "calibrate_onp_process_noise",
    "combine_uncertainty_budget",
    "discretize_process_noise_history",
    "estimate_empirical_acceleration",
    "estimate_empirical_acceleration_from_onp",
    "onp_transition_history",
    "propagate_multi_arc_covariance",
    "smooth_covariance_chain",
]
