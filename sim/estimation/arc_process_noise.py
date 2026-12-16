"""Correlated integrated-acceleration uncertainty for frozen OD forecasts.

This module is an uncertainty transport owner.  It does not propagate an
orbit or estimate a force model.  A caller supplies the state transitions and
the maintained engine's sensitivity of each state endpoint to a piecewise
constant RTN acceleration over the preceding interval.

The acceleration source is a zero-mean stationary process.  Its declared
``spectral_density`` has units of native acceleration squared times second
and is the continuous white-noise limit.  A positive ``correlation_time_s``
turns that source into an exponentially correlated Gauss-Markov process while
preserving the same white-noise limit as the correlation time tends to zero.
The resulting covariance includes cross-interval terms, so measurements in a
single held-out pass retain their time correlation.

The caller must add this covariance once.  In particular, do not pass the
same empirical-acceleration covariance as both a fitted parameter covariance
and this process source.  Independent process sources may be supplied through
``independent_process_covariances`` and are kept separate in the calculation.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from .covariance import validate_covariance


def _matrix(value, shape, name):
    result = np.asarray(value, dtype=float)
    if result.shape != shape or not np.all(np.isfinite(result)):
        raise ValueError(f"{name} must be a finite {shape} matrix")
    return result


def _epochs(value):
    result = np.asarray(value, dtype=float).reshape(-1)
    if result.size < 2 or not np.all(np.isfinite(result)) or np.any(np.diff(result) <= 0.0):
        raise ValueError("epochs_s must contain at least two finite, strictly increasing epochs")
    if result[0] != 0.0:
        raise ValueError("epochs_s must start at the issue epoch, zero")
    return result


def _spectral_density(value):
    result = _matrix(value, (3, 3), "acceleration_spectral_density")
    # Off-diagonal covariances may be negative. Let the shared validator
    # reject asymmetry and non-PSD matrices without silently repairing them.
    return validate_covariance(result, 3, name="acceleration_spectral_density").copy()


def _diagonal_weight(duration_s, correlation_time_s):
    """Normalized double integral for one interval, stable for dt/tau -> 0."""

    ratio = duration_s / correlation_time_s
    if ratio < 1.0e-3:
        # x - 1 + exp(-x), divided by tau*x^2. The series avoids losing all
        # significant digits when a very short interval meets a long tau.
        series = 0.5 - ratio / 6.0 + ratio * ratio / 24.0 - ratio**3 / 120.0 + ratio**4 / 720.0
        return series / correlation_time_s
    return (duration_s - correlation_time_s * (-np.expm1(-ratio))) / (duration_s * duration_s)


def integrated_acceleration_covariance(
    epochs_s: Sequence[float],
    acceleration_spectral_density: Sequence[Sequence[float]],
    correlation_time_s: float | None = None,
) -> np.ndarray:
    """Return covariance of interval-average accelerations.

    ``epochs_s`` contains the issue epoch followed by each forecast endpoint.
    The return value has shape ``(interval, interval, 3, 3)``.  Its ``(i, j)``
    block is the covariance of the average acceleration on intervals ``i``
    and ``j``.  The acceleration units are those of the supplied spectral
    density.  The spectral-density units are native acceleration squared
    times second.  For zero or absent correlation time the diagonal is exactly
    ``spectral_density / interval_duration`` and off-diagonal blocks are zero.
    """

    epochs = _epochs(epochs_s)
    density = _spectral_density(acceleration_spectral_density)
    durations = np.diff(epochs)
    tau = 0.0 if correlation_time_s is None else float(correlation_time_s)
    if not np.isfinite(tau) or tau < 0.0:
        raise ValueError("correlation_time_s must be finite and nonnegative")
    count = len(durations)
    weights = np.zeros((count, count), dtype=float)
    if tau == 0.0:
        np.fill_diagonal(weights, 1.0 / durations)
    else:
        for i, duration_i in enumerate(durations):
            # Integral of exp(-|t-u|/tau) over one interval, normalized by
            # the stationary OU covariance density and both interval lengths.
            weights[i, i] = _diagonal_weight(duration_i, tau)
            for j in range(i + 1, count):
                duration_j = durations[j]
                gap = epochs[j] - epochs[i + 1]
                weight = (
                    tau
                    * (-np.expm1(-duration_i / tau))
                    * (-np.expm1(-duration_j / tau))
                    * np.exp(-gap / tau)
                    / (2.0 * duration_i * duration_j)
                )
                weights[i, j] = weights[j, i] = weight
    blocks = weights[:, :, None, None] * density[None, None, :, :]
    blocks = 0.5 * (blocks + np.swapaxes(blocks, 0, 1).swapaxes(2, 3))
    return blocks


def orbit_arc_prior(
    layout,
    state_and_scale_covariance: Sequence[Sequence[float]],
    spectral_densities: Sequence[Sequence[Sequence[float]]],
    correlation_time_s: float | None = 0.0,
) -> np.ndarray:
    """Build a joint prior covariance in one :class:`ArcParameters` order.

    The leading block covers Cartesian state and force-scale parameters in
    ``layout.names`` order.  Empirical coefficients follow ``layout.indices``
    and are assigned independent acceleration spectral-density matrices for
    the constant, sine and cosine waves.  ``spectral_densities`` therefore
    has shape ``(3, 3, 3)`` with axes ``(wave, RTN, RTN)``.  Each matrix has
    units of ``(m/s²)² s`` and is integrated over ``layout.forces.boundaries``
    to produce coefficient covariance in ``(m/s²)²``.  Negative off-diagonal
    RTN covariances are valid.  Fixed or otherwise constrained leading
    parameters may have zero variance as long as their covariance is
    semidefinite.

    The terms in ``layout.terms`` need not be sorted.  Their declared order is
    retained through ``layout.indices`` and ``layout.names``.  Wave processes
    are independent of one another, while intervals for the same wave retain
    the correlation specified by ``correlation_time_s``.
    """

    from .planetary_arc import ArcParameters

    if not isinstance(layout, ArcParameters):
        raise TypeError("layout must be an ArcParameters instance")
    leading = 6 + len(layout.scale_names)
    leading_covariance = validate_covariance(state_and_scale_covariance, leading, name="state_and_scale_covariance")
    raw_spectral = np.asarray(spectral_densities, dtype=float)
    if raw_spectral.shape != (3, 3, 3) or not np.all(np.isfinite(raw_spectral)):
        raise ValueError("spectral_densities must have shape (3, 3, 3) and contain finite values")
    indices = layout.indices
    # Validate the noise model even when no empirical terms were requested.
    if not indices:
        for density in raw_spectral:
            _spectral_density(density)
        if correlation_time_s is not None and (not np.isfinite(correlation_time_s) or correlation_time_s < 0):
            raise ValueError("correlation_time_s must be finite and nonnegative")
        return leading_covariance.copy()
    boundaries = np.asarray(layout.forces.boundaries, dtype=float)
    result = np.zeros((len(layout.names),) * 2)
    result[:leading, :leading] = leading_covariance
    interval, axis, wave = np.asarray(indices).T
    for mode, density in enumerate(raw_spectral):
        blocks = integrated_acceleration_covariance(boundaries - boundaries[0], density, correlation_time_s)
        selected = np.flatnonzero(wave == mode)
        t, i = interval[selected], axis[selected]
        result[np.ix_(leading + selected, leading + selected)] = blocks[t[:, None], t, i[:, None], i]
    return validate_covariance(result, len(layout.names), name="orbit arc prior covariance")


def correlated_acceleration_state_covariance(
    epochs_s: Sequence[float],
    state_transitions: Sequence[Sequence[Sequence[float]]],
    acceleration_sensitivities: Sequence[Sequence[Sequence[float]]],
    acceleration_spectral_density: Sequence[Sequence[float]],
    correlation_time_s: float | None = None,
    *,
    independent_process_covariances: Sequence[Sequence[Sequence[float]]] | None = None,
) -> np.ndarray:
    """Transport integrated acceleration noise to every state endpoint.

    ``state_transitions[i]`` maps the state at ``epochs_s[i]`` to the state at
    ``epochs_s[i + 1]``.  ``acceleration_sensitivities[i]`` maps the average
    acceleration on that interval to the latter endpoint.  The return value
    has shape ``(interval, interval, 6, 6)`` and preserves cross-epoch terms.
    ``independent_process_covariances`` is an optional, separate local source
    with one 6 by 6 covariance per interval.
    """

    epochs = _epochs(epochs_s)
    count = len(epochs) - 1
    transitions = np.asarray(state_transitions, dtype=float)
    sensitivities = np.asarray(acceleration_sensitivities, dtype=float)
    if transitions.shape != (count, 6, 6) or not np.all(np.isfinite(transitions)):
        raise ValueError("state_transitions must have shape (interval, 6, 6)")
    if sensitivities.shape != (count, 6, 3) or not np.all(np.isfinite(sensitivities)):
        raise ValueError("acceleration_sensitivities must have shape (interval, 6, 3)")
    interval_covariance = integrated_acceleration_covariance(epochs, acceleration_spectral_density, correlation_time_s)
    independent = np.zeros((count, 6, 6), dtype=float)
    if independent_process_covariances is not None:
        independent = np.asarray(independent_process_covariances, dtype=float)
        if independent.shape != (count, 6, 6) or not np.all(np.isfinite(independent)):
            raise ValueError("independent_process_covariances must have shape (interval, 6, 6)")
        for matrix in independent:
            validate_covariance(matrix, 6, name="independent process covariance")

    # maps[endpoint, interval] transports the interval's local disturbance to
    # the requested endpoint.  Endpoints are numbered one through count.
    maps = np.zeros((count, count, 6, 3), dtype=float)
    independent_maps = np.zeros((count, count, 6, 6), dtype=float)
    for endpoint in range(count):
        maps[endpoint, endpoint] = sensitivities[endpoint]
        independent_maps[endpoint, endpoint] = np.eye(6)
        for interval in range(endpoint):
            maps[endpoint, interval] = transitions[endpoint] @ maps[endpoint - 1, interval]
            independent_maps[endpoint, interval] = transitions[endpoint] @ independent_maps[endpoint - 1, interval]

    # Collapse the interval block matrix once. The previous four nested
    # interval loops were O(n^4) for n forecast intervals. This equivalent
    # block multiplication is O(n^3), while preserving the complete endpoint
    # cross-covariance tensor required by the measurement projection below.
    stacked_maps = np.zeros((count, 6, 3 * count), dtype=float)
    for endpoint in range(count):
        stacked_maps[endpoint, :, : 3 * (endpoint + 1)] = (
            maps[endpoint, : endpoint + 1].transpose(1, 0, 2).reshape(6, 3 * (endpoint + 1))
        )
    block_covariance = np.transpose(interval_covariance, (0, 2, 1, 3)).reshape(3 * count, 3 * count)
    result = np.einsum("eau,uv,fbv->efab", stacked_maps, block_covariance, stacked_maps, optimize=True)
    result += np.einsum("eiax,ixy,fiby->efab", independent_maps, independent, independent_maps, optimize=True)
    return 0.5 * (result + np.swapaxes(result, 0, 1).swapaxes(2, 3))


def joint_innovation_covariance_with_correlated_acceleration(
    initial_covariance: Sequence[Sequence[float]],
    epochs_s: Sequence[float],
    state_transitions: Sequence[Sequence[Sequence[float]]],
    measurement_partials: Sequence[Sequence[Sequence[float]]],
    measurement_covariance: Sequence[Sequence[float]],
    acceleration_sensitivities: Sequence[Sequence[Sequence[float]]],
    acceleration_spectral_density: Sequence[Sequence[float]],
    correlation_time_s: float | None = None,
    *,
    independent_process_covariances: Sequence[Sequence[Sequence[float]]] | None = None,
) -> np.ndarray:
    """Build a stacked measurement covariance with correlated acceleration.

    Measurement blocks correspond to each endpoint in ``epochs_s[1:]``.  The
    initial state covariance is transported through the supplied transitions.
    ``measurement_covariance`` is the complete stacked sensor covariance and
    may itself contain correlations.  This function adds the acceleration
    source exactly once.  It does not accept a fitted empirical parameter
    covariance because that uncertainty belongs in the initial-partials path
    and must not be duplicated here.
    """

    epochs = _epochs(epochs_s)
    count = len(epochs) - 1
    prior = validate_covariance(initial_covariance, 6, name="initial covariance")
    transitions = np.asarray(state_transitions, dtype=float)
    if transitions.shape != (count, 6, 6) or not np.all(np.isfinite(transitions)):
        raise ValueError("state_transitions must have shape (interval, 6, 6)")
    blocks = [np.asarray(block, dtype=float) for block in measurement_partials]
    if len(blocks) != count or any(
        block.ndim != 2 or block.shape[1] != 6 or not np.all(np.isfinite(block)) for block in blocks
    ):
        raise ValueError("measurement_partials must contain one finite (rows, 6) block per interval")
    total = sum(len(block) for block in blocks)
    sensor = np.asarray(measurement_covariance, dtype=float)
    if sensor.shape != (total, total) or not np.all(np.isfinite(sensor)):
        raise ValueError("measurement_covariance must match the stacked measurement rows")
    sensor = validate_covariance(sensor, total, name="measurement covariance")
    process = correlated_acceleration_state_covariance(
        epochs,
        transitions,
        acceleration_sensitivities,
        acceleration_spectral_density,
        correlation_time_s,
        independent_process_covariances=independent_process_covariances,
    )
    transition_to_endpoint = np.empty((count, 6, 6), dtype=float)
    running = np.eye(6)
    for index, transition in enumerate(transitions):
        running = transition @ running
        transition_to_endpoint[index] = running
    state_covariance = np.empty_like(process)
    for left in range(count):
        for right in range(count):
            state_covariance[left, right] = (
                transition_to_endpoint[left] @ prior @ transition_to_endpoint[right].T + process[left, right]
            )
    result = sensor.copy()
    offsets = np.cumsum([0, *[len(block) for block in blocks]])
    for left, partial_left in enumerate(blocks):
        for right, partial_right in enumerate(blocks):
            result[offsets[left] : offsets[left + 1], offsets[right] : offsets[right + 1]] += (
                partial_left @ state_covariance[left, right] @ partial_right.T
            )
    return validate_covariance(0.5 * (result + result.T), total, name="joint innovation covariance")


__all__ = [
    "correlated_acceleration_state_covariance",
    "integrated_acceleration_covariance",
    "orbit_arc_prior",
    "joint_innovation_covariance_with_correlated_acceleration",
]
