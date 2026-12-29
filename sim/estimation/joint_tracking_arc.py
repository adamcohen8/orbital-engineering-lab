"""Joint tracking over a time-bounded arc with explicit observation quality."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from scipy.linalg import solve_triangular

from sim.numeric_backend import normalize_numeric_backend

from .covariance import validate_covariance
from .deep_space_covariance import JointTrackingForecast, forecast_joint_tracking


@dataclass(frozen=True)
class TrackingErrorSource:
    """One independent shared bias or stationary exponentially correlated error.

    Loadings are signed one-sigma contributions in each observable's native
    units, ordered as all training rows followed by prediction rows. Use zero
    for an unaffected link. A missing time constant means a constant bias.
    """

    loadings: Sequence[float]
    correlation_time_s: float | None = None


@dataclass(frozen=True)
class TrackingArcResult:
    """The fit uses training_indices in input order, including repeated epochs.

    conditional_z and added_variance follow the same indices. The former is
    measured before optional adaptive variance inflation, the latter includes
    both explicit quality variance and any adaptive increment.
    """

    forecast: JointTrackingForecast
    training_indices: np.ndarray
    conditional_z: np.ndarray
    added_variance: np.ndarray


def _vector(value, label: str, length: int | None = None) -> np.ndarray:
    v = np.asarray(value, dtype=float)
    if v.ndim != 1 or not v.size or (length is not None and len(v) != length) or not np.all(np.isfinite(v)):
        raise ValueError(f"{label} must be a finite nonempty vector of the expected length")
    return v


def _conditional_errors(y, design, prior, noise, *, numeric_backend="rust"):
    # For a joint Gaussian innovation with precision Q, the conditional
    # variance of row i given every other row is 1 / Q_ii. Use column norms
    # of the inverse triangular factor to obtain the diagonal without Q.
    try:
        factor = np.linalg.cholesky(noise + design @ prior @ design.T)
    except np.linalg.LinAlgError as exc:
        raise ValueError("training innovation covariance must be positive definite") from exc
    backend = normalize_numeric_backend(numeric_backend, field_name="numeric_backend")
    if backend == "rust":
        from sim.rust_joint_backend import whiten_joint_block_matrix

        whitened_y, inverse_factor = whiten_joint_block_matrix(y, np.eye(len(y)), factor)
    else:
        inverse_factor = solve_triangular(factor, np.eye(len(y)), lower=True)
        whitened_y = solve_triangular(factor, y, lower=True)
    diag = np.sum(inverse_factor**2, axis=0)
    score = inverse_factor.T @ whitened_y
    z = score / np.sqrt(diag)
    variance = 1.0 / diag
    if not np.isfinite(z).all() or not np.isfinite(variance).all() or np.any(variance <= 0.0):
        raise ValueError("conditional errors require finite scores and positive finite variances")
    return z, variance


def forecast_tracking_arc(
    innovation,
    design,
    prediction_partials,
    prior_covariance,
    measurement_covariance,
    *,
    training_epochs_s,
    prediction_epochs_s,
    fit_start_s: float,
    cutoff_s: float,
    valid=None,
    extra_sigma=None,
    sources: Sequence[TrackingErrorSource] = (),
    conditional_limit: float | None = None,
    minimum_information: float = 0.0,
    numeric_backend: str = "rust",
) -> TrackingArcResult:
    """Fit a joint state using observations in [fit_start_s, cutoff_s).

    Supply training innovations only, with one row per scalar observation.
    All rows differentiate the same prior state, using the caller's physical
    transitions. Use measurement availability epochs for the cutoff. Earlier
    training rows may be supplied for matched comparisons of arc length.
    Prediction epochs must be at or after cutoff_s.

    Supply the base noise covariance in training then prediction order.
    Optional training-only valid flags remove rows. Independent extra_sigma
    adds variance to the remaining training rows without scaling shared
    sources. Each additional source spans both blocks. Do not count the
    same error in the base covariance, state prior and sources.

    conditional_limit enables one simultaneous pass of leave-one-out checks.
    A row above the limit receives independent variance sufficient to bring
    its conditional score to the limit if only that row changed. Scores are
    prior predictive, independent of the solver's information threshold.
    Adaptive covariance is conditional on these weights and requires separate
    empirical calibration. No prediction observation enters the interface.
    """
    backend = normalize_numeric_backend(numeric_backend, field_name="numeric_backend")
    train = _vector(training_epochs_s, "training_epochs_s")
    future = _vector(prediction_epochs_s, "prediction_epochs_s")
    n, m = len(train), len(future)
    start, stop = float(fit_start_s), float(cutoff_s)
    if not np.isfinite([start, stop]).all() or start >= stop:
        raise ValueError("fit_start_s must be finite and precede finite cutoff_s")
    if np.any(train >= stop) or np.any(future < stop):
        raise ValueError("training and prediction epochs must respect cutoff_s")
    use = train >= start
    if valid is not None:
        flags = np.asarray(valid)
        if flags.dtype.kind != "b" or flags.shape != (n,):
            raise ValueError("valid must contain one boolean per training row")
        use &= flags
    rows = np.flatnonzero(use)
    size = rows.size
    if not size:
        raise ValueError("no valid training rows in the requested arc")
    y = np.asarray(innovation, dtype=float)
    h = np.asarray(design, dtype=float)
    g = np.asarray(prediction_partials, dtype=float)
    if y.shape != (n,) or h.ndim != 2 or h.shape[0] != n or not h.shape[1] or g.shape != (m, h.shape[1]):
        raise ValueError("innovation and designs must agree with the epoch counts and state dimension")
    y = _vector(y[rows], "selected innovations")
    h = h[rows]
    if not np.isfinite(h).all() or not np.isfinite(g).all():
        raise ValueError("selected designs must be finite")
    prior = validate_covariance(prior_covariance, h.shape[1], name="prior covariance")
    base = np.asarray(measurement_covariance, dtype=float)
    if base.shape != (n + m, n + m):
        raise ValueError("measurement_covariance must include every training and prediction row")
    indices = np.r_[rows, n:n + m]
    noise = base[np.ix_(indices, indices)]
    validate_covariance(noise, size + m, name="selected base covariance")
    times = np.r_[train[rows], future]
    for source in sources:
        loading = _vector(source.loadings, "source loadings", n + m)[indices]
        contribution = np.outer(loading, loading)
        if source.correlation_time_s is not None:
            tau = float(source.correlation_time_s)
            if not np.isfinite(tau) or tau <= 0.0:
                raise ValueError("correlation_time_s must be finite and positive")
            contribution *= np.exp(-np.abs(times[:, None] - times) / tau)
        noise += contribution
    added = np.zeros(size)
    diagonal = np.diag_indices(size)
    if extra_sigma is not None:
        sigma = _vector(extra_sigma, "extra_sigma", n)
        if np.any(sigma < 0):
            raise ValueError("extra_sigma must be nonnegative")
        added = sigma[rows] ** 2
        noise[diagonal] += added
    z, variance = _conditional_errors(y, h, prior, noise[:size, :size], numeric_backend=backend)
    if conditional_limit is not None:
        limit = float(conditional_limit)
        if not np.isfinite(limit) or limit <= 0.0:
            raise ValueError("conditional_limit must be finite and positive")
        extra = variance * np.maximum((z / limit) ** 2 - 1.0, 0.0)
        noise[diagonal] += extra
        added += extra
    result = forecast_joint_tracking(y, h, g, prior, noise, minimum_information=minimum_information)
    for array in (rows, z, added):
        array.setflags(write=False)
    return TrackingArcResult(result, rows, z, added)
