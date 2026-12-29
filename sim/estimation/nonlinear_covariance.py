"""Nonlinear covariance forecasts using maintained OEL Earth--Moon dynamics.

The comparison in this module is intentionally about uncertainty transport,
not about selecting a new force model.  The STM, scaled unscented transform,
and Monte Carlo paths all call the checked-in OEL CR3BP propagators.  The
Monte Carlo draws are seeded and independent from the sigma-point calculation;
their sample covariance, full correlations, and mean shifts are retained for
inspection.

The API accepts any small model object implementing ``propagate(state,
start_s, end_s)`` and ``transition(state, start_s, end_s)``.  The public
``OELCR3BPForecastModel`` adapter supplies that contract from OEL's physical
Earth--Moon CR3BP state and reference-STM owners.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol, Sequence

import numpy as np

from sim.dynamics.orbit.cr3bp import (
    EARTH_MOON_CR3BP,
    CR3BPSystem,
    cr3bp_jacobian_physical,
    propagate_cr3bp_reference_stm,
    propagate_cr3bp_state,
)

from .covariance import correlation_from_covariance, validate_covariance
from .orbit_ukf import _load_rust_estimation_backend, _recombine_sigma_points, _symmetric_sigma_points


class ForecastDynamics(Protocol):
    """Minimal maintained-dynamics contract consumed by the forecast paths."""

    def propagate(self, state: np.ndarray, start_s: float, end_s: float) -> np.ndarray: ...

    def transition(self, state: np.ndarray, start_s: float, end_s: float) -> tuple[np.ndarray, np.ndarray]: ...


def _finite(value: Any, name: str) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{name} must be finite") from exc
    if not np.isfinite(result):
        raise ValueError(f"{name} must be finite")
    return result


def _state(value: Any, name: str = "state") -> np.ndarray:
    try:
        result = np.asarray(value, dtype=float).reshape(-1)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a finite state vector") from exc
    if result.size != 6 or not np.all(np.isfinite(result)):
        raise ValueError(f"{name} must contain six finite values")
    return result.copy()


def _covariance(value: Any, name: str = "covariance") -> np.ndarray:
    result = validate_covariance(np.asarray(value, dtype=float), 6, name=name)
    if not np.all(np.linalg.eigvalsh(0.5 * (result + result.T)) > 0.0):
        raise ValueError(f"{name} must be positive definite")
    return result.copy()


def _times(value: Sequence[float], model: ForecastDynamics) -> np.ndarray:
    try:
        times = np.asarray(value, dtype=float).reshape(-1)
    except (TypeError, ValueError) as exc:
        raise ValueError("times_s must be a finite one-dimensional sequence") from exc
    if times.size == 0 or not np.all(np.isfinite(times)) or times[0] < 0.0 or np.any(np.diff(times) <= 0.0):
        raise ValueError("times_s must be strictly increasing and nonnegative")
    duration = getattr(model, "duration_s", None)
    if duration is not None and np.any(times > _finite(duration, "model duration_s")):
        raise ValueError("forecast time exceeds model duration")
    return times


def _failure(policy: str, method: str, epoch: float, exc: Exception) -> None:
    if policy == "raise":
        raise ValueError(f"{method} forecast failed at {epoch:g} s: {exc}") from exc


def _process_covariance(process_noise: Any, count: int) -> np.ndarray:
    if process_noise is None:
        return np.zeros((count, 6, 6), dtype=float)
    raw = np.asarray(process_noise, dtype=float)
    if raw.shape == (6, 6):
        raw = np.broadcast_to(raw, (count, 6, 6)).copy()
    if raw.shape != (count, 6, 6) or not np.all(np.isfinite(raw)):
        raise ValueError("process_noise must be a finite 6x6 matrix or one matrix per forecast epoch")
    for index, row in enumerate(raw):
        validate_covariance(row, 6, name=f"process_noise[{index}]")
    return raw.copy()


def _symmetrize_covariance(value: np.ndarray) -> np.ndarray:
    matrix = 0.5 * (np.asarray(value, dtype=float) + np.asarray(value, dtype=float).T)
    if not np.all(np.isfinite(matrix)):
        raise ValueError("nonlinear covariance is non-finite")
    eigenvalues, vectors = np.linalg.eigh(matrix)
    scale = max(float(np.max(np.abs(eigenvalues))), 1.0)
    if float(np.min(eigenvalues)) < -1.0e-9 * scale:
        raise ValueError("nonlinear covariance became materially indefinite")
    if np.any(eigenvalues < 0.0):
        matrix = vectors @ np.diag(np.maximum(eigenvalues, 0.0)) @ vectors.T
    return 0.5 * (matrix + matrix.T)


def _correlation_or_nan(value: np.ndarray) -> np.ndarray:
    try:
        return correlation_from_covariance(value)
    except (ValueError, np.linalg.LinAlgError):
        return np.full((6, 6), np.nan)


def _readonly(value: np.ndarray) -> np.ndarray:
    result = np.asarray(value, dtype=float).copy()
    result.flags.writeable = False
    return result


@dataclass(frozen=True, slots=True)
class OELCR3BPForecastModel:
    """OEL-maintained physical CR3BP propagation and variational adapter."""

    duration_s: float
    system: CR3BPSystem = EARTH_MOON_CR3BP
    integrator: str = "dopri5"
    adaptive_atol: float = 1.0e-11
    adaptive_rtol: float = 1.0e-11
    numeric_backend: str = "rust"

    def __post_init__(self) -> None:
        duration = _finite(self.duration_s, "duration_s")
        if duration <= 0.0:
            raise ValueError("duration_s must be positive")
        if not isinstance(self.system, CR3BPSystem):
            raise ValueError("system must be a CR3BPSystem")
        method = str(self.integrator).strip().lower()
        if method not in {"rk4", "rkf78", "adaptive", "dopri5"}:
            raise ValueError("unsupported CR3BP integrator")
        backend = str(self.numeric_backend).strip().lower()
        if backend not in {"python", "rust"}:
            raise ValueError("numeric_backend must be python or rust")
        atol, rtol = _finite(self.adaptive_atol, "adaptive_atol"), _finite(self.adaptive_rtol, "adaptive_rtol")
        if atol <= 0.0 or rtol <= 0.0:
            raise ValueError("adaptive tolerances must be positive")
        object.__setattr__(self, "duration_s", duration)
        object.__setattr__(self, "integrator", method)
        object.__setattr__(self, "adaptive_atol", atol)
        object.__setattr__(self, "adaptive_rtol", rtol)
        object.__setattr__(self, "numeric_backend", backend)

    def _epoch(self, value: float) -> float:
        epoch = _finite(value, "epoch")
        if not 0.0 <= epoch <= self.duration_s:
            raise ValueError("epoch outside model coverage")
        return epoch

    def propagate(self, state: np.ndarray, start_s: float, end_s: float) -> np.ndarray:
        x = _state(state)
        start, end = self._epoch(start_s), self._epoch(end_s)
        if end < start:
            raise ValueError("forecast epochs must increase")
        if end == start:
            return x.copy()
        return np.asarray(
            propagate_cr3bp_state(
                x,
                end - start,
                start,
                system=self.system,
                integrator=self.integrator,
                adaptive_atol=self.adaptive_atol,
                adaptive_rtol=self.adaptive_rtol,
                numeric_backend=self.numeric_backend,
            ),
            dtype=float,
        )

    def transition(self, state: np.ndarray, start_s: float, end_s: float) -> tuple[np.ndarray, np.ndarray]:
        x = _state(state)
        start, end = self._epoch(start_s), self._epoch(end_s)
        if end < start:
            raise ValueError("forecast epochs must increase")
        if end == start:
            return x.copy(), np.eye(6)
        return propagate_cr3bp_reference_stm(
            x,
            np.eye(6),
            end - start,
            start,
            system=self.system,
            integrator=self.integrator,
            adaptive_atol=self.adaptive_atol,
            adaptive_rtol=self.adaptive_rtol,
            numeric_backend=self.numeric_backend,
        )

    def metadata(self, initial_state: np.ndarray) -> dict[str, Any]:
        jacobian = cr3bp_jacobian_physical(initial_state, system=self.system)
        return {
            "model": "oel_earth_moon_cr3bp",
            "system": self.system.name,
            "integrator": self.integrator,
            "numeric_backend": self.numeric_backend,
            "adaptive_atol": self.adaptive_atol,
            "adaptive_rtol": self.adaptive_rtol,
            "duration_s": self.duration_s,
            "initial_jacobian_frobenius": float(np.linalg.norm(jacobian)),
            "initial_jacobian_spectral": float(np.linalg.norm(jacobian, ord=2)),
            "initial_force_curvature_spectral": float(np.linalg.norm(jacobian[3:, :3], ord=2)),
        }


@dataclass(frozen=True, slots=True)
class NonlinearCovarianceForecast:
    """One covariance forecast with complete state covariance and correlation."""

    method: str
    times_s: np.ndarray
    nominal_states: np.ndarray
    means: np.ndarray
    covariances: np.ndarray
    correlations: np.ndarray
    mean_shifts: np.ndarray
    sample_count: int | None
    valid_sample_counts: np.ndarray
    status: tuple[str, ...]
    failures: tuple[dict[str, Any], ...] = ()
    samples: tuple[np.ndarray | None, ...] = ()
    metadata: dict[str, Any] | None = None

    def __post_init__(self) -> None:
        times = np.asarray(self.times_s, dtype=float).reshape(-1)
        nominal = np.asarray(self.nominal_states, dtype=float)
        means = np.asarray(self.means, dtype=float)
        covariance = np.asarray(self.covariances, dtype=float)
        correlation = np.asarray(self.correlations, dtype=float)
        shifts = np.asarray(self.mean_shifts, dtype=float)
        counts = np.asarray(self.valid_sample_counts, dtype=int).reshape(-1)
        expected = (len(times), 6)
        if nominal.shape != expected or means.shape != expected or shifts.shape != expected:
            raise ValueError("forecast state arrays must have shape (epochs, 6)")
        if covariance.shape != (len(times), 6, 6) or correlation.shape != covariance.shape:
            raise ValueError("forecast covariance arrays must have shape (epochs, 6, 6)")
        if counts.shape != (len(times),) or len(self.status) != len(times):
            raise ValueError("forecast statuses and sample counts must match epochs")
        for array in (times, nominal, means, covariance, correlation, shifts, counts):
            array.flags.writeable = False
        object.__setattr__(self, "times_s", times)
        object.__setattr__(self, "nominal_states", nominal)
        object.__setattr__(self, "means", means)
        object.__setattr__(self, "covariances", covariance)
        object.__setattr__(self, "correlations", correlation)
        object.__setattr__(self, "mean_shifts", shifts)
        object.__setattr__(self, "valid_sample_counts", counts)
        object.__setattr__(self, "status", tuple(str(item) for item in self.status))
        object.__setattr__(self, "failures", tuple(dict(item) for item in self.failures))
        object.__setattr__(self, "samples", tuple(self.samples))
        object.__setattr__(self, "metadata", dict(self.metadata or {}))

    @property
    def successful(self) -> bool:
        return all(item == "ok" for item in self.status)

    @property
    def covariance_trace(self) -> np.ndarray:
        return np.trace(self.covariances, axis1=1, axis2=2)

    def to_dict(self, *, include_samples: bool = False) -> dict[str, Any]:
        result: dict[str, Any] = {
            "schema": "oel.nonlinear_covariance_forecast.v1",
            "method": self.method,
            "times_s": self.times_s.tolist(),
            "nominal_states": self.nominal_states.tolist(),
            "means": self.means.tolist(),
            "covariances": self.covariances.tolist(),
            "correlations": self.correlations.tolist(),
            "mean_shifts": self.mean_shifts.tolist(),
            "sample_count": self.sample_count,
            "valid_sample_counts": self.valid_sample_counts.tolist(),
            "status": list(self.status),
            "failures": list(self.failures),
            "metadata": self.metadata,
        }
        if include_samples:
            result["samples"] = [None if sample is None else np.asarray(sample).tolist() for sample in self.samples]
        return result


def _nominal_arc(model: ForecastDynamics, initial_state: np.ndarray, times: np.ndarray) -> np.ndarray:
    states = []
    for time in times:
        states.append(_state(model.propagate(initial_state, 0.0, float(time)), "propagated state"))
    return np.asarray(states, dtype=float)


def _base_output(model: ForecastDynamics, initial_state: np.ndarray, covariance: np.ndarray, times: np.ndarray):
    nominal = _nominal_arc(model, initial_state, times)
    return nominal, np.zeros((len(times), 6, 6)), np.zeros((len(times), 6)), ["ok"] * len(times), [], [len(times) * 0]


def forecast_stm(
    model: ForecastDynamics,
    initial_state: Sequence[float] | np.ndarray,
    initial_covariance: Sequence[Sequence[float]] | np.ndarray,
    times_s: Sequence[float],
    *,
    process_noise: Sequence[Sequence[float]] | np.ndarray | None = None,
    failure_policy: str = "raise",
) -> NonlinearCovarianceForecast:
    """First-order STM covariance forecast using OEL transition matrices."""

    x0, p0 = _state(initial_state, "initial_state"), _covariance(initial_covariance, "initial_covariance")
    times = _times(times_s, model)
    policy = str(failure_policy).strip().lower()
    if policy not in {"raise", "record"}:
        raise ValueError("failure_policy must be 'raise' or 'record'")
    process = _process_covariance(process_noise, len(times))
    nominal = np.full((len(times), 6), np.nan)
    means = np.full_like(nominal, np.nan)
    covariances = np.full((len(times), 6, 6), np.nan)
    statuses: list[str] = []
    failures: list[dict[str, Any]] = []
    for index, time in enumerate(times):
        try:
            state, transition = model.transition(x0, 0.0, float(time))
            state = _state(state, "STM state")
            transition = np.asarray(transition, dtype=float)
            if transition.shape != (6, 6) or not np.all(np.isfinite(transition)):
                raise ValueError("model transition must return a finite 6x6 matrix")
            covariance = _symmetrize_covariance(transition @ p0 @ transition.T + process[index])
            validate_covariance(covariance, 6, name="STM forecast covariance")
            nominal[index] = means[index] = state
            covariances[index] = covariance
            statuses.append("ok")
        except Exception as exc:  # noqa: BLE001 - record policy is an evidence boundary
            _failure(policy, "STM", float(time), exc)
            statuses.append("propagation_failed")
            failures.append({"method": "stm", "time_s": float(time), "error": str(exc)})
    correlations = np.asarray([_correlation_or_nan(row) for row in covariances])
    return NonlinearCovarianceForecast(
        "stm",
        times,
        nominal,
        means,
        covariances,
        correlations,
        means - nominal,
        None,
        np.ones(len(times), dtype=int),
        tuple(statuses),
        tuple(failures),
        tuple(None for _ in times),
        _model_metadata(model, x0, method="stm"),
    )


def _sigma_points(
    state: np.ndarray, covariance: np.ndarray, alpha: float, beta: float, kappa: float, *, numeric_backend="python"
):
    dimension = state.size
    alpha, beta, kappa = _finite(alpha, "alpha"), _finite(beta, "beta"), _finite(kappa, "kappa")
    if alpha <= 0.0 or beta < 0.0 or dimension + kappa <= 0.0:
        raise ValueError("invalid scaled unscented parameters")
    lam = alpha * alpha * (dimension + kappa) - dimension
    scale = dimension + lam
    if not np.isfinite(scale) or scale <= 0.0:
        raise ValueError("invalid scaled unscented parameters")
    if numeric_backend == "rust":
        return _load_rust_estimation_backend().ukf_sigma_points(
            state, covariance, alpha=alpha, beta=beta, kappa=kappa
        )
    matrix = covariance * scale
    try:
        root = np.linalg.cholesky(matrix)
    except np.linalg.LinAlgError as exc:
        raise ValueError("UKF sigma-point covariance is not positive definite") from exc
    points = _symmetric_sigma_points(state, root.T)
    mean_weights = np.full(2 * dimension + 1, 1.0 / (2.0 * scale))
    covariance_weights = mean_weights.copy()
    mean_weights[0] = lam / scale
    covariance_weights[0] = mean_weights[0] + 1.0 - alpha * alpha + beta
    return points, mean_weights, covariance_weights


def forecast_unscented(
    model: ForecastDynamics,
    initial_state: Sequence[float] | np.ndarray,
    initial_covariance: Sequence[Sequence[float]] | np.ndarray,
    times_s: Sequence[float],
    *,
    alpha: float = 0.3,
    beta: float = 2.0,
    kappa: float = 0.0,
    process_noise: Sequence[Sequence[float]] | np.ndarray | None = None,
    failure_policy: str = "raise",
) -> NonlinearCovarianceForecast:
    """Scaled unscented covariance forecast using OEL propagation per sigma point."""

    x0, p0 = _state(initial_state, "initial_state"), _covariance(initial_covariance, "initial_covariance")
    times = _times(times_s, model)
    policy = str(failure_policy).strip().lower()
    if policy not in {"raise", "record"}:
        raise ValueError("failure_policy must be 'raise' or 'record'")
    process = _process_covariance(process_noise, len(times))
    backend = getattr(model, "numeric_backend", "python")
    points, mean_weights, covariance_weights = _sigma_points(x0, p0, alpha, beta, kappa, numeric_backend=backend)
    nominal = np.full((len(times), 6), np.nan)
    means = np.full_like(nominal, np.nan)
    covariances = np.full((len(times), 6, 6), np.nan)
    statuses: list[str] = []
    failures: list[dict[str, Any]] = []
    for index, time in enumerate(times):
        try:
            nominal_state = _state(model.propagate(x0, 0.0, float(time)), "UT nominal state")
            propagated = np.asarray([_state(model.propagate(point, 0.0, float(time)), "UT sigma state") for point in points])
            if time == 0.0 and np.array_equal(propagated, points):
                # No evolution. Do not reconstruct the prior from rounded
                # displacements, but retain any explicit per-epoch noise.
                mean, covariance = x0, p0 + process[index]
            else:
                mean, covariance = _recombine_sigma_points(
                    propagated, mean_weights, covariance_weights, process[index], numeric_backend=backend
                )
            covariance = _symmetrize_covariance(covariance)
            validate_covariance(covariance, 6, name="UT forecast covariance")
            nominal[index], means[index], covariances[index] = nominal_state, mean, covariance
            statuses.append("ok")
        except Exception as exc:  # noqa: BLE001 - record policy is an evidence boundary
            _failure(policy, "scaled unscented", float(time), exc)
            statuses.append("propagation_failed")
            failures.append({"method": "unscented", "time_s": float(time), "error": str(exc)})
    correlations = np.asarray([_correlation_or_nan(row) for row in covariances])
    return NonlinearCovarianceForecast(
        "unscented",
        times,
        nominal,
        means,
        covariances,
        correlations,
        means - nominal,
        len(points),
        np.full(len(times), len(points), dtype=int),
        tuple(statuses),
        tuple(failures),
        tuple(None for _ in times),
        _model_metadata(model, x0, method="unscented", alpha=alpha, beta=beta, kappa=kappa),
    )


def forecast_monte_carlo(
    model: ForecastDynamics,
    initial_state: Sequence[float] | np.ndarray,
    initial_covariance: Sequence[Sequence[float]] | np.ndarray,
    times_s: Sequence[float],
    *,
    sample_count: int = 1000,
    seed: int = 0,
    failure_policy: str = "raise",
) -> NonlinearCovarianceForecast:
    """Seeded independent Monte Carlo covariance forecast using OEL propagation."""

    x0, p0 = _state(initial_state, "initial_state"), _covariance(initial_covariance, "initial_covariance")
    times = _times(times_s, model)
    policy = str(failure_policy).strip().lower()
    if policy not in {"raise", "record"}:
        raise ValueError("failure_policy must be 'raise' or 'record'")
    count = int(sample_count)
    if count < 2:
        raise ValueError("sample_count must be at least two")
    rng = np.random.default_rng(int(seed))
    initial_samples = rng.multivariate_normal(x0, p0, size=count, method="eigh")
    nominal = np.full((len(times), 6), np.nan)
    means = np.full_like(nominal, np.nan)
    covariances = np.full((len(times), 6, 6), np.nan)
    valid_counts = np.zeros(len(times), dtype=int)
    statuses: list[str] = []
    failures: list[dict[str, Any]] = []
    samples: list[np.ndarray | None] = []
    for index, time in enumerate(times):
        try:
            nominal[index] = _state(model.propagate(x0, 0.0, float(time)), "MC nominal state")
        except Exception as exc:  # noqa: BLE001 - record policy is an evidence boundary
            _failure(policy, "Monte Carlo nominal", float(time), exc)
            failures.append({"method": "monte_carlo_nominal", "time_s": float(time), "error": str(exc)})
            statuses.append("propagation_failed")
            samples.append(None)
            continue
        propagated: list[np.ndarray] = []
        for sample_index, sample in enumerate(initial_samples):
            try:
                propagated.append(_state(model.propagate(sample, 0.0, float(time)), "MC sample state"))
            except Exception as exc:  # noqa: BLE001 - preserve partial sample counts
                if policy == "raise":
                    raise ValueError(f"Monte Carlo sample {sample_index} failed at {time:g} s: {exc}") from exc
                failures.append({"method": "monte_carlo", "time_s": float(time), "sample_index": sample_index, "error": str(exc)})
        valid_counts[index] = len(propagated)
        if len(propagated) < 2:
            statuses.append("insufficient_samples")
            samples.append(None if not propagated else np.asarray(propagated))
            continue
        sample_array = np.asarray(propagated, dtype=float)
        means[index] = np.mean(sample_array, axis=0)
        covariances[index] = _symmetrize_covariance(np.cov(sample_array, rowvar=False, ddof=1))
        validate_covariance(covariances[index], 6, name="MC forecast covariance")
        statuses.append("ok" if valid_counts[index] == count else "partial")
        samples.append(sample_array)
    correlations = np.asarray([_correlation_or_nan(row) for row in covariances])
    return NonlinearCovarianceForecast(
        "monte_carlo",
        times,
        nominal,
        means,
        covariances,
        correlations,
        means - nominal,
        count,
        valid_counts,
        tuple(statuses),
        tuple(failures),
        tuple(samples),
        _model_metadata(model, x0, method="monte_carlo", seed=int(seed), sample_count=count),
    )


def _model_metadata(model: ForecastDynamics, state: np.ndarray, **extra: Any) -> dict[str, Any]:
    metadata = dict(model.metadata(state)) if hasattr(model, "metadata") else {"model": type(model).__name__}
    metadata.update(extra)
    return metadata


def _metric(candidate: NonlinearCovarianceForecast, reference: NonlinearCovarianceForecast, index: int) -> dict[str, Any]:
    mean_difference = candidate.means[index] - reference.means[index]
    covariance_difference = candidate.covariances[index] - reference.covariances[index]
    scale = max(float(np.linalg.norm(reference.covariances[index], ord="fro")), np.finfo(float).tiny)
    correlation_difference = candidate.correlations[index] - reference.correlations[index]
    finite_correlation_difference = np.abs(correlation_difference[np.isfinite(correlation_difference)])
    return {
        "time_s": float(candidate.times_s[index]),
        "position_mean_error_km": float(np.linalg.norm(mean_difference[:3])),
        "velocity_mean_error_km_s": float(np.linalg.norm(mean_difference[3:])),
        "covariance_relative_frobenius": float(np.linalg.norm(covariance_difference, ord="fro") / scale),
        "max_abs_correlation_error": float(np.max(finite_correlation_difference)) if finite_correlation_difference.size else None,
        "candidate_status": candidate.status[index],
        "reference_status": reference.status[index],
    }


@dataclass(frozen=True, slots=True)
class NonlinearCovarianceComparison:
    """STM/UT/MC comparison, convergence records, and independent holdout."""

    forecasts: dict[str, NonlinearCovarianceForecast]
    convergence: tuple[dict[str, Any], ...]
    holdout_forecast: NonlinearCovarianceForecast | None
    holdout_checks: dict[str, tuple[dict[str, Any], ...]]
    metadata: dict[str, Any]

    @property
    def successful(self) -> bool:
        return all(forecast.successful for forecast in self.forecasts.values())

    def to_dict(self, *, include_samples: bool = False) -> dict[str, Any]:
        return {
            "schema": "oel.nonlinear_covariance_comparison.v1",
            "forecasts": {name: forecast.to_dict(include_samples=include_samples) for name, forecast in self.forecasts.items()},
            "convergence": list(self.convergence),
            "holdout_forecast": None if self.holdout_forecast is None else self.holdout_forecast.to_dict(include_samples=include_samples),
            "holdout_checks": {name: list(rows) for name, rows in self.holdout_checks.items()},
            "metadata": dict(self.metadata),
        }


def compare_nonlinear_covariance(
    model: ForecastDynamics,
    initial_state: Sequence[float] | np.ndarray,
    initial_covariance: Sequence[Sequence[float]] | np.ndarray,
    times_s: Sequence[float],
    *,
    sample_counts: Sequence[int] = (128, 512),
    seed: int = 0,
    holdout_sample_count: int | None = None,
    holdout_seed: int | None = None,
    holdout_mean_position_tolerance_km: float | None = None,
    holdout_covariance_relative_tolerance: float | None = None,
    convergence_covariance_relative_tolerance: float | None = None,
    failure_policy: str = "record",
    unscented_alpha: float = 0.3,
    unscented_beta: float = 2.0,
    unscented_kappa: float = 0.0,
) -> NonlinearCovarianceComparison:
    """Compare local STM/UT forecasts with independent seeded MC references.

    ``holdout_seed`` is deliberately independent of ``seed``.  Holdout checks
    are descriptive unless explicit tolerances are supplied; no synthetic
    consistency result becomes a qualification claim automatically.
    """

    x0, p0 = _state(initial_state, "initial_state"), _covariance(initial_covariance, "initial_covariance")
    times = _times(times_s, model)
    counts = tuple(int(value) for value in sample_counts)
    if not counts or any(value < 2 for value in counts) or len(set(counts)) != len(counts):
        raise ValueError("sample_counts must contain unique values >= 2")
    if holdout_sample_count is not None and int(holdout_sample_count) < 2:
        raise ValueError("holdout_sample_count must be at least two")
    forecasts: dict[str, NonlinearCovarianceForecast] = {
        "stm": forecast_stm(model, x0, p0, times, failure_policy=failure_policy),
        "unscented": forecast_unscented(
            model,
            x0,
            p0,
            times,
            alpha=unscented_alpha,
            beta=unscented_beta,
            kappa=unscented_kappa,
            failure_policy=failure_policy,
        ),
    }
    mc_forecasts = []
    for index, count in enumerate(counts):
        # SeedSequence.spawn keeps each sample count independent, including
        # when the caller changes the order of the requested convergence grid.
        child = np.random.SeedSequence([int(seed), int(count), index])
        child_seed = int(child.generate_state(1, dtype=np.uint64)[0])
        forecast = forecast_monte_carlo(
            model,
            x0,
            p0,
            times,
            sample_count=count,
            seed=child_seed,
            failure_policy=failure_policy,
        )
        forecasts[f"monte_carlo_{count}"] = forecast
        mc_forecasts.append(forecast)
    reference_mc = mc_forecasts[-1]
    convergence: list[dict[str, Any]] = []
    for forecast in mc_forecasts:
        rows = tuple(_metric(forecast, reference_mc, index) for index in range(len(times)))
        terminal = rows[-1]
        record = {
            "sample_count": forecast.sample_count,
            "reference_sample_count": reference_mc.sample_count,
            "terminal": terminal,
            "per_epoch": rows,
            "status": "converged" if forecast is reference_mc or convergence_covariance_relative_tolerance is None or terminal["covariance_relative_frobenius"] <= float(convergence_covariance_relative_tolerance) else "not_converged",
        }
        convergence.append(record)
    holdout = None
    holdout_checks: dict[str, tuple[dict[str, Any], ...]] = {}
    if holdout_sample_count is not None:
        independent_seed = int(seed) + 1 if holdout_seed is None else int(holdout_seed)
        if independent_seed == int(seed):
            raise ValueError("holdout_seed must be independent from seed")
        holdout = forecast_monte_carlo(
            model,
            x0,
            p0,
            times,
            sample_count=int(holdout_sample_count),
            seed=independent_seed,
            failure_policy=failure_policy,
        )
        for name, forecast in forecasts.items():
            if name.startswith("monte_carlo_") and forecast is reference_mc:
                continue
            rows = []
            for index in range(len(times)):
                row = _metric(forecast, holdout, index)
                if holdout_mean_position_tolerance_km is None and holdout_covariance_relative_tolerance is None:
                    row["status"] = "descriptive"
                else:
                    row["status"] = "pass" if (
                        holdout_mean_position_tolerance_km is None or row["position_mean_error_km"] <= float(holdout_mean_position_tolerance_km)
                    ) and (
                        holdout_covariance_relative_tolerance is None or row["covariance_relative_frobenius"] <= float(holdout_covariance_relative_tolerance)
                    ) else "fail"
                rows.append(row)
            holdout_checks[name] = tuple(rows)
    metadata = _model_metadata(
        model,
        x0,
        seed=int(seed),
        sample_counts=list(counts),
        holdout_sample_count=None if holdout_sample_count is None else int(holdout_sample_count),
        holdout_seed=None if holdout is None else int(holdout.metadata.get("seed", -1)),
        failure_policy=failure_policy,
        holdout_evidence="independent_seeded_monte_carlo" if holdout is not None else "not_run",
    )
    return NonlinearCovarianceComparison(forecasts, tuple(convergence), holdout, holdout_checks, metadata)


def write_nonlinear_covariance_receipt(path: str | Path, comparison: NonlinearCovarianceComparison) -> Path:
    """Write a compact private receipt without serializing every MC sample."""

    target = Path(path).expanduser()
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(comparison.to_dict(include_samples=False), indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return target


__all__ = [
    "ForecastDynamics",
    "NonlinearCovarianceComparison",
    "NonlinearCovarianceForecast",
    "OELCR3BPForecastModel",
    "compare_nonlinear_covariance",
    "forecast_monte_carlo",
    "forecast_stm",
    "forecast_unscented",
    "write_nonlinear_covariance_receipt",
]
