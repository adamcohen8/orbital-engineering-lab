from __future__ import annotations

from dataclasses import dataclass
from threading import RLock

import numpy as np

from sim.core.interfaces import Estimator
from sim.core.models import Measurement, StateBelief
from sim.dynamics.orbit.accelerations import OrbitContext
from sim.dynamics.orbit.propagator import OrbitPropagator
from sim.estimation.covariance import validate_covariance
from sim.estimation.orbit_ekf import _condition_identity_measurement
from sim.numeric_backend import normalize_numeric_backend

rust_estimation_backend = None
_RUST_ESTIMATION_BACKEND_LOCK = RLock()


def _load_rust_estimation_backend():
    global rust_estimation_backend
    backend = rust_estimation_backend
    if backend is None:
        with _RUST_ESTIMATION_BACKEND_LOCK:
            backend = rust_estimation_backend
            if backend is None:
                from sim import rust_estimation_backend as loaded_backend

                backend = loaded_backend
                rust_estimation_backend = backend
    return backend


def _symmetric_sigma_points(state: np.ndarray, displacements: np.ndarray) -> np.ndarray:
    """Round each pair once on the coarser, outward side of the state."""
    magnitude = np.abs(state)
    steps = np.copysign((magnitude + np.abs(displacements)) - magnitude, displacements)
    points = np.empty((2 * state.size + 1, state.size))
    points[0] = state
    points[1::2] = state + steps
    points[2::2] = state - steps
    return points


def _recombine_sigma_points(points, wm, wc, noise, *, numeric_backend):
    # Keep the host boundary centered too. Earlier native builds sum the
    # input directly, so large signed weights lose small absolute shifts.
    offsets = points - points[0]
    if numeric_backend == "rust":
        mean_offset, covariance = _load_rust_estimation_backend().ukf_recombine(offsets, wm, wc, noise)
        return points[0] + mean_offset, covariance
    mean_offset = np.sum(wm[:, None] * offsets, axis=0)
    covariance = noise.copy()
    for weight, delta in zip(wc, offsets - mean_offset, strict=True):
        covariance += weight * np.outer(delta, delta)
    return points[0] + mean_offset, 0.5 * (covariance + covariance.T)


@dataclass
class OrbitUKFEstimator(Estimator):
    propagator: OrbitPropagator
    context: OrbitContext
    dt_s: float
    process_noise_diag: np.ndarray
    meas_noise_diag: np.ndarray
    alpha: float = 1e-3
    beta: float = 2.0
    kappa: float = 0.0
    numeric_backend: str = "rust"

    def __post_init__(self) -> None:
        if not np.isfinite(float(self.dt_s)) or float(self.dt_s) <= 0.0:
            raise ValueError("dt_s must be finite and positive.")
        if not np.isfinite(float(self.alpha)) or float(self.alpha) <= 0.0:
            raise ValueError("alpha must be finite and positive.")
        if not np.isfinite(float(self.beta)) or not np.isfinite(float(self.kappa)):
            raise ValueError("beta and kappa must be finite.")
        self.numeric_backend = normalize_numeric_backend(self.numeric_backend, error_message="numeric_backend must be 'python' or 'rust'.")
        if self.numeric_backend not in {"python", "rust"}:
            raise ValueError("numeric_backend must be 'python' or 'rust'.")
        for name in ("process_noise_diag", "meas_noise_diag"):
            values = np.asarray(getattr(self, name), dtype=float).reshape(-1)
            if values.size == 0 or np.any(~np.isfinite(values)) or np.any(values < 0.0):
                raise ValueError(f"{name} must contain finite, nonnegative values.")
            setattr(self, name, values)

    def update(self, belief: StateBelief, measurement: Measurement | None, t_s: float) -> StateBelief:
        output_t_s = float(t_s)
        belief_t_s = float(belief.last_update_t_s)
        if not np.isfinite(output_t_s) or not np.isfinite(belief_t_s) or output_t_s < belief_t_s:
            raise ValueError("output epoch must be finite and not precede the belief epoch.")
        state = np.asarray(belief.state, dtype=float).reshape(-1)
        covariance = np.asarray(belief.covariance, dtype=float)
        if state.size == 0 or np.any(~np.isfinite(state)):
            raise ValueError("belief state must contain finite values.")
        if covariance.shape != (state.size, state.size) or np.any(~np.isfinite(covariance)):
            raise ValueError("belief covariance must be a finite square matrix matching the state.")
        if not np.allclose(covariance, covariance.T, rtol=1.0e-10, atol=1.0e-14):
            raise ValueError("belief covariance must be symmetric.")
        try:
            validate_covariance(covariance, state.size, name="belief covariance")
        except ValueError as exc:
            raise ValueError("belief covariance must be positive semidefinite.") from exc
        if self.process_noise_diag.size != state.size or self.meas_noise_diag.size != state.size:
            raise ValueError("UKF noise vectors must match the belief-state dimension.")
        meas_t_s = output_t_s
        if measurement is not None:
            meas_t_s = float(measurement.t_s)
            if not np.isfinite(meas_t_s) or meas_t_s < belief_t_s or meas_t_s > output_t_s:
                raise ValueError("measurement epoch must lie within the belief-to-output interval.")
        x_pred, p_pred, _, _, _ = self._predict(
            state,
            covariance,
            from_t_s=float(belief.last_update_t_s),
            to_t_s=meas_t_s,
        )

        if measurement is None:
            if meas_t_s < output_t_s:
                x_pred, p_pred, _, _, _ = self._predict(x_pred, p_pred, from_t_s=meas_t_s, to_t_s=output_t_s)
            return StateBelief(state=x_pred, covariance=p_pred, last_update_t_s=output_t_s)
        z = np.asarray(measurement.vector, dtype=float).reshape(-1)
        if np.any(~np.isfinite(z)):
            raise ValueError("measurement vector must contain only finite values.")
        if z.size < x_pred.size:
            if meas_t_s < output_t_s:
                x_pred, p_pred, _, _, _ = self._predict(x_pred, p_pred, from_t_s=meas_t_s, to_t_s=output_t_s)
            return StateBelief(state=x_pred, covariance=p_pred, last_update_t_s=output_t_s)

        n = x_pred.size
        r = np.diag(self.meas_noise_diag)
        # Direct state observations admit the same exact Gaussian update
        # as the EKF, including when some coordinates have zero variance.
        x_upd, p_upd, _ = _condition_identity_measurement(
            x_pred, p_pred, z[:n], z[:n] - x_pred, p_pred + r,
            identity=np.eye(n), noise=r, numeric_backend=self.numeric_backend,
        )
        if meas_t_s < output_t_s:
            x_upd, p_upd, _, _, _ = self._predict(x_upd, p_upd, from_t_s=meas_t_s, to_t_s=output_t_s)
        return StateBelief(state=x_upd, covariance=p_upd, last_update_t_s=output_t_s)

    def _predict(
        self,
        state: np.ndarray,
        covariance: np.ndarray,
        *,
        from_t_s: float,
        to_t_s: float,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        n = np.asarray(state, dtype=float).reshape(-1).size
        lam = self.alpha**2 * (n + self.kappa) - n
        if not np.isfinite(lam) or n + lam <= 0.0:
            raise ValueError("UKF alpha/kappa parameters produce invalid sigma-point weights.")
        wm = np.full(2 * n + 1, 1.0 / (2.0 * (n + lam)))
        wc = wm.copy()
        wm[0] = lam / (n + lam)
        wc[0] = wm[0] + (1.0 - self.alpha**2 + self.beta)

        sigma = self._sigma_points(state, covariance, lam)
        dt_s = max(float(to_t_s) - float(from_t_s), 0.0)
        if dt_s == 0.0:
            # No flow or process noise. Recombining rounded sigma points
            # here would change uncertainty on each same-epoch observation.
            return state.copy(), covariance.copy(), sigma, wm, wc
        # If every point rounded back to a coordinate of the mean, the
        # transform would silently discard that coordinate's uncertainty.
        # Deterministic axes and exact same-epoch updates remain valid.
        if np.any((np.diag(covariance) > 0.0) & np.all(sigma == state, axis=0)):
            raise ValueError("UKF sigma points cannot resolve this covariance; increase alpha.")
        sigma_pred = None
        if self.numeric_backend == "rust":
            from sim.rust_relative_backend import try_orbit_trial_batch

            sigma_pred = try_orbit_trial_batch(self.propagator, sigma, [dt_s], self.context)
        if sigma_pred is None:
            sigma_pred = np.array(
                [
                    self.propagator.propagate(
                        x_eci=s,
                        dt_s=dt_s,
                        t_s=float(from_t_s),
                        command_accel_eci_km_s2=np.zeros(3),
                        env={},
                        ctx=self.context,
                    )
                    for s in sigma
                ]
            )

        q_scale = dt_s / self.dt_s if self.dt_s > 0.0 else 1.0
        process_covariance = np.diag(self.process_noise_diag) * max(q_scale, 0.0)
        mean, p_pred = _recombine_sigma_points(
            sigma_pred, wm, wc, process_covariance, numeric_backend=self.numeric_backend
        )
        return mean, p_pred, sigma_pred, wm, wc

    def _sigma_points(self, x: np.ndarray, p: np.ndarray, lam: float) -> np.ndarray:
        n = x.size
        # Resolve singular directions in normalized coordinates. Unpivoted
        # Cholesky can fail on a valid rank-deficient covariance, and adding
        # fixed jitter to the scaled matrix injects noise amplified by 1/(n+λ).
        scales = np.sqrt(np.diag(p))
        normalizer = np.where(scales > 0.0, scales, 1.0)
        normalized = p / np.outer(normalizer, normalizer)
        # Exact zero-variance rows can remain in the ordinary Cartesian
        # basis. Only correlated null directions need principal axes.
        fixed = scales == 0.0
        normalized[fixed, fixed] = 1.0
        values, axes = np.linalg.eigh(normalized)
        tolerance = n * np.finfo(float).eps * values[-1]
        singular = values[0] <= tolerance
        if singular:
            origin = np.zeros(n)
            covariance = np.diag(np.where(values > tolerance, values, 0.0))
        else:
            origin, covariance = x, p
        if self.numeric_backend == "rust":
            points, _wm, _wc = _load_rust_estimation_backend().ukf_sigma_points(
                origin,
                covariance,
                alpha=self.alpha,
                beta=self.beta,
                kappa=self.kappa,
            )
        else:
            scaled = (n + lam) * covariance
            if singular:
                root = np.sqrt(scaled)
            elif np.any(fixed):
                root = np.zeros_like(scaled)
                active = np.ix_(~fixed, ~fixed)
                root[active] = np.linalg.cholesky(scaled[active])
            else:
                root = np.linalg.cholesky(scaled)
            points = _symmetric_sigma_points(origin, root.T)
        if singular:
            return _symmetric_sigma_points(x, (points[1::2] @ axes.T) * scales)
        return points
