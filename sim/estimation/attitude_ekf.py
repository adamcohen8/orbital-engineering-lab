from __future__ import annotations

from dataclasses import dataclass, field
from threading import RLock

import numpy as np

from sim.acceleration.settings import acceleration_settings_from_mode
from sim.core.interfaces import Estimator
from sim.core.models import Measurement, StateBelief
from sim.estimation.covariance import validate_covariance
from sim.utils.quaternion import normalize_quaternion, omega_matrix

attitude_ekf_numerical_jacobian_kernel = None
attitude_ekf_propagate_state_kernel = None
_ESTIMATION_KERNEL_LOCK = RLock()
_SQRT_EPS = np.sqrt(np.finfo(float).eps)
_AXIS_PRODUCTS = np.array([omega_matrix(axis) for axis in np.eye(3)])
_ABOVE_DIAGONAL = np.triu_indices(7, k=1)


def _load_acceleration_kernels() -> None:
    global attitude_ekf_numerical_jacobian_kernel, attitude_ekf_propagate_state_kernel
    if attitude_ekf_propagate_state_kernel is not None:
        return
    with _ESTIMATION_KERNEL_LOCK:
        if attitude_ekf_propagate_state_kernel is not None:
            return
        from sim.acceleration.kernels.estimation import (
            attitude_ekf_numerical_jacobian_kernel as accelerated_jacobian,
        )
        from sim.acceleration.kernels.estimation import (
            attitude_ekf_propagate_state_kernel as accelerated_propagate,
        )

        attitude_ekf_numerical_jacobian_kernel = accelerated_jacobian
        attitude_ekf_propagate_state_kernel = accelerated_propagate


@dataclass
class AttitudeEKFEstimator(Estimator):
    dt_s: float
    inertia_kg_m2: np.ndarray
    process_noise_diag: np.ndarray
    meas_noise_diag: np.ndarray
    acceleration_mode: str = "off"
    numeric_backend: str = "rust"
    _acceleration_enabled_value: bool = field(default=False, init=False, repr=False)
    _q: np.ndarray = field(default_factory=lambda: np.zeros((7, 7)), init=False, repr=False)
    _r: np.ndarray = field(default_factory=lambda: np.zeros((7, 7)), init=False, repr=False)
    _i7: np.ndarray = field(default_factory=lambda: np.eye(7), init=False, repr=False)

    def __post_init__(self) -> None:
        self.numeric_backend = str(self.numeric_backend).strip().lower()
        if self.numeric_backend not in {"python", "rust"}:
            raise ValueError("numeric_backend must be 'python' or 'rust'.")
        if not np.isfinite(float(self.dt_s)) or float(self.dt_s) <= 0.0:
            raise ValueError("dt_s must be positive and finite.")
        self.inertia_kg_m2 = np.asarray(self.inertia_kg_m2, dtype=float).reshape(3, 3)
        self.process_noise_diag = np.asarray(self.process_noise_diag, dtype=float).reshape(7)
        self.meas_noise_diag = np.asarray(self.meas_noise_diag, dtype=float).reshape(7)
        if not np.all(np.isfinite(self.inertia_kg_m2)):
            raise ValueError("inertia_kg_m2 must contain finite values.")
        if not np.allclose(self.inertia_kg_m2, self.inertia_kg_m2.T, rtol=1.0e-12, atol=1.0e-12):
            raise ValueError("inertia_kg_m2 must be symmetric.")
        if np.min(np.linalg.eigvalsh(self.inertia_kg_m2)) <= 0.0:
            raise ValueError("inertia_kg_m2 must be positive definite.")
        for name, values in (("process_noise_diag", self.process_noise_diag), ("meas_noise_diag", self.meas_noise_diag)):
            if not np.all(np.isfinite(values)) or np.any(values < 0.0):
                raise ValueError(f"{name} must contain seven finite nonnegative values.")
        if self.numeric_backend == "rust":
            from sim.rust_attitude_ekf_backend import _factory

            _factory()
        self._q = np.diag(self.process_noise_diag)
        self._r = np.diag(self.meas_noise_diag)
        self._acceleration_enabled_value = bool(acceleration_settings_from_mode(self.acceleration_mode).enabled)
        if self._acceleration_enabled_value and self.numeric_backend == "python":
            _load_acceleration_kernels()

    def _acceleration_enabled(self) -> bool:
        return self._acceleration_enabled_value

    def update(self, belief: StateBelief, measurement: Measurement | None, t_s: float) -> StateBelief:
        output_t_s = float(t_s)
        belief_t_s = float(belief.last_update_t_s)
        if not np.isfinite(output_t_s) or not np.isfinite(belief_t_s) or output_t_s < belief_t_s:
            raise ValueError("output epoch must be finite and not precede the belief epoch.")
        meas_t_s = output_t_s
        if measurement is not None:
            meas_t_s = float(measurement.t_s)
            if not np.isfinite(meas_t_s) or meas_t_s < belief_t_s or meas_t_s > output_t_s:
                raise ValueError("measurement epoch must lie within the belief-to-output interval.")

        belief_covariance = validate_covariance(belief.covariance, 7, name="belief covariance")
        z = None if measurement is None else np.asarray(measurement.vector, dtype=float).reshape(-1)
        if z is None or z.size < 7:
            x_pred, p_pred = self._predict(
                belief.state, belief_covariance, from_t_s=belief_t_s, to_t_s=meas_t_s,
            )
            if meas_t_s < output_t_s:
                x_pred, p_pred = self._predict(x_pred, p_pred, from_t_s=meas_t_s, to_t_s=output_t_s)
            return StateBelief(state=x_pred, covariance=p_pred, last_update_t_s=output_t_s)

        elapsed_s = meas_t_s - belief_t_s
        state = np.asarray(belief.state, dtype=float).reshape(7)
        norm_sq = state[:4] @ state[:4]
        tangent = (
            self._r[0, 0] > 0.0
            and np.finfo(float).tiny <= norm_sq < np.inf
            and (self._r.diagonal()[:4] == self._r[0, 0]).all()
            and (elapsed_s == 0.0 or (self._q.diagonal()[:4] == self._q[0, 0]).all())
        )
        if tangent:
            x_pred = self._propagate_state(state, dt_s=elapsed_s)
        else:
            x_pred, p_pred, transition = self._predict_with_transition(
                belief.state, belief_covariance, from_t_s=belief_t_s, to_t_s=meas_t_s,
            )
        z = z[:7].copy()
        if not np.all(np.isfinite(z)):
            raise ValueError("attitude measurement vector must contain finite values.")
        z[:4] = normalize_quaternion(z[:4])
        if np.dot(z[:4], x_pred[:4]) < 0.0:
            z[:4] *= -1.0

        if not tangent and not np.any(self._r[:4]):
            # A noiseless quaternion fixes attitude. Its radial component is
            # redundant, and including it can corrupt even a successful solve
            # when the three rate measurements have nonzero noise.
            x_upd, p_upd = z.copy(), np.zeros_like(p_pred)
            if np.any(self._r[4:]):
                # Use the analytic derivative in tangent coordinates.
                # Keep the selected predictor's original transition at the
                # quaternion normalization fallback and extreme input scales.
                if np.finfo(float).tiny <= norm_sq < np.inf:
                    transition = self._constraint_transition(state, elapsed_s)
                    p_pred = transition @ belief_covariance @ transition.T + self._q * (elapsed_s / self.dt_s)
                indices, rates, covariance = self._condition_noisy_rates(
                    x_pred, p_pred, z, transition, belief_covariance, elapsed_s,
                )
                x_upd[indices] = rates
                p_upd[np.ix_(indices, indices)] = covariance
            if meas_t_s < output_t_s:
                x_upd, p_upd = self._predict(x_upd, p_upd, from_t_s=meas_t_s, to_t_s=output_t_s)
            return StateBelief(state=x_upd, covariance=p_upd, last_update_t_s=output_t_s)

        if tangent:
            x_upd, p_upd = self._condition_tangent(state, belief_covariance, x_pred, z, elapsed_s)
            x_upd[:4] = normalize_quaternion(x_upd[:4])
            if meas_t_s < output_t_s:
                x_upd, p_upd = self._predict(x_upd, p_upd, from_t_s=meas_t_s, to_t_s=output_t_s)
            return StateBelief(state=x_upd, covariance=p_upd, last_update_t_s=output_t_s)

        y = z - x_pred
        s = p_pred + self._r
        hp_t = p_pred
        try:
            k = np.linalg.solve(s.T, hp_t.T).T
        except np.linalg.LinAlgError:
            # Exact channels can make S singular. Preserve independent
            # small-variance axes with the shared scaled identity update.
            from sim.estimation.orbit_ekf import _condition_identity_measurement

            x_upd, p_upd, _ = _condition_identity_measurement(
                x_pred, p_pred, z, y, s, identity=self._i7, noise=self._r, numeric_backend=self.numeric_backend
            )
        else:
            x_upd = x_pred + k @ y
            i_kh = self._i7 - k
            p_upd = i_kh @ p_pred @ i_kh.T + k @ self._r @ k.T
            p_upd = 0.5 * (p_upd + p_upd.T)
        x_upd[:4] = normalize_quaternion(x_upd[:4])
        if meas_t_s < output_t_s:
            x_upd, p_upd = self._predict(x_upd, p_upd, from_t_s=meas_t_s, to_t_s=output_t_s)
        return StateBelief(state=x_upd, covariance=p_upd, last_update_t_s=output_t_s)

    def _condition_tangent(
        self,
        state: np.ndarray,
        covariance: np.ndarray,
        predicted: np.ndarray,
        measurement: np.ndarray,
        elapsed_s: float,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Condition independent radial and tangent observations in their own coordinates."""
        # The normalized Euler derivative has no radial component. With
        # isotropic quaternion noise, only the independent process term
        # contributes to the radial prior.
        project = self._tangent_rows(predicted)
        transition = self._constraint_transition(state, elapsed_s)
        residual = project @ (measurement - predicted)
        # Marginalize the independent process increments into the
        # observation noise. Restore their conditional moments below.
        process = self._q.diagonal()[1:] * (elapsed_s / self.dt_s)
        observed = self._r.diagonal()[1:]
        variance = observed + process
        _, design, pivots = self._projected_root(project, transition, covariance, elapsed_s=None)
        prior = design @ design.T
        # With positive, resolvable diagonal noise the small Joseph
        # update avoids a QR solve. Both paths use the same
        # analytic derivative, including at the resolution boundary.
        largest = max(max(covariance.diagonal()), max(prior.diagonal()))
        if design.shape[1] == 7 and min(variance) > _SQRT_EPS * largest:
            gain = np.linalg.solve((prior + np.diag(variance)).T, prior.T).T
            increment = gain @ residual
            remaining = np.eye(6) - gain
            post = remaining @ prior @ remaining.T + (gain * variance) @ gain.T
        else:
            increment, post = self._condition_projected_root(design, residual, variance, pivots)

        if process.any():
            # For each independent increment v and measurement noise n,
            # E[v | v+n] = Q/(Q+R) * (v+n). A zero sum is an exact row.
            active = variance > 0.
            gain = np.divide(process, variance, out=np.zeros(6), where=active)
            retain = np.divide(observed, variance, out=np.ones(6), where=active)
            increment = retain * increment + gain * residual
            post = retain[:, None] * post * retain + np.diag(gain * observed)
        state_update = predicted + project.T @ increment
        covariance_update = project.T @ (0.5 * (post + post.T)) @ project
        radial_prior = self._q[0, 0] * (elapsed_s / self.dt_s)
        if radial_prior:
            q = predicted[:4]
            gain = radial_prior / (radial_prior + self._r[0, 0])
            state_update[:4] += gain * (q @ (measurement[:4] - q)) * q
            covariance_update[:4, :4] += (gain * self._r[0, 0]) * np.outer(q, q)
        return state_update, covariance_update

    def _condition_projected_root(
        self, design: np.ndarray, residual: np.ndarray, variance: np.ndarray, pivots: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        from sim.estimation.arc_calibration import calibrate_arc

        exact = variance == 0.0
        increment = np.zeros(6)
        if np.any(exact) and design.shape[1]:
            # Keep independent columns outside the numerical null-space solve.
            constrained = np.any(design[exact] != 0., axis=0)
            if np.any(constrained):
                coupled = design[:, constrained]
                increment, free = self._condition_exact_rows(coupled[exact], residual[exact], coupled)
                # Factoring a singular prior perturbs even identical rows
                # at the precision of their original norms. Remove only
                # unresolved rows before conditioning on tiny variances.
                scale = np.linalg.norm(coupled, axis=1)
                coupled_pivot = np.min(pivots[constrained])
                bound = max(coupled.shape) * np.finfo(float).eps * scale / coupled_pivot
                free[np.linalg.norm(free, axis=1) <= bound] = 0.
                design = np.column_stack((free, design[:, ~constrained]))
                pivots = np.r_[np.full(free.shape[1], coupled_pivot), pivots[~constrained]]
            # The free subspace cannot move a constrained rate.
            design[exact] = 0.
        active = np.any(design, axis=0)
        design = design[:, active]
        dim = design.shape[1]
        if dim:
            # Fit unit-variance prior coordinates by QR. Positive noise
            # remains informative even when a diagonal sum rounds it away.
            fit = design[~exact]
            innovation = (residual - increment)[~exact]
            sigma = np.sqrt(variance[~exact])
            # Isotropic orientation noise permits an orthogonal rotation.
            # Remove unsupported tangent residuals before whitening, so
            # tiny variances cannot amplify noise in a singular prior.
            tangent = fit[:3]
            # Weight each column by its own pivot for the rank decision.
            # A small pivot in an unrelated block must not reduce the
            # resolution of an independent rate. Fit in physical units.
            weighted = tangent * pivots[active]
            scale = np.linalg.norm(weighted, axis=1)
            scale[scale == 0.] = 1.
            singular = np.linalg.svd(weighted / scale[:, None], compute_uv=False)
            cutoff = max(tangent.shape) * np.finfo(float).eps * singular[0]
            rank = int(np.count_nonzero(singular > cutoff))
            if rank < 3:
                left, singular, right = np.linalg.svd(tangent, full_matrices=False)
                fit = np.vstack((singular[:rank, None] * right[:rank], fit[3:]))
                innovation = np.r_[left[:, :rank].T @ innovation[:3], innovation[3:]]
                sigma = sigma[3 - rank:]
            if fit.shape[0]:
                zeros = np.zeros(dim)
                update = calibrate_arc(
                    [f"prior_{i}" for i in range(dim)], zeros, zeros, np.eye(dim),
                    innovation, np.zeros_like(innovation), fit, sigma=sigma,
                )
                increment += design @ update.values
                design = design @ update.root
        return increment, design @ design.T

    def _tangent_rows(self, predicted: np.ndarray) -> np.ndarray:
        project = self._i7[1:].copy()
        project[:3, :4] = _AXIS_PRODUCTS @ predicted[:4]
        return project

    @staticmethod
    def _condition_exact_rows(
        fixed: np.ndarray, residual: np.ndarray, target: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return the constrained shift and the remaining uncertainty in target coordinates."""
        # Rank is dimensionless. A tiny exact gyro row can determine
        # an ordinary noisy rate through the prior correlations.
        scale = np.max(np.abs(fixed), axis=1)
        active = scale > 0.0
        scale[~active] = 1.0
        left, singular, right = np.linalg.svd(fixed / scale[:, None])
        cutoff = np.finfo(float).eps * max(fixed.shape) * singular[0]
        rank = int(np.count_nonzero(singular > cutoff))
        if 0 < rank < np.count_nonzero(active):
            # Preserve the original least-squares metric across redundant
            # exact rows, which can disagree. Downweighting a strong row
            # can make a weak component dominate the rate estimate.
            # Left null vectors identify rows involved in dependencies.
            # Keep independent rows scaled and retain the resolved rank.
            dependent = active & (np.linalg.norm(left[:, rank:], axis=1) > cutoff)
            common = scale.copy()
            common[dependent] = np.max(scale[dependent])
            u, s, vt = np.linalg.svd(fixed / common[:, None])
            if s[rank - 1] > np.finfo(float).eps * max(fixed.shape) * s[0]:
                scale, left, singular, right = common, u, s, vt
        residual = residual / scale
        residual[~active] = 0.0
        fitted = (left[:, :rank].T @ residual) / singular[:rank]
        return (target @ right[:rank].T) @ fitted, target @ right[rank:].T

    @staticmethod
    def _prior_root(belief_covariance: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        from scipy.linalg.lapack import dpstrf

        # Factor the validated prior in correlation units. Pivoted
        # Cholesky preserves identical rows even when another component
        # is strongly correlated with them. Eigenvector roundoff in
        # those rows can otherwise become information after whitening.
        diagonal = belief_covariance.diagonal()
        scale = np.sqrt(diagonal)
        # A positive diagonal prior has an identity correlation matrix.
        # Its Cholesky pivots are one, in the original coordinate order.
        if np.count_nonzero(belief_covariance) == 7 and diagonal.min() >= np.finfo(float).tiny:
            return np.diag(scale), np.ones(7)
        scale[scale == 0.] = 1.
        corr = belief_covariance / np.outer(scale, scale)
        # sqrt(v) squared need not round back to v. Restore unit
        # correlations within that normalization error, before pivoting.
        corr = 0.5 * (corr + corr.T)
        unit = np.abs(np.abs(corr) - 1.) <= 2. * np.finfo(float).eps
        corr[unit] = np.sign(corr[unit])
        factor, pivots, rank, info = dpstrf(corr, lower=True)
        if info < 0:
            raise np.linalg.LinAlgError("Attitude prior factorization failed.")
        prior = np.empty((7, rank))
        factor[_ABOVE_DIAGONAL] = 0.
        prior[pivots - 1] = factor[:, :rank]
        prior *= scale[:, None]
        return prior, factor.diagonal()[:rank]

    def _projected_root(
        self, rows: np.ndarray, transition: np.ndarray, belief_covariance: np.ndarray, elapsed_s: float | None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        prior, pivots = self._prior_root(belief_covariance)
        root = transition @ prior
        magnitudes = np.abs(transition) @ np.abs(prior)
        if elapsed_s is not None:
            diagonal = np.sqrt(self._q.diagonal() * (elapsed_s / self.dt_s))
            process = np.diag(diagonal)[:, diagonal > 0.]
            root = np.column_stack((root, process))
            magnitudes = np.column_stack((magnitudes, process))
        fixed = rows @ root
        # Cancellation in projected rows must not turn arithmetic
        # roundoff into an observation. Bound each dot product before
        # summation, keeping tiny independent prior and process terms.
        bound = np.abs(rows) @ magnitudes
        fixed[np.abs(fixed) <= (2 * transition.shape[0] * np.finfo(float).eps) * bound] = 0.0
        # A Cholesky column divides by its diagonal pivot. Account for
        # that amplification when assessing the projected root, in
        # correlation units so small independent variances survive.
        return root, fixed, pivots

    def _constraint_transition(self, state: np.ndarray, elapsed_s: float) -> np.ndarray:
        """Euler derivative modulo the radial quaternion row, for tangent constraints only."""
        if self.numeric_backend == "rust":
            from sim.rust_attitude_ekf_backend import constraint_transition

            return constraint_transition(state, self.inertia_kg_m2, elapsed_s)

        q, w = state[:4], state[4:]
        h = 0.5 * elapsed_s
        scale = np.sqrt(1.0 + (h * w) @ (h * w))
        norm = np.linalg.norm(q)
        transition = self._i7.copy()
        transition[:4, :4] = (np.eye(4) + omega_matrix(h * w)) / scale / norm
        momentum = self.inertia_kg_m2 @ w
        for j, axis in enumerate(np.eye(3)):
            transition[:4, 4 + j] = (omega_matrix(axis) @ (q / norm)) * (h / scale)
            rhs = -(np.cross(axis, momentum) + np.cross(w, self.inertia_kg_m2[:, j]))
            transition[4:, 4 + j] += elapsed_s * np.linalg.solve(self.inertia_kg_m2, rhs)
        return transition

    def _condition_noisy_rates(
        self,
        x_pred: np.ndarray,
        p_pred: np.ndarray,
        z: np.ndarray,
        transition: np.ndarray,
        belief_covariance: np.ndarray,
        elapsed_s: float,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Condition gyro channels given an exact unit-quaternion observation."""
        from sim.estimation.arc_calibration import calibrate_arc

        # The three body-axis products span the predicted quaternion's
        # tangent plane. Include any exact gyro axes with those rows.
        project = self._tangent_rows(x_pred)
        exact = np.diag(self._r)[1:] == 0.0
        indices = np.flatnonzero(~exact) + 1
        rate_mean = x_pred[indices].copy()
        rate_cov = p_pred[np.ix_(indices, indices)]
        if np.any(project[exact] @ p_pred[:, indices]):
            # Apply the exact rows to the prior square root before
            # adding gyro noise. The null space holds the remaining
            # rate uncertainty and can have dimension zero.
            rows = project[exact]
            root, fixed, _ = self._projected_root(rows, transition, belief_covariance, elapsed_s)
            shift, free = self._condition_exact_rows(fixed, rows @ (z - x_pred), root[indices])
            rate_mean += shift
            rate_cov = free @ free.T
        # The independent gyro sigmas are strictly positive. QR
        # conditioning preserves small noise in correlated rates.
        updated = calibrate_arc(
            [f"rate_{index}" for index in indices], rate_mean, rate_mean, rate_cov,
            z[indices], rate_mean, np.eye(indices.size), sigma=np.sqrt(np.diag(self._r)[indices]),
        )
        return indices, updated.values, updated.covariance

    def _predict(
        self,
        x_prev: np.ndarray,
        p_prev: np.ndarray,
        *,
        from_t_s: float,
        to_t_s: float,
    ) -> tuple[np.ndarray, np.ndarray]:
        x, p, _ = self._predict_with_transition(x_prev, p_prev, from_t_s=from_t_s, to_t_s=to_t_s)
        return x, p

    def _predict_with_transition(
        self,
        x_prev: np.ndarray,
        p_prev: np.ndarray,
        *,
        from_t_s: float,
        to_t_s: float,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        dt_s = max(float(to_t_s) - float(from_t_s), 0.0)
        if self.numeric_backend == "rust":
            from sim.rust_attitude_ekf_backend import predict

            x_pred, f = predict(x_prev, self.inertia_kg_m2, dt_s)
        else:
            x_pred = self._propagate_state(x_prev, dt_s=dt_s)
            f = self._numerical_jacobian(x_prev, base=x_pred, dt_s=dt_s)
        q_scale = dt_s / self.dt_s if self.dt_s > 0.0 else 1.0
        p_pred = f @ p_prev @ f.T + self._q * max(q_scale, 0.0)
        return x_pred, p_pred, f

    def _propagate_state(self, x: np.ndarray, *, dt_s: float | None = None) -> np.ndarray:
        step_dt_s = self.dt_s if dt_s is None else float(dt_s)
        if self.numeric_backend == "rust":
            from sim.rust_attitude_ekf_backend import propagate

            return propagate(x, self.inertia_kg_m2, step_dt_s)
        if self._acceleration_enabled():
            _load_acceleration_kernels()
            return attitude_ekf_propagate_state_kernel(
                np.asarray(x, dtype=float).reshape(7),
                step_dt_s,
                np.asarray(self.inertia_kg_m2, dtype=float).reshape(3, 3),
            )
        q = normalize_quaternion(x[:4])
        w = x[4:7]

        q_dot = 0.5 * (omega_matrix(w) @ q)
        q_next = normalize_quaternion(q + step_dt_s * q_dot)

        iw = self.inertia_kg_m2 @ w
        w_dot = np.linalg.solve(self.inertia_kg_m2, -np.cross(w, iw))
        w_next = w + step_dt_s * w_dot
        return np.hstack((q_next, w_next))

    def _numerical_jacobian(
        self,
        x: np.ndarray,
        *,
        base: np.ndarray | None = None,
        dt_s: float | None = None,
    ) -> np.ndarray:
        step_dt_s = self.dt_s if dt_s is None else float(dt_s)
        if self.numeric_backend == "rust":
            from sim.rust_attitude_ekf_backend import predict

            return predict(x, self.inertia_kg_m2, step_dt_s, base=base)[1]
        eps = 1e-6
        base_eval = base
        if base_eval is None:
            base_eval = self._propagate_state(x, dt_s=step_dt_s)
        if self._acceleration_enabled():
            _load_acceleration_kernels()
            return attitude_ekf_numerical_jacobian_kernel(
                np.asarray(x, dtype=float).reshape(7),
                np.asarray(base_eval, dtype=float).reshape(7),
                step_dt_s,
                np.asarray(self.inertia_kg_m2, dtype=float).reshape(3, 3),
            )
        j = np.zeros((7, 7))
        for i in range(7):
            xp = np.asarray(x, dtype=float).reshape(7).copy()
            xp[i] += eps
            yp = self._propagate_state(xp, dt_s=step_dt_s)
            j[:, i] = (yp - base_eval) / eps
        return j
