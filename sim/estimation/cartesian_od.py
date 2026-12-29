"""Standalone Cartesian observation profile. All residuals use native coordinates."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.sparse import block_diag

from sim.dynamics.orbit.propagator import OrbitPropagator

from .batch_least_squares import solve_batch_least_squares
from .covariance import validate_covariance
from .od_dynamics import STEPS, CartesianEstimate, EarthONP, ODTransition, _can_resume_earth_steps
from .parameters import EstimatedParameter, ParameterSet
from .sequential_od import SequentialODConfig, SequentialProcessNoise, _rts_smooth, _sigma_prediction, joseph_update


@dataclass(frozen=True)
class ODLayout:
    """Ordered spacecraft and constant shared scalars, including consider terms."""

    spacecraft: tuple[str, ...]
    shared: tuple[str, ...] = ()

    def __post_init__(self):
        names = self.spacecraft + self.shared
        if (
            not self.spacecraft
            or any(not isinstance(s, str) or not s.strip() for s in names)
            or len(set(names)) != len(names)
        ):
            raise ValueError("Unique nonempty OD block names required")

    def block(self, name):
        if name in self.spacecraft:
            i = self.spacecraft.index(name) * 6
            return slice(i, i + 6)
        i = len(self.spacecraft) * 6 + self.shared.index(name)
        return slice(i, i + 1)

    def transition(self, transitions):
        if set(transitions) != set(self.spacecraft):
            raise ValueError("Supply all spacecraft transitions")
        rows = [transitions[key] for key in self.spacecraft]
        if len({(row.start, row.end) for row in rows}) != 1:
            raise ValueError("Joint prediction requires common frames and epochs")
        matrix = block_diag([row.stm for row in rows] + [np.eye(len(self.shared))], format="lil")
        if _assign_shared_columns(self, matrix, transitions, rows):
            return matrix.tocsr()
        for key, row in transitions.items():
            for name, column in row.partials.items():
                if name not in self.shared:
                    raise ValueError("Missing shared parameter")
                matrix[self.block(key), self.block(name)] = column[:, None]
        return matrix.tocsr()

    def predict_covariance(self, transitions, covariance, noise):
        phi = self.transition(transitions)
        p, q = (validate_covariance(x, phi.shape[0]) for x in (covariance, noise))
        return validate_covariance(phi @ p @ phi.T + q, len(p))


_LAYOUT_BLOCK = ODLayout.block


def _assign_shared_columns(layout, matrix, transitions, rows):
    """Batch disjoint, ordinary six-vector assignments on the same LIL matrix."""
    if (
        type(layout) is not ODLayout or ODLayout.block is not _LAYOUT_BLOCK or "block" in vars(layout)
        or type(transitions) is not dict
        or type(layout.spacecraft) is not tuple or type(layout.shared) is not tuple or not layout.shared
        or any(type(key) is not str for key in (*layout.spacecraft, *layout.shared, *transitions))
    ):
        return False
    # Retain slice assignment, coercion, and error order for custom adapters,
    # broadcast columns, and nonstandard matrix shapes or dtypes.
    shared = {name: 6 * len(rows) + j for j, name in enumerate(layout.shared)}
    starts, columns, values = [], [], []
    for i, row in enumerate(rows):
        if (type(row) is not ODTransition or type(row.stm) is not np.ndarray
                or row.stm.shape != (6, 6) or row.stm.dtype != float
                or type(getattr(row, "partials", None)) is not dict):
            return False
        for name, column in row.partials.items():
            if (type(name) is not str or name not in shared or type(column) is not np.ndarray
                    or column.shape != (6,) or column.dtype != float):
                return False
            starts.append(i * 6)
            columns.append(shared[name])
            values.append(column)
    if values:
        indices = np.asarray(starts)[:, None] + np.arange(6)
        matrix[indices, np.asarray(columns)[:, None]] = np.asarray(values)
    return True


def _inputs(model, initial, observations):
    initial = model.native(initial)
    model._check(initial.state)
    rows = [model.native(row) for row in observations]
    if not rows:
        raise ValueError("Cartesian observations required")
    previous = initial.frame.elapsed_s
    for row in rows:
        if row.frame.elapsed_s < previous:
            raise ValueError("Cartesian observations must be chronological")
        previous = row.frame.elapsed_s
    for row in [initial, *rows]:
        try:
            np.linalg.cholesky(row.covariance)
        except np.linalg.LinAlgError as exc:
            raise ValueError("Positive definite prior and observation covariances required") from exc
    return initial, rows


_ORBIT_STEP = OrbitPropagator.propagate
_ORBIT_IMPL = OrbitPropagator._propagate


def _earth_grid_rows(model, start, rows):
    """Mark exact restart epochs, or return None for custom dynamics."""
    if type(model) is not EarthONP or type(model.engine) is not OrbitPropagator:
        return None
    engine = model.engine
    if engine.model != "two_body" or engine.integrator != "rk4" or engine.plugins:
        return None
    if OrbitPropagator.propagate is not _ORBIT_STEP or OrbitPropagator._propagate is not _ORBIT_IMPL:
        return None
    if {"propagate", "_check", "_time", "_advance", "_propagate_checked", "_fit_predictor"} & vars(model).keys():
        return None
    if {"propagate", "_propagate"} & vars(engine).keys():
        return None

    # The elapsed step additions and endpoint subtractions must all be
    # exact. In the common binary tick unit, require every tick count to
    # fit the float mantissa. A modulo test alone can admit drifting grids.
    step = model.step_s
    ticks = max(start.as_integer_ratio()[1], step.as_integer_ratio()[1])
    limit = 2**53 // ticks
    return tuple(
        end <= limit and end.as_integer_ratio()[1] <= ticks and (end - start) % step == 0
        for end in (row.frame.elapsed_s for row in rows)
    )


def fit_cartesian(model, initial, observations):
    """Return the posterior at the prior epoch and the native solver evidence."""
    prior, rows = _inputs(model, initial, observations)
    scale = np.sqrt(np.diag(prior.covariance))
    params = ParameterSet(
        [EstimatedParameter(k, 0.0, v) for k, v in zip(("x", "y", "z", "vx", "vy", "vz"), scale, strict=True)]
    )
    factors = [np.linalg.cholesky(row.covariance) for row in rows]

    start = prior.frame.elapsed_s
    grid_rows = _earth_grid_rows(model, start, rows)
    resume = grid_rows is not None and not all(grid_rows) and _can_resume_earth_steps()
    if grid_rows is None:
        grid_rows = (False,) * len(rows)

    def residual(delta):
        # Keep the public propagation schedule for aligned grids and hooks.
        predict = model._fit_predictor(prior.state + delta, start) if resume else None
        checkpoint, epoch = None, start
        values = []
        for row, factor, on_grid in zip(rows, factors, grid_rows, strict=True):
            end = row.frame.elapsed_s
            if predict is not None:
                predicted = predict(end)
            elif on_grid and checkpoint is not None:
                predicted = model.propagate(checkpoint, epoch, end)
            else:
                predicted = model.propagate(prior.state + delta, start, end)
            if on_grid:
                checkpoint, epoch = predicted, end
            values.append(np.linalg.solve(factor, predicted - row.state))
        return np.concatenate(values)

    result = solve_batch_least_squares(
        params,
        residual,
        prior_mean_native=np.zeros(6),
        prior_covariance_native=prior.covariance,
        jacobian_step_native=STEPS,
        covariance_scale_policy="absolute",
    )
    if not result.success or result.covariance_native is None:
        raise ValueError(f"Unusable Cartesian fit: {result.message}")
    return CartesianEstimate(prior.frame, model._check(prior.state + result.x_native), result.covariance_native), result


@dataclass(frozen=True)
class CartesianHistory:
    filtered: tuple[CartesianEstimate, ...]
    smoothed: tuple[CartesianEstimate, ...]
    innovations: tuple[np.ndarray, ...]


def filter_cartesian(model, initial, observations, *, estimator="ekf", process_noise=None):
    """Native discrete additive Q per update. The first history row is the prior."""
    prior, rows = _inputs(model, initial, observations)
    if estimator not in ("ekf", "ukf"):
        raise ValueError("Expected ekf or ukf")
    noise = SequentialProcessNoise(spectral_density=(0.0,) * 3) if process_noise is None else process_noise
    cfg = SequentialODConfig(
        estimator=estimator, process_noise=noise, ukf_alpha=1.0, covariance_eigenvalue_floor=np.finfo(float).tiny
    )
    filtered = [prior]
    innovations = []
    records = [dict(filtered_state=prior.state, filtered_covariance=prior.covariance)]
    for row in rows:
        previous = filtered[-1]
        start, end = previous.frame.elapsed_s, row.frame.elapsed_s
        dt = end - start
        x, p = previous.state, previous.covariance
        if estimator == "ekf":
            step = model.transition(x, start, end)
            predicted, phi = step.state, step.stm
            cross = p @ phi.T
            covariance = phi @ cross + noise.covariance(dt)
        else:
            predicted, covariance, bundle = _sigma_prediction(
                x,
                p,
                dt,
                cfg,
                lambda points, start=start, end=end: np.array([model.propagate(a, start, end) for a in points]),
            )
            cross = bundle["cross_covariance"]
            phi = np.linalg.solve(p, cross).T
        innovation = row.state - predicted
        updated, posterior = joseph_update(predicted, covariance, innovation, np.eye(6), row.covariance)
        filtered.append(CartesianEstimate(row.frame, model._check(updated), posterior))
        innovations.append(innovation)
        records.append(
            dict(
                filtered_state=updated,
                filtered_covariance=posterior,
                predicted_state=predicted,
                predicted_covariance=covariance,
                transition_from_previous=phi,
                smoother_cross_covariance_from_previous=cross,
            )
        )
    xs, ps = _rts_smooth(records, 0.0, numeric_backend=getattr(getattr(model, "engine", None), "numeric_backend", None))
    smooth = tuple(CartesianEstimate(row.frame, model._check(x), p) for row, x, p in zip(filtered, xs, ps, strict=True))
    return CartesianHistory(tuple(filtered), smooth, tuple(innovations))
