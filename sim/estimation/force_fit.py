"""Bounded force fits on a fixed initial state, with an unknown constant x offset."""

from __future__ import annotations

from functools import lru_cache

import numpy as np
from scipy.linalg import solve_triangular
from scipy.optimize import least_squares

from .orbit_od_parameters import EFFECTIVE_FORCES as FORCES
from .orbit_od_parameters import build_property_parameter_set
from .physical_profiles import _summary
from .weighting import prepare_covariance_whitener


class ForceFit:
    """Evaluate every trial with ONP. Eliminate the linear measurement offset exactly."""

    def __init__(self, arc, observations, covariance, bounds, limit):
        self.arc = arc
        self.y = np.asarray(observations, dtype=float).reshape(-1)
        self.factor = prepare_covariance_whitener(covariance, dimension=len(self.y))
        self.parameters = build_property_parameter_set(bounds)
        self.bounds = np.column_stack([self.parameters.lower_native(), self.parameters.upper_native()])
        self.span = self.parameters.scales()
        self.limit = limit
        self.offset = np.zeros_like(self.y)
        self.offset[::6] = 1.0
        self.axis = self.whiten(self.offset)
        # Local to this fit. A changed arc never shares trajectory samples.
        self.predict = lru_cache(maxsize=256)(lambda drag, srp: arc.predict(drag, srp).reshape(-1))

    def whiten(self, x):
        return solve_triangular(self.factor, x, lower=True)

    def residual(self, forces):
        raw = self.whiten(self.y - self.predict(*forces))
        bias = float(np.clip((raw @ self.axis) / (self.axis @ self.axis), *self.bounds[2]))
        return raw - bias * self.axis, bias

    def solve(self, initial, *, fixed=None, prior=None):
        free = [i for i in (0, 1) if i != fixed]
        lo, hi = self.bounds[free].T

        def reconstruct(x):
            values = initial.copy()
            values[free] = x
            return values

        def objective(x):
            values = reconstruct(x)
            r, _ = self.residual(values)
            if not prior:
                return r
            penalties = [(values[i] - prior[k][0]) / prior[k][1] for i, k in enumerate(FORCES) if k in prior]
            return np.r_[r, penalties]

        fit = least_squares(
            objective,
            initial[free],
            bounds=(lo, hi),
            x_scale=hi - lo,
            diff_step=1e-4,
            xtol=1e-7,
            ftol=1e-8,
            max_nfev=self.limit,
        )
        values = reconstruct(fit.x)
        r, bias = self.residual(values)
        return dict(
            values=[*values.tolist(), bias],
            chi2=float(r @ r),
            objective=float(fit.fun @ fit.fun),
            converged=bool(fit.success),
            evaluations=int(fit.nfev),
        )

    def multistart(self):
        lo = self.bounds[:2, 0]
        trials = [self.solve(lo + self.span[:2] * f) for f in (0.5, 0.15, 0.85)]
        return sorted(trials, key=lambda t: t["chi2"])

    def derivatives(self, best):
        """Check physical-unit partials at two spacings, confined to the declared box."""
        center = np.array(best["values"][:2])
        estimates = []
        for fraction in (1e-3, 5e-4):
            columns = []
            for i in range(2):
                plus, minus = center.copy(), center.copy()
                plus[i] = min(self.bounds[i, 1], center[i] + fraction * self.span[i])
                minus[i] = max(self.bounds[i, 0], center[i] - fraction * self.span[i])
                columns.append((self.predict(*plus) - self.predict(*minus)) / (plus[i] - minus[i]))
            estimates.append(np.column_stack([*columns, self.offset]))
        coarse, fine = map(self.whiten, estimates)
        error = np.linalg.norm((fine - coarse) * self.span, axis=0)
        scale = np.maximum(1.0, np.linalg.norm(fine * self.span, axis=0))
        return estimates[-1], (error / scale).tolist()

    def profile(self, ix, best, points, threshold, sigma):
        center = np.array(best["values"][:2])
        low, high = self.bounds[ix]
        # Include the complete search interval plus a fine grid near the minimum.
        radius = min(self.span[ix], 1.45 * np.sqrt(threshold) * sigma)
        grid = np.unique(
            np.r_[
                np.linspace(low, high, points),
                np.clip(center[ix] + np.linspace(-radius, radius, points), low, high),
                center[ix],
            ]
        )
        trials = []
        for value in grid:
            initial = center.copy()
            initial[ix] = value
            trials.append(self.solve(initial, fixed=ix))
        chi = np.array([trial["chi2"] for trial in trials])
        result = _summary(grid, chi, threshold, regime_bounds=(low, high))
        result.update(points=trials, parameter=FORCES[ix], interval=None)
        if result["status"] == "bounded_profile_interval":
            # Interpolate the two adjacent threshold crossings, never extrapolate.
            left, right = result["accepted_indices"][0], result["accepted_indices"][-1]

            def crossing(i, j):
                return float(grid[i] + (grid[j] - grid[i]) * (chi.min() + threshold - chi[i]) / (chi[j] - chi[i]))

            result["interval"] = [crossing(left, left - 1), crossing(right, right + 1)]
        return result
