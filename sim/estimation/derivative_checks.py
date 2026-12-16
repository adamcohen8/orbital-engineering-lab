"""Independent central-step checks for OD design and forecast maps."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class DerivativeCheck:
    jacobian: np.ndarray
    column_change: np.ndarray
    inverse_change: float
    covariance_change: float | None
    ranks: tuple[int, int]
    tolerance: float

    @property
    def stable(self):
        return bool(
            self.ranks[0] == self.ranks[1]
            and max(self.column_change.max(), self.inverse_change, self.covariance_change or 0.0) <= self.tolerance
        )

    def evidence(self):
        return dict(
            stable=self.stable,
            relative_column_change=self.column_change.tolist(),
            relative_inverse_change=self.inverse_change,
            relative_covariance_change=self.covariance_change,
            rank=list(self.ranks),
            tolerance=self.tolerance,
        )


def compare_design_matrices(coarse, fine, *, tolerance=0.01):
    """Check both direct sensitivity and the inverse on a common column scale.

    Use whitened design rows when the observations have different units.
    Stable rank deficiency is still rank deficiency, not a covariance.
    """
    a, b = map(lambda x: np.asarray(x, dtype=float), (coarse, fine))
    if a.ndim != 2 or not a.size or b.shape != a.shape or not np.isfinite([a, b]).all():
        raise ValueError("Expected equal, finite, nonempty design matrices")
    if not 0 < tolerance < 1:
        raise ValueError("Relative tolerance must be between zero and one")
    scales = np.maximum(np.linalg.norm(a, axis=0), np.linalg.norm(b, axis=0))
    scales[scales == 0] = 1.0
    x, y = a / scales, b / scales
    cutoff = max(x.shape) * np.finfo(float).eps
    inv1, inv2 = (np.linalg.pinv(q, rcond=cutoff) for q in (x, y))
    change = float(np.linalg.norm(inv1 - inv2) / max(1e-30, np.linalg.norm(inv1), np.linalg.norm(inv2)))
    ranks = tuple(int(np.linalg.matrix_rank(q)) for q in (x, y))
    covariance_change = None
    if ranks == (x.shape[1], x.shape[1]):
        # Compare ellipsoids in units of each coordinate's uncertainty. This
        # preserves sensitivity to weak correlations across unlike units.
        p, q = inv1 @ inv1.T, inv2 @ inv2.T
        sigma = np.sqrt(np.maximum(np.diag(p), np.diag(q)))
        covariance_change = float(np.max(np.abs(p - q) / np.outer(sigma, sigma)))
    return DerivativeCheck(b.copy(), np.linalg.norm(x - y, axis=0), change, covariance_change, ranks, float(tolerance))


def check_central_steps(function, point, steps, *, ratio=2.0, tolerance=0.01):
    """Evaluate two independent symmetric stencils at h and h/ratio."""
    x, h = map(lambda a: np.array(a, dtype=float, copy=True), (point, steps))
    if x.ndim != 1 or not len(x) or h.shape != x.shape or not np.isfinite([x, h]).all() or min(h) <= 0:
        raise ValueError("Expected a finite point and positive steps")
    if not np.isfinite(ratio) or ratio <= 1:
        raise ValueError("Step ratio must exceed one")

    def central(width):
        columns = []
        for i, v in enumerate(width):
            lo, hi = x.copy(), x.copy()
            lo[i] -= v
            hi[i] += v
            if not np.isfinite([lo[i], hi[i]]).all() or not lo[i] < x[i] < hi[i]:
                raise ValueError("Perturbation not representable")
            plus = np.array(function(hi), dtype=float, copy=True)
            minus = np.asarray(function(lo), dtype=float)
            if plus.ndim != 1 or plus.shape != minus.shape:
                raise ValueError("Expected fixed vector response")
            columns.append((plus - minus) / (hi[i] - lo[i]))
        return np.column_stack(columns)

    return compare_design_matrices(central(h), central(h / ratio), tolerance=tolerance)
