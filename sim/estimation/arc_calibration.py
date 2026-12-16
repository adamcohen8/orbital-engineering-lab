"""Condition a joint orbit and force prior on training data alone.

Use one parameter order throughout the arc, including future force intervals.
The prior may fix parameters exactly or express common-mode uncertainty.
Observation designs include propagation from the initial epoch.
"""

from dataclasses import dataclass

import numpy as np
from scipy.linalg import solve_triangular

from .covariance import validate_covariance


def _vector(value, name):
    v = np.array(value, dtype=float, copy=True)
    if v.ndim != 1 or not v.size or not np.isfinite(v).all():
        raise ValueError(f"Expected a finite {name} vector")
    v.setflags(write=False)
    return v


def _design(value, shape):
    a = np.asarray(value, dtype=float)
    if a.shape != shape or not np.isfinite(a).all():
        raise ValueError("Unexpected design dimensions or nonfinite partials")
    return a


def _factor(covariance):
    """Factor in correlation units so a small acceleration prior survives."""
    sigma = np.sqrt(covariance.diagonal())
    active = sigma > 0
    if not active.any():
        return np.empty((len(sigma), 0))
    # Exclude exactly fixed coordinates before diagonalization. Tiny components
    # in those rows would otherwise become stochastic on the next update.
    scale = sigma[active]
    corr = covariance[np.ix_(active, active)] / np.outer(scale, scale)
    w, vectors = np.linalg.eigh(0.5 * (corr + corr.T))
    keep = w > len(w) * np.finfo(float).eps * w.max()
    root = np.zeros((len(sigma), keep.sum()))
    root[active] = scale[:, None] * vectors[:, keep] * np.sqrt(w[keep])
    return root


@dataclass(frozen=True)
class ArcCalibration:
    """Conditional linearized estimate and a rectangular posterior square root."""

    names: tuple[str, ...]
    linearization: np.ndarray
    values: np.ndarray
    root: np.ndarray
    residual: np.ndarray
    prior_rank: int
    data_rank: int
    effective_parameters: float
    negative_log_likelihood: float

    @property
    def covariance(self):
        return self.root @ self.root.T

    def predict(self, nominal, design, *, noise_covariance=None):
        """Project a map evaluated at linearization, retaining all cross terms.

        Noise must be independent of the fit. Represent shared noise sources
        explicitly as parameters. Never add their variance a second time.
        """
        y = _vector(nominal, "nominal")
        h = _design(design, (len(y), len(self.values)))
        mapped = h @ self.root
        covariance = mapped @ mapped.T
        if noise_covariance is not None:
            covariance += validate_covariance(noise_covariance, len(y), name="prediction noise")
        return y + h @ (self.values - self.linearization), covariance


def calibrate_arc(
    names, linearization, prior_mean, prior_covariance, observed, computed, design, *, sigma=None, noise_covariance=None
):
    """One Gaussian differential correction with a fixed joint prior.

    Supply scalar or per-row independent standard deviations, or the full
    positive definite training noise covariance. Recompute nonlinear values
    and designs at each trial, always retaining the original prior. The
    reported marginal likelihood is comparable only on identical training
    observations, units and linearization conventions. No parameter bounds
    or nonlinear convergence are inferred by this local update.
    """
    if isinstance(names, str):
        raise ValueError("Expected parameter names")
    names = tuple(names)
    v = _vector(linearization, "linearization")
    mean = _vector(prior_mean, "prior")
    if (
        len(names) != len(v)
        or len(mean) != len(v)
        or any(not isinstance(k, str) or not k.strip() for k in names)
        or len(set(names)) != len(v)
    ):
        raise ValueError("Require unique parameter names and one mean per coordinate")
    y = _vector(observed, "observed")
    f = _vector(computed, "computed")
    if len(y) != len(f) or (sigma is None) == (noise_covariance is None):
        raise ValueError("Match training vectors and specify one noise model")
    h = _design(design, (len(y), len(v)))
    prior = validate_covariance(prior_covariance, len(v), name="parameter prior")
    root = _factor(prior)
    rhs = np.column_stack((y - f - h @ (mean - v), h @ root))
    if sigma is not None:
        std = np.broadcast_to(np.asarray(sigma, dtype=float), y.shape)
        if not np.isfinite(std).all() or min(std) <= 0:
            raise ValueError("Expected positive training sigmas")
        whitened = rhs / std[:, None]
        logdet = np.log(std).sum()
    else:
        noise = validate_covariance(noise_covariance, len(y), name="training noise")
        try:
            lower = np.linalg.cholesky(noise)
        except np.linalg.LinAlgError as exc:
            raise ValueError("Expected positive definite training noise") from exc
        whitened = solve_triangular(lower, rhs, lower=True)
        logdet = np.log(lower.diagonal()).sum()
    b, a = whitened[:, 0], whitened[:, 1:]
    dim = a.shape[1]
    # Orthogonal triangularization of the augmented problem keeps the
    # prior-only subspace even with fewer observations than parameters.
    if dim:
        q, r = np.linalg.qr(np.vstack((a, np.eye(dim))), mode="reduced")
        delta = solve_triangular(r, q[: len(y)].T @ b)
        posterior = solve_triangular(r, root.T, trans="T").T
        logdet += np.log(np.abs(r.diagonal())).sum()
        effective = float(np.linalg.norm(q[: len(y)]) ** 2)
        rank = int(np.linalg.matrix_rank(a))
    else:
        delta = np.empty(0)
        posterior, effective, rank = root, 0.0, 0
    innovation = b - a @ delta
    nll = logdet + 0.5 * (innovation @ innovation + delta @ delta + len(y) * np.log(2 * np.pi))
    values = _vector(mean + root @ delta, "posterior")
    residual = _vector(y - f - h @ (values - v), "residual")
    posterior.setflags(write=False)
    return ArcCalibration(names, v, values, posterior, residual, dim, rank, effective, float(nll))
