from __future__ import annotations

import numpy as np


def validate_central_steps(values: np.ndarray, steps: np.ndarray) -> None:
    """Require distinct finite trials on both sides of each nominal coordinate."""
    with np.errstate(over="ignore"):
        lower, upper = values - steps, values + steps
    if not (np.isfinite(lower).all() and np.isfinite(upper).all()
            and np.all(lower < values) and np.all(upper > values)):
        raise ValueError("Central difference perturbation is not representable at the nominal value.")


def singular_threshold(shape, largest, *, rank_rtol=0.0):
    """Keep covariance and reported rank on the same numerical resolution."""
    if not np.isfinite(rank_rtol) or not 0 <= rank_rtol < 1:
        raise ValueError("Relative rank tolerance must be in [0, 1).")
    return max(max(shape) * np.finfo(float).eps, rank_rtol) * largest


def covariance_from_jacobian(
    jacobian: np.ndarray, residual: np.ndarray, *, dof: int | None = None, scale_policy: str = "conservative",
    rank_rtol: float = 0.0,
) -> np.ndarray:
    """Full-rank local covariance from a whitened Jacobian, without squaring its condition.

    ``absolute`` trusts supplied measurement variances; ``residual`` estimates
    one common noise multiplier; ``conservative`` preserves the historic floor
    of one. A singular likelihood has no finite covariance: never interpret a
    pseudoinverse's zero null-space variance as certainty.
    """

    j = np.asarray(jacobian, dtype=float)
    r = np.asarray(residual, dtype=float).reshape(-1)
    if j.ndim != 2:
        raise ValueError("jacobian must be a 2D array.")
    if j.shape[0] != r.size:
        raise ValueError("jacobian row count must match residual length.")
    if not np.all(np.isfinite(j)) or not np.all(np.isfinite(r)) or j.shape[1] == 0:
        raise ValueError("jacobian and residual must be finite with a nonzero parameter dimension.")
    if scale_policy not in {"absolute", "residual", "conservative"}:
        raise ValueError("scale_policy must be absolute, residual, or conservative.")
    n_params = j.shape[1]
    degrees = int(dof if dof is not None else r.size - n_params)
    if scale_policy == "residual" and degrees <= 0:
        raise ValueError("residual covariance scale requires positive residual degrees of freedom.")
    variance = float(np.dot(r, r) / max(degrees, 1))
    variance = 1.0 if scale_policy == "absolute" else max(variance, 1.0) if scale_policy == "conservative" else variance
    _, singular, vt = np.linalg.svd(j, full_matrices=False)
    threshold = singular_threshold(j.shape, singular[0], rank_rtol=rank_rtol) if singular.size else 0.0
    if singular.size < n_params or np.count_nonzero(singular > threshold) != n_params:
        raise ValueError("rank-deficient Jacobian has no finite full-parameter covariance.")
    inverse = vt.T / singular
    covariance = (inverse @ inverse.T) * variance
    if not np.all(np.isfinite(covariance)):
        raise ValueError("Jacobian covariance is non-finite at the requested numerical resolution.")
    return 0.5 * (covariance + covariance.T)


def validate_covariance(value: np.ndarray, dimension: int, *, name: str = "covariance") -> np.ndarray:
    """Validate a finite symmetric PSD matrix without silently repairing inputs."""
    covariance = np.asarray(value, dtype=float)
    if covariance.shape != (dimension, dimension) or not np.all(np.isfinite(covariance)):
        raise ValueError(f"{name} must be a finite ({dimension}, {dimension}) matrix.")
    # Normalize by each coordinate's own standard deviation. A tolerance
    # based on the largest Cartesian entry can hide invalid velocity or force
    # variances when position and velocity have very different native scales.
    diagonal = np.diag(covariance)
    if np.any(diagonal < 0):
        raise ValueError(f"{name} must have nonnegative diagonal variances.")
    # A finite diagonal matrix is PSD exactly when its diagonal is nonnegative.
    if np.count_nonzero(covariance) == np.count_nonzero(diagonal):
        return covariance
    positive = diagonal > 0
    if positive.all():
        scales = np.sqrt(diagonal)
        _validate_normalized_covariance(covariance / np.outer(scales, scales), name)
        return covariance
    if np.any(covariance[~positive, :] != 0) or np.any(covariance[:, ~positive] != 0):
        raise ValueError(f"{name} has a nonzero covariance with a zero-variance coordinate.")
    if np.any(positive):
        scales = np.sqrt(diagonal[positive])
        normalized = covariance[np.ix_(positive, positive)] / np.outer(scales, scales)
        _validate_normalized_covariance(normalized, name)
    return covariance


def _validate_normalized_covariance(normalized: np.ndarray, name: str) -> None:
    """Apply the same PSD criterion to one positive-variance block or a stack of blocks."""
    # Correlations have magnitude at most one. Use a loose bound before
    # adding or subtracting the transpose so impossible entries cannot
    # overflow and make the eigenvalue comparison silently accept NaN.
    message = f"{name} must be symmetric positive semidefinite in normalized coordinates."
    if not np.max(np.abs(normalized)) <= 2.0:
        raise ValueError(message)
    transpose = normalized.swapaxes(-1, -2)
    if np.max(np.abs(normalized - transpose)) > 1e-10:
        raise ValueError(message)
    spectrum = np.linalg.eigvalsh(0.5 * (normalized + transpose))
    if not np.isfinite(spectrum).all() or (spectrum[..., 0] < -1e-10 * normalized.shape[-1]).any():
        raise ValueError(message)


def is_well_conditioned_covariance(value: np.ndarray | None) -> bool:
    """Check physical validity and the OD reports' native-coordinate condition limit."""
    if value is None:
        return False
    covariance = np.asarray(value, dtype=float)
    if covariance.ndim != 2 or covariance.size == 0:
        return False
    try:
        validate_covariance(covariance, covariance.shape[0])
    except ValueError:
        return False
    condition = np.linalg.cond(covariance)
    return bool(np.isfinite(condition) and condition < 1.0e16)


def correlation_from_covariance(covariance: np.ndarray) -> np.ndarray:
    cov = np.asarray(covariance, dtype=float)
    if cov.ndim != 2 or cov.shape[0] != cov.shape[1]:
        raise ValueError("covariance must be a square matrix.")
    diag = np.sqrt(np.maximum(np.diag(cov), 0.0))
    denom = np.outer(diag, diag)
    with np.errstate(divide="ignore", invalid="ignore"):
        corr = np.divide(cov, denom, out=np.zeros_like(cov), where=denom > 0.0)
    np.fill_diagonal(corr, 1.0)
    return corr
