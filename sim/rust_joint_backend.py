"""Rust dispatch for joint tracking updates and fusion residuals.

The joint-estimator module owns observation semantics and solver policy.  This
adapter only binds the repeated matrix operations that already have native
contracts, while preserving an explicit Python reference at each call site.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np

from sim.rust_estimation_backend import (
    ekf_update_innovation,
    measurement_whiten_variable_rows,
    ukf_recombine,
    ukf_sigma_points,
)


def whiten_joint_blocks(
    residual_blocks: Sequence[Sequence[float] | np.ndarray],
    factor_blocks: Sequence[Sequence[Sequence[float]] | np.ndarray],
) -> np.ndarray:
    """Whiten a sequence of correlated residual blocks in Rust."""

    return measurement_whiten_variable_rows(residual_blocks, factor_blocks)


def whiten_joint_block_matrix(
    residual: Sequence[float] | np.ndarray,
    design: Sequence[Sequence[float]] | np.ndarray,
    factor: Sequence[Sequence[float]] | np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Whiten one residual and its design matrix with the same Cholesky factor."""

    values = np.asarray(residual, dtype=np.float64).reshape(-1)
    matrix = np.asarray(design, dtype=np.float64)
    lower = np.asarray(factor, dtype=np.float64)
    if matrix.ndim != 2 or matrix.shape[0] != values.size:
        raise ValueError("design must have one row per residual")
    if lower.shape != (values.size, values.size):
        raise ValueError("factor must be square and match residual dimension")
    residual_out = measurement_whiten_variable_rows([values], [lower])
    # Treat each state column as a measurement row. This uses the same lower
    # triangular solve as the residual path without forming an inverse factor.
    design_out = measurement_whiten_variable_rows(matrix.T, [lower] * matrix.shape[1])
    return residual_out, design_out.reshape(matrix.shape[1], matrix.shape[0]).T


__all__ = [
    "ekf_update_innovation",
    "ukf_recombine",
    "ukf_sigma_points",
    "whiten_joint_block_matrix",
    "whiten_joint_blocks",
]
