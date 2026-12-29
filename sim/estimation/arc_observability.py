"""Local information and force-parameter observability diagnostics.

The routines in this module inspect a supplied measurement design matrix. They
do not run an estimator, select observations, or read a flight-data source.
Rows are measurement components and columns are native solve-for parameters.
The result is expressed in dimensionless, measurement-whitened and
parameter-scaled coordinates so position, velocity and acceleration columns
can be compared without hiding a weak direction behind units.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
from scipy.linalg import solve_triangular

from .arc_calibration import calibrate_arc
from .covariance import validate_covariance


def _matrix(value, *, name: str, square: bool = False) -> np.ndarray:
    array = np.asarray(value, dtype=float)
    if array.ndim != 2 or not array.size or not np.isfinite(array).all():
        raise ValueError(f"{name} must be a non-empty finite two-dimensional array")
    if square and array.shape[0] != array.shape[1]:
        raise ValueError(f"{name} must be square")
    return array


def _names(value: Sequence[str], *, name: str, expected: int | None = None) -> tuple[str, ...]:
    if isinstance(value, (str, bytes)):
        raise ValueError(f"{name} must be a sequence of unique strings")
    result = tuple(value)
    if expected is not None and len(result) != expected:
        raise ValueError(f"{name} must contain {expected} entries")
    if any(not isinstance(item, str) or not item.strip() for item in result):
        raise ValueError(f"{name} must contain non-empty strings")
    if len(result) != len(set(result)):
        raise ValueError(f"{name} must contain unique entries")
    return result


def _indices(names: tuple[str, ...], selected: Sequence[str], *, name: str) -> tuple[int, ...]:
    selected_names = _names(selected, name=name)
    unknown = sorted(set(selected_names) - set(names))
    if unknown:
        raise ValueError(f"{name} contains unknown parameters: {unknown}")
    return tuple(names.index(item) for item in selected_names)


def _whiten(design: np.ndarray, measurement_covariance: np.ndarray | Sequence[float] | None) -> np.ndarray:
    rows = design.shape[0]
    if measurement_covariance is None:
        return design.copy()
    covariance = np.asarray(measurement_covariance, dtype=float)
    if covariance.ndim == 1:
        if covariance.size != rows or not np.isfinite(covariance).all() or np.any(covariance <= 0.0):
            raise ValueError("measurement variances must be finite and positive")
        return design / np.sqrt(covariance)[:, None]
    covariance = _matrix(covariance, name="measurement covariance", square=True)
    if covariance.shape != (rows, rows):
        raise ValueError("measurement covariance dimension does not match design rows")
    # Validate before factoring so an asymmetric input cannot be silently
    # repaired into a different measurement model.
    covariance = validate_covariance(covariance, rows, name="measurement covariance")
    try:
        factor = np.linalg.cholesky(covariance)
    except np.linalg.LinAlgError as exc:
        raise ValueError("measurement covariance must be positive definite") from exc
    return solve_triangular(factor, design, lower=True)


def _scaled_columns(design: np.ndarray, parameter_scales: Sequence[float] | None) -> tuple[np.ndarray, np.ndarray]:
    if parameter_scales is None:
        scales = np.ones(design.shape[1], dtype=float)
    else:
        scales = np.asarray(parameter_scales, dtype=float).reshape(-1)
        if scales.size != design.shape[1] or not np.isfinite(scales).all() or np.any(scales <= 0.0):
            raise ValueError("parameter scales must be finite and positive")
    return design * scales[None, :], scales


def _rank_cutoff(matrix: np.ndarray, largest: float, rank_rtol: float) -> float:
    return float(largest) * max(float(rank_rtol), np.finfo(float).eps * max(matrix.shape))


def _rank_condition(matrix: np.ndarray, rank_rtol: float) -> tuple[int, np.ndarray, float | None]:
    if matrix.shape[1] == 0:
        return 0, np.empty(0, dtype=float), None
    singular = np.linalg.svd(matrix, compute_uv=False)
    threshold = _rank_cutoff(matrix, singular[0], rank_rtol)
    rank = int(np.count_nonzero(singular > threshold))
    condition = float(singular[0] / singular[-1]) if rank == matrix.shape[1] else None
    return rank, singular, condition


def _projection_basis(matrix: np.ndarray, rank_rtol: float) -> np.ndarray:
    if matrix.shape[1] == 0:
        return np.empty((matrix.shape[0], 0), dtype=float)
    left, singular, _ = np.linalg.svd(matrix, full_matrices=False)
    threshold = _rank_cutoff(matrix, singular[0], rank_rtol)
    return left[:, singular > threshold]


def _projection_residual(target: np.ndarray, other: np.ndarray, rank_rtol: float) -> np.ndarray:
    if other.shape[1] == 0:
        return target.copy()
    basis = _projection_basis(other, rank_rtol)
    return target - basis @ (basis.T @ target)


def _separation(matrix: np.ndarray, index: int, other_indices: Sequence[int], rank_rtol: float):
    target = matrix[:, index]
    other = matrix[:, tuple(other_indices)]
    residual = _projection_residual(target, other, rank_rtol)
    norm = float(np.linalg.norm(target))
    residual_norm = float(np.linalg.norm(residual))
    combined = np.column_stack((other, target))
    rank_with, singular, _ = _rank_condition(combined, rank_rtol)
    # Removing a strong column must not promote weak directions by lowering the cutoff.
    threshold = _rank_cutoff(combined, singular[0], rank_rtol)
    rank_without = int(np.count_nonzero(np.linalg.svd(other, compute_uv=False) > threshold))
    return norm, residual_norm, residual_norm / norm if norm else 0.0, rank_without, rank_with


@dataclass(frozen=True)
class ForceObservability:
    """Observability details for one force or empirical solve-for column."""

    name: str
    column_index: int
    scaled_column_norm: float
    residual_norm: float
    separation_fraction: float
    maximum_abs_correlation: float
    variance_reduction: float | None
    rank_without_force: int
    rank_with_force: int
    separable: bool

    def to_dict(self) -> dict[str, float | bool | int | None | str]:
        return {
            "name": self.name,
            "column_index": self.column_index,
            "scaled_column_norm": self.scaled_column_norm,
            "residual_norm": self.residual_norm,
            "separation_fraction": self.separation_fraction,
            "maximum_abs_correlation": self.maximum_abs_correlation,
            "variance_reduction": self.variance_reduction,
            "rank_without_force": self.rank_without_force,
            "rank_with_force": self.rank_with_force,
            "separable": self.separable,
        }


@dataclass(frozen=True)
class ArcObservability:
    """Immutable, serializable local information diagnostic."""

    parameter_names: tuple[str, ...]
    nuisance_names: tuple[str, ...]
    force_names: tuple[str, ...]
    parameter_scales: np.ndarray
    whitened_scaled_design: np.ndarray
    singular_values: np.ndarray
    rank: int
    condition_number: float | None
    force_metrics: tuple[ForceObservability, ...]
    prior_covariance: np.ndarray | None
    posterior_covariance: np.ndarray | None
    posterior_variance_reduction: np.ndarray | None
    posterior_std_reduction: np.ndarray | None
    correlation: np.ndarray
    rank_rtol: float

    @property
    def data_full_rank(self) -> bool:
        return self.rank == len(self.parameter_names)

    def to_dict(self) -> dict[str, object]:
        return {
            "schema": "oel.arc_observability.v1",
            "parameter_names": list(self.parameter_names),
            "nuisance_names": list(self.nuisance_names),
            "force_names": list(self.force_names),
            "parameter_scales": self.parameter_scales.tolist(),
            "rows": int(self.whitened_scaled_design.shape[0]),
            "parameters": int(self.whitened_scaled_design.shape[1]),
            "singular_values": self.singular_values.tolist(),
            "rank": self.rank,
            "data_full_rank": self.data_full_rank,
            "condition_number": self.condition_number,
            "force_metrics": [item.to_dict() for item in self.force_metrics],
            "prior_covariance": None if self.prior_covariance is None else self.prior_covariance.tolist(),
            "posterior_covariance": None if self.posterior_covariance is None else self.posterior_covariance.tolist(),
            "posterior_variance_reduction": None
            if self.posterior_variance_reduction is None
            else self.posterior_variance_reduction.tolist(),
            "posterior_std_reduction": None
            if self.posterior_std_reduction is None
            else self.posterior_std_reduction.tolist(),
            "correlation": self.correlation.tolist(),
            "rank_rtol": self.rank_rtol,
        }


def _posterior(
    whitened_design: np.ndarray,
    scaled_design: np.ndarray,
    names: tuple[str, ...],
    scales: np.ndarray,
    prior_covariance: np.ndarray | Sequence[Sequence[float]] | None,
    rank_rtol: float,
) -> tuple[np.ndarray | None, np.ndarray | None, np.ndarray | None, np.ndarray | None]:
    dimension = scaled_design.shape[1]
    if prior_covariance is None:
        rank, _, _ = _rank_condition(scaled_design, rank_rtol)
        if rank < dimension:
            return None, None, None, None
        _, singular, right = np.linalg.svd(scaled_design, full_matrices=False)
        covariance_scaled = (right.T / singular**2) @ right
        posterior = covariance_scaled * scales[:, None] * scales[None, :]
        return posterior, None, None, None
    prior = validate_covariance(
        _matrix(prior_covariance, name="prior covariance", square=True),
        dimension,
        name="prior covariance",
    )
    if prior.shape != (dimension, dimension):
        raise ValueError("prior covariance dimension does not match parameter count")
    zeros = np.zeros(dimension, dtype=float)
    calibration = calibrate_arc(
        names,
        zeros,
        zeros,
        prior,
        np.zeros(whitened_design.shape[0], dtype=float),
        np.zeros(whitened_design.shape[0], dtype=float),
        whitened_design,
        sigma=np.ones(whitened_design.shape[0], dtype=float),
    )
    posterior = calibration.covariance
    prior_diagonal = np.diag(prior)
    posterior_diagonal = np.diag(posterior)
    variance_reduction = np.zeros(dimension, dtype=float)
    std_reduction = np.zeros(dimension, dtype=float)
    positive = prior_diagonal > 0.0
    variance_reduction[positive] = 1.0 - posterior_diagonal[positive] / prior_diagonal[positive]
    std_reduction[positive] = 1.0 - np.sqrt(np.maximum(posterior_diagonal[positive], 0.0) / prior_diagonal[positive])
    return posterior, prior, variance_reduction, std_reduction


def analyze_arc_observability(
    design: np.ndarray | Sequence[Sequence[float]],
    parameter_names: Sequence[str],
    *,
    measurement_covariance: np.ndarray | Sequence[Sequence[float]] | Sequence[float] | None = None,
    parameter_scales: Sequence[float] | None = None,
    nuisance_names: Sequence[str] = (),
    force_names: Sequence[str] = (),
    prior_covariance: np.ndarray | Sequence[Sequence[float]] | None = None,
    rank_rtol: float = 1.0e-10,
    minimum_separation: float = 0.05,
) -> ArcObservability:
    """Analyze a whitened information geometry without executing an OD fit.

    ``design`` is ordered by ``parameter_names``. ``measurement_covariance``
    may be a vector of independent variances or a full positive-definite
    covariance. ``parameter_scales`` converts native parameter increments into
    dimensionless solve-for increments. Force separation is the norm left in a
    force column after least-squares projection onto all other supplied
    columns. A force is marked separable only when that fraction meets
    ``minimum_separation`` and including the column increases the data rank.

    ``prior_covariance`` is in native parameter units. Posterior covariance and
    reductions retain those units. A covariance without a prior is returned
    only for full data rank.
    """
    matrix = _matrix(design, name="design")
    names = _names(parameter_names, name="parameter_names", expected=matrix.shape[1])
    if not np.isfinite(rank_rtol) or not 0.0 <= rank_rtol < 1.0:
        raise ValueError("rank_rtol must be finite and in [0, 1)")
    if not np.isfinite(minimum_separation) or not 0.0 <= minimum_separation <= 1.0:
        raise ValueError("minimum_separation must be in [0, 1]")
    nuisance = _names(nuisance_names, name="nuisance_names")
    forces = _names(force_names, name="force_names")
    if set(nuisance) & set(forces):
        raise ValueError("nuisance_names and force_names must be disjoint")
    _indices(names, nuisance, name="nuisance_names")
    force_indices = _indices(names, forces, name="force_names")
    whitened = _whiten(matrix, measurement_covariance)
    scaled, scales = _scaled_columns(whitened, parameter_scales)
    rank, singular, condition = _rank_condition(scaled, rank_rtol)
    # Use the cosine correlation of the information columns. It remains
    # defined for a constant (bias-like) column, unlike Pearson correlation,
    # and measures the same geometry used by the projection diagnostics.
    norms = np.linalg.norm(scaled, axis=0)
    normalized = scaled / np.where(norms == 0.0, 1.0, norms)[None, :]
    correlation = normalized.T @ normalized
    np.fill_diagonal(correlation, 1.0)
    posterior, prior, variance_reduction, std_reduction = _posterior(
        whitened, scaled, names, scales, prior_covariance, rank_rtol
    )
    force_metrics = []
    for index, name in zip(force_indices, forces, strict=True):
        other_indices = tuple(i for i in range(scaled.shape[1]) if i != index)
        norm, residual_norm, separation, rank_without, rank_with = _separation(scaled, index, other_indices, rank_rtol)
        others = [abs(float(correlation[index, i])) for i in other_indices]
        reduction_value = None if variance_reduction is None else float(variance_reduction[index])
        force_metrics.append(
            ForceObservability(
                name,
                index,
                norm,
                residual_norm,
                separation,
                max(others, default=0.0),
                reduction_value,
                rank_without,
                rank_with,
                bool(norm > 0.0 and rank_with > rank_without and separation >= minimum_separation),
            )
        )
    return ArcObservability(
        names,
        nuisance,
        forces,
        scales,
        scaled,
        singular,
        rank,
        condition,
        tuple(force_metrics),
        prior,
        posterior,
        variance_reduction,
        std_reduction,
        correlation,
        float(rank_rtol),
    )


def select_force_subset(
    report: ArcObservability,
    *,
    minimum_separation: float = 0.05,
    maximum_condition: float = 1.0e8,
) -> dict[str, object]:
    """Choose a force subset that remains separable with the declared nuisance set.

    Selection is deterministic and information-only. Candidates are considered
    by decreasing individual residualized norm, then name. A candidate is
    accepted only if its separation from nuisance and already selected forces
    meets the threshold and the resulting scaled design remains full rank for
    the selected columns. The result is a review aid, not an automatic model
    change.
    """
    if not np.isfinite(minimum_separation) or not 0.0 <= minimum_separation <= 1.0:
        raise ValueError("minimum_separation must be in [0, 1]")
    if not np.isfinite(maximum_condition) or maximum_condition <= 1.0:
        raise ValueError("maximum_condition must be finite and greater than one")
    matrix = report.whitened_scaled_design
    indices = {name: report.parameter_names.index(name) for name in report.parameter_names}
    nuisance = [indices[name] for name in report.nuisance_names]
    candidates = sorted(
        report.force_metrics,
        key=lambda item: (-item.residual_norm, item.name),
    )
    selected: list[str] = []
    rejected: dict[str, str] = {}
    for candidate in candidates:
        current = nuisance + [indices[name] for name in selected]
        candidate_index = indices[candidate.name]
        norm, residual_norm, separation, rank_without, rank_with = _separation(
            matrix, candidate_index, current, report.rank_rtol
        )
        trial = current + [indices[candidate.name]]
        rank, _, condition = _rank_condition(matrix[:, trial], report.rank_rtol)
        preserved = True
        for selected_name in selected:
            selected_index = indices[selected_name]
            selected_others = nuisance + [indices[name] for name in selected if name != selected_name]
            _, _, selected_separation, selected_without, selected_with = _separation(
                matrix, selected_index, selected_others + [candidate_index], report.rank_rtol
            )
            preserved &= bool(selected_with > selected_without and selected_separation >= minimum_separation)
        if norm == 0.0 or rank_with <= rank_without or separation < minimum_separation:
            rejected[candidate.name] = "insufficient_separation"
        elif rank < len(trial):
            rejected[candidate.name] = "rank_deficient_with_selected_parameters"
        elif condition is not None and condition > maximum_condition:
            rejected[candidate.name] = "condition_limit"
        elif not preserved:
            rejected[candidate.name] = "degrades_selected_separation"
        else:
            selected.append(candidate.name)
    final_indices = nuisance + [indices[name] for name in selected]
    final_rank, final_singular, final_condition = _rank_condition(matrix[:, final_indices], report.rank_rtol)
    return {
        "schema": "oel.arc_force_subset.v1",
        "selected_force_names": selected,
        "rejected_force_names": rejected,
        "nuisance_names": list(report.nuisance_names),
        "rank": final_rank,
        "parameters": len(final_indices),
        "condition_number": final_condition,
        "singular_values": final_singular.tolist(),
        "minimum_separation": float(minimum_separation),
        "maximum_condition": float(maximum_condition),
    }


__all__ = ["ArcObservability", "ForceObservability", "analyze_arc_observability", "select_force_subset"]
