"""Transparent covariance projection and educational two-dimensional Pc."""

from __future__ import annotations

import math
from fractions import Fraction
from typing import Any, Sequence

import numpy as np
from scipy.integrate import quad
from scipy.special import ndtr


class ConjunctionProbabilityError(ValueError):
    """Raised for invalid covariance or probability inputs."""


def _check_cartesian_covariance(covariance: np.ndarray) -> None:
    """Check joint position and velocity uncertainty in dimensionless coordinates."""
    variances = np.diag(covariance)
    if np.any(variances < 0.0):
        raise ConjunctionProbabilityError("Covariance must be positive semidefinite; negative variance.")
    zero = variances == 0.0
    if np.any(covariance[zero, :]) or np.any(covariance[:, zero]):
        raise ConjunctionProbabilityError("Covariance must be positive semidefinite; nonzero coupling to zero variance.")

    # A global tolerance can hide an impossible correlation in a small block.
    # Divide by the smaller sigma first to avoid forming extreme products.
    sigma = np.sqrt(np.where(zero, 1.0, variances))
    with np.errstate(over="ignore", under="ignore"):
        correlation = covariance / np.minimum.outer(sigma, sigma) / np.maximum.outer(sigma, sigma)
    if not np.all(np.isfinite(correlation)) or np.max(np.abs(correlation)) > 1.0 + 1.0e-12:
        raise ConjunctionProbabilityError("Covariance must be positive semidefinite; invalid correlation.")
    if np.max(np.abs(correlation - correlation.T)) > 1.0e-12:
        raise ConjunctionProbabilityError("Covariance must be symmetric.")
    if np.linalg.eigvalsh(0.5 * (correlation + correlation.T))[0] < -1.0e-12:
        raise ConjunctionProbabilityError("Covariance must be positive semidefinite in normalized coordinates.")


def validate_covariance(matrix: Sequence[Sequence[float]], *, dimension: int) -> np.ndarray:
    covariance = np.asarray(matrix, dtype=float)
    if covariance.shape != (dimension, dimension) or not np.all(np.isfinite(covariance)):
        raise ConjunctionProbabilityError(f"Covariance must be a finite {dimension}x{dimension} matrix.")
    scale = float(np.max(np.abs(covariance)))
    if scale == 0.0:
        return covariance
    if dimension == 6:
        _check_cartesian_covariance(covariance)
    scaled = covariance / scale
    if float(np.max(np.abs(scaled - scaled.T))) > 1.0e-12:
        raise ConjunctionProbabilityError("Covariance must be symmetric.")
    scaled = 0.5 * (scaled + scaled.T)
    minimum = float(np.min(np.linalg.eigvalsh(scaled)))
    if minimum < -1.0e-12:
        raise ConjunctionProbabilityError(f"Covariance must be positive semidefinite; minimum eigenvalue={minimum}.")
    # Avoid losing a small position variance in a round trip through the
    # velocity scale. Direct 2D probability inputs retain their old normalization.
    if dimension == 6 and np.array_equal(covariance, covariance.T):
        return covariance.copy()
    return scaled * scale


def ric_basis(state_eci_km_km_s: Sequence[float]) -> np.ndarray:
    state = np.asarray(state_eci_km_km_s, dtype=float)
    if state.shape != (6,) or not np.all(np.isfinite(state)):
        raise ConjunctionProbabilityError("RIC basis requires one finite six-element Cartesian state.")
    position_norm = math.hypot(*[float(value) for value in state[:3]])
    if not math.isfinite(position_norm) or position_norm <= 0.0:
        raise ConjunctionProbabilityError("RIC basis requires finite nonzero position magnitude.")
    radial = state[:3] / position_norm
    # Scale position and velocity independently before the cross product so a
    # valid mixed-scale orbit does not become NaN when raw angular momentum
    # exceeds float64 range.  The physical threshold is restored below.
    position_scale = float(np.max(np.abs(state[:3])))
    velocity_scale = float(np.max(np.abs(state[3:])))
    if (
        not math.isfinite(position_scale)
        or not math.isfinite(velocity_scale)
        or position_scale <= 0.0
        or velocity_scale <= 0.0
    ):
        raise ConjunctionProbabilityError("RIC basis requires nonzero orbital angular momentum.")
    cross = np.cross(state[:3] / position_scale, state[3:] / velocity_scale)
    cross_norm = math.hypot(*[float(value) for value in cross])
    physical_cross_norm = (position_scale * velocity_scale) * cross_norm
    if (
        not math.isfinite(cross_norm)
        or cross_norm <= 0.0
        or physical_cross_norm <= 1.0e-12
    ):
        raise ConjunctionProbabilityError("RIC basis requires nonzero orbital angular momentum.")
    cross_track = cross / cross_norm
    in_track = np.cross(cross_track, radial)
    basis = np.column_stack((radial, in_track, cross_track))
    if not np.all(np.isfinite(basis)):
        raise ConjunctionProbabilityError("RIC basis construction produced non-finite directions.")
    return basis


def covariance_rtn_si_to_eci_km(matrix: Sequence[Sequence[float]], state_eci_km_km_s: Sequence[float]) -> np.ndarray:
    """Rotate a CDM RTN covariance from SI units into ECI km/km-s units."""

    covariance_si = validate_covariance(matrix, dimension=6)
    rotation = ric_basis(state_eci_km_km_s)
    transform = np.zeros((6, 6), dtype=float)
    transform[:3, :3] = rotation
    transform[3:, 3:] = rotation
    covariance_km = covariance_si * 1.0e-6
    rotated = transform @ covariance_km @ transform.T
    result = 0.5 * (rotated + rotated.T)
    try:
        validate_covariance(result, dimension=6)
    except ConjunctionProbabilityError:
        # Cancellation can turn a zero variance negative for a singular input.
        # Retry from the validated SI matrix, rounding only after unit conversion.
        basis = np.array([[Fraction(float(x)) for x in row] for row in transform], dtype=object)
        original = np.array([[Fraction(float(x)) for x in row] for row in covariance_si], dtype=object)
        result = np.asarray((basis @ original @ basis.T) / 1_000_000, dtype=float)
        validate_covariance(result, dimension=6)
    return result


def project_combined_covariance(
    primary_covariance_eci_km: Sequence[Sequence[float]],
    secondary_covariance_eci_km: Sequence[Sequence[float]],
    encounter_basis_rows_eci: Sequence[Sequence[float]],
) -> dict[str, Any]:
    primary = validate_covariance(primary_covariance_eci_km, dimension=6)
    secondary = validate_covariance(secondary_covariance_eci_km, dimension=6)
    basis = np.asarray(encounter_basis_rows_eci, dtype=float)
    if (
        basis.shape != (3, 3)
        or not np.all(np.isfinite(basis))
        or float(np.max(np.abs(basis @ basis.T - np.eye(3)))) > 1.0e-9
    ):
        raise ConjunctionProbabilityError("Encounter basis must be an orthonormal 3x3 matrix.")
    projection = basis[:2, :]
    combined_position = primary[:3, :3] + secondary[:3, :3]
    projected = projection @ combined_position @ projection.T
    plane = 0.5 * (projected + projected.T)
    validate_covariance(plane, dimension=2)
    eigenvalues = np.linalg.eigvalsh(plane)
    if float(np.min(eigenvalues)) <= 0.0:
        raise ConjunctionProbabilityError("Encounter-plane covariance must be positive definite for 2D Pc.")
    # Projection can lose the minor variance before quadrature begins, even
    # when the two retained axes look equally well resolved. Compare against
    # the full position block, excluding velocity components in different units.
    position_scale = float(np.linalg.eigvalsh(combined_position)[-1])
    if float(eigenvalues[0]) <= 1.0e-8 * position_scale:
        raise ConjunctionProbabilityError("Minor variance is below the supported projection precision for 2D Pc.")
    return {
        "combined_position_covariance_eci_km2": combined_position.tolist(),
        "encounter_plane_covariance_km2": plane.tolist(),
        "sigma_minor_km": math.sqrt(float(np.min(eigenvalues))),
        "sigma_major_km": math.sqrt(float(np.max(eigenvalues))),
    }


def collision_probability_2d(
    mean_plane_km: Sequence[float],
    covariance_plane_km2: Sequence[Sequence[float]],
    hard_body_radius_km: float,
    *,
    radial_order: int = 48,
    angular_order: int = 96,
    numeric_backend: str = "rust",
) -> dict[str, Any]:
    """Integrate a bivariate Gaussian over a circular hard-body region.

    The integral is reduced to one standardized marginal coordinate and solved
    with adaptive quadrature.  Standardization prevents a concentrated Gaussian
    from falling between a fixed set of physical-space nodes.
    """

    backend = str(numeric_backend).strip().lower()
    if backend not in {"python", "rust"}:
        raise ConjunctionProbabilityError("numeric_backend must be python or rust.")
    mean = np.asarray(mean_plane_km, dtype=float)
    supplied = np.asarray(covariance_plane_km2, dtype=float)
    covariance = validate_covariance(supplied, dimension=2)
    radius = float(hard_body_radius_km)
    if mean.shape != (2,) or not np.all(np.isfinite(mean)):
        raise ConjunctionProbabilityError("Encounter-plane mean must be a finite two-vector.")
    if not math.isfinite(radius) or radius <= 0.0:
        raise ConjunctionProbabilityError("Hard-body radius must be positive and finite.")
    # Both callbacks form the squared half-chord, whose maximum is r².
    # Overflow can give both adaptive passes the same incorrect Gaussian mass.
    radius_squared = radius * radius
    if not math.isfinite(radius_squared) or radius_squared == 0.0:
        raise ConjunctionProbabilityError("Hard-body squared radius must be positive and finite for 2D Pc.")
    if radial_order < 8 or angular_order < 16:
        raise ConjunctionProbabilityError("Quadrature orders must be at least 8 radial and 16 angular.")
    determinant_sign, _ = np.linalg.slogdet(covariance)
    if determinant_sign <= 0.0:
        raise ConjunctionProbabilityError("Encounter-plane covariance must be positive definite.")
    variance_x = float(covariance[0, 0])
    variance_y = float(covariance[1, 1])
    covariance_xy = float(covariance[0, 1])
    sigma_x = math.sqrt(variance_x)
    conditional_slope = covariance_xy / sigma_x
    conditional_variance_y = variance_y - conditional_slope * conditional_slope
    if not math.isfinite(conditional_variance_y) or conditional_variance_y <= 0.0:
        raise ConjunctionProbabilityError("Conditional encounter-plane variance must be positive and finite.")
    # Keep the original admission checks above. For highly correlated inputs,
    # even a validation scale round trip can change the narrow axis. Evaluate
    # the Schur complement of the supplied binary floats with a single rounding.
    if conditional_variance_y <= 1.0e-5 * variance_y:
        if supplied[0, 1] != supplied[1, 0]:
            raise ConjunctionProbabilityError("Highly correlated encounter-plane covariance must be exactly symmetric.")
        variance_x = float(supplied[0, 0])
        variance_y = float(supplied[1, 1])
        covariance_xy = float(supplied[0, 1])
        sigma_x = math.sqrt(variance_x)
        conditional_slope = covariance_xy / sigma_x
        conditional_variance_y = float(Fraction(variance_y) - Fraction(covariance_xy) ** 2 / Fraction(variance_x))
        if conditional_variance_y <= 0.0:
            raise ConjunctionProbabilityError("Encounter-plane covariance must be positive definite.")
    conditional_sigma_y = math.sqrt(conditional_variance_y)
    standard_tail_limit = 12.0
    with np.errstate(over="ignore", invalid="ignore"):
        lower_z = max(float((-radius - mean[0]) / sigma_x), -standard_tail_limit)
        upper_z = min(float((radius - mean[0]) / sigma_x), standard_tail_limit)

    # A highly correlated Gaussian can graze the disk in a narrow interior
    # interval that neither adaptive pass would sample. Seed the quadrature
    # with intersections of the disk and the conditional mean line plus its
    # two tail limits. Projection onto the line avoids a cancellation-prone
    # quadratic discriminant near tangency.
    line_scale = math.hypot(sigma_x, conditional_slope)
    line_x = sigma_x / line_scale
    line_y = conditional_slope / line_scale
    mean_x, mean_y = float(mean[0]), float(mean[1])
    breakpoints: set[float] = set()
    for tail in (-standard_tail_limit, 0.0, standard_tail_limit):
        shifted_y = mean_y + tail * conditional_sigma_y
        perpendicular = abs(shifted_y * line_x - mean_x * line_y)
        if perpendicular <= radius:
            along = -(mean_x * line_x + shifted_y * line_y)
            half_chord = math.sqrt((radius - perpendicular) * (radius + perpendicular))
            for limit in ((along - half_chord) / line_scale, (along + half_chord) / line_scale):
                if lower_z < limit < upper_z:
                    breakpoints.add(limit)
    integration_points = sorted(breakpoints)

    def cdf_interval(lower: float, upper: float) -> float:
        if lower >= upper:
            return 0.0
        if lower > 0.0:
            return float(ndtr(-lower) - ndtr(-upper))
        return float(ndtr(upper) - ndtr(lower))

    def integrand(z_value: float) -> float:
        # Preserve displacements smaller than one ulp of a mean at either disk edge.
        offset_x = sigma_x * z_value
        half_height_squared = ((radius - mean_x) - offset_x) * ((radius + mean_x) + offset_x)
        if half_height_squared <= 0.0:
            return 0.0
        half_height = math.sqrt(half_height_squared)
        conditional_mean_y = float(mean[1]) + conditional_slope * z_value
        lower_y = (-half_height - conditional_mean_y) / conditional_sigma_y
        upper_y = (half_height - conditional_mean_y) / conditional_sigma_y
        standard_density = math.exp(-0.5 * z_value * z_value) / math.sqrt(2.0 * math.pi)
        return standard_density * cdf_interval(lower_y, upper_y)

    callback = integrand
    callback_args = ()
    if backend == "rust":
        from sim.rust_conjunction_probability_backend import integrand as native_integrand

        callback = native_integrand()
        callback_args = (float(mean[0]), sigma_x, radius, float(mean[1]), conditional_slope, conditional_sigma_y)
    integration_limit = max(100, int(radial_order) + int(angular_order))

    def integrate(*, absolute_tolerance: float, relative_tolerance: float, limit: int) -> tuple[float, float]:
        if not lower_z < upper_z:
            return 0.0, float(2.0 * ndtr(-standard_tail_limit))
        result = quad(
            callback,
            lower_z,
            upper_z,
            epsabs=absolute_tolerance,
            epsrel=relative_tolerance,
            limit=limit,
            points=integration_points or None,
            full_output=1,
            **({"args": callback_args} if backend == "rust" else {}),
        )
        if len(result) != 3:
            message = str(result[3]) if len(result) > 3 else "adaptive integration did not converge"
            raise ConjunctionProbabilityError(f"2D Pc integration failed closed: {message}")
        value, estimated_error, _ = result
        if not math.isfinite(value) or not math.isfinite(estimated_error):
            raise ConjunctionProbabilityError("2D Pc integration produced non-finite value or error evidence.")
        if estimated_error < 0.0:
            raise ConjunctionProbabilityError("2D Pc integration produced a negative error estimate.")
        return float(value), float(estimated_error + 2.0 * ndtr(-standard_tail_limit))

    probability, fine_error = integrate(
        absolute_tolerance=1.0e-13,
        relative_tolerance=1.0e-10,
        limit=integration_limit,
    )
    coarse, coarse_error = integrate(
        absolute_tolerance=1.0e-10,
        relative_tolerance=1.0e-8,
        limit=max(50, integration_limit // 2),
    )
    convergence = max(abs(probability - coarse), fine_error)
    acceptance_tolerance = max(5.0e-12, 5.0e-9 * abs(probability))
    if convergence > acceptance_tolerance:
        raise ConjunctionProbabilityError(
            "2D Pc integration failed closed because the adaptive convergence estimate "
            f"{convergence} exceeds {acceptance_tolerance}."
        )
    if probability < -acceptance_tolerance or probability > 1.0 + acceptance_tolerance:
        raise ConjunctionProbabilityError("2D Pc integration produced a probability outside [0, 1].")
    probability = float(min(max(probability, 0.0), 1.0))
    return {
        "collision_probability": probability,
        **({"numeric_backend": backend} if backend == "rust" else {}),
        "method": "foster_2d_gaussian_disk_conditional_adaptive",
        "hard_body_radius_km": radius,
        "hard_body_radius_m": radius * 1000.0,
        "quadrature": {
            "algorithm": "standardized_conditional_gaussian_scipy_quad",
            "legacy_work_controls": {
                "radial_order": radial_order,
                "angular_order": angular_order,
            },
            "adaptive_subinterval_limit": integration_limit,
            "seeded_breakpoint_count": len(integration_points),
            "coarse_probability": coarse,
            "fine_error_estimate": fine_error,
            "coarse_error_estimate": coarse_error,
            "absolute_convergence_estimate": convergence,
            "acceptance_tolerance": acceptance_tolerance,
            "standard_normal_tail_limit": standard_tail_limit,
        },
        "assumptions": [
            "linear relative motion through the encounter",
            "independent primary and secondary Gaussian state errors",
            "position uncertainty projected onto the plane normal to relative velocity",
            "circular combined hard-body region",
        ],
        "qualification": "educational screening evidence; not operational maneuver authorization",
    }


def small_object_collision_probability(
    mean_plane_km: Sequence[float], covariance_plane_km2: Sequence[Sequence[float]], hard_body_radius_km: float
) -> float:
    """Legacy density-at-origin approximation retained for scenario compatibility."""

    mean = np.asarray(mean_plane_km, dtype=float)
    if mean.shape != (2,) or not np.all(np.isfinite(mean)):
        raise ConjunctionProbabilityError("Encounter-plane mean must be a finite two-vector.")
    covariance = validate_covariance(covariance_plane_km2, dimension=2)
    radius = float(hard_body_radius_km)
    if not math.isfinite(radius) or radius <= 0.0:
        raise ConjunctionProbabilityError("Hard-body radius must be positive and finite.")
    determinant = float(np.linalg.det(covariance))
    if determinant <= 0.0:
        raise ConjunctionProbabilityError("Encounter-plane covariance must be positive definite.")
    exponent = -0.5 * float(mean.T @ np.linalg.inv(covariance) @ mean)
    if exponent < -745.0:
        return 0.0
    density = math.exp(exponent) / (2.0 * math.pi * math.sqrt(determinant))
    return float(min(max(math.pi * radius**2 * density, 0.0), 1.0))


__all__ = [
    "ConjunctionProbabilityError",
    "collision_probability_2d",
    "covariance_rtn_si_to_eci_km",
    "project_combined_covariance",
    "ric_basis",
    "small_object_collision_probability",
    "validate_covariance",
]
