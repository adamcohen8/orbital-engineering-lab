"""Chain the OGP element derivative into the fitter's native coordinates."""

from __future__ import annotations

import math

import numpy as np

from sim.estimation.covariance import correlation_from_covariance


def element_map(template, parameters, vector, parameterization):
    """Return dp/dx before solver scaling, in the seven physical OGP rows."""
    names = parameters.names
    if "epoch_offset_s" in names:
        raise ValueError("Epoch adjustment requires a verified epoch derivative")
    matrix = np.zeros((7, len(names)))
    matrix[0, names.index("mean_motion_rev_per_day")] = 1.0
    if "bstar" in names:
        matrix[6, names.index("bstar")] = 1.0
    if parameterization == "classical_delta":
        for row, name in enumerate(
            ("eccentricity", "inclination_deg", "raan_delta_deg", "argp_delta_deg", "mean_anomaly_delta_deg"), 1
        ):
            matrix[row, names.index(name)] = 1.0
        return matrix
    if parameterization != "equinoctial_nonsingular":
        raise ValueError("Unsupported OGP coordinate chart")
    values = parameters.mapping(vector)
    ex, ey = values["eccentricity_x"], values["eccentricity_y"]
    hx, hy = values["inclination_x"], values["inclination_y"]
    e, h = math.hypot(ex, ey), math.hypot(hx, hy)
    if min(e, h) <= 1e-14:
        raise ValueError("Undefined angle in nonsingular OGP coordinate map")
    sign = -1.0 if template.inclination_deg > 90 else 1.0
    deg = 180.0 / math.pi
    ecols = [names.index("eccentricity_x"), names.index("eccentricity_y")]
    hcols = [names.index("inclination_x"), names.index("inclination_y")]
    matrix[1, ecols] = [ex / e, ey / e]
    matrix[2, hcols] = np.array([hx, hy]) * (sign * 2 * deg / (h * (1 + h * h)))
    matrix[3, hcols] = np.array([-hy, hx]) * (deg / (h * h))
    # omega = longitude_periapsis - sign * node, M = longitude - longitude_periapsis.
    matrix[4, ecols] = np.array([-ey, ex]) * (deg / (e * e))
    matrix[4, hcols] = -sign * matrix[3, hcols]
    matrix[5, ecols] = -matrix[4, ecols]
    matrix[5, names.index("mean_longitude_delta_deg")] = 1.0
    return matrix


def choose_mode(requested, batch, regime, active_epoch):
    if requested == "finite_difference":
        return False, None
    if requested not in ("analytic", "auto"):
        raise ValueError("jacobian_mode must be finite_difference, analytic or auto")
    reason = None
    if active_epoch:
        reason = "epoch_derivative_unverified"
    elif regime != "sgp4" and not getattr(batch, "supports_deep_jacobian", False):
        reason = "deep_space_derivative_unsupported"
    elif batch is None or not batch.supports_jacobian:
        reason = "full_rust_observation_jacobian_unavailable"
    if reason and requested == "analytic":
        raise ValueError(f"Analytic OGP fit unavailable ({reason})")
    return reason is None, reason


def fit_evidence(solve, requested, reason, calls, sample_count):
    """Summarize the scaled, active data rows separately from prior information."""
    if solve.jacobian is None:
        raise ValueError("OGP fit ended without a Jacobian for the observability check")
    data = solve.jacobian[: sample_count * 6]
    if solve.rejected_indices:
        data = np.delete(data, solve.rejected_indices, axis=0)
    # Rows have already been weighted by the solver's chosen robust loss.
    _, singular, vh = np.linalg.svd(data, full_matrices=data.shape[0] < data.shape[1])
    names = solve.parameter_names
    data_cov = solve.data_covariance_native
    posterior = solve.covariance_native
    ratio = None
    if data_cov is not None and posterior is not None:
        ratio = {
            name: float(post / var)
            for name, post, var in zip(names, posterior.diagonal(), data_cov.diagonal())
            if var > 0
        }
    return dict(
        requested=requested,
        used="finite_difference" if reason else "analytic",
        fallback_reason=reason,
        parameters=list(names),
        fit_samples=sample_count,
        **calls,
        data_rank=solve.diagnostics["observability"]["data_rank"],
        augmented_rank=solve.diagnostics["observability"]["augmented_rank"],
        active_data_singular_values=singular.tolist(),
        weakest_scaled_combination=dict(zip(names, vh[-1].tolist())),
        data_correlation=None if data_cov is None else correlation_from_covariance(data_cov).tolist(),
        posterior_correlation=None if posterior is None else correlation_from_covariance(posterior).tolist(),
        posterior_to_data_variance=ratio,
        prior_dominated_parameters=[
            row["parameter"] for row in solve.diagnostics["observability"]["parameters"] if row["prior_dominated"]
        ],
    )
