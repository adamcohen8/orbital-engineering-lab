from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Sequence

import numpy as np

from sim.estimation import covariance as _covariance
from sim.estimation.covariance import correlation_from_covariance, covariance_from_jacobian, singular_threshold
from sim.estimation.parameters import ParameterSet
from sim.estimation.residual_audit import _residual_serial_statistics
from sim.estimation.weighting import (
    prepare_covariance_whitener,
    robust_weights,
    whiten_residual_with_factor,
)


@dataclass(frozen=True)
class BatchLeastSquaresResult:
    parameter_names: list[str]
    x_native: np.ndarray
    x_scaled: np.ndarray
    residual: np.ndarray
    cost: float
    initial_cost: float
    success: bool
    message: str
    nfev: int
    jacobian: np.ndarray | None = None
    covariance_native: np.ndarray | None = None
    raw_residual: np.ndarray | None = None
    residual_weights: np.ndarray | None = None
    rejected_indices: tuple[int, ...] = ()
    decision_records: tuple[dict[str, Any], ...] = ()
    diagnostics: dict[str, Any] = field(default_factory=dict)
    data_covariance_native: np.ndarray | None = None
    covariance_evidence: dict[str, Any] = field(default_factory=dict)

    @property
    def rms_residual(self) -> float:
        # ``residual`` is the solver objective and therefore contains zeros for
        # sigma-clipped components. Reporting must use the actual post-fit
        # residuals so rejected observations remain visible rather than
        # appearing to be exact fits.
        reported = self.raw_residual if self.raw_residual is not None else self.residual
        return float(np.sqrt(np.mean(np.asarray(reported, dtype=float) ** 2)))


def solve_batch_least_squares(
    parameters: ParameterSet,
    residual_fn_native: Callable[[np.ndarray], np.ndarray],
    *,
    max_nfev: int = 40,
    xtol: float = 1.0e-8,
    ftol: float = 1.0e-8,
    gtol: float = 1.0e-8,
    robust_loss: str = "linear",
    robust_f_scale: float = 1.0,
    sigma_clip_threshold: float | None = None,
    prior_mean_native: np.ndarray | None = None,
    prior_covariance_native: np.ndarray | None = None,
    prior_parameter_names: Sequence[str] | None = None,
    jacobian_fn_native: Callable[[np.ndarray], np.ndarray] | None = None,
    jacobian_step_native: Sequence[float] | np.ndarray | None = None,
    jacobian_scheme: str = "forward",
    residual_batch_fn_native: Callable[[np.ndarray], np.ndarray] | None = None,
    covariance_scale_policy: str = "conservative",
    rank_rtol: float = 0.0,
    derivative_tolerance: float | None = None,
) -> BatchLeastSquaresResult:
    """Solve a scaled nonlinear least-squares problem with auditable weighting.

    jacobian_fn_native returns the finite data-residual Jacobian in native
    parameter units. It must use the same weighting and order as the data
    residual. The solver owns scaling, prior rows, robust loss and clipping.

    Specify jacobian_scheme="central" with explicit native steps to sample
    both sides of each parameter. A bound that prevents one trial selects
    the feasible one-sided difference. The default preserves forward steps.
    An optional derivative_tolerance requires two symmetric stencils at
    the final fit and rejects unstable data sensitivities before handoff.
    """
    if jacobian_fn_native is not None and (
        jacobian_step_native is not None or jacobian_scheme != "forward"
        or residual_batch_fn_native is not None or derivative_tolerance is not None
    ):
        raise ValueError("jacobian_fn_native cannot be combined with numerical derivative options")
    if jacobian_scheme not in ("forward", "central"):
        raise ValueError("jacobian_scheme must be forward or central")
    central = jacobian_scheme == "central"
    if central and jacobian_step_native is None:
        raise ValueError("central differences require jacobian_step_native")

    if derivative_tolerance is not None and (not central or not 0 < derivative_tolerance < 1):
        raise ValueError("derivative_tolerance requires central differences and a value in (0,1)")
    if not np.isfinite(rank_rtol) or not 0 <= rank_rtol < 1:
        raise ValueError("Relative rank tolerance must be in [0, 1).")
    x0_native = parameters.initial_native()
    x0_scaled = parameters.to_scaled(x0_native)
    lower_scaled = parameters.lower_scaled()
    upper_scaled = parameters.upper_scaled()
    if jacobian_step_native is None:
        jacobian_step_scaled = None
    else:
        step_native = np.asarray(jacobian_step_native, dtype=float).reshape(-1)
        if step_native.size != x0_native.size or not np.all(np.isfinite(step_native)) or np.any(step_native <= 0.0):
            raise ValueError("jacobian_step_native must contain one finite positive step per parameter")
        with np.errstate(over="ignore", under="ignore"):
            jacobian_step_scaled = step_native / parameters.scales()
        if not np.all(np.isfinite(jacobian_step_scaled)) or np.any(jacobian_step_scaled <= 0.0):
            raise ValueError("Finite-difference perturbation is not representable in scaled coordinates.")

    loss_key = str(robust_loss or "linear").strip().lower()
    if covariance_scale_policy not in {"absolute", "residual", "conservative"}:
        raise ValueError("covariance_scale_policy must be absolute, residual, or conservative")
    robust_weights(np.zeros(1), loss=loss_key, f_scale=robust_f_scale)
    clip_threshold = None if sigma_clip_threshold is None else float(sigma_clip_threshold)
    if clip_threshold is not None and (not np.isfinite(clip_threshold) or clip_threshold <= 0.0):
        raise ValueError("sigma_clip_threshold must be finite and positive when provided.")

    # SciPy commonly asks for the residual at the same point more than once
    # (initialization, termination, and post-solve reporting).  OD residuals
    # can materialize and propagate a complete deterministic scenario, so a
    # one-point exact cache avoids repeating that work without changing the
    # numerical path or reusing results at merely-nearby parameter vectors.
    residual_cache_key: bytes | None = None
    residual_cache_value: np.ndarray | None = None

    def data_residual_scaled(x_scaled: np.ndarray) -> np.ndarray:
        nonlocal residual_cache_key, residual_cache_value
        scaled = np.ascontiguousarray(np.asarray(x_scaled, dtype=float).reshape(-1))
        key = scaled.tobytes()
        if residual_cache_key == key and residual_cache_value is not None:
            return residual_cache_value.copy()
        # A callback may reuse its scratch array on the next trial. SciPy
        # retains the baseline across finite differences and can modify its
        # working residual for robust losses. Keep both copies independent.
        value = np.array(residual_fn_native(parameters.to_native(scaled)), dtype=float, copy=True).reshape(-1)
        residual_cache_key = key
        residual_cache_value = value.copy()
        return value

    prior_count = 0
    prior_indices = np.array([], dtype=int)
    prior_names: list[str] = []
    if (prior_mean_native is None) != (prior_covariance_native is None):
        raise ValueError("prior_mean_native and prior_covariance_native must be provided together.")
    if prior_mean_native is not None and prior_covariance_native is not None:
        prior_mean = np.asarray(prior_mean_native, dtype=float).reshape(-1)
        if prior_parameter_names is None:
            prior_names = list(parameters.names)
        else:
            prior_names = [str(name) for name in prior_parameter_names]
            if not prior_names or len(prior_names) != len(set(prior_names)):
                raise ValueError("prior_parameter_names must be non-empty and unique when provided.")
            unknown = sorted(set(prior_names) - set(parameters.names))
            if unknown:
                raise ValueError(f"Unknown prior parameter names: {unknown}.")
        prior_indices = np.array([parameters.names.index(name) for name in prior_names], dtype=int)
        if prior_mean.size != prior_indices.size:
            raise ValueError("prior_mean_native must match the selected prior parameter dimension.")
        prior_covariance = np.asarray(prior_covariance_native, dtype=float)
        prior_count = int(prior_mean.size)
        prior_factor = prepare_covariance_whitener(
            prior_covariance,
            dimension=prior_count,
            field_name="parameter prior covariance",
        )
    else:
        prior_mean = None
        prior_covariance = None
        prior_factor = None

    def residual_scaled(x_scaled: np.ndarray) -> np.ndarray:
        data = data_residual_scaled(x_scaled)
        if prior_mean is None or prior_covariance is None:
            return data
        assert prior_factor is not None
        prior = whiten_residual_with_factor(
            parameters.to_native(x_scaled)[prior_indices] - prior_mean,
            prior_factor,
            field_name="parameter prior covariance",
        )
        return np.concatenate((data, prior))

    def residual_batch_scaled(trials: np.ndarray) -> np.ndarray:
        native = np.asarray([parameters.to_native(x) for x in trials])
        data = np.asarray(residual_batch_fn_native(native), dtype=float)
        if data.ndim != 2 or data.shape[0] != len(trials) or not np.all(np.isfinite(data)):
            raise ValueError("batched residuals must be finite (trials, residuals) values")
        if prior_mean is None:
            return data
        priors = np.asarray([whiten_residual_with_factor(x[prior_indices] - prior_mean,
            prior_factor, field_name="parameter prior covariance") for x in native])
        return np.hstack((data, priors))

    initial_residual = residual_scaled(x0_scaled)
    data_shape = (initial_residual.size - prior_count, x0_native.size)
    prior_jacobian = None
    if jacobian_fn_native is not None and prior_factor is not None:
        prior_jacobian = np.linalg.solve(prior_factor, np.eye(x0_native.size)[prior_indices])

    def jacobian_scaled(x_scaled: np.ndarray) -> np.ndarray:
        # SciPy applies robust weighting in place. Never lend it callback storage.
        data = np.asarray(jacobian_fn_native(parameters.to_native(x_scaled)), dtype=float)
        if data.shape != data_shape or not np.isfinite(data).all():
            raise ValueError(f"Native data Jacobian must be finite with shape {data_shape}")
        matrix = data if prior_jacobian is None else np.vstack((data, prior_jacobian))
        scaled = matrix * parameters.scales()
        if not np.isfinite(scaled).all():
            raise ValueError("Non-finite scaled Jacobian")
        return scaled

    initial_cost = 0.5 * float(np.dot(initial_residual, initial_residual))
    result = _run_least_squares(
        residual_scaled,
        jacobian_fn=jacobian_scaled if jacobian_fn_native is not None else None,
        x0_scaled=x0_scaled,
        lower_scaled=lower_scaled,
        upper_scaled=upper_scaled,
        max_nfev=max_nfev,
        xtol=xtol,
        ftol=ftol,
        gtol=gtol,
        robust_loss=loss_key,
        robust_f_scale=float(robust_f_scale),
        jacobian_step_scaled=jacobian_step_scaled,
        central=central,
        native_scales=parameters.scales(),
        residual_batch_fn=residual_batch_scaled if residual_batch_fn_native is not None else None,
    )
    raw_first = residual_scaled(np.asarray(result.x, dtype=float))
    data_count = int(raw_first.size - prior_count)
    rejected = np.zeros(raw_first.size, dtype=bool)
    # A budget-limited iterate can still be the initial guess. Freezing
    # rejections there can discard the signal and turn failure into success.
    if clip_threshold is not None and data_count > 0 and result.success:
        candidates = np.abs(raw_first[:data_count]) > clip_threshold
        if int(np.count_nonzero(~candidates)) >= int(x0_scaled.size):
            rejected[:data_count] = candidates
    if np.any(rejected):
        first_x = np.asarray(result.x, dtype=float)

        def clipped_residual(x_scaled: np.ndarray) -> np.ndarray:
            values = residual_scaled(x_scaled)
            values[rejected] = 0.0
            return values

        def clipped_jacobian(x_scaled: np.ndarray) -> np.ndarray:
            matrix = jacobian_scaled(x_scaled)
            matrix[rejected] = 0.0
            return matrix

        def clipped_batch(trials: np.ndarray) -> np.ndarray:
            values = residual_batch_scaled(trials).copy()
            values[:, rejected] = 0.0
            return values

        result = _run_least_squares(
            clipped_residual,
            jacobian_fn=clipped_jacobian if jacobian_fn_native is not None else None,
            x0_scaled=first_x,
            lower_scaled=lower_scaled,
            upper_scaled=upper_scaled,
            max_nfev=max_nfev,
            xtol=xtol,
            ftol=ftol,
            gtol=gtol,
            robust_loss=loss_key,
            robust_f_scale=float(robust_f_scale),
            jacobian_step_scaled=jacobian_step_scaled,
            central=central,
            native_scales=parameters.scales(),
            residual_batch_fn=clipped_batch if residual_batch_fn_native is not None else None,
        )
    x_scaled = np.asarray(result.x, dtype=float)
    raw_residual = residual_scaled(x_scaled)
    residual = raw_residual.copy()
    residual[rejected] = 0.0
    weights = robust_weights(raw_residual, loss=loss_key, f_scale=float(robust_f_scale))
    weights[rejected] = 0.0
    jac_scaled = None if getattr(result, "jac", None) is None else np.asarray(result.jac, dtype=float)
    cov_native = None
    data_cov_native = None
    insufficient_residual_dof = False
    if jac_scaled is not None and residual.size >= x_scaled.size:
        scale = parameters.scales()
        active = ~rejected[:data_count]
        data_jac = jac_scaled[:data_count][active]
        data_residual = residual[:data_count][active]
        estimated_scale = covariance_scale_policy == "residual"
        data_dimension = _svd_diagnostics(data_jac, rank_rtol)[0] if estimated_scale else len(scale)
        residual_dof = len(data_residual) - data_dimension
        insufficient_residual_dof = estimated_scale and residual_dof <= 0
        if not insufficient_residual_dof:
            # A measurement variance multiplier applies only to data information.
            variance = float(data_residual @ data_residual / max(residual_dof, 1))
            variance = (1.0 if covariance_scale_policy == "absolute" else
                        max(variance, 1.0) if covariance_scale_policy == "conservative" else variance)
            effective_jac = np.vstack((data_jac / np.sqrt(max(variance, np.finfo(float).tiny)),
                                       jac_scaled[data_count:]))
            try:
                cov_native = covariance_from_jacobian(effective_jac, np.zeros(len(effective_jac)),
                                                      scale_policy="absolute", rank_rtol=rank_rtol) * np.outer(scale, scale)
            except ValueError:
                pass  # No finite covariance in an unobservable augmented direction.
            # With absolute weights and no prior rows, the effective matrix
            # is exactly the active data Jacobian divided by one. Keep the
            # separately writable result, without a second identical SVD.
            # Retain both evaluations for exceptional numerical conditions.
            if (
                prior_count == 0 and covariance_scale_policy == "absolute"
                and _can_reuse_svd() and type(cov_native) is np.ndarray
                and cov_native.dtype == float and np.isfinite(cov_native).all()
            ):
                data_cov_native = cov_native.copy()
            else:
                try:
                    data_cov_native = covariance_from_jacobian(data_jac, data_residual,
                        scale_policy=covariance_scale_policy, rank_rtol=rank_rtol) * np.outer(scale, scale)
                except ValueError:
                    pass
    diagnostics = _batch_diagnostics(
        jacobian=jac_scaled,
        covariance_native=cov_native,
        data_covariance_native=data_cov_native,
        x_scaled=x_scaled,
        lower_scaled=lower_scaled,
        upper_scaled=upper_scaled,
        parameters=parameters,
        raw_residual=raw_residual,
        rejected=rejected,
        data_count=data_count,
        prior_count=prior_count,
        prior_parameter_indices=prior_indices,
        prior_parameter_names=prior_names,
        robust_loss=loss_key,
        robust_f_scale=float(robust_f_scale),
        solver_success=bool(getattr(result, "success", False)),
        rank_rtol=rank_rtol,
    )
    if jacobian_fn_native is not None:
        diagnostics["jacobian_scheme"] = "native_callback"
    if central:
        diagnostics["jacobian_scheme"] = jacobian_scheme
        diagnostics["jacobian_step_native"] = step_native.tolist()
    if derivative_tolerance is not None:
        from .derivative_checks import check_central_steps

        # Verify absolute native perturbations independently of optimizer scaling.
        point = parameters.to_native(x_scaled)
        if (
            np.any(x_scaled - jacobian_step_scaled < lower_scaled)
            or np.any(x_scaled + jacobian_step_scaled > upper_scaled)
            or np.any(point - step_native < parameters.lower_native())
            or np.any(point + step_native > parameters.upper_native())
        ):
            raise ValueError("Cannot verify symmetric steps at a parameter bound")
        check = check_central_steps(
            lambda x: np.asarray(residual_fn_native(x), dtype=float).reshape(-1)[~rejected[:data_count]],
            point,
            step_native,
            tolerance=derivative_tolerance,
        )
        diagnostics["derivative_check"] = check.evidence()
        if not check.stable:
            raise ValueError(f"Unstable final data Jacobian: {check.evidence()}")
    unavailable_status = (
        "unavailable_insufficient_residual_dof"
        if insufficient_residual_dof and diagnostics["observability"]["augmented_rank"] == len(x_scaled)
        else "unavailable_rank_deficient"
    )
    covariance_evidence = {
        "method": "whitened_jacobian_svd", "scale_policy": covariance_scale_policy,
        "data_covariance_available": data_cov_native is not None,
        "posterior_covariance_available": cov_native is not None,
        "prior_information_included": prior_count > 0,
        "prior_information_rescaled": False,
        # A budget-limited iterate can have full-rank curvature even at
        # the initial guess. Keep that matrix for diagnostics only.
        "status": (unavailable_status if cov_native is None else
                   "unconverged_local_approximation" if not result.success else
                   "conditional_on_selected_data_or_bounds" if np.any(rejected) or diagnostics["bound_activity"] else
                   "robust_local_approximation" if loss_key != "linear" else "formal_local_gaussian"),
        "empirically_calibrated": False,
        "nullspace_policy": "no_finite_full_covariance",
    }
    diagnostics["covariance"] = covariance_evidence
    decision_records = tuple(
        {
            "residual_index": int(index),
            "standardized_residual": float(raw_residual[index]),
            "robust_weight": float(weights[index]),
            "accepted": not bool(rejected[index]),
            "reasons": ["sigma_clip_threshold_exceeded"]
            if bool(rejected[index])
            else (["robust_loss_downweight"] if float(weights[index]) < 1.0 - 1.0e-12 else []),
        }
        for index in range(data_count)
    )
    return BatchLeastSquaresResult(
        parameter_names=parameters.names,
        x_native=parameters.to_native(x_scaled),
        x_scaled=x_scaled,
        residual=residual,
        cost=0.5 * float(np.dot(residual, residual)),
        initial_cost=initial_cost,
        success=bool(getattr(result, "success", False)),
        message=str(getattr(result, "message", "")),
        nfev=int(getattr(result, "nfev", 0)),
        jacobian=jac_scaled,
        covariance_native=cov_native,
        raw_residual=raw_residual,
        residual_weights=weights,
        rejected_indices=tuple(int(index) for index in np.flatnonzero(rejected[:data_count])),
        decision_records=decision_records,
        diagnostics=diagnostics,
        data_covariance_native=data_cov_native,
        covariance_evidence=covariance_evidence,
    )


def _run_least_squares(
    residual_fn: Callable[[np.ndarray], np.ndarray],
    *,
    x0_scaled: np.ndarray,
    lower_scaled: np.ndarray,
    upper_scaled: np.ndarray,
    max_nfev: int,
    xtol: float,
    ftol: float,
    gtol: float,
    robust_loss: str,
    robust_f_scale: float,
    jacobian_fn: Callable[[np.ndarray], np.ndarray] | None = None,
    jacobian_step_scaled: np.ndarray | None = None,
    native_scales: np.ndarray | None = None,
    central: bool = False,
    residual_batch_fn: Callable[[np.ndarray], np.ndarray] | None = None,
) -> Any:
    try:
        from scipy.optimize import least_squares  # type: ignore
    except Exception:

        def fallback_residual(x_scaled: np.ndarray) -> np.ndarray:
            raw = np.asarray(residual_fn(x_scaled), dtype=float).reshape(-1)
            weights = robust_weights(raw, loss=robust_loss, f_scale=robust_f_scale)
            return np.sqrt(weights) * raw

        def fallback_jacobian(x_scaled: np.ndarray) -> np.ndarray:
            matrix = jacobian_fn(x_scaled)
            if robust_loss == "linear":
                return matrix
            # Differentiate the fallback objective sqrt(w(r)) * r, including
            # the weight derivative. SciPy handles its own robust transform.
            raw = residual_fn(x_scaled)
            w = robust_weights(raw, loss=robust_loss, f_scale=robust_f_scale)
            if robust_loss == "soft_l1":
                factor = (1.0 + w * w) / 2.0
            elif robust_loss == "huber":
                factor = np.where(w < 1.0, 0.5, 1.0)
            elif robust_loss == "cauchy":
                factor = w
            else:  # arctan
                factor = 2.0 * w - 1.0
            return matrix * (np.sqrt(w) * factor)[:, None]

        return _solve_gauss_newton_fallback(
            fallback_residual,
            jacobian_fn=fallback_jacobian if jacobian_fn is not None else None,
            x0_scaled=x0_scaled,
            lower_scaled=lower_scaled,
            upper_scaled=upper_scaled,
            max_nfev=max_nfev,
            xtol=xtol,
            jacobian_step_scaled=jacobian_step_scaled,
            native_scales=native_scales,
            central=central,
        )
    jacobian = "2-point" if jacobian_fn is None else jacobian_fn
    if jacobian_step_scaled is not None:
        steps = np.asarray(jacobian_step_scaled, dtype=float).reshape(-1)

        def absolute_step_jacobian(x_scaled: np.ndarray) -> np.ndarray:
            x = np.asarray(x_scaled, dtype=float).reshape(-1)
            baseline = np.asarray(residual_fn(x), dtype=float).reshape(-1)
            return _finite_difference_jacobian(
                residual_fn, x, baseline, steps=steps, lower=lower_scaled,
                upper=upper_scaled, central=central, batch_fn=residual_batch_fn, native_scales=native_scales,
            )

        jacobian = absolute_step_jacobian
    return least_squares(
        residual_fn,
        x0_scaled,
        jac=jacobian,
        bounds=(lower_scaled, upper_scaled),
        max_nfev=max_nfev,
        xtol=xtol,
        ftol=ftol,
        gtol=gtol,
        x_scale=np.ones_like(x0_scaled),
        loss=robust_loss,
        f_scale=robust_f_scale,
    )


def _batch_diagnostics(
    *,
    jacobian: np.ndarray | None,
    covariance_native: np.ndarray | None,
    data_covariance_native: np.ndarray | None,
    x_scaled: np.ndarray,
    lower_scaled: np.ndarray,
    upper_scaled: np.ndarray,
    parameters: ParameterSet,
    raw_residual: np.ndarray,
    rejected: np.ndarray,
    data_count: int,
    prior_count: int,
    prior_parameter_indices: np.ndarray,
    prior_parameter_names: list[str],
    robust_loss: str,
    robust_f_scale: float,
    solver_success: bool,
    rank_rtol: float,
) -> dict[str, Any]:
    parameter_count = int(x_scaled.size)
    if jacobian is None:
        data_jacobian = np.empty((0, parameter_count), dtype=float)
        augmented_jacobian = data_jacobian
    else:
        augmented_jacobian = np.asarray(jacobian, dtype=float)
        data_jacobian = augmented_jacobian[:data_count]
    data_rank, data_singular_values, data_condition = _svd_diagnostics(data_jacobian, rank_rtol)
    # These are the same rows when no prior was appended. The diagnostics
    # use a values-only SVD, distinct from the covariance decomposition.
    if data_jacobian.shape == augmented_jacobian.shape and _can_reuse_svd() and np.isfinite(data_singular_values).all():
        # Rebuild independent Python scalars as well as the result list.
        augmented_rank = int(np.intp(data_rank))
        augmented_condition = None if data_condition is None else float(np.float64(data_condition))
        augmented_singular_values = np.asarray(data_singular_values, dtype=float).tolist()
    else:
        augmented_rank, augmented_singular_values, augmented_condition = _svd_diagnostics(augmented_jacobian, rank_rtol)
    bound_records = []
    for index, name in enumerate(parameters.names):
        tolerance = 1.0e-7 * max(1.0, abs(float(x_scaled[index])))
        at_lower = abs(float(x_scaled[index] - lower_scaled[index])) <= tolerance
        at_upper = abs(float(upper_scaled[index] - x_scaled[index])) <= tolerance
        if at_lower or at_upper:
            bound_records.append(
                {
                    "parameter": name,
                    "bound": "lower" if at_lower else "upper",
                    "scaled_value": float(x_scaled[index]),
                }
            )
    correlation = None
    if covariance_native is not None:
        try:
            correlation = correlation_from_covariance(covariance_native)
        except ValueError:
            correlation = None
    # A prior can decorrelate the posterior without adding any data information.
    data_correlation = correlation
    if prior_count:
        data_correlation = None
        if data_covariance_native is not None:
            try:
                # An exact fit under residual scaling can yield zero variance.
                # Correlations depend on geometry alone in that case.
                geometry = data_covariance_native
                if np.any(np.diag(geometry) <= 0.0):
                    geometry = covariance_from_jacobian(
                        data_jacobian, np.zeros(data_count), scale_policy="absolute", rank_rtol=rank_rtol,
                    )
                data_correlation = correlation_from_covariance(geometry)
            except ValueError:
                pass
    parameter_diagnostics = []
    prior_index_set = set(prior_parameter_indices.tolist())
    for index, name in enumerate(parameters.names):
        column_norm = (
            float(np.linalg.norm(data_jacobian[:, index]))
            if data_jacobian.ndim == 2 and data_jacobian.shape[0]
            else 0.0
        )
        max_abs_correlation = None
        if data_correlation is not None and data_correlation.shape == (parameter_count, parameter_count):
            peers = np.delete(np.abs(data_correlation[index]), index)
            max_abs_correlation = float(np.max(peers)) if peers.size else 0.0
        identifiable = bool(
            data_rank >= parameter_count
            and (not prior_count or data_correlation is not None)
            and column_norm > 1.0e-10
            and (max_abs_correlation is None or max_abs_correlation < 0.9999)
        )
        prior_dominated = index in prior_index_set and (
            not identifiable or (
                covariance_native is not None and data_covariance_native is not None
                and covariance_native[index, index] < 0.5 * data_covariance_native[index, index]
            )
        )
        parameter_diagnostics.append(
            {
                "parameter": name,
                "data_jacobian_column_norm": column_norm,
                "max_abs_correlation": max_abs_correlation,
                "identifiable": identifiable,
                "prior_dominated": bool(prior_dominated),
            }
        )
    active_data = np.asarray(raw_residual[:data_count], dtype=float)[~rejected[:data_count]]
    whiteness = _residual_whiteness(active_data)
    rejected_count = int(np.count_nonzero(rejected[:data_count]))
    rejected_fraction = float(rejected_count / data_count) if data_count else 0.0
    if not np.all(np.isfinite(raw_residual)):
        failure_classification = "numerical_failure"
    elif data_count and float(np.max(np.abs(raw_residual[:data_count]))) >= 1.0e8:
        failure_classification = "propagation_failure"
    elif data_rank < parameter_count:
        failure_classification = "non_observability"
    elif not solver_success:
        failure_classification = "solver_failure"
    elif bound_records:
        failure_classification = "bound_saturation"
    elif rejected_count >= 3 and rejected_fraction >= 0.2:
        failure_classification = "bad_data"
    elif rejected_count:
        failure_classification = "data_contamination_handled"
    else:
        failure_classification = "none"
    return {
        "schema_version": 1,
        "failure_classification": failure_classification,
        "parameter_scaling": [
            {"parameter": name, "native_scale": float(scale)}
            for name, scale in zip(parameters.names, parameters.scales(), strict=True)
        ],
        "prior": {
            "enabled": prior_count > 0,
            "residual_count": prior_count,
            "parameter_names": list(prior_parameter_names),
        },
        "robust_processing": {
            "loss": robust_loss,
            "f_scale": robust_f_scale,
            "rejected_residual_count": rejected_count,
            "rejected_residual_fraction": rejected_fraction,
            "accepted_residual_count": int(np.count_nonzero(~rejected[:data_count])),
        },
        "observability": {
            "parameter_count": parameter_count,
            "data_residual_count": data_count,
            **({"data_correlation_matrix": None if data_correlation is None else data_correlation.tolist()}
               if prior_count else {}),
            "data_rank": data_rank,
            "data_full_rank": data_rank >= parameter_count,
            "data_condition_number": data_condition,
            "data_singular_values": data_singular_values,
            "augmented_rank": augmented_rank,
            "augmented_condition_number": augmented_condition,
            "augmented_singular_values": augmented_singular_values,
            "parameters": parameter_diagnostics,
        },
        "correlation_matrix": None if correlation is None else correlation.tolist(),
        "bound_activity": bound_records,
        "residual_whiteness": whiteness,
    }


def _svd_diagnostics(matrix: np.ndarray, rank_rtol: float = 0.0) -> tuple[int, list[float], float | None]:
    array = np.asarray(matrix, dtype=float)
    if array.ndim != 2 or array.size == 0 or not np.all(np.isfinite(array)):
        return 0, [], None
    singular_values = np.linalg.svd(array, compute_uv=False)
    if singular_values.size == 0:
        return 0, [], None
    tolerance = singular_threshold(array.shape, float(singular_values[0]), rank_rtol=rank_rtol)
    rank = int(np.count_nonzero(singular_values > tolerance))
    smallest = float(singular_values[-1])
    condition = None if rank < array.shape[1] else float(singular_values[0] / smallest)
    return rank, [float(value) for value in singular_values], condition


_COVARIANCE = covariance_from_jacobian
_DIAGNOSTICS = _svd_diagnostics
_THRESHOLD = singular_threshold
_SVD = np.linalg.svd


def _can_reuse_svd() -> bool:
    # A replacement can be stateful or signal on its second call. Preserve
    # both calls for hooks and nonstandard floating-point reporting modes.
    return (
        covariance_from_jacobian is _COVARIANCE
        and _svd_diagnostics is _DIAGNOSTICS
        and singular_threshold is _THRESHOLD
        and _covariance.singular_threshold is _THRESHOLD
        and np.linalg.svd is _SVD
        and np.geterr() == {"divide": "warn", "over": "warn", "under": "ignore", "invalid": "warn"}
    )


def _residual_whiteness(residual: np.ndarray) -> dict[str, Any]:
    values = np.asarray(residual, dtype=float).reshape(-1)
    if values.size < 2:
        return {
            "sample_count": int(values.size),
            "lag1_autocorrelation": None,
            "durbin_watson": None,
            "status": "insufficient_samples",
        }
    lag1, durbin_watson = _residual_serial_statistics(values)
    return {
        "sample_count": int(values.size),
        "lag1_autocorrelation": lag1,
        "durbin_watson": durbin_watson,
        "status": "computed",
    }


@dataclass
class _FallbackResult:
    x: np.ndarray
    fun: np.ndarray
    jac: np.ndarray
    success: bool
    message: str
    nfev: int


def _solve_gauss_newton_fallback(
    residual_fn: Callable[[np.ndarray], np.ndarray],
    *,
    x0_scaled: np.ndarray,
    lower_scaled: np.ndarray,
    upper_scaled: np.ndarray,
    max_nfev: int,
    xtol: float,
    jacobian_fn: Callable[[np.ndarray], np.ndarray] | None = None,
    jacobian_step_scaled: np.ndarray | None = None,
    native_scales: np.ndarray | None = None,
    central: bool = False,
) -> _FallbackResult:
    x = np.clip(np.asarray(x0_scaled, dtype=float), lower_scaled, upper_scaled)
    r = residual_fn(x)
    nfev = 1
    last_j = np.zeros((r.size, x.size), dtype=float)
    damping = 1.0e-3
    # A fallback iteration forms a finite-difference Jacobian, so it consumes
    # many residual evaluations compared with SciPy's trust-region step. Treat
    # max_nfev as the caller's iteration-scale budget and expand it into an
    # actual residual-evaluation ceiling for the finite-difference path.
    max_residual_evals = max(int(max_nfev), int(max_nfev) * (2 * int(x.size) + 1))
    for _ in range(max(max_nfev - 1, 0)):
        if jacobian_fn is None:
            j = _finite_difference_jacobian(
                residual_fn, x, r, steps=jacobian_step_scaled,
                lower=lower_scaled, upper=upper_scaled, central=central, native_scales=native_scales,
            )
            if jacobian_step_scaled is None:
                nfev += 2 * x.size
            else:
                nfev += x.size
                if central:
                    nfev += int(np.sum((x + jacobian_step_scaled <= upper_scaled)
                                       & (x - jacobian_step_scaled >= lower_scaled)))
        else:
            j = jacobian_fn(x)
        last_j = j
        base_cost = float(np.dot(r, r))
        gradient = j.T @ r
        if float(np.linalg.norm(gradient, ord=np.inf)) <= xtol:
            return _FallbackResult(x=x, fun=r, jac=j, success=True, message="fallback gradient convergence", nfev=nfev)
        accepted = False
        try:
            gn_step, *_ = np.linalg.lstsq(j, -r, rcond=None)
        except np.linalg.LinAlgError:
            gn_step = np.zeros_like(x)
        alpha = 1.0
        for _ls in range(8):
            if float(np.linalg.norm(alpha * gn_step)) <= xtol * (xtol + float(np.linalg.norm(x))):
                return _FallbackResult(x=x, fun=r, jac=j, success=True, message="fallback step convergence", nfev=nfev)
            trial = np.clip(x + alpha * gn_step, lower_scaled, upper_scaled)
            r_trial = residual_fn(trial)
            nfev += 1
            if float(np.dot(r_trial, r_trial)) < base_cost:
                x, r = trial, r_trial
                accepted = True
                damping = max(damping * 0.3, 1.0e-12)
                break
            alpha *= 0.5
        if accepted:
            if nfev >= max_residual_evals:
                break
            continue
        jt_j = j.T @ j
        diag = np.maximum(np.diag(jt_j), 1.0)
        for _ls in range(12):
            lhs = jt_j + damping * np.diag(diag)
            try:
                step = np.linalg.solve(lhs, -gradient)
            except np.linalg.LinAlgError:
                step, *_ = np.linalg.lstsq(lhs, -gradient, rcond=None)
            if float(np.linalg.norm(step)) <= xtol * (xtol + float(np.linalg.norm(x))):
                return _FallbackResult(x=x, fun=r, jac=j, success=True, message="fallback step convergence", nfev=nfev)
            trial = np.clip(x + step, lower_scaled, upper_scaled)
            r_trial = residual_fn(trial)
            nfev += 1
            if float(np.dot(r_trial, r_trial)) < base_cost:
                x, r = trial, r_trial
                accepted = True
                damping = max(damping * 0.3, 1.0e-12)
                break
            damping = min(damping * 10.0, 1.0e12)
        if not accepted:
            return _FallbackResult(x=x, fun=r, jac=j, success=False, message="fallback damped step stalled", nfev=nfev)
        if nfev >= max_residual_evals:
            break
    if jacobian_fn is not None:
        last_j = jacobian_fn(x)
    return _FallbackResult(x=x, fun=r, jac=last_j, success=False, message="fallback max evaluations reached", nfev=nfev)


def _finite_difference_jacobian(
    residual_fn: Callable[[np.ndarray], np.ndarray],
    x: np.ndarray,
    r0: np.ndarray,
    *,
    steps: np.ndarray | None = None,
    lower: np.ndarray | None = None,
    upper: np.ndarray | None = None,
    central: bool = False,
    batch_fn: Callable[[np.ndarray], np.ndarray] | None = None,
    native_scales: np.ndarray | None = None,
) -> np.ndarray:
    if steps is not None:
        trials = []
        pairs = []
        for idx, step in enumerate(steps):
            plus = upper is None or x[idx] + step <= upper[idx]
            minus = lower is None or x[idx] - step >= lower[idx]
            if not (plus or minus):
                raise ValueError("finite-difference step does not fit within parameter bounds")
            # The callback sees rounded native coordinates. Use their actual
            # separation, expressed in optimizer units, even at a bound.
            scale = 1.0 if native_scales is None else float(native_scales[idx])
            origin = float(x[idx]) * scale
            first = len(trials)
            trial = x.copy()
            trial[idx] += step if plus else -step
            start = float(trial[idx]) * scale
            if not np.isfinite(origin) or not np.isfinite(start) or (start <= origin if plus else start >= origin):
                raise ValueError("Finite-difference perturbation is not representable in native coordinates.")
            trials.append(trial)
            end, second = origin, None
            if central and plus and minus:
                trial = x.copy()
                trial[idx] -= step
                end, second = float(trial[idx]) * scale, first + 1
                if not np.isfinite(end) or end >= origin:
                    raise ValueError("Finite-difference perturbation is not representable in native coordinates.")
                trials.append(trial)
            width = (start - end) / scale
            if not np.isfinite(width) or not width:
                raise ValueError("Finite-difference span is not representable.")
            pairs.append((first, second, width))
        if batch_fn is None:
            rows = [np.asarray(residual_fn(t), dtype=float).reshape(-1) for t in trials]
        else:
            rows = np.asarray(batch_fn(np.asarray(trials)), dtype=float)
            if len(rows) != len(trials):
                raise ValueError("batched finite-difference residual count changed")
        if any(row.shape != r0.shape for row in rows):
            raise ValueError("finite-difference residual dimension changed")
        return np.column_stack([
            (rows[i] - (r0 if j is None else rows[j])) / width for i, j, width in pairs
        ])
    j = np.zeros((r0.size, x.size), dtype=float)
    for idx in range(x.size):
        step = max(1.0e-6, abs(float(x[idx])) * 1.0e-6)
        xp = x.copy()
        xm = x.copy()
        xp[idx] += step
        xm[idx] -= step
        rp = residual_fn(xp)
        rm = residual_fn(xm)
        j[:, idx] = (rp - rm) / (2.0 * step)
    return j
