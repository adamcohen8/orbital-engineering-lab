"""Precision ONP laser fits with fit-only REML or a frozen stochastic linearization."""

from __future__ import annotations

import numpy as np

from sim.estimation.forecast_verification import score_correlated_innovations
from sim.estimation.sequential_od import SequentialODConfig
from sim.pro_slr_od.measurement_policy import require_complete_measurement_models
from sim.pro_slr_od.media import two_way_optical_media_correction
from sim.pro_slr_od.native import try_slr_context
from sim.pro_slr_od.noise_estimation import estimate_session_noise
from sim.pro_slr_od.pooled_forecast import _condition, _mask_reserved, _ranges
from sim.slr_tracking import _require_single_slr_target


def _noise(rows, residual, design, drift):
    try:
        return estimate_session_noise(rows, residual, design, include_session_drift=drift)
    except ValueError as err:
        if str(err) != "SLR training-noise optimization did not converge.":
            raise
    # Restricted contrasts annihilate fixed effects. Center them to improve
    # numerical precision of the training likelihood for a distant seed.
    scales = np.linalg.norm(design, axis=0)
    if np.any(scales == 0):
        raise ValueError("Unobservable laser state")
    shift = np.linalg.lstsq(design / scales, residual, rcond=1.0e-13)[0] / scales
    law, receipt = estimate_session_noise(rows, residual - design @ shift, design, include_session_drift=drift)
    receipt.update(removed_fixed_effect_native=shift.tolist(), recovery="training_only_fixed_effect_recentering")
    return law, receipt


def _frozen_matrices(anchor, observed, initial, size, scales, weights):
    """Rebuild a joint law without reading any reserved observations."""

    def array(key, shape):
        x = np.asarray(anchor[key], dtype=float)
        if x.shape != shape or not np.isfinite(x).all():
            raise ValueError(f"Invalid frozen laser {key}")
        return x

    if not np.array_equal(array("fit", observed.shape), observed) or not np.array_equal(
        array("initial", (6,)), initial
    ):
        raise ValueError("Laser linearization differs from fit arc or initial state")
    scale = np.asarray(scales, dtype=float)
    w = np.asarray(weights, dtype=float)
    if (
        scale.shape != (6,)
        or w.shape != (6,)
        or not np.all(np.isfinite(w) & (w > 0) & np.isfinite(scale) & (scale >= 0))
    ):
        raise ValueError("Expected six scale factors and six positive variance multipliers")
    # The fixed component already incorporates the original floor scale.
    covariance = w[0] * array("fixed", (size, size)) + np.einsum(
        "i,ijk->jk", w[1:] * scale[1:], array("components", (5, size, size))
    )
    if not np.allclose(covariance, covariance.T, rtol=1.0e-9, atol=1.0e-16):
        raise ValueError("Asymmetric laser covariance")
    np.linalg.cholesky(covariance)
    return array("design", (size, 6)), covariance


def fit_native_slr(
    rows,
    orbit,
    *,
    initial,
    fit_count,
    holdout_count,
    include_session_drift=True,
    linearization=None,
    scales=None,
    weights=None,
):
    """Predict reserved normal points without using their observed ranges in estimation.

    The optional fixed-design route takes an independently prepared fit-only
    design and covariance components. Its nonlinear defect must fall below 1 mm.
    """
    m, n = fit_count, holdout_count
    if any(type(i) is not int for i in (m, n)) or m < 8 or n < 1 or m + n > len(rows) or len(rows) > 1000:
        raise ValueError("Invalid precision laser partition")
    if type(include_session_drift) is not bool:
        raise ValueError("Expected Boolean session drift")
    ids = [r["measurement_id"] for r in rows]
    t = np.asarray([r["time_s"] for r in rows], dtype=float)
    if len(set(ids)) != len(rows) or not np.isfinite(t).all() or np.any(np.diff(t) < 0) or t[0] < 0 or t[m] <= t[m - 1]:
        raise ValueError("Laser epochs must be chronological with unique IDs and a clean fit boundary")
    state = np.array(initial, dtype=float, copy=True)
    if state.shape != (6,) or not np.isfinite(state).all():
        raise ValueError("Expected an initial six-state vector")
    _require_single_slr_target(rows)
    require_complete_measurement_models(rows)
    blind = _mask_reserved(rows[:m], rows[m:])
    context = try_slr_context(
        blind,
        initial_time_s=0.0,
        propagator=orbit.propagator,
        context=orbit.context,
        config=SequentialODConfig(integration_substep_s=orbit.step_s),
        environment=orbit.environment,
        frame_model="hpop_like",
        eop_path=orbit.environment["spherical_harmonics_eop_path"],
        range_correction_model=two_way_optical_media_correction,
        prediction_backend="rust",
        relative_light_time=True,
        earth_shapiro_mu_km3_s2=orbit.context.mu_km3_s2,
    )
    if context is None:
        raise ValueError("Native precision SLR context unavailable")
    y = _ranges(blind[:m])
    history = []
    if linearization is None:
        if scales is not None or weights is not None:
            raise ValueError("Frozen weights require a fit-only linearization")
        for i in range(8):
            nominal, design = context.sensitivities(state, {})
            residual = y - nominal[:m]
            if i == 0:
                law, noise = _noise(blind[:m], residual, design[:m], include_session_drift)
                joint = law.covariance_km2(blind)
            delta, correction, cov = _condition(design, joint, residual)
            history.append(dict(delta=delta.tolist()))
            if np.linalg.norm(delta[:3]) < 1.0e-6 and np.linalg.norm(delta[3:]) < 1.0e-9:
                predicted = nominal[m:] + correction
                break
            state += delta
        else:
            raise ValueError("Native session GLS did not converge in eight iterations")
    else:
        design, joint = _frozen_matrices(linearization, y, state, len(rows), scales, weights)
        noise = dict(method="fixed_design", scales=list(scales), weights=list(weights))
        nominal = context.predict(state, {})
        for _ in range(5):
            delta, correction, cov = _condition(design, joint, y - nominal[:m])
            updated = context.predict(state + delta, {})
            defect = float(np.max(np.abs(updated - (nominal + design @ delta))) * 1.0e3)
            history.append(dict(delta=delta.tolist(), defect_m=defect))
            state += delta
            nominal = updated
            if defect < 1.0e-3:
                predicted = updated[m:] + correction - design[m:] @ delta
                break
        else:
            raise ValueError("Frozen laser linearization exceeds 1 mm defect")
    errors = (_ranges(rows[-n:]) - predicted[-n:]) * 1.0e3
    shape = cov[-n:, -n:] * 1.0e6
    score = score_correlated_innovations(errors, shape, sample_ids=ids[-n:], arc_id="slr_geodetic")
    return dict(
        schema="oel.geodetic_slr.v1",
        model=orbit.identity(),
        initial_state_eci_km_km_s=state.tolist(),
        fit_count=m,
        holdout_count=n,
        validation_count=len(rows) - m - n,
        fit_ids=ids[:m],
        holdout_ids=ids[-n:],
        fit_rms_m=float(np.sqrt(np.mean((y - nominal[:m]) ** 2)) * 1.0e3),
        iterations=history,
        noise=noise,
        errors_m=errors.tolist(),
        predicted_km=predicted[-n:].tolist(),
        covariance_m2=shape.tolist(),
        rms_m=float(np.sqrt(np.mean(errors**2))),
        score=score,
        holdout_assimilated=False,
    )
