"""Nonlinear ONP arc calibration with a fixed joint state and force prior."""

from dataclasses import dataclass, replace

import numpy as np

from .arc_calibration import ArcCalibration, calibrate_arc
from .covariance import validate_covariance
from .planetary_arc import ArcHistory, ArcParameters
from .weighting import robust_weights


@dataclass(frozen=True)
class ArcIteration:
    """Remaining correction evaluated at one propagated trial."""

    training_rms_sigma: float
    correction_rms_sigma: float
    position_correction_km: float
    weights_converged: bool


@dataclass(frozen=True)
class CorrelatedArcFit:
    """The last propagated solution, its local update and convergence evidence."""

    history: ArcHistory
    local: ArcCalibration
    iterations: tuple[ArcIteration, ...]
    converged: bool

    @property
    def values(self):
        """Parameters used for history. The remaining local update is unapplied."""
        return self.local.linearization

    @property
    def covariance(self):
        return self.local.covariance


def fit_correlated_arc(
    layout: ArcParameters,
    initial_state,
    prior_covariance,
    observed,
    sigma,
    propagate,
    observe,
    *,
    check_time_s,
    position_tolerance_km,
    correction_tolerance_sigma=0.05,
    max_updates=4,
    huber_scale=None,
    max_reweights=15,
    weight_tolerance_sigma=1e-5,
    initial_trial=None,
) -> CorrelatedArcFit:
    """Iterate against training rows and check an unobserved forecast epoch.

    As in fit_planetary_arc, propagate(active_layout, trial) returns an
    ArcHistory and observe(history) returns training predictions and their
    derivatives. Propagate through check_time_s on each trial. Supply the
    original prior mean via layout and initial_state. A different initial_trial
    only changes the first linearization. sigma is independent sensor noise
    in native units per row. Optional Huber weights apply to data alone.

    The stopping checks use the *remaining* linear correction to the computed
    training data and to the predicted position, never a held observation.
    The last exact nonlinear history is returned even when these checks fail.
    Under robust weighting the local covariance conditions on the final
    weights and the local likelihood is not a Gaussian model comparison.
    """
    if any(type(v) is not int or v <= 0 for v in (max_updates, max_reweights)):
        raise ValueError("Expected positive integer iteration limits")
    tolerances = [position_tolerance_km, correction_tolerance_sigma, weight_tolerance_sigma]
    if huber_scale is not None:
        tolerances.append(huber_scale)
    if not np.isfinite(tolerances).all() or min(tolerances) <= 0:
        raise ValueError("Expected positive finite tolerances and Huber scale")
    if not np.isfinite(check_time_s) or check_time_s < 0:
        raise ValueError("Invalid forecast check time")
    mean = layout.initial(initial_state)
    prior = validate_covariance(prior_covariance, len(mean), name="parameter prior").copy()
    y = np.array(observed, dtype=float, copy=True)
    noise = np.broadcast_to(np.asarray(sigma, dtype=float), y.shape).copy()
    if y.ndim != 1 or not y.size or not np.isfinite([y, noise]).all() or min(noise) <= 0:
        raise ValueError("Expected finite training data and positive sigmas")
    trial = mean.copy() if initial_trial is None else np.array(initial_trial, dtype=float, copy=True)
    steps = []
    for iteration in range(max_updates + 1):
        active = replace(layout, forces=layout.at(trial))
        history = propagate(active, trial.copy())
        if history.names != layout.names:
            raise ValueError("Parameter order changed during propagation")
        if not history.times_s[0] <= check_time_s <= history.times_s[-1]:
            raise ValueError("Forecast check time outside propagated arc")
        prediction, design = (np.asarray(v, dtype=float) for v in observe(history))
        args = (layout.names, trial, mean, prior, y, prediction, design)
        fit, stable = _condition_training(args, noise, huber_scale, max_reweights, weight_tolerance_sigma)
        delta = fit.values - trial
        dr = history.partials_at(check_time_s)[:3] @ delta
        step = ArcIteration(
            float(np.sqrt(np.mean(((y - prediction) / noise) ** 2))),
            float(np.sqrt(np.mean(((design @ delta) / noise) ** 2))),
            float(np.linalg.norm(dr)),
            stable,
        )
        steps.append(step)
        converged = (
            (iteration > 0 or initial_trial is None)
            and stable
            and step.correction_rms_sigma <= correction_tolerance_sigma
            and step.position_correction_km <= position_tolerance_km
        )
        if converged:
            break
        trial = fit.values
    return CorrelatedArcFit(history, fit, tuple(steps), converged)


def _condition_training(args, noise, huber_scale, max_reweights, weight_tolerance_sigma):
    """Reweight only the current training block, keeping its input prior fixed."""
    fit = calibrate_arc(*args, sigma=noise)
    stable = huber_scale is None
    if not stable:
        for _ in range(max_reweights):
            weights = robust_weights(fit.residual / noise, loss="huber", f_scale=huber_scale)
            updated = calibrate_arc(*args, sigma=noise / np.sqrt(weights))
            change = np.max(np.abs((updated.residual - fit.residual) / noise))
            fit = updated
            if change <= weight_tolerance_sigma:
                stable = True
                break
    return fit, stable
