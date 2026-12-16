"""Small Mars-centered OD study used to exercise the X2/I.4 path.

The fixture is intentionally synthetic.  It uses the public Mars planetary
engine and the shared Cartesian batch solver, with disjoint fit and holdout
epochs.  It is a model-closure control, not a substitute for a calibrated MRO
radio arc: :mod:`sim.estimation.mro_odf` keeps that real-data boundary explicit.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from sim.estimation.cartesian_od import fit_cartesian
from sim.estimation.od_dynamics import CartesianEstimate, PlanetaryONP
from sim.scenarios import ScenarioArtifact

_TRUTH_STATE = np.array([3546.19, 0.0, 0.0, 0.0, 3.48, 0.2], dtype=float)


@dataclass(frozen=True)
class SyntheticMarsODResult:
    """Traceable fit/holdout result for the public Mars model-closure fixture."""

    model: dict[str, Any]
    truth_state: np.ndarray
    prior_state: np.ndarray
    posterior_state: np.ndarray
    fit_epochs_s: tuple[float, ...]
    holdout_epochs_s: tuple[float, ...]
    fit_position_rms_km: float
    fit_velocity_rms_km_s: float
    holdout_position_rms_km: float
    holdout_velocity_rms_km_s: float
    solver_success: bool
    solver_message: str

    def __post_init__(self) -> None:
        for name in ("truth_state", "prior_state", "posterior_state"):
            value = np.asarray(getattr(self, name), dtype=float).copy()
            if value.shape != (6,) or not np.isfinite(value).all():
                raise ValueError(f"{name} must be a finite six-vector")
            value.flags.writeable = False
            object.__setattr__(self, name, value)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": "oel.synthetic_mars_od.v1",
            "study_kind": "synthetic_model_closure",
            "model": self.model,
            "truth_state": self.truth_state.tolist(),
            "prior_state": self.prior_state.tolist(),
            "posterior_state": self.posterior_state.tolist(),
            "fit_epochs_s": list(self.fit_epochs_s),
            "holdout_epochs_s": list(self.holdout_epochs_s),
            "fit_position_rms_km": self.fit_position_rms_km,
            "fit_velocity_rms_km_s": self.fit_velocity_rms_km_s,
            "holdout_position_rms_km": self.holdout_position_rms_km,
            "holdout_velocity_rms_km_s": self.holdout_velocity_rms_km_s,
            "solver_success": self.solver_success,
            "solver_message": self.solver_message,
            "evidence_limits": [
                "truth and observations share the public OEL Mars planetary model",
                "no station geometry, radiometric light-time, media or calibration terms are exercised",
                "real MRO ODF admission remains structural until external products are bound",
            ],
        }


def _mars_model(duration_s: float) -> PlanetaryONP:
    if not np.isfinite(duration_s) or duration_s <= 0:
        raise ValueError("duration_s must be positive and finite")
    # The checked-in fixture contains the bounded Mars force/rotation catalog.
    # Disable the 135--165 km MAVEN atmosphere because this OD control is not
    # an atmospheric study; gravity remains the declared GMM-2B model.
    from sim.installation import resources

    artifact = ScenarioArtifact.from_yaml(resources.resource_path("configs", "mars_reference_drag.yaml"))
    artifact = artifact.with_value("simulator.duration_s", float(duration_s))
    artifact = artifact.with_value("simulator.planetary.drag.enabled", False)
    return PlanetaryONP(artifact.to_scenario_config(), "probe")


def synthetic_mars_cartesian_od(
    *, duration_s: float = 240.0, fit_end_s: float = 120.0, sample_step_s: float = 30.0
) -> SyntheticMarsODResult:
    """Fit a Mars-centered Cartesian state and score disjoint holdout epochs.

    Truth and observations are generated from the same native Mars engine, so
    this is deliberately a regression/control case.  The fit is performed
    only on epochs ``<= fit_end_s``; holdout propagation is never provided to
    the solver.
    """

    if not np.isfinite(fit_end_s) or fit_end_s <= 0 or fit_end_s >= duration_s:
        raise ValueError("fit_end_s must lie strictly inside duration_s")
    if not np.isfinite(sample_step_s) or sample_step_s <= 0:
        raise ValueError("sample_step_s must be positive and finite")
    model = _mars_model(float(duration_s))
    epochs = np.arange(sample_step_s, duration_s + sample_step_s * 0.25, sample_step_s, dtype=float)
    fit_epochs = tuple(float(x) for x in epochs if x <= fit_end_s + 1e-9)
    holdout_epochs = tuple(float(x) for x in epochs if x > fit_end_s + 1e-9)
    if len(fit_epochs) < 2 or not holdout_epochs:
        raise ValueError("Mars fixture needs at least two fit and one holdout epoch")
    measurement_covariance = np.diag([0.005**2] * 3 + [1e-5**2] * 3)
    prior_covariance = np.diag([0.25**2] * 3 + [5e-4**2] * 3)
    prior_state = _TRUTH_STATE + np.array([0.08, -0.06, 0.04, 2e-4, -1.5e-4, 1e-4])
    prior = CartesianEstimate(model.frame(0.0), prior_state, prior_covariance)
    observations = tuple(
        CartesianEstimate(model.frame(epoch), model.propagate(_TRUTH_STATE, 0.0, epoch), measurement_covariance)
        for epoch in fit_epochs
    )
    posterior, solver = fit_cartesian(model, prior, observations)

    def errors(epochs_to_score: tuple[float, ...]) -> tuple[float, float]:
        values = np.asarray([model.propagate(posterior.state, 0.0, epoch) for epoch in epochs_to_score])
        truths = np.asarray([model.propagate(_TRUTH_STATE, 0.0, epoch) for epoch in epochs_to_score])
        delta = values - truths
        return float(np.sqrt(np.mean(np.sum(delta[:, :3] ** 2, axis=1)))), float(
            np.sqrt(np.mean(np.sum(delta[:, 3:] ** 2, axis=1)))
        )

    fit_position, fit_velocity = errors(fit_epochs)
    holdout_position, holdout_velocity = errors(holdout_epochs)
    return SyntheticMarsODResult(
        model=model.metadata(),
        truth_state=_TRUTH_STATE,
        prior_state=prior_state,
        posterior_state=posterior.state,
        fit_epochs_s=fit_epochs,
        holdout_epochs_s=holdout_epochs,
        fit_position_rms_km=fit_position,
        fit_velocity_rms_km_s=fit_velocity,
        holdout_position_rms_km=holdout_position,
        holdout_velocity_rms_km_s=holdout_velocity,
        solver_success=bool(solver.success),
        solver_message=str(solver.message),
    )


__all__ = ["SyntheticMarsODResult", "synthetic_mars_cartesian_od"]
