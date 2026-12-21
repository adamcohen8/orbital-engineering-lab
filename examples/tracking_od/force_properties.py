"""Open E exercise for effective force and mass-property inference.

The request contains a measured Cartesian arc, its native covariance, explicit
model alternatives and engineering bounds.  It deliberately omits the values
used to make the synthetic observations.  ``sim.orbint.force_properties`` owns
the fit, profiling, U2 binding and claim withholding.
"""

from __future__ import annotations

import hashlib
import json
from copy import deepcopy
from typing import Any

import numpy as np

from sim.dynamics.spacecraft_geometry import RectangularPrismGeometry
from sim.estimation.property_dynamics import PropertyArc

SCHEMA = "oel.orbint.force_properties.request.v1"
FRAME = "EME2000"
EPOCH_UTC = "2022-01-01T00:00:00Z"
MU_KM3_S2 = 398600.4418
EARTH_RADIUS_KM = 6378.137
INITIAL_STATE = [6778.0, 0.0, 80.0, 0.0, 7.668558175407055, 0.12]
DRAG_TRUE = 20.0 * 2.2 / 300.0
SRP_TRUE = 20.0 * 1.2 / 300.0
BIAS_TRUE_KM = 0.0015
_PRISM = RectangularPrismGeometry(4.0, 3.0, 1.0)
_REFERENCE_AREA_M2 = _PRISM.projected_area_m2(np.array([1.0, 0.0, 0.0]))


def _digest(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()


def _model(
    *,
    eclipse: bool = False,
    density_scale: float = 1.0,
    attitude: str = "fixed",
    density_profile: list[dict[str, float]] | None = None,
) -> dict[str, Any]:
    """Return a complete, reviewable dynamics declaration for PropertyArc."""

    initial_state = list(INITIAL_STATE)
    if eclipse:
        initial_state[0] *= -1.0
        initial_state[4] *= -1.0
    model = {
        "schema": "oel.property_arc.model.v1",
        "initial_state": initial_state,
        "mass_kg": 300.0,
        "density_kg_m3": 1.0e-11 * float(density_scale),
        "drag_coefficient": 2.2,
        "reflectivity_coefficient": 1.2,
        "sun_pos_eci_km": [149597870.7, 0.0, 0.0],
        "shadow_model": "cylindrical" if eclipse else "none",
    }
    if attitude == "bounded_projected_area":
        model["area_profile"] = _attitude_area_profile()
        model["srp_area_profile"] = deepcopy(model["area_profile"])
    if density_profile is not None:
        model["density_profile"] = deepcopy(density_profile)
    return model


def _attitude_area_profile() -> list[dict[str, float]]:
    """Convert sampled prism directions into the PropertyArc area profile."""

    directions = (
        (0.0, np.array([1.0, 0.0, 0.0])),
        (450.0, np.array([1.0, 1.0, 0.0])),
        (900.0, np.array([0.0, 0.0, 1.0])),
    )
    return [
        {"time_s": time_s, "multiplier": float(_PRISM.projected_area_m2(direction) / _REFERENCE_AREA_M2)}
        for time_s, direction in directions
    ]


def _arc(model: dict[str, Any], times: np.ndarray, drag: float, srp: float) -> np.ndarray:
    arc = PropertyArc(model, times.tolist())
    values = arc.predict(drag, srp, refinement=1)
    values = np.asarray(values, dtype=float)
    if values.shape != (len(times), 6) or not np.all(np.isfinite(values)):
        raise ValueError("PropertyArc returned an invalid Cartesian history")
    return values


def _case_config(case: str) -> tuple[np.ndarray, float, dict[str, Any], list[str], dict[str, float]]:
    if case == "nominal":
        times = np.arange(0.0, 901.0, 30.0)
        model = _model()
        assumptions = ["constant density scale", "fixed projected area", "two-body plus drag and SRP"]
        truth = {"drag_m2_kg": DRAG_TRUE, "srp_m2_kg": SRP_TRUE}
        fit_through_s = 450.0
    elif case == "weak_short_arc":
        times = np.arange(0.0, 121.0, 30.0)
        model = _model()
        assumptions = ["short arc", "constant density scale", "fixed projected area"]
        truth = {"drag_m2_kg": DRAG_TRUE, "srp_m2_kg": SRP_TRUE}
        fit_through_s = 60.0
    elif case == "eclipse":
        times = np.arange(0.0, 301.0, 30.0)
        model = _model(eclipse=True)
        assumptions = ["cylindrical eclipse removes SRP sensitivity", "constant density scale"]
        truth = {"drag_m2_kg": DRAG_TRUE, "srp_m2_kg": SRP_TRUE}
        fit_through_s = 150.0
    elif case == "density_uncertain":
        times = np.arange(0.0, 901.0, 30.0)
        # The observations use the high-density context.  ``generate`` adds a
        # low-density alternative to the request without changing these rows,
        # so the estimator must show the effective-coefficient trade rather
        # than silently choosing a density normalization.
        model = _model(density_scale=1.25)
        assumptions = ["density normalization is uncertain", "drag area-to-mass is effective"]
        truth = {"drag_m2_kg": DRAG_TRUE, "srp_m2_kg": SRP_TRUE}
        fit_through_s = 450.0
    elif case in {"attitude_context", "attitude_supplied"}:
        times = np.arange(0.0, 901.0, 30.0)
        model = _model(attitude="bounded_projected_area")
        assumptions = [
            "projected area is supplied by sampled prism directions",
            "attitude context is independently bound",
        ]
        truth = {"drag_m2_kg": DRAG_TRUE, "srp_m2_kg": SRP_TRUE}
        fit_through_s = 450.0
    elif case == "tight_prior":
        times = np.arange(0.0, 901.0, 30.0)
        model = _model()
        assumptions = ["tight drag prior supplied as a sensitivity control", "prior is not a measurement"]
        truth = {"drag_m2_kg": DRAG_TRUE, "srp_m2_kg": SRP_TRUE}
        fit_through_s = 450.0
    else:
        raise ValueError(f"Unknown force-property case {case!r}")
    return times, fit_through_s, model, assumptions, truth


def generate(case: str = "nominal", *, seed: int = 417) -> dict[str, Any]:
    """Generate a sealed-looking, truth-free E request for one open case."""

    if type(seed) is not int or seed < 0:
        raise ValueError("seed must be a nonnegative integer")
    times, fit_through_s, model, assumptions, truth = _case_config(case)
    clean = _arc(model, times, truth["drag_m2_kg"], truth["srp_m2_kg"])
    rng = np.random.default_rng(seed)
    sigma = np.tile([1.0e-4, 1.0e-4, 1.0e-4, 1.0e-7, 1.0e-7, 1.0e-7], len(times))
    noise = rng.normal(0.0, sigma).reshape(len(times), 6)
    observed = clean + noise
    observed[:, 0] += BIAS_TRUE_KM
    ids = [f"state-{i:04d}" for i in range(len(times))]
    if case == "density_uncertain":
        area_assumptions = [
            "density scale 1.0",
            "fixed projected area",
            "effective drag coefficient absorbs density uncertainty",
        ]
        dense_assumptions = [
            "density scale 1.25",
            "fixed projected area",
            "effective drag coefficient absorbs density uncertainty",
        ]
        models = [
            {"id": "density-low", "dynamics": _model(density_scale=1.0), "assumptions": area_assumptions},
            {"id": "density-high", "dynamics": model, "assumptions": dense_assumptions},
        ]
    elif case == "attitude_context":
        profile = _attitude_area_profile()
        models = [
            {
                "id": "attitude-profile",
                "dynamics": model,
                "assumptions": [
                    "sampled RectangularPrismGeometry projected area is known",
                    "time-varying drag and SRP area profile",
                    "attitude context is supplied for comparison only",
                ],
            },
            {
                "id": "density-equivalent",
                "dynamics": _model(density_profile=profile),
                "assumptions": [
                    "fixed projected area",
                    "time-varying density profile is an alternative explanation",
                    "SRP area remains fixed",
                ],
            },
            {
                "id": "fixed-both",
                "dynamics": _model(),
                "assumptions": [
                    "fixed density",
                    "fixed projected area",
                    "no supplied attitude context",
                ],
            },
        ]
    elif case == "attitude_supplied":
        models = [
            {
                "id": "attitude-profile",
                "dynamics": model,
                "assumptions": [
                    "sampled RectangularPrismGeometry projected area is independently supplied",
                    "time-varying drag and SRP area profile",
                ],
            }
        ]
    else:
        models = [{"id": "fixed-force", "dynamics": model, "assumptions": assumptions}]
    request: dict[str, Any] = {
        "times_s": times.tolist(),
        "states": observed.tolist(),
        "measurement_ids": ids,
        "covariance": (sigma * sigma).tolist(),
        "fit_through_s": fit_through_s,
        "models": models,
        "bounds": {
            "drag_m2_kg": [0.001, 0.20],
            "srp_m2_kg": [0.001, 0.20],
            "bias_x_km": [-0.02, 0.02],
        },
        "profile_points": 11,
        "delta_chi2": 3.84,
    }
    if case == "tight_prior":
        request["prior"] = {"drag_m2_kg": [DRAG_TRUE * 1.01, 0.0002]}
    return request


__all__ = ["SCHEMA", "generate"]
