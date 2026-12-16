"""Reproducible Sun-centered OD and sparse small-body encounter control.

Run from the repository root after activating OEL's environment::

    python examples/tracking_od/heliocentric_sparse_encounter.py

The observer is an explicitly supplied moving endpoint in the heliocentric
J2000 frame.  The synthetic optical rows are generated from the same native
Sun-centered PlanetaryONP used by the fit; the example is a software contract
and geometry control, not an independent mission-accuracy claim.
"""

from __future__ import annotations

import json

import numpy as np

from sim.config.scenario_yaml import scenario_config_from_dict
from sim.estimation import CartesianEstimate, PlanetaryONP
from sim.estimation.heliocentric_od import (
    SUN_FRAME,
    HeliocentricEndpoint,
    HeliocentricObservation,
    evaluate_range_hypotheses,
    fit_heliocentric_arc,
    predict_heliocentric_encounter,
    predict_heliocentric_observation,
)


def build_model() -> PlanetaryONP:
    state = {
        "position_inertial_km": [150_000_000.0, 0.0, 0.0],
        "velocity_inertial_km_s": [0.0, 29.733, 0.0],
    }
    raw = {
        "scenario_name": "heliocentric_sparse_encounter_example",
        "objects": {
            "probe": {
                "kind": "satellite",
                "specs": {"mass_kg": 100.0, "cd": 0.0, "drag_area_m2": 0.0, "cr": 0.0, "srp_area_m2": 0.0},
                "initial_state": state,
            }
        },
        "simulator": {
            "central_body": "sun",
            "initial_jd_utc": 2457065.5,
            "duration_s": 1800.0,
            "dt_s": 10.0,
            "planetary": {"gravity": {"model": "point_mass"}},
            "dynamics": {"orbit": {"integrator": "rkf78"}},
        },
        "outputs": {"stats": {"print_summary": False}},
    }
    return PlanetaryONP(scenario_config_from_dict(raw), "probe")


def main() -> None:
    model = build_model()
    truth = np.array([150_000_000.0, 0.0, 0.0, 0.0, 29.733, 0.0])
    truth_estimate = CartesianEstimate(model.frame(0.0), truth, np.diag([1.0e4] * 3 + [1.0e-2] * 3))
    observer = HeliocentricEndpoint(
        "earth-observer",
        SUN_FRAME,
        (0.0, 1800.0),
        lambda t: np.array([140_000_000.0 + 0.1 * t, 2_000_000.0 + 29.0 * t, 0.0, 0.1, 29.0, 0.0]),
        epoch_anchor="JDUTC:2457065.5",
    )
    observations = []
    for epoch in (100.0, 300.0, 500.0, 700.0, 900.0):
        template = HeliocentricObservation("optical", epoch, (0.0, 0.0), (1.0e-5, 1.0e-5), observer)
        value = tuple(predict_heliocentric_observation(model, truth_estimate, template))
        observations.append(HeliocentricObservation("optical", epoch, value, (1.0e-5, 1.0e-5), observer))

    prior = CartesianEstimate(
        model.frame(0.0),
        truth + np.array([10.0, -5.0, 3.0, 1.0e-4, -2.0e-4, 1.0e-4]),
        np.diag([1.0e6] * 3 + [1.0e-3] * 3),
    )
    fit = fit_heliocentric_arc(model, prior, observations, max_nfev=100)
    branches = evaluate_range_hypotheses(model, observations[:3], ((10_000_000.0, 0.0), (10_000_500.0, 0.0)))
    body = HeliocentricEndpoint(
        "small-body",
        SUN_FRAME,
        (0.0, 1800.0),
        lambda t: np.array([150_001_000.0 - t, -100_000.0 + 29.733 * t, 5_000.0, -1.0, 29.733, 0.0]),
        epoch_anchor="JDUTC:2457065.5",
    )
    encounter = predict_heliocentric_encounter(
        model,
        fit.estimate,
        body,
        start_s=0.0,
        stop_s=1800.0,
        coarse_samples=19,
        covariance_samples=16,
        encounter_radius_km=10_000.0,
    )
    packet = {
        "schema": "oel.heliocentric_od_example.v1",
        "model": fit.estimate.to_dict()["frame"],
        "fit": {"success": fit.result.success, "cost": fit.result.cost, "residual_rms_sigma": fit.residual_rms},
        "range_hypotheses": [
            {"id": branch.hypothesis_id, "max_sigma": branch.max_sigma, "accepted": branch.accepted}
            for branch in branches
        ],
        "encounter": {
            "status": encounter.status,
            "tca_s": encounter.tca_s,
            "miss_distance_km": encounter.miss_distance_km,
            "nonlinear_samples": len(encounter.samples),
        },
        "limits": [
            "synthetic observations use the native model and do not establish external accuracy",
            "endpoint states are geometric Sun-centered J2000 inputs; no station or attitude solution is inferred",
            "relativity, aberration, media, clocks, and nongravitational small-body activity are excluded",
        ],
    }
    print(json.dumps(packet, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
