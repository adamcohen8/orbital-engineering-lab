"""Public X4 worked example: frozen CR3BP versus ephemeris-backed Earth ONP.

Run from the repository root with::

    python examples/tracking_od/cislunar_model_comparison.py

The ephemeris is intentionally synthetic and is a numerical-control fixture,
not an external lunar-accuracy claim.  The output reports matched controls,
the physical-to-CR3BP mismatch, a fixed observation draw and the first
requirement crossing.
"""

from __future__ import annotations

import json

import numpy as np

from sim.dynamics.orbit.cr3bp import cr3bp_halo_seed_state_km_s
from sim.estimation.cislunar_model_comparison import (
    CislunarEphemeris,
    FrozenCircularAlignment,
    fit_shared_crosslink_forecast,
    generate_crosslink_observations,
    run_cislunar_model_matrix,
)
from sim.estimation.cislunar_od import CislunarCR3BP
from sim.estimation.od_dynamics import CircularEarthMoon


def main() -> None:
    epochs = np.arange(0.0, 7201.0, 600.0)
    ephemeris = CislunarEphemeris.synthetic(epochs)
    alignment = FrozenCircularAlignment.from_ephemeris(ephemeris)
    moon, _sun = ephemeris.state_at(0.0)
    earth_barycentric = np.r_[-alignment.system.mu * moon[:3], -alignment.system.mu * moon[3:]]
    states = tuple(
        alignment.from_rotating(cr3bp_halo_seed_state_km_s(system=alignment.system, family=family)) - earth_barycentric
        for family in ("l1_northern_large", "l2_nrho_southern")
    )
    result = run_cislunar_model_matrix(
        epochs_s=epochs,
        ephemeris=ephemeris,
        initial_states_earth_centered=states,
        fit_through_s=3600.0,
        seed=202,
        availability=[True, True, True, True, True, True, False, True, True, True, True, True, True],
        requirement_km=100.0,
    )
    # Fit the matched circular control through the same typed crosslink packet
    # used by the model-comparison protocol.  This is intentionally a small
    # deterministic fit; absolute observability remains a study result.
    native = tuple(
        alignment.to_rotating(alignment.earth_centered_to_barycentric(state, ephemeris, 0.0)) for state in states
    )
    circular = CircularEarthMoon(float(epochs[-1]))
    histories = tuple(
        np.asarray(
            [alignment.from_rotating(circular.propagate(state, 0.0, float(time)), float(time)) for time in epochs]
        )
        for state in native
    )
    fit_observations = generate_crosslink_observations(
        epochs,
        histories[0],
        histories[1],
        sigma_range_km=0.01,
        sigma_range_rate_km_s=1.0e-5,
        seed=202,
        available=[True, True, True, True, True, True, False, True, True, True, True, True, True],
    )
    prior = np.concatenate(native) + np.tile([0.1, -0.1, 0.05, 1.0e-5, -1.0e-5, 2.0e-5], 2)
    covariance = np.diag([100.0**2] * 3 + [0.01**2] * 3 + [100.0**2] * 3 + [0.01**2] * 3)
    fit = fit_shared_crosslink_forecast(
        model=CislunarCR3BP(float(epochs[-1]), numeric_backend="rust"),
        prior_state_native=prior,
        prior_covariance=covariance,
        observations=fit_observations,
        fit_through_s=3600.0,
        truth_state_native=np.concatenate(native),
        max_nfev=20,
    )
    summary = {
        "schema": result["schema"],
        "ephemeris": result["ephemeris"],
        "controls": result["controls"],
        "cases": {
            name: {
                "position_rms_km": report["spacecraft"]["first"]["position_rms_km"],
                "first_crossing_s": report["spacecraft"]["first"]["first_crossing_s"],
                "holdout_normalized_rms": report["observations"]["holdout"]["normalized_rms"],
            }
            for name, report in result["reports"].items()
        },
        "matched_crosslink_fit": {
            "success": fit["solver"]["success"],
            "weighted_rms": fit["solver"]["weighted_rms"],
            "data_rank": fit["observability"]["data_rank"],
            "ambiguity_status": fit["observability"]["ambiguity_status"],
            "holdout_normalized_rms": fit["observations"]["holdout"]["normalized_rms"],
        },
    }
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
