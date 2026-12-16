"""Reproducible synthetic Earth--Moon CR3BP joint OD study.

Run from the repository root with::

    python examples/tracking_od/cislunar_joint_od.py

The output is deliberately a small JSON summary.  It is a model study: the
ideal rotating CR3BP is not an ephemeris, Earth-orientation, or operational
station solution.
"""

from __future__ import annotations

import json

import numpy as np

from sim.dynamics.orbit.cr3bp import cr3bp_halo_seed_state_km_s
from sim.estimation.cislunar_od import (
    CislunarCR3BP,
    CislunarSensor,
    assess_cislunar_ambiguity,
    filter_cislunar_joint_od,
    fit_cislunar_joint_od,
    generate_cislunar_observations,
)


def main() -> dict[str, object]:
    model = CislunarCR3BP(2400.0, adaptive_atol=1.0e-9, adaptive_rtol=1.0e-9)
    truth = np.hstack(
        (
            cr3bp_halo_seed_state_km_s(family="l1_large"),
            cr3bp_halo_seed_state_km_s(family="nrho"),
            [1.0e-6, 2.0e-10, -1.0e-6, -1.0e-10],
        )
    )
    sensors = (
        CislunarSensor("inter_range", sigma=0.02, name="crosslink_range"),
        CislunarSensor("inter_range_rate", sigma=2.0e-5, name="crosslink_rate"),
        CislunarSensor(
            "station_range",
            target="a",
            sigma=0.1,
            station_body="earth",
            station_latitude_rad=0.3,
            station_longitude_rad=1.1,
            minimum_elevation_deg=-10.0,
            name="earth_station",
        ),
        CislunarSensor(
            "station_bearing",
            target="b",
            sigma=(2.0e-5, 2.0e-5),
            station_body="moon",
            station_latitude_rad=-0.2,
            station_longitude_rad=0.4,
            minimum_elevation_deg=-10.0,
            name="lunar_optical",
        ),
    )
    observations = generate_cislunar_observations(
        model,
        truth,
        [0.0, 300.0, 600.0, 900.0, 1200.0, 1500.0, 1800.0],
        sensors,
        seed=7,
        outage_intervals=[(600.0, 900.0)],
    )
    prior = truth.copy()
    prior[:12] += np.r_[np.full(6, 0.5), np.full(6, -0.5)]
    prior_covariance = np.diag(
        np.r_[np.full(6, 50.0**2), np.full(6, 50.0**2), 1.0e-5**2, 1.0e-8**2, 1.0e-5**2, 1.0e-8**2]
    )
    fit = fit_cislunar_joint_od(
        model,
        prior,
        prior_covariance,
        observations,
        estimate_clocks=True,
        max_nfev=30,
    )
    history = filter_cislunar_joint_od(
        model,
        prior,
        prior_covariance,
        observations,
        estimator="ekf",
    )
    # Crosslink-only fitting is intentionally shown as an ambiguity control,
    # not as an absolute-navigation result.
    # A single same-epoch crosslink and a common translation are a deliberately
    # ambiguous pair: both starts have the same relative geometry.  Keep this
    # control separate from the richer mixed-data fit above.
    crosslink_only = observations.by_kind("inter_range")[:1]
    common_translation = np.r_[np.array([5.0, -2.0, 1.0, 0.0, 0.0, 0.0]), np.array([5.0, -2.0, 1.0, 0.0, 0.0, 0.0])]
    ambiguity = assess_cislunar_ambiguity(
        model,
        (truth[:12], truth[:12] + common_translation),
        prior_covariance[:12, :12],
        crosslink_only,
        estimate_clocks=False,
        cost_tolerance=2.0,
        max_nfev=3,
    )
    return {
        "observations": observations.metadata(),
        "batch": {
            "success": fit.batch.success,
            "weighted_rms": fit.weighted_rms,
            "data_rank": fit.data_rank,
            "parameter_count": len(fit.parameter_names),
            "ambiguity_status": fit.ambiguity_status,
        },
        "ekf": {
            "records": len(history.records),
            "final_innovation_norm": float(np.linalg.norm(history.records[-1].innovation)),
        },
        "crosslink_only_ambiguity": {
            "ambiguous": ambiguity.ambiguous,
            "cost_difference": ambiguity.cost_difference,
            "state_separation_km": ambiguity.state_separation_km,
        },
        "limitations": [
            "ideal rotating Earth-Moon CR3BP dynamics",
            "synthetic observations with surveyed fixed rotating-frame stations",
            "crosslink-only absolute state remains prior dependent when data rank is deficient",
        ],
    }


if __name__ == "__main__":
    print(json.dumps(main(), indent=2, sort_keys=True))
