"""Reproducible forecast-uncertainty qualification controls.

This is a statistical protocol example, not a physical orbit propagator.  It
uses the production qualification owner with a known Gaussian population to
demonstrate a nominal covariance, an overconfident covariance, and an overly
conservative covariance.  Replace the saved records with records from an OEL
filter or an independently generated reference before making an engineering
claim.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

from sim.estimation.forecast_qualification import (
    ForecastProtocol,
    ForecastRequirement,
    qualify_forecast_records,
    reconstruct_forecast_report,
    simulate_gaussian_forecasts,
)


def protocol() -> ForecastProtocol:
    horizons = (600.0, 3600.0)
    return ForecastProtocol(
        regime="LEO/GNSS statistical control",
        arc_duration_s=7200.0,
        sensor_mix=("GNSS code",),
        force_products=("declared two-body control",),
        noise_sources=("independent white measurement draws",),
        prior="declared six-state prior; not used by this statistical control",
        issue_time_policy="causal cutoff",
        horizons_s=horizons,
        sampling_unit="one independent simulated arc per member",
        minimum_independent_members=100,
        alpha_family=0.01,
        family_test_count=4,
        modes=("predicted",),
        coordinate_labels=("x", "y", "z"),
        coordinate_units=("km", "km", "km"),
        requirements=tuple(
            ForecastRequirement(
                mode="predicted",
                horizon_s=horizon,
                vector_rms_max=2.2,
                coverage_probability=0.95,
                coverage_min=0.85,
            )
            for horizon in horizons
        ),
    )


def run() -> dict:
    frozen = protocol()
    nominal_records = simulate_gaussian_forecasts(frozen, np.eye(3), members=300, seed=1600)
    too_small_records = simulate_gaussian_forecasts(
        frozen, np.eye(3), members=300, seed=1600, reported_covariance_scale=0.25
    )
    too_large_records = simulate_gaussian_forecasts(
        frozen, np.eye(3), members=300, seed=1600, reported_covariance_scale=4.0
    )
    nominal = qualify_forecast_records(nominal_records, frozen)
    too_small = qualify_forecast_records(too_small_records, frozen)
    too_large = qualify_forecast_records(too_large_records, frozen)
    replay = reconstruct_forecast_report(
        {"records": nominal_records, "protocol": frozen.to_dict(), "protocol_sha256": frozen.digest}
    )
    return {
        "protocol": frozen.to_dict(),
        "protocol_sha256": frozen.digest,
        "nominal": nominal,
        "reported_covariance_scale_0.25": too_small,
        "reported_covariance_scale_4.0": too_large,
        "nominal_replay_matches": replay["record_sha256"] == nominal["record_sha256"]
        and replay["verdict"] == nominal["verdict"],
        "limitations": [
            "The generated population is a statistical control, not a physical orbit or measurement simulation.",
            "A nominal synthetic result supports only consistency for this declared population.",
            "An empirical state claim requires an independent reference covariance and dependence accounting.",
        ],
    }


if __name__ == "__main__":
    destination = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("outputs/forecast_qualification")
    destination.mkdir(parents=True, exist_ok=True)
    result = run()
    (destination / "forecast_qualification.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(
        json.dumps(
            {
                name: value["verdict"]
                for name, value in result.items()
                if isinstance(value, dict) and "verdict" in value
            },
            indent=2,
        )
    )
