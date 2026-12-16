"""Reproducible 1/2/3-sigma covariance coverage controls.

The population is a statistical Gaussian control, not an orbit propagation or
measurement simulation. Replace its retained arrays with OEL estimator errors
and an independent reference before making an empirical state claim.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

from sim.estimation.covariance_coverage import (
    CoverageProtocol,
    assess_coverage,
    covariance_scale_controls,
    reconstruct_coverage_report,
    simulate_covariance_population,
)


def protocol() -> CoverageProtocol:
    return CoverageProtocol(
        regime="LEO covariance statistical control",
        dimension=3,
        sigma_levels=(1.0, 2.0, 3.0),
        minimum_independent_members=100,
        alpha_family=0.01,
        family_test_count=6,
        sampling_unit="one independent simulated arc",
        ellipsoid_mode="radius_sigma",
    )


def run() -> dict:
    frozen = protocol()
    packet = simulate_covariance_population(frozen, np.eye(3), members=1000, seed=1600)
    nominal = assess_coverage(packet["errors"], packet["covariances"], protocol=frozen, unit_ids=packet["unit_ids"])
    controls = covariance_scale_controls(
        packet["errors"], packet["covariances"], protocol=frozen, unit_ids=packet["unit_ids"]
    )
    replay = reconstruct_coverage_report(packet)
    return {
        "packet": packet,
        "protocol": frozen.to_dict(),
        "protocol_sha256": frozen.digest,
        "nominal": nominal,
        "scale_controls": controls,
        "replay_matches": replay["verdict"] == nominal["verdict"]
        and replay["arrays_sha256"] == nominal["arrays_sha256"],
        "limitations": [
            "Gaussian controls are not trajectories, observations, or force-model validation.",
            "Marginal and simultaneous ellipsoid coverage have different nominal probabilities.",
            "Empirical state coverage requires characterized independent-reference uncertainty and dependence.",
        ],
    }


if __name__ == "__main__":
    destination = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("outputs/covariance_coverage")
    destination.mkdir(parents=True, exist_ok=True)
    result = run()
    (destination / "population.json").write_text(json.dumps(result.pop("packet"), allow_nan=False) + "\n")
    (destination / "covariance_coverage.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(
        json.dumps(
            {
                "nominal": result["nominal"]["verdict"],
                "scale_controls": {
                    key: value["verdict"] for key, value in result["scale_controls"]["controls"].items()
                },
                "negative_controls_failed": result["scale_controls"]["negative_controls_failed"],
                "replay_matches": result["replay_matches"],
            },
            indent=2,
        )
    )
