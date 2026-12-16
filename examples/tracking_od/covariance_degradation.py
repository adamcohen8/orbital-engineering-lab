"""Run a small native OEL covariance-degradation study.

The cases use deterministic truth propagation, noisy normalized observations,
the sequential OEL EKF/RTS owner, and an untouched holdout. No actual errors
are fabricated by the example. Optional output is intended for a private
study receipt and is deliberately not a public qualification artifact.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from sim.estimation.covariance_degradation import (
    CovarianceDegradationCase,
    run_covariance_degradation,
)
from sim.security.output_writes import mkdir_output, write_output_text


def cases() -> tuple[CovarianceDegradationCase, ...]:
    return (
        CovarianceDegradationCase("nominal"),
        CovarianceDegradationCase(
            "outage-station-clock",
            outage_intervals=((240.0, 480.0),),
            station_failure_intervals={"station-a": ((300.0, 420.0),)},
            clock_failure_start_s=360.0,
            clock_bias_s=0.2,
            clock_drift_s_per_s=1.0e-4,
        ),
        CovarianceDegradationCase(
            "j2-truth-two-body-estimator",
            force_truth_model="j2",
            force_estimator_model="two_body",
        ),
        CovarianceDegradationCase(
            "maneuver-cross-covariance",
            maneuver_time_s=300.0,
            maneuver_delta_v_km_s=(0.0, 8.0e-4, 0.0),
            maneuver_execution_covariance_km2_s2=(
                (1.0e-8, 0.0, 0.0),
                (0.0, 1.0e-8, 0.0),
                (0.0, 0.0, 1.0e-8),
            ),
            maneuver_state_cross_covariance=(
                (1.0e-6, 0.0, 0.0),
                (0.0, 1.0e-6, 0.0),
                (0.0, 0.0, 1.0e-6),
                (0.0, 0.0, 0.0),
                (0.0, 0.0, 0.0),
                (0.0, 0.0, 0.0),
            ),
        ),
    )


def run() -> dict[str, object]:
    initial_state = [7000.0, 0.0, 50.0, 0.0, 7.52, 0.4]
    initial_covariance = np.diag([0.01, 0.01, 0.01, 1.0e-5, 1.0e-5, 1.0e-5])
    fit_times = np.arange(0.0, 601.0, 60.0)
    holdout_times = np.asarray([660.0, 720.0, 780.0])
    results = [
        run_covariance_degradation(
            case,
            initial_state_eci_km_s=initial_state,
            initial_covariance=initial_covariance,
            times_s=fit_times,
            holdout_times_s=holdout_times,
            seed=1606,
        )
        for case in cases()
    ]
    return {
        "schema_version": "oel.covariance_degradation.example.v1",
        "summary": [
            {
                "case_id": result.case_id,
                "evidence_status": result.evidence_status,
                "filtered_recovery": result.breach_and_recovery["filtered"]["recovery_status"],
                "smoothed_recovery": result.breach_and_recovery["smoothed"]["recovery_status"],
                "holdout_filtered_rms_position_error_m": result.forecast["filtered"]["horizons"][-1][
                    "interval_position_rms_m"
                ],
                "holdout_smoothed_rms_position_error_m": result.forecast["smoothed"]["horizons"][-1][
                    "interval_position_rms_m"
                ],
            }
            for result in results
        ],
        "cases": [result.to_dict() for result in results],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, default=None)
    args = parser.parse_args()
    packet = run()
    if args.output_dir is not None:
        # The secure OEL writer requires an absolute, normalized destination;
        # resolve a caller's convenient relative path before crossing it.
        destination = args.output_dir.expanduser().resolve()
        if destination.exists() and any(destination.iterdir()):
            raise SystemExit(f"output directory must be absent or empty: {destination}")
        mkdir_output(destination)
        write_output_text(
            str(destination / "campaign.json"),
            json.dumps(packet, indent=2, sort_keys=True, allow_nan=False) + "\n",
        )
    print(json.dumps(packet["summary"], indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
