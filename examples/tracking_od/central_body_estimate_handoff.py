"""Reproducible Earth-to-Sun-to-Mars estimate handoff control.

This is a contract-level example: it exercises fixed-epoch coordinate changes,
full covariance propagation, an uncertain trigger time, restart decisions and
an Earth round trip.  It deliberately does not claim that the synthetic
offsets are an ephemeris or that the coordinate map is a force-model
validation.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from sim.interchange.estimate_handoff import (
    EstimateHandoff,
    OriginMap,
    StateDistribution,
    account_for_trigger_time_uncertainty,
    compare_overlap,
    continue_handoff,
    map_estimate_handoff,
)


def build_demo() -> dict:
    covariance = np.diag([4.0, 9.0, 16.0, 1e-4, 2e-4, 3e-4])
    state = np.array([7000.0, 30.0, -10.0, -0.02, 7.5, 0.1])
    filtered = StateDistribution(
        state,
        covariance,
        parameter_cross_covariance=np.full((6, 1), 0.01),
        cross_time_covariance=np.eye(6) * 0.1,
        transition=np.eye(6),
        metadata={"population": "synthetic-control"},
    )
    earth = EstimateHandoff(
        object_id="synthetic-probe",
        boundary_epoch_tai_s=1234.0,
        boundary_epoch_jd_utc=2460310.5,
        source_center_id="NAIF:399",
        target_center_id="NAIF:10",
        source_frame="J2000",
        target_frame="J2000",
        estimated_state=state,
        covariance=covariance,
        physical_state=state,
        mass_kg=100.0,
        parameter_ids=("cr",),
        parameter_cross_covariance=np.full((6, 1), 0.01),
        filtered=filtered,
        predicted=filtered,
        event_history=(
            {"event_id": "departure-observation", "kind": "observation_before_boundary"},
            {"event_id": "injection-end", "kind": "burn_end", "coordinate_only": False},
        ),
        clocks={"mission": "TAI"},
        process_model={"force_model": "earth-two-body"},
        measurement_ledger=({"record_id": "departure-observation", "used": True},),
        filter_memory={
            "complete": True,
            "state": state.tolist(),
            "covariance": covariance.tolist(),
            "innovation_whitener": [1.0, 2.0],
        },
        reference_digests={"ephemeris": "earth-eph", "force_plan": "earth-force"},
        as_issued_forecasts={"mars_arrival": {"position_sigma_km": 120.0}},
    )
    earth_to_sun = OriginMap(
        "NAIF:399",
        "NAIF:10",
        "J2000",
        "J2000",
        position_offset_km=[1.0e8, -2.0e7, 3.0e6],
        velocity_offset_km_s=[0.1, -0.2, 0.03],
        source_ephemeris_digest="earth-eph",
        target_ephemeris_digest="sun-eph",
        source_force_plan_digest="earth-force",
        target_force_plan_digest="sun-force",
        event_id="earth-sun-switch",
    )
    sun_to_mars = OriginMap(
        "NAIF:10",
        "NAIF:499",
        "J2000",
        "J2000",
        position_offset_km=[-2.2e8, 1.1e8, 4.0e6],
        velocity_offset_km_s=[-0.2, 0.1, 0.02],
        source_ephemeris_digest="sun-eph",
        target_ephemeris_digest="mars-eph",
        source_force_plan_digest="sun-force",
        target_force_plan_digest="mars-force",
        event_id="sun-mars-switch",
    )
    sun = map_estimate_handoff(earth, earth_to_sun)
    mars = map_estimate_handoff(sun, sun_to_mars)
    mars_timed = account_for_trigger_time_uncertainty(
        mars,
        sigma_s=0.25,
        state_rate=[-0.02, 7.5, 0.1, 0.001, 0.0, -0.0001],
    )
    restart = continue_handoff(
        mars_timed,
        required_memory=("innovation_whitener",),
        required_parameter_ids=("cr",),
        expected_ephemeris_digest="mars-eph",
        expected_force_plan_digest="mars-force",
        require_cross_terms=True,
    )
    round_trip = map_estimate_handoff(
        map_estimate_handoff(mars, sun_to_mars.inverse()),
        earth_to_sun.inverse(),
    )
    overlap = compare_overlap(earth, round_trip)
    return {
        "schema": "oel.example.central_body_estimate_handoff.v1",
        "scope": "synthetic fixed-epoch coordinate-control",
        "earth_to_sun": sun.to_dict(),
        "sun_to_mars": mars_timed.to_dict(),
        "restart_decision": restart.to_dict(),
        "earth_round_trip_overlap": overlap,
        "limitations": [
            "Offsets and digests are synthetic controls, not ephemeris accuracy evidence.",
            "The example maps an estimate; it does not run a force model or estimator.",
            "Coordinate invariance does not validate a changed force plan.",
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="optional JSON output path")
    args = parser.parse_args()
    payload = build_demo()
    encoded = json.dumps(payload, indent=2, sort_keys=True) + "\n"
    if args.output is None:
        print(encoded, end="")
    else:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(encoded, encoding="utf-8")
        print(args.output)


if __name__ == "__main__":
    main()
