"""Run the open synthetic visible-arc SLR control from a template TLE."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import yaml

from sim.dynamics.orbit.tle import tle_block_to_rv_eci
from sim.pro_tracking_od.continuous import SCHEMA, run_continuous_tracking_od
from sim.pro_tracking_od.slr_inputs import prepare_slr_rows
from sim.utils.geodesy import geodetic_to_ecef_km

ROOT = Path(__file__).resolve().parent
# Synthetic stations at zero ellipsoidal height. Two stations track each epoch.
SITES = [(48, 55), (51, 66), (36, 79), (40, 88), (21, 96), (28, 102), (10, 107), (13, 114), (-5, 116), (1, 124)]


def visible_problem(path=ROOT / "synthetic_visible.np2"):
    config = json.loads((ROOT / "synthetic_problem.json").read_text())
    catalog = {
        f"S{i:03d}": dict(
            ecef_m=(1000 * geodetic_to_ecef_km(lat, lon, 0.0)).tolist(),
            coordinate_frame="synthetic_WGS84",
            source_url="synthetic://visible_laser/SITES",
            quality="synthetic",
        )
        for i, (lat, lon) in enumerate(SITES)
    }
    data = prepare_slr_rows(path, catalog, sigma_floor_ps=50.0)
    epoch = data["epoch_jd_utc"]
    tle = config["template_tle"]
    scenario = yaml.safe_load((ROOT.parents[1] / "configs/automation_smoke.yaml").read_text())
    scenario["scenario_name"] = "visible_laser"
    target = scenario["objects"]["target"]
    target["initial_state"] = {"tle": tle}
    scenario["objects"] = {config["object_id"]: target}
    simulator = scenario["simulator"]
    simulator.update(initial_jd_utc=epoch, duration_s=1400.0)
    simulator["dynamics"]["attitude"]["enabled"] = False
    simulator["dynamics"]["orbit"].update(numeric_backend="python", j2=True)
    return dict(
        schema=SCHEMA,
        object_id=config["object_id"],
        scenario=scenario,
        initial_state=np.concatenate(tle_block_to_rv_eci(tle, target_jd_utc=epoch)).tolist(),
        initial_covariance=config["sequential"]["initial_covariance_eci"],
        epoch_jd_utc=epoch,
        inertial_frame="EME2000",
        step_s=5.0,
        acceleration_spectral_density=[0.0] * 3,
        gate_probability=0.999,
        slr_min_elevation_deg=10.0,
        slr_acquisition=dict(epochs=4, max_condition_number=1000.0),
        measurements=data["rows"],
        sources=[data["source"]],
        independent_measurements=True,
        fit_through_s=750.0,
        closed_through_s=data["rows"][-1]["time_s"],
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    report = run_continuous_tracking_od(visible_problem(), args.output)
    batch = report["slr_acquisition"]["batch"]
    print(
        json.dumps(
            {
                "synthetic": True,
                "acquisition_epochs": len(batch["measurement_evidence"]["fit"]),
                "scaled_condition_number": batch["observability"]["data_condition_number"],
                "filter_accepted": report["accepted_count"],
                "filter_rejected": report["rejected_count"],
                "withheld_epochs": len(report["holdout"]),
                "withheld_range_rms_m": float(
                    1000 * np.sqrt(np.mean(np.square([h["innovation"] for h in report["holdout"]])))
                ),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
