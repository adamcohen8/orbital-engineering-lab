"""Fit a native range/range-rate RPO arc through the ORBINT adapter."""

from __future__ import annotations

import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from sim.dynamics.orbit.environment import EARTH_MU_KM3_S2
from sim.estimation.formation_observations import native_units, solve_native_relative_od
from sim.estimation.relative_od import sample_relative_od_observations


def run(directory: Path) -> dict:
    radius_km = 7000.0
    mean_motion = float(np.sqrt(EARTH_MU_KM3_S2 / radius_km**3))
    initial = np.array([0.35, -1.2, 0.25, 2e-4, -1e-4, 1.5e-4])
    model = "relative_range_rate"
    noise = np.array([1e-6, 1e-10])
    sampled = sample_relative_od_observations(
        dynamics_model="hcw",
        initial_relative_state_ric=initial,
        times_s=np.arange(0.0, 721.0, 60.0),
        measurement_model=model,
        noise_diag=noise,
        mean_motion_rad_s=mean_motion,
        numeric_backend="python",
    )
    rows = [
        {
            "measurement_id": f"r-{index:02d}",
            "time_s": observation.time_s,
            "available_s": observation.time_s + 1.0,
            "values": observation.vector.tolist(),
            "covariance": np.diag(noise).tolist(),
            "units": list(native_units(model)),
        }
        for index, observation in enumerate(sampled.observations)
    ]
    result = solve_native_relative_od(
        rows,
        chief_id="chief",
        deputy_id="deputy",
        measurement_model=model,
        issue_cutoff_s=1000.0,
        dynamics_model="hcw",
        initial_guess_ric=initial + np.array([0.02, -0.02, 0.01, 1e-5, -1e-5, 1e-5]),
        truth_initial_relative_state_ric=initial,
        mean_motion_rad_s=mean_motion,
        fit_duration_s=480.0,
        holdout_duration_s=240.0,
        max_nfev=30,
        numeric_backend="python",
    )
    path = Path(directory) / "native_relative_fit.json"
    path.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return {
        "path": str(path),
        "measurement_model": result["native_measurement_model"],
        "fit_weighted_rms": result["fit_metrics"]["weighted_rms"],
        "holdout_weighted_rms": result["holdout_metrics"]["weighted_rms"],
    }


if __name__ == "__main__":
    with TemporaryDirectory() as scratch:
        print(json.dumps(run(Path(scratch)), indent=2))
