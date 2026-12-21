from __future__ import annotations

import numpy as np

from sim.dynamics.orbit.environment import EARTH_MU_KM3_S2
from sim.estimation.relative_od import sample_relative_od_observations
from sim.orbint.formation_observations import dispatch


def test_orbint_route_delegates_native_fit() -> None:
    radius = 7000.0
    mean_motion = float(np.sqrt(EARTH_MU_KM3_S2 / radius**3))
    initial = np.array([0.35, -1.2, 0.25, 2e-4, -1e-4, 1.5e-4])
    noise = np.array([1e-6, 1e-10])
    sampled = sample_relative_od_observations(
        dynamics_model="hcw",
        initial_relative_state_ric=initial,
        times_s=np.arange(0.0, 721.0, 60.0),
        measurement_model="relative_range_rate",
        noise_diag=noise,
        mean_motion_rad_s=mean_motion,
        numeric_backend="python",
    )
    rows = [
        {
            "measurement_id": f"r-{index}",
            "time_s": row.time_s,
            "available_s": row.time_s + 1.0,
            "values": row.vector.tolist(),
            "covariance": np.diag(noise).tolist(),
            "units": ["km", "km/s"],
        }
        for index, row in enumerate(sampled.observations)
    ]
    result = dispatch(
        "fit_native_relative_od",
        {
            "observations": rows,
            "chief_id": "chief",
            "deputy_id": "deputy",
            "measurement_model": "relative_range_rate",
            "dynamics_model": "hcw",
            "initial_guess_ric": (initial + [0.02, -0.02, 0.01, 1e-5, -1e-5, 1e-5]).tolist(),
            "mean_motion_rad_s": mean_motion,
            "fit_duration_s": 480.0,
            "holdout_duration_s": 240.0,
            "max_nfev": 20,
            "numeric_backend": "python",
        },
    )
    assert result["native_measurement_model"] == "relative_range_rate"
    assert result["chief_id"] == "chief"


def test_native_route_honors_packet_origin_and_fit_availability():
    from sim.estimation.formation_observations import make_native_relative_arc

    initial = np.array([0.15, -0.6, 0.2, 1e-4, -1e-4, 0.0])
    sampled = sample_relative_od_observations(
        dynamics_model="hcw", initial_relative_state_ric=initial, times_s=[0, 60, 120, 180],
        measurement_model="relative_state", measurement_origin="deputy",
        noise_diag=np.ones(6) * 1e-6, mean_motion_rad_s=0.0011, numeric_backend="python",
    )
    rows = [
        dict(measurement_id=str(i), time_s=o.time_s, available_s=o.time_s + 1,
             values=o.vector.tolist(), covariance=np.diag(o.noise_diag).tolist())
        for i, o in enumerate(sampled.observations)
    ]
    arc = make_native_relative_arc(
        rows, chief_id="A", deputy_id="B", measurement_model="relative_state", measurement_origin="deputy",
    )
    result = dispatch("fit_native_relative_od", dict(
        observations=arc.to_dict(), chief_id="A", deputy_id="B", measurement_model="relative_state",
        dynamics_model="hcw", mean_motion_rad_s=0.0011, initial_guess_ric=initial,
        fit_duration_s=120, fit_cutoff_s=121, numeric_backend="python",
    ))
    assert result["measurement_origin"] == "deputy"
    assert result["holdout_observation_ids"] == ["3"]
    assert result["holdout_metrics"]["weighted_rms"] < 1e-6
