"""Small ORBINT Earth-observation structure example.

This example supplies a Cartesian history to the typed ground-structure
adapter.  It is a geometry diagnostic and does not infer a maneuver or intent.
"""

from __future__ import annotations

import json

import numpy as np

from sim.dynamics.orbit.elements import coe_to_rv_eci
from sim.orbint.ground_structure import REQUEST, fit_ground_structure


def request() -> dict:
    times = np.linspace(0.0, 18_000.0, 19)
    states = []
    for time_s in times:
        r, v = coe_to_rv_eci(
            a_km=7000.0,
            ecc=0.02,
            inc_deg=51.6,
            raan_deg=35.0 + 0.02 * time_s / 86_400.0,
            argp_deg=12.0,
            true_anomaly_deg=48.0 + 360.0 * time_s / 5828.5166,
        )
        states.append(np.r_[r, v].tolist())
    return {
        "schema": REQUEST,
        "history": {
            "schema": "oel.orbint.history.v1",
            "epoch_utc": "2024-01-01T00:00:00Z",
            "times_s": times.tolist(),
            "states": states,
            "frame": "EME2000",
        },
        "candidate": {
            "repeat_ground_track": {"max_days": 30, "orbits": 1, "longitude_shift_deg": 0.0},
            "nodal_behavior": {"tolerance_deg_day": 0.1},
            "local_solar_time": {"target_h": 10.0, "tolerance_h": 2.0},
        },
    }


def run() -> dict:
    packet = fit_ground_structure(request())
    return {
        "fit_sha256": packet["sha256"],
        "structure": packet["data"]["structure"],
        "models": packet["data"]["models"],
        "intent_established": packet["data"]["intent_established"],
    }


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
