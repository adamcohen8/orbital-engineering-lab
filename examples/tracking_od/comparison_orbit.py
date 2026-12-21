"""Small native-observable comparison generated through OEL's ONP owner.

The fixture deliberately keeps the scientific question narrow.  It compares a
passive Earth orbit with the same orbit followed by one declared ECI impulse.
The observation rows are reduced ground azimuth/elevation/range rows and every
candidate is passed through :func:`predict_measurements`.  Initial-state draws
are shared between candidates so a model comparison does not accidentally
turn a common navigation uncertainty into a difference between models.
"""

from __future__ import annotations

from copy import deepcopy
from typing import Any

import numpy as np

from sim.dynamics.orbit.accelerations import OrbitContext
from sim.dynamics.orbit.environment import EARTH_MU_KM3_S2
from sim.dynamics.orbit.propagator import OrbitPropagator
from sim.estimation.augmented_dynamics import AugmentedONPDynamics
from sim.estimation.measurement_prediction import predict_measurements
from sim.estimation.tracking_measurements import TrackingMeasurementModel

EPOCH_JD_UTC = 2451545.0
OBJECT_ID = "OEL-SAT"
STATION_ID = "OEL-STATION"
FRAME = "EME2000"
# The fixed schedule is the visible portion of this synthetic pass.  Keeping
# the schedule explicit means an issue packet can preload every request while
# still scoring only observations above the station horizon.
TIMES_S = tuple(float(value) for value in range(0, 421, 60))
TRUTH_STEP_S = 1.0
COMPONENTS = ("azimuth_deg", "elevation_deg", "range_km")
UNITS = ("deg", "deg", "km")
BASE_SIGMA = np.asarray((0.005, 0.005, 0.01), dtype=float)
INITIAL_STATE = np.asarray((6878.137, 0.0, 0.0, 0.0, 6.592712067068919, 3.806304086611934), dtype=float)
INITIAL_DRAW_SIGMA = np.asarray((0.02, 0.02, 0.02, 2.0e-5, 2.0e-5, 2.0e-5), dtype=float)
STATION = {"id": STATION_ID, "lat_deg": 10.0, "lon_deg": 79.53938163, "alt_km": 0.0}


def _finite_positive(value: Any, name: str) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a positive finite number")
    result = float(value)
    if not np.isfinite(result) or result <= 0.0:
        raise ValueError(f"{name} must be a positive finite number")
    return result


def _dynamics(step_s: float, *, impulse: bool) -> AugmentedONPDynamics:
    events = (
        [
            {
                "time_s": 360.0,
                "parameters": {},
                "delta_v_eci_km_s": [0.0, 0.001, 0.0],
            }
        ]
        if impulse
        else []
    )
    return AugmentedONPDynamics(
        propagator=OrbitPropagator(numeric_backend="python"),
        context=OrbitContext(EARTH_MU_KM3_S2, 100.0),
        environment={},
        step_s=step_s,
        events=events,
    )


def _row(time_s: float, sigma_scale: float) -> dict[str, Any]:
    sigma = BASE_SIGMA * sigma_scale
    vector = [0.0, 0.0, 0.0]
    return {
        "kind": "ground",
        "measurement_id": f"ground-{int(time_s):04d}",
        "measurement_semantics": "reduced_geometric",
        "time_s": float(time_s),
        "time_jd_utc": EPOCH_JD_UTC + float(time_s) / 86400.0,
        "time_system": "UTC",
        "inertial_frame": FRAME,
        "station_id": STATION_ID,
        "station": deepcopy(STATION),
        "components": list(COMPONENTS),
        "units": list(UNITS),
        "values": dict(zip(COMPONENTS, vector, strict=True)),
        "vector": vector,
        "uncertainty": {"matrix": np.diag(sigma**2).tolist()},
        # The request is available at issue.  The measurement value remains
        # held out from the prediction owner by ``predict_measurements``.
        "available_s": 0.0,
        "partition": "holdout",
    }


def _trajectory(dynamics: AugmentedONPDynamics, state: np.ndarray) -> dict[str, Any]:
    states = [dynamics.propagate_mean(state, 0.0, time_s).tolist() for time_s in TIMES_S]
    return {
        "object_id": OBJECT_ID,
        "center": "EARTH",
        "frame": FRAME,
        "times_s": list(TIMES_S),
        "states": states,
        "metadata": {"source": "comparison_orbit", "dynamics": dynamics.identity()},
    }


def _packet(
    dynamics: AugmentedONPDynamics,
    model: TrackingMeasurementModel,
    state: np.ndarray,
    requests: list[dict[str, Any]],
) -> dict[str, Any]:
    return predict_measurements(
        model,
        _trajectory(dynamics, state),
        requests,
        issue_cutoff_s=TIMES_S[-1],
        include_jacobian=False,
    )


def generate(
    *,
    step_s: float = 10.0,
    draws: int = 4,
    seed: int = 42,
    truth: str = "baseline",
    sigma_scale: float = 1.0,
) -> list[dict[str, Any]]:
    """Return native ground observations and shared-draw candidate forecasts.

    ``truth`` selects which declared physical history generates the observed
    values.  This is a controlled way to reverse the expected comparison and
    exercise both sides of the model-selection workflow.  ``sigma_scale``
    changes only the declared measurement error, allowing a precision-versus-
    ambiguity control without changing the generated orbit.
    """

    step_s = _finite_positive(step_s, "step_s")
    if isinstance(draws, bool) or not isinstance(draws, (int, np.integer)) or not 1 <= int(draws) <= 64:
        raise ValueError("draws must be an integer in [1, 64]")
    if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)):
        raise ValueError("seed must be an integer")
    if truth not in {"baseline", "alternate"}:
        raise ValueError("truth must be 'baseline' or 'alternate'")
    sigma_scale = _finite_positive(sigma_scale, "sigma_scale")

    baseline_dynamics = _dynamics(step_s, impulse=False)
    alternate_dynamics = _dynamics(step_s, impulse=True)
    baseline_model = TrackingMeasurementModel(baseline_dynamics, inertial_frame=FRAME, target=OBJECT_ID)
    alternate_model = TrackingMeasurementModel(alternate_dynamics, inertial_frame=FRAME, target=OBJECT_ID)
    requests = [_row(time_s, sigma_scale) for time_s in TIMES_S]
    truth_dynamics = _dynamics(TRUTH_STEP_S, impulse=truth == "alternate")
    truth_model = TrackingMeasurementModel(truth_dynamics, inertial_frame=FRAME, target=OBJECT_ID)
    for request in requests:
        state = truth_dynamics.propagate_mean(INITIAL_STATE, 0.0, request["time_s"])
        observed = truth_model.simulate(request, state)
        request["vector"] = [float(value) for value in observed]
        request["values"] = dict(zip(COMPONENTS, request["vector"], strict=True))

    rng = np.random.default_rng(int(seed))
    offsets: list[list[float]] = []
    baseline_packets: list[dict[str, Any]] = []
    alternate_packets: list[dict[str, Any]] = []
    for _draw in range(int(draws)):
        # One draw is used by both candidates.  This is the shared initial
        # state uncertainty required for a paired forecast comparison.
        offset = rng.normal(0.0, INITIAL_DRAW_SIGMA)
        offsets.append([float(value) for value in offset])
        baseline_packets.append(_packet(baseline_dynamics, baseline_model, INITIAL_STATE + offset, requests))
        alternate_packets.append(_packet(alternate_dynamics, alternate_model, INITIAL_STATE + offset, requests))

    # One packet represents all components and epochs for a draw.  Every
    # component row shares these packet objects, preserving paired-draw
    # identity without serializing duplicate forecasts.
    collapsed: list[dict[str, Any]] = []
    for request in requests:
        for index, (component, units) in enumerate(zip(COMPONENTS, UNITS, strict=True)):
            row = {
                "profile": "ground",
                "measurement_id": request["measurement_id"],
                "component": component,
                "epoch_s": request["time_s"],
                "frame": FRAME,
                "time_system": "UTC",
                "units": units,
                "observed": float(request["vector"][index]),
                "sigma": float(BASE_SIGMA[index] * sigma_scale),
                "truth": truth,
                "offsets": deepcopy(offsets),
                "baseline": baseline_packets,
                "alternate": alternate_packets,
            }
            collapsed.append(row)
    return collapsed


if __name__ == "__main__":
    import json
    import sys

    json.dump(generate(), sys.stdout, indent=2, allow_nan=False)
    sys.stdout.write("\n")
