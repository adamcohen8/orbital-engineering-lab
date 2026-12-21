"""Paired synthetic environmental and impulsive change studies.

The example makes the causal boundary explicit.  At the issue cutoff the
analyst has three independent Cartesian epochs and reduced geometric ranges
from stations A and B, but none of the future range values.  A fixed schedule
is then scored against a passive model, a finite drag-density change, and an
independent impulse.  The two truth cases use the same discovery packet and
the same future schedule, so a drag explanation is tested against a competing
impulse instead of being selected by construction.

``study(case)`` returns the sealed discovery snapshot, the fixed design, and
the later snapshot.  ``run(case)`` opens the issue and assessment workflow,
and ``generate(case)`` returns the sealed analyst-visible assessment report.
The archive is generated with the maintained ONP propagator, in fixed 10 s
steps, rather than a shortcut orbit calculation.
"""

from __future__ import annotations

import json
from copy import deepcopy
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from sim.dynamics.orbit.frames import frame_context_from_mapping
from sim.estimation.ground_station_od import predict_ground_station_measurement
from sim.estimation.tracking_events import SCHEMA as CONTROL
from sim.orbint.change_analysis import assess_changes
from sim.orbint.change_forecast import issue_changes
from sim.orbint.delivery import delivery_packet, select_snapshot
from sim.pro_tracking_od.continuous import SCHEMA, dynamics_from_scenario, validate_problem

ROOT = Path(__file__).resolve().parents[2]
CASES = ("density", "impulse")
_DENSITY_FACTOR = 50.0
_CHANGE_TIME_S = 690.0
_DENSITY_UNTIL_S = 840.0
_DISCOVERY_CUTOFF_S = 600.0
_DURATION_S = 900.0
_STEP_S = 10.0
_EPOCH_JD_UTC = 2459580.5
_FUTURE_TIMES_S = (660.0, 720.0, 780.0, 840.0, 900.0)
_DISCOVERY_TIMES_S = (0.0, 300.0, 600.0)
_DELTA_V_KM_S = (0.001, -0.0004, 0.0002)
_STATIONS = (
    {"id": "A", "lat_deg": 2.0, "lon_deg": -53.5, "alt_km": 0.0},
    {"id": "B", "lat_deg": -2.0, "lon_deg": -53.25, "alt_km": 0.0},
)


def _case_name(case: str) -> str:
    if case == "drag":
        case = "density"
    if case not in CASES:
        raise ValueError(f"Unknown environmental-change case: {case!r}")
    return case


def _scene() -> tuple[dict[str, Any], np.ndarray]:
    scene = yaml.safe_load((ROOT / "configs/automation_smoke.yaml").read_text(encoding="utf-8"))
    scene["objects"] = {"target": scene["objects"]["target"]}
    target = scene["objects"]["target"]
    nominal = np.array([6800.0, 0.0, 0.0, 0.0, 7.62, 0.7])
    prior = nominal + np.array([0.005, -0.003, 0.004, 1.0e-5, 0.0, 0.0])
    target["initial_state"] = {
        "position_eci_km": prior[:3].tolist(),
        "velocity_eci_km_s": prior[3:].tolist(),
    }
    target["specs"].update(mass_kg=300.0, drag_area_m2=20.0, cd=2.2)
    simulator = scene["simulator"]
    simulator.update(duration_s=_DURATION_S, initial_jd_utc=_EPOCH_JD_UTC)
    simulator["dynamics"]["attitude"]["enabled"] = False
    simulator["dynamics"]["orbit"].update(numeric_backend="python", drag=True, drag_frame_model="simple")
    simulator["environment"] = {"density_kg_m3": 1.0e-8, "drag_frame_model": "simple"}
    return scene, prior


def _truth_problem(case: str) -> dict[str, Any]:
    """Build the embedded causal archive using the maintained ONP owner."""

    case = _case_name(case)
    scene, prior = _scene()
    model = dynamics_from_scenario(scene, "target", step_s=_STEP_S)
    context, environment = model.force_inputs(prior)
    frame = frame_context_from_mapping(
        {"model": "simple_gmst"}, jd_utc_start=_EPOCH_JD_UTC, source="change_environment"
    )
    state = prior.copy()
    previous = 0.0
    rows: list[dict[str, Any]] = []
    arrivals: dict[str, float] = {}
    pv_covariance = np.diag(np.square([0.001] * 3 + [2.0e-6] * 3)).tolist()
    range_covariance = [[0.01**2]]
    observed_times = (*_DISCOVERY_TIMES_S, *_FUTURE_TIMES_S)
    for time_s in observed_times:
        while previous < time_s - 1.0e-12:
            step = min(_STEP_S, time_s - previous)
            changed = case == "density" and _CHANGE_TIME_S <= previous < _DENSITY_UNTIL_S
            inputs = dict(
                environment,
                density_kg_m3=_DENSITY_FACTOR * environment["density_kg_m3"]
                if changed
                else environment["density_kg_m3"],
            )
            if case == "impulse" and abs(previous - _CHANGE_TIME_S) < 1.0e-12:
                state[3:6] += np.asarray(_DELTA_V_KM_S)
            state = model.propagator.propagate(state, step, previous, np.zeros(3), inputs, context)
            previous += step
        if time_s in _DISCOVERY_TIMES_S:
            measurement_id = f"pv-{int(time_s)}"
            rows.append(
                dict(
                    kind="pv",
                    measurement_id=measurement_id,
                    time_s=time_s,
                    vector=state.tolist(),
                    covariance=deepcopy(pv_covariance),
                )
            )
            arrivals[measurement_id] = time_s
        for station in _STATIONS:
            if time_s not in _DISCOVERY_TIMES_S and time_s not in _FUTURE_TIMES_S:
                continue
            measurement = predict_ground_station_measurement(
                target_state_eci=state,
                station=station,
                t_s=time_s,
                jd_utc_start=_EPOCH_JD_UTC,
                frame_context=frame,
            )
            measurement_id = f"range-{station['id']}-{int(time_s)}"
            rows.append(
                dict(
                    kind="ground",
                    measurement_id=measurement_id,
                    station_id=station["id"],
                    time_s=time_s,
                    time_jd_utc=_EPOCH_JD_UTC + time_s / 86400.0,
                    station=deepcopy(station),
                    measurement_semantics="reduced_geometric",
                    components=["range_km"],
                    values={"range_km": measurement["range_km"]},
                    uncertainty={"matrix": deepcopy(range_covariance)},
                )
            )
            arrivals[measurement_id] = time_s
    problem = dict(
        schema=SCHEMA,
        scenario=scene,
        object_id="target",
        initial_state=prior.tolist(),
        initial_covariance=np.diag(np.square([0.05] * 3 + [0.0005] * 3)).tolist(),
        parameters=[],
        measurements=rows,
        epoch_jd_utc=_EPOCH_JD_UTC,
        inertial_frame="EME2000",
        independent_measurements=True,
        step_s=_STEP_S,
        acceleration_spectral_density=[0.0, 0.0, 0.0],
        maneuver_control=dict(schema=CONTROL, commands=[]),
        analysis_mode="continuous",
        fit_through_s=_DURATION_S,
        closed_through_s=_DURATION_S,
    )
    validate_problem(problem)
    return delivery_packet(
        problem,
        available_s=arrivals,
        model_available_s=0.0,
        independent_epochs=True,
    )


def _design() -> dict[str, Any]:
    schedule = [
        dict(measurement_id=f"range-{station}-{int(time_s)}", station_id=station, time_s=time_s)
        for time_s in _FUTURE_TIMES_S
        for station in ("A", "B")
    ]
    return dict(
        schedule=schedule,
        stations=[dict(station_id=station, group=station, shared_sigma_km=0.0) for station in ("A", "B")],
        hypotheses=[
            dict(id="passive", kind="passive"),
            dict(id="drag", kind="density", at_s=_CHANGE_TIME_S, until_s=_DENSITY_UNTIL_S, factor=_DENSITY_FACTOR),
            dict(id="change", kind="impulse", at_s=_CHANGE_TIME_S, delta_v_km_s=list(_DELTA_V_KM_S)),
        ],
        min_margin_nats=5.0,
        min_upper_tail=0.001,
    )


def study(case: str = "density") -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    """Return discovery, fixed design, and later snapshots for one truth case."""

    _case_name(case)
    archive = _truth_problem(case)
    return (
        select_snapshot(archive, cutoff_s=_DISCOVERY_CUTOFF_S),
        _design(),
        select_snapshot(archive, cutoff_s=_DURATION_S),
    )


def run(case: str = "density") -> tuple[dict[str, Any], dict[str, Any]]:
    """Issue frozen alternatives and assess the later delivered observations."""

    early, design, later = study(case)
    issued = issue_changes(early, design, expected_sha256=early["sha256"])
    report = assess_changes(issued, later, expected_sha256=issued["sha256"], later_sha256=later["sha256"])
    return issued, report


def generate(case: str = "density") -> dict[str, Any]:
    """Return the sealed analyst-visible assessment for ``case``."""

    return run(case)[1]


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--case", choices=("density", "drag", "impulse"), default="density")
    args = parser.parse_args()
    args.output.write_text(json.dumps(generate(args.case), allow_nan=False, indent=2) + "\n", encoding="utf-8")
