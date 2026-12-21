"""Two-station synthetic tracking with a gap, two impulses and a finite burn."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import yaml

from sim.dynamics.orbit.frames import eci_to_ecef_rotation_context
from sim.estimation.tracking_events import SCHEMA as CONTROL
from sim.pro_tracking_od.continuous import SCHEMA, validate_problem

ERRORS = np.array([[0.00014, -0.00008, 0.00011], [-0.00012, 0.00009, 0.00006], [0.00009, 0.00015, -0.00010]])


def maneuver_problem(*, lag=None, fault=None, periodic=False):
    if periodic and fault is not None:
        raise ValueError("Select one synthetic control")
    if fault not in (None, "quiet", "impulse", "weak", "range_bias", "clock_offset"):
        raise ValueError("Unknown synthetic control")
    scene = yaml.safe_load((Path(__file__).resolve().parents[2] / "configs/automation_smoke.yaml").read_text())
    scene["objects"] = {"target": scene["objects"]["target"]}
    sim = scene["simulator"]
    jd = 2459580.5
    sim.update(duration_s=360.0, initial_jd_utc=jd)
    sim["dynamics"]["attitude"]["enabled"] = False
    sim["dynamics"]["orbit"]["numeric_backend"] = "python"
    commands = (
        [
            dict(id="first", time_s=60.0, delta_v_eci_km_s=[0.0, 0.001, 0.0]),
            dict(
                id="finite",
                time_s=91.0,
                segments=[
                    dict(duration_s=12.0, acceleration_eci_km_s2=[1e-5, 0.0, -2e-5]),
                    dict(duration_s=22.0, acceleration_eci_km_s2=[0.0, 2e-5, 1e-5]),
                ],
            ),
            dict(id="second", time_s=180.0, delta_v_eci_km_s=[-0.002, 0.001, 0.001]),
        ]
        if fault is None
        else []
    )
    if periodic:
        # Compressed cadence for a stationkeeping review exercise.
        commands = [dict(id=f"trim-{t}", time_s=float(t), delta_v_eci_km_s=[0.0, 0.001, 0.0]) for t in (60, 180, 300)]
    params = []
    for c in commands:
        c["correction_slots"] = [c["id"] + "_" + axis for axis in "xyz"]
        params.extend(dict(name=k, kind="execution_error", unit="km/s", step=1e-6) for k in c["correction_slots"])
    times = [t for t in range(0, 361, 15) if not 75 < t < 150]
    x = np.array([7000.0, 0.0, 0.0, 0.0, 7.5, 0.6])
    sigma = [0.05] * 3 + [0.0005] * 3 + [0.001] * len(params)
    gps_cov = np.diag(np.square([0.001] * 3 + [0.00001] * 3)).tolist()
    rows = [
        dict(kind="pv", measurement_id=f"position-{t}", time_s=float(t), vector=x.tolist(), covariance=gps_cov)
        for t in times
    ]
    raw = dict(
        schema=SCHEMA,
        scenario=scene,
        object_id="target",
        initial_state=(x + [0.005, -0.003, 0.004, 1e-5, 0.0, 0.0]).tolist() + [0.0] * len(params),
        initial_covariance=np.diag(np.square(sigma)).tolist(),
        parameters=params,
        measurements=rows,
        maneuver_control=dict(schema=CONTROL, commands=commands, lag_epochs=lag),
        epoch_jd_utc=jd,
        inertial_frame="EME2000",
        independent_measurements=True,
        step_s=5.0,
        acceleration_spectral_density=[0.0] * 3,
        fit_through_s=300.0,
        closed_through_s=360.0,
    )
    _, _, d, measurement, _ = validate_problem(raw)
    x = np.r_[x, ERRORS.ravel()] if commands else x
    # Truth uses the maintained ONP directly with executed commands, independently
    # of the estimator's command scheduling and augmented transition matrices.
    held = np.zeros(3)
    previous = 0.0
    inv = eci_to_ecef_rotation_context(0.0, measurement.frame_context)
    lon = np.degrees(np.arctan2(inv[1, 0], inv[0, 0]))
    ctx, env = d.force_inputs(x)
    for t in sorted(set(times) | {91, 103, 125}):
        while previous < t:
            h = min(5.0, t - previous)
            x[:6] = d.propagator.propagate(x[:6].copy(), h, previous, held, env, ctx)
            previous += h
        if periodic:
            if t in (60, 180, 300):
                k = (t - 60) // 120
                x[3:6] += commands[k]["delta_v_eci_km_s"] + ERRORS[k]
        elif commands:
            if t in (60, 180):
                k = 0 if t == 60 else 2
                x[3:6] += commands[k]["delta_v_eci_km_s"] + ERRORS[k]
            if t in (91, 103):
                held = commands[1]["segments"][int(t == 103)]["acceleration_eci_km_s2"] + ERRORS[1] / 34.0
            if t == 125:
                held = np.zeros(3)
        elif t == 180 and fault == "weak":
            x[3:6] += [1e-8] * 3
        elif t == 180 and fault == "impulse":
            x[3:6] += [-0.002, 0.001, 0.001]
        if t not in times:
            continue
        rows[times.index(t)]["vector"] = x[:6].tolist()
        for name, lat, offset in [("A", 2.0, 7.0), ("B", -4.0, 12.0)]:
            r = dict(
                kind="ground",
                station_id=name,
                time_s=float(t),
                time_jd_utc=jd + t / 86400.0,
                measurement_id=f"{name}-{t}",
                station=dict(id=name, lat_deg=lat, lon_deg=float(lon + offset), alt_km=0.0),
                measurement_semantics="reduced_geometric",
                components=["range_km", "range_rate_km_s"],
                values=dict(range_km=0.0, range_rate_km_s=0.0),
                uncertainty=dict(matrix=np.diag(np.square([0.002, 0.00002])).tolist()),
            )
            state = x
            if fault == "clock_offset" and t >= 180 and name == "A":
                state = d.propagator.propagate(x[:6].copy(), 0.008, float(t), np.zeros(3), env, ctx)
                tag = dict(r, time_s=t + 0.008, time_jd_utc=jd + (t + 0.008) / 86400.0)
            else:
                tag = r
            r["values"] = dict(zip(r["components"], measurement.simulate(tag, state), strict=True))
            if fault == "range_bias" and t >= 180 and name == "A":
                r["values"]["range_km"] += 0.08
            rows.append(r)
    return raw


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    case = parser.add_mutually_exclusive_group()
    case.add_argument("--periodic", action="store_true", help="Three scheduled stationkeeping trims")
    case.add_argument("--fault", choices=["quiet", "impulse", "weak", "range_bias", "clock_offset"])
    args = parser.parse_args()
    problem = maneuver_problem(periodic=args.periodic, fault=args.fault)
    args.output.write_text(json.dumps(problem, allow_nan=False, indent=2) + "\n")
