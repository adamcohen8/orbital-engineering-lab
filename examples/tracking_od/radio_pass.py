"""Visible synthetic passes, using the same radio owner for simulation and OD."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import yaml

from sim.dynamics.orbit.frames import eci_to_ecef_rotation, simple_gmst_offset_rotation
from sim.estimation.augmented_dynamics import AugmentedParameter
from sim.estimation.radiometric import CONTRACT, C
from sim.estimation.tracking_measurements import TrackingMeasurementModel
from sim.pro_tracking_od.batch import fit_tracking_batch
from sim.pro_tracking_od.continuous import SCHEMA, dynamics_from_scenario

JD = 2459580.5
CLOCK = 2.5e-6
FREQUENCY = 2.1e9
RATIO = 240 / 221


def station(name, direction):
    p = eci_to_ecef_rotation(0.0, JD) @ np.array(direction, float)
    return dict(
        id=name,
        frame="ECEF",
        position_km=(6378 * p / np.linalg.norm(p)).tolist(),
        velocity_km_s=[0.0, 0.0, 0.0],
        clock_correction_s=0.0,
    )


def observation(t, rx, tx=None, *, count=False):
    delays = dict(hardware_s=3e-8, media_s=1e-8)
    link = dict(
        receiver=rx,
        uplink=tx,
        spacecraft_clock_correction_s=None if tx else -1e-6,
        transponder_delay_s=2e-6 if tx else 0.0,
        turnaround_ratio=RATIO if tx else 1.0,
        downlink_delay=delays,
        uplink_delay=delays.copy() if tx else None,
    )
    row = dict(
        kind="radio",
        measurement_id=f"{rx['id']}-{t}-{'count' if count else 'range'}",
        measurement_contract=CONTRACT,
        epoch_event="receive",
        station_id=rx["id"],
        link=link,
        time_s=float(t),
        time_jd_utc=JD + t / 86400.0,
        participants=([tx["id"]] if tx else []) + ["target", rx["id"]],
        observed=0.0,
    )
    if count:
        row.update(
            observable="doppler",
            units=["Hz"],
            sigma=0.05,
            integration_interval_s=20.0,
            reference_frequency_hz=FREQUENCY * link["turnaround_ratio"],
            signal=dict(
                sign="received_minus_reference",
                ramps=[
                    dict(start_s=-60.0, stop_s=82.0, start_hz=FREQUENCY, rate_hz_s=2.0),
                    dict(start_s=82.0, stop_s=400.0, start_hz=FREQUENCY + 500.0, rate_hz_s=0.0),
                ],
            ),
        )
    else:
        row.update(observable="range", units=["km"], sigma=0.003, path_scale=0.5 if tx else 1.0)
    return row


def radio_problem(one_way=False):
    scene = yaml.safe_load((Path(__file__).resolve().parents[2] / "configs/automation_smoke.yaml").read_text())
    scene["objects"] = {"target": scene["objects"]["target"]}
    sim = scene["simulator"]
    sim.update(initial_jd_utc=JD, duration_s=360.0)
    sim["dynamics"]["attitude"]["enabled"] = False
    sim["dynamics"]["orbit"]["numeric_backend"] = "python"
    params = (
        [dict(name="rx_clock_correction", kind="clock_offset", station_id="A", unit="s", step=1e-8)] if one_way else []
    )
    events = [] if one_way else [dict(time_s=136.0, parameters={}, delta_v_eci_km_s=[0.0, 0.001, 0.0])]
    dynamics = dynamics_from_scenario(
        scene, "target", step_s=5.0, parameters=[AugmentedParameter(**p) for p in params], events=events
    )
    model = TrackingMeasurementModel(dynamics, target="target", inertial_frame="EME2000")
    sites = [station("A", [1, 0.16, 0]), station("B", [1, 0.22, 0.1]), station("C", [1, 0.13, -0.11])]
    truth = np.array([7000.0, 0.0, 0.0, 0.0, 7.5, 0.6] + ([CLOCK] if one_way else []))
    seed = truth[:6] + np.array([0.02, -0.06, 0.03, 1e-4, -1e-4, 2e-5])
    rows = []
    for t in range(0, 331, 30):
        if t:
            truth = dynamics.propagate_mean(truth, t - 30, 30.0)
        for site in sites:
            tx = None if one_way else sites[0]
            row = observation(t, site, tx)
            row["observed"] = model.simulate(row, truth)[0]
            rows.append(row)
        if t and not one_way:
            row = observation(t, sites[0] if t % 60 else sites[1], sites[0], count=True)
            row["observed"] = model.simulate(row, truth)[0]
            rows.append(row)
    return dict(
        schema=SCHEMA,
        object_id="target",
        scenario=scene,
        measurements=rows,
        parameters=params,
        events=events,
        initial_state=seed.tolist() + ([0.0] if one_way else []),
        initial_covariance=np.diag(np.square([0.3] * 3 + [0.001] * 3 + ([1e-5] if one_way else []))).tolist(),
        step_s=5.0,
        acceleration_spectral_density=[0.0] * 3,
        independent_measurements=True,
        closed_through_s=330.0,
        fit_through_s=240.0,
        inertial_frame="EME2000",
        epoch_jd_utc=JD,
    )


def instantaneous_control(problem, fit):
    """Deliberately wrong instantaneous substitution at the final monostatic tag."""
    row = problem["measurements"][-1]
    t = row["time_s"]
    d = dynamics_from_scenario(problem["scenario"], "target", step_s=problem["step_s"], events=problem["events"])
    x = d.propagate_mean(fit["values"], 0.0, t)
    rx = row["link"]["receiver"]

    def site(epoch):
        return eci_to_ecef_rotation(0.0, JD).T @ simple_gmst_offset_rotation(0.0, JD, epoch).T @ rx["position_km"]

    delta = x[:3] - site(t)
    rate = delta @ (x[3:6] - (site(t + 0.01) - site(t - 0.01)) / 0.02) / np.linalg.norm(delta)
    f = row["signal"]["ramps"][-1]["start_hz"]
    instant = RATIO * (f - 2 * f * rate / C) - row["reference_frequency_hz"]
    return dict(
        tag_s=t,
        geometric_km_s=float(rate),
        instantaneous_error_hz=float(instant - row["observed"]),
        count_error_hz=float(fit["measurement_evidence"]["holdout"][-1]["native_innovation"][0]),
    )


if __name__ == "__main__":
    dest = Path(sys.argv[1])
    dest.mkdir(parents=True, exist_ok=True)
    for key in ("one_way", "coherent"):
        p = radio_problem(key == "one_way")
        (dest / (key + ".json")).write_text(json.dumps(p, allow_nan=False, indent=2))
        fit = fit_tracking_batch(p, output_path=dest / (key + "-fit.json"))
        print(key, fit["success"], fit["observability"]["data_rank"], fit["values"], fit["nfev"], flush=True)
        if key == "coherent":
            print(instantaneous_control(p, fit))
