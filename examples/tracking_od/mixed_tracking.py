"""Synthetic mixed orbit determination with a drifting station and receiver clock."""

from __future__ import annotations

import json
import runpy
import sys
from pathlib import Path

import numpy as np
import yaml

from sim.data_io.time import parse_time
from sim.dynamics.orbit.frames import eci_to_ecef_rotation_context
from sim.estimation.mixed_gnss import precise_input
from sim.frame_time import epoch_julian_date
from sim.pro_tracking_od.batch import fit_tracking_batch
from sim.pro_tracking_od.continuous import SCHEMA, validate_problem


def mixed_problem(mode="code"):
    here = Path(__file__).resolve()
    epochs, product, _, truth = runpy.run_path(str(here.with_name("spaceborne_gnss.py")))["fixture"](("G",))
    jd = epoch_julian_date(parse_time(epochs[0]["epoch"], "GPS"), "UTC")
    scene = yaml.safe_load((here.parents[2] / "configs/automation_smoke.yaml").read_text())
    scene["objects"] = {"target": scene["objects"]["target"]}
    sim = scene["simulator"]
    sim.update(initial_jd_utc=jd, duration_s=150.0)
    sim["dynamics"]["attitude"]["enabled"] = False
    sim["dynamics"]["orbit"]["numeric_backend"] = "python"
    rows = [
        dict(kind="gnss", station_id="RX", measurement_id=f"RX-{i}", mode=mode, time_s=10.0 * i, receiver_epoch=e)
        for i, e in enumerate(epochs)
        if i % 2 == 0
    ]
    params = [
        dict(name="bias_A", kind="range_bias", unit="km", step=1e-5, station_id="A"),
        dict(name="drift_A", kind="range_drift", unit="km/s", step=1e-7, station_id="A"),
    ]
    sigma = [0.2] * 3 + [0.001] * 3 + [0.1, 0.001]
    injected = [0.025, 0.00008]
    if mode == "code":
        params.extend(
            [
                dict(name="clock", kind="gnss_clock", unit="m", step=0.01, station_id="RX"),
                dict(name="rate", kind="gnss_drift", unit="m/s", step=0.001, station_id="RX"),
            ]
        )
        sigma.extend([300.0, 1.0])
        injected.extend([120.0, 0.05])
    raw = dict(
        schema=SCHEMA,
        scenario=scene,
        object_id="target",
        initial_state=truth[0].tolist() + [0.0] * len(params),
        initial_covariance=np.diag(np.square(sigma)).tolist(),
        parameters=params,
        measurements=rows,
        gnss_product=precise_input(product),
        epoch_jd_utc=jd,
        inertial_frame="EME2000",
        independent_measurements=True,
        step_s=5.0,
        acceleration_spectral_density=[0.0] * 3,
        fit_through_s=110.0,
        closed_through_s=140.0,
        editing=dict(elevation=dict(components=["range_km"], minimum_sine=0.2, exponent=1.0)),
    )
    _, _, orbit, model, _ = validate_problem(raw)
    rotation = eci_to_ecef_rotation_context(0.0, model.frame_context)
    x = np.r_[(truth[0].reshape(2, 3) @ rotation).ravel(), injected]
    raw["initial_state"][:6] = (x[:6] + [0.02, -0.01, 0.03, 0.0001, -0.0001, 0.0002]).tolist()
    for t in range(0, 141, 10):
        if t:
            x = orbit.propagate_mean(x, t - 10.0, 10.0)
        tag = dict(time_s=float(t), time_jd_utc=jd + t / 86400, pass_id="early" if t < 60 else "late")
        ground = dict(
            tag,
            kind="ground",
            measurement_id=f"A-{t}",
            station_id="A",
            station=dict(id="A", lat_deg=0.0, lon_deg=0.0, alt_km=0.0),
            measurement_semantics="reduced_geometric",
            components=["range_km", "elevation_deg"],
            values=dict(range_km=0.0, elevation_deg=0.0),
            uncertainty=dict(matrix=np.diag([0.002**2, 0.002**2]).tolist()),
        )
        ground["values"] = dict(zip(ground["components"], model.simulate(ground, x), strict=True))
        rows.append(ground)
        for site, offset in (("B", [6340.0, 600.0, 200.0]), ("C", [6340.0, -300.0, -500.0])):
            optical = dict(
                tag,
                kind="optical",
                station_id=site,
                measurement_id=f"{site}-{t}",
                observer_eci_km=(eci_to_ecef_rotation_context(t, model.frame_context).T @ offset).tolist(),
                measurement_semantics="reduced_geometric",
                ra_deg=0.0,
                dec_deg=0.0,
                angular_covariance_deg2=(np.eye(2) * 1e-8).tolist(),
            )
            optical["ra_deg"], optical["dec_deg"] = model.simulate(optical, x)
            rows.append(optical)
        if t % 20 == 10:
            laser = dict(
                tag,
                kind="slr",
                measurement_id=f"L-{t}",
                station_id="L",
                epoch_event=0,
                observed_time_of_flight_s=0.01,
                sigma_range_km=0.001,
                station_metadata=dict(ecef_km=[6378.137, 0.0, 0.0]),
                correction_flags={},
                corrections={
                    k: dict(status="unmodeled")
                    for k in ("troposphere", "center_of_mass", "target_signature", "station_eccentricity", "instrument")
                },
            )
            laser["observed_time_of_flight_s"] = model.simulate(laser, x)[0]
            rows.append(laser)
    return raw


if __name__ == "__main__":
    result = fit_tracking_batch(mixed_problem())
    Path(sys.argv[1]).write_text(json.dumps(result, allow_nan=False, indent=2) + "\n")
