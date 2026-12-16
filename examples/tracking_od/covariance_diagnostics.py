"""Produce a synthetic GPS forecast packet for the read-only covariance review."""

from __future__ import annotations

import argparse
import json
import runpy
from pathlib import Path

import numpy as np

from sim.estimation.covariance_diagnostics import SCHEMA, diagnose
from sim.estimation.gnss_measurements import acquire, code_block
from sim.estimation.gnss_od import recover
from sim.estimation.od_dynamics import CartesianEstimate, ODFrame


def run():
    demo = runpy.run_path(str(Path(__file__).with_name("spaceborne_gnss.py")))
    epochs, product, orbit, _ = demo["fixture"](("G",))
    solution = recover(epochs, product, orbit, demo["rotation"], fit_count=13, mode="code")
    last = solution["records"][-1]
    forecasts = solution["holdout"]
    # Only one epoch supplies measurement errors. Consecutive predictions
    # from the same fit share their state uncertainty.
    first = forecasts[0]
    assert not first["assimilated"]

    def estimate(row, prefix):
        frame = ODFrame(
            "NAIF:399",
            "EME2000",
            epochs[0]["epoch"],
            row["time_s"],
            "GPS anchor + elapsed seconds",
            "synthetic GPS fixture",
        )
        return CartesianEstimate(
            frame, np.asarray(row[prefix + "state"])[:6], np.asarray(row[prefix + "covariance"])[:6, :6]
        ).to_dict()

    # Geometry of a single code fix, with columns X, Y, Z and receiver clock in metres.
    fix = acquire(epochs[0], product)
    terms, _ = code_block(epochs[0], product, np.asarray(fix["position_m"]), fix["clock_m"])
    design = [(np.r_[los, 1.0] / np.sqrt(m["code_var"])).tolist() for m, _, los, _ in terms]
    packet = dict(
        schema=SCHEMA,
        object_id="Synthetic GPS receiver",
        forecast_origin_s=last["time_s"],
        whitened_design=design,
        forecast=[estimate(last, "filtered_")] + [estimate(row, "") for row in forecasts],
        innovations=[
            dict(
                arc_id="first held-out code epoch",
                horizon_s=first["time_s"] - last["time_s"],
                sample_ids=[x["sv"] for x in first["terms"]],
                innovations=first["innovation"],
                joint_covariance=first["innovation_covariance"],
            )
        ],
    )
    diagnose(packet)
    return packet


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path)
    path = parser.parse_args().destination
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(run(), indent=2, allow_nan=False) + "\n", encoding="utf8")
