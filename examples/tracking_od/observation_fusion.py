"""Offline synthetic cooperative tracking example. No ORBINT dependency."""

from __future__ import annotations

import json

import numpy as np

from sim.estimation.observation_fusion import SCHEMA, issue_fusion, score_fusion
from sim.estimation.od_dynamics import EarthONP
from sim.optical_tracking import los_to_ra_dec

EPOCH = "2025-01-01T00:00:00Z"


def example(pair=False):
    engine = EarthONP(EPOCH, 1800.0, step_s=2.0)
    truth = [7000.0, 0.0, 100.0, 0.0, 7.5, 0.2]
    objects = ["A"]
    if pair:
        truth += [7002.0, -1.0, 100.0, 0.001, 7.497, 0.2]
        objects.append("B")
    rows, future, answers = [], [], []
    for i, name in enumerate(objects):
        for j, t in enumerate([0.0, 60.0, 120.0, 180.0, 240.0, 300.0, 600.0, 660.0, 900.0, 960.0]):
            x = engine.propagate(truth[6 * i : 6 * i + 6], 0.0, t)
            group = "training" if t < 600 else "selection" if t < 900 else "confirmation"
            key = f"{name}-{j}"
            observer = [6370.0, -200.0, 0.0]
            if j % 2:
                sensor, units = "optical", ["deg", "deg"]
                values = list(los_to_ra_dec(x[:3] - observer))
                extra = dict(observer_eci_km=observer)
                sigma = 1.0 / 3600.0
            else:
                sensor, units = "position", ["km"] * 3
                values = x[:3].tolist()
                extra = {}
                sigma = 0.01
            r = dict(
                id=key,
                object=name,
                sensor=sensor,
                station=sensor,
                time_s=t,
                pass_id=group,
                night=group + "-" + sensor,
                units=units,
                covariance=(np.eye(len(units)) * sigma**2).tolist(),
                shared={group + "-" + sensor: [sigma * 0.5] * len(units)},
                parents=["raw-" + key],
                **extra,
            )
            actual = dict(id=key, values=values, available_s=t + 1.0)
            if t < 600:
                rows.append(dict(r, **actual, revision=1, ancestry_complete=True, association="independent"))
            else:
                future.append(r)
                answers.append(actual)
    prior = dict(
        state=(np.asarray(truth) + [0.1, 0.0, 0.0, 0.0, 0.0001, 0.0] * len(objects)).tolist(),
        covariance=np.diag([0.1] * 3 + [1e-6] * 3 if not pair else ([0.1] * 3 + [1e-6] * 3) * 2).tolist(),
        epoch_utc=EPOCH,
        available_s=0.0,
        parents=["separate-catalog"],
        ancestry_complete=True,
    )
    seed = dict(
        state=(np.asarray(truth) + 0.0002).tolist(),
        origin="independent",
        available_s=0.0,
        parents=["separate-acquisition"],
    )
    problem = dict(
        schema=SCHEMA,
        objects=objects,
        epoch_utc=EPOCH,
        cutoff_s=360.0,
        forces={"orbit": {}},
        step_s=5.0,
        catalog=prior,
        seed=seed,
        measurements=rows,
        schedule=future,
    )
    return problem, answers


if __name__ == "__main__":
    request, later = example()
    packet = issue_fusion(request)
    print(json.dumps(score_fusion(packet, later, expected_sha256=packet["sha256"]), allow_nan=False))
