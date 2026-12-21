"""Small public O5 example using native range and range-rate observations."""

from __future__ import annotations

import json

import numpy as np

from sim.estimation.augmented_dynamics import canonical_digest
from sim.estimation.periodic_orbits import correct_member, trajectory
from sim.orbint.periodic_observations import (
    SCHEDULE,
    compare_periodic_observations,
    issue_periodic_observation_predictions,
    make_periodic_observations,
)


def _schedule(times):
    rows = []
    for index, time_s in enumerate(times):
        rows.extend(
            (
                dict(
                    measurement_id=f"range-{index}",
                    time_s=float(time_s),
                    component="range_km",
                    units="km",
                    observer_state_km_s=[0.0] * 6,
                ),
                dict(
                    measurement_id=f"range-rate-{index}",
                    time_s=float(time_s),
                    component="range_rate_km_s",
                    units="km/s",
                    observer_state_km_s=[0.0] * 6,
                ),
            )
        )
    return dict(
        schema=SCHEDULE,
        arc_id="public-periodic-native-example",
        frame="Earth-Moon barycentric rotating",
        time_system="relative_seconds",
        observer_id="barycenter",
        rows=rows,
        covariance=(np.eye(len(rows)) * 1e-8).tolist(),
        min_margin_nats=1.0,
        min_upper_tail=1e-6,
        fidelity=dict(
            dynamics="circular_restricted_three_body",
            ephemeris="analytic_public_earth_moon",
            frame_transform="barycentric_rotating_native",
            measurement_operator="instantaneous_range_and_range_rate",
        ),
    )


def run():
    member = correct_member("L1_N")
    sample = trajectory(member)
    period = member["data"]["period_s"]
    times = np.asarray([0.70 * period, 0.82 * period, 0.94 * period])
    states = sample(times)
    schedule = _schedule(times)
    covariance = (np.eye(len(times) * 6) * 1e-10).tolist()
    free = (states + np.array([20.0, 0.0, 0.0, 0.0, 0.0, 0.0])).tolist()
    fit_data = dict(
        schema="oel.orbint.structure_fit.v1",
        request=dict(
            schema="oel.orbint.structure_request.v1",
            domain="cislunar",
            future_s=times.tolist(),
        ),
        models=[
            dict(id="free", status="fitted", predictions=free, prediction_covariance=covariance),
            dict(id="L1_N", status="fitted", predictions=states.tolist(), prediction_covariance=covariance),
        ],
    )
    fit = {"data": fit_data, "sha256": canonical_digest(fit_data)}
    schedule_pin = canonical_digest(schedule)
    issue = issue_periodic_observation_predictions(fit, schedule, fit["sha256"], schedule_pin)
    candidate = next(item for item in issue["data"]["predictions"] if item["id"] == "L1_N")
    values = {
        row["measurement_id"]: value
        for row, value in zip(schedule["rows"], candidate["values"], strict=True)
    }
    observations = make_periodic_observations(schedule, values, schedule_pin)
    result = compare_periodic_observations(issue, observations, issue["sha256"], observations["sha256"])
    return dict(schedule=schedule, issue=issue, observations=observations, result=result)


if __name__ == "__main__":
    report = run()["result"]["data"]
    print(json.dumps({key: report[key] for key in ("status", "outcome", "preferred", "gain_over_free_nats")}, indent=2))
