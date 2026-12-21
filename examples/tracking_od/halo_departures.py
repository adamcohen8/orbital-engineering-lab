"""Small O5 near-family/open-arc control example."""

from __future__ import annotations

import json

import numpy as np

from sim.estimation.halo_departures import (
    compare_open_arc,
    fit_near_family,
    fit_open_arc,
    recurrence_diagnostics,
    transverse_departures,
)
from sim.estimation.periodic_orbits import correct_member, trajectory


def run(*, branch: str = "L1_N", z_offset_km: float = 32.0, phase_cycles: float = 0.17):
    member = correct_member(branch, z_offset_km=z_offset_km)
    sample = trajectory(member)
    period_s = member["data"]["period_s"]
    times = np.linspace(0.0, period_s * 0.85, 18)
    reference = sample(times + phase_cycles * period_s)
    # A deliberately small transverse displacement is used as a near-family
    # control. The free arc is fit only to the discovery interval.
    observed = reference.copy()
    observed[:, 0] += 2.0
    observed[:, 2] -= 1.0
    projection = transverse_departures(times, reference, observed)
    near = fit_near_family(times, reference, observed, max_position_departure_km=100.0)
    recurrence = recurrence_diagnostics(times, observed, period_s)
    free = fit_open_arc(times, observed)
    future_times = np.linspace(times[-1] + 300.0, times[-1] + 1800.0, 5)
    future = sample(future_times + phase_cycles * period_s)
    comparison = compare_open_arc(
        future_times,
        future,
        forecast_origin_s=float(times[-1]),
        candidates={
            "near_family": trajectory(member)(future_times + phase_cycles * period_s),
            "free": trajectory(member)(future_times),
        },
    )
    return {
        "projection": projection,
        "near_family": near,
        "recurrence": recurrence,
        "free": free,
        "comparison": comparison,
        "limitations": "Synthetic local control. No mission or intent claim.",
    }


if __name__ == "__main__":
    result = run()
    print(
        json.dumps(
            {key: value.get("status", "complete") for key, value in result.items() if isinstance(value, dict)}, indent=2
        )
    )
