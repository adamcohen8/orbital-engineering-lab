"""Compare a perturbed cislunar forecast with a separate synthetic trajectory."""

from __future__ import annotations

import json

import numpy as np

from sim.estimation.od_dynamics import CartesianEstimate, CircularEarthMoon
from sim.review.od import _digest, make_packet


def forecast():
    model = CircularEarthMoon(7200)
    nominal = np.array([320000.0, 100.0, 60000.0, 0.0, 0.27, 0.0])
    offset = np.array([0.05, -0.08, 0.01, 0.0, -0.00001, 0.00002])
    covariance = np.diag(np.square([0.1] * 3 + [0.00002] * 3))
    inputs = dict(
        model=model.metadata(),
        nominal=nominal.tolist(),
        offset=offset.tolist(),
        covariance=covariance.tolist(),
        step_s=600,
        limit_m=200,
    )
    samples = []
    for t in range(0, 7201, inputs["step_s"]):
        transition = model.transition(nominal + offset, 0, t)
        truth = model.propagate(nominal, 0, t)
        estimate = CartesianEstimate(model.frame(t), transition.state, transition.stm @ covariance @ transition.stm.T)
        samples.append(dict(estimate=estimate.to_dict(), reference_position_km=truth[:3].tolist()))
    margins = [
        dict(
            case=f"{i * 10} min",
            units="m",
            requirement="position error at most 200 m",
            margin=inputs["limit_m"]
            - 1000 * float(np.linalg.norm(np.subtract(s["estimate"]["state"][:3], s["reference_position_km"]))),
        )
        for i, s in enumerate(samples)
        if i % 3 == 0
    ]
    return make_packet(
        object_id="Probe",
        solution="forecast",
        direction="none",
        reference="Unperturbed synthetic CR3BP trajectory",
        command="python examples/tracking_od/od_review.py",
        source_sha256=_digest(inputs),
        assumptions="Ideal rotating Earth-Moon model, one draw, no measurement updates",
        samples=samples,
        margins=margins,
        intervals=[
            dict(phase="Forecast", start_s=0, end_s=7200, status="completed"),
            dict(phase="Tracking", start_s=0, end_s=7200, status="unavailable"),
        ],
    )


if __name__ == "__main__":
    print(json.dumps(forecast(), allow_nan=False, indent=2))
