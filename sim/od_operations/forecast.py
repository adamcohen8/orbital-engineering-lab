"""Issue sampled joint forecasts from a continuous filter's terminal posterior."""

from __future__ import annotations

import math

import numpy as np

from sim.estimation.covariance import validate_covariance
from sim.pro_tracking_od.continuous import file_sha, validate_problem, verify_sources


def forecast_samples(problem, report, times_s):
    """Propagate at explicit elapsed seconds, preserving the augmented state ordering.

    The caller must bind the continuous result to its original problem using the
    verified revision. No interpolated measurements, smoother or holdout values
    are consumed. The scenario duration is also the ephemeris coverage limit.
    """
    _, _, model, _, _ = validate_problem(problem)
    order = list(model.state_names)
    if order != report["identifiability"]["parameter_order"]:
        raise ValueError("Forecast basis differs from filter basis")
    last = report["records"][-1]
    t = float(last["time_s"])
    end = float(problem["scenario"]["simulator"]["duration_s"])
    if not 0 <= t <= problem["fit_through_s"] <= end or not math.isfinite(end):
        raise ValueError("Invalid forecast coverage")
    if not isinstance(times_s, (list, tuple)) or len(times_s) > 20000:
        raise ValueError("Expected up to 20000 forecast epochs")
    previous = None
    for at in times_s:
        if type(at) not in (int, float) or not t <= at <= end or (previous is not None and at <= previous):
            raise ValueError("Forecast times must increase from the last filter epoch within scenario coverage")
        previous = at
    state = np.array(last["filtered_state"], dtype=float)
    cov = validate_covariance(last["filtered_covariance"], len(order))
    samples = []
    for at in times_s:
        if at > t:
            state, transition, noise = model.predict(state, t, at - t)
            cov = model.stabilize(transition @ cov @ transition.T + noise)
            validate_covariance(cov, len(order))
        if state.shape != (len(order),) or not np.isfinite(state).all():
            raise ValueError("Nonfinite or inconsistent forecast state")
        t = float(at)
        samples.append(dict(time_s=t, state=state.tolist(), covariance=cov.tolist()))
    verify_sources(problem.get("sources", []))
    if any(file_sha(path) != digest for path, digest in model.model_identity["assets"].items()):
        raise ValueError("Forecast force inputs changed during propagation")
    return samples
