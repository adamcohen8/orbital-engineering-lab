"""Cooperative circular formation and Earth–Moon structure development controls."""

from __future__ import annotations

import json

import numpy as np

from sim.dynamics.orbit.relative_linear import RelativeLinearDynamics
from sim.estimation.augmented_dynamics import canonical_digest
from sim.estimation.periodic_orbits import correct_member, trajectory
from sim.estimation.structure_fits import predict_formation_policy
from sim.orbint.interface import execute
from sim.orbint.structures import FRAMES


def example(domain, *, feedback=False, branch="L1_N", phase=0.17, offset=32.0, seed=173):
    """Synthetic evaluator. Only return the discovery design to a fitting agent."""
    if domain == "formation":
        objects = ["chief", "deputy"]
        n = 0.001
        times = np.arange(0.0, 10801.0, 300.0)
        initial = np.array([0.5, -0.3, 1.0, -0.0001, -0.001, -0.0002])
        dynamics = RelativeLinearDynamics.hcw(n, numeric_backend="python")
        states = np.array([dynamics.propagate(initial, t) for t in times])
        policy = dict(target_ric=[0.0, -1.0, 0.0, 0.0, 0.0, 0.0], max_accel_km_s2=1e-6, navigation_bias=[0.0] * 6)
        settings = dict(mean_motion_rad_s=n, policy=policy)
        split = 21
        if feedback:
            states[split:], _ = predict_formation_policy(
                states[split - 1], n, times[split:] - times[split - 1], **policy
            )
        sigmas = [0.002] * 3 + [2e-6] * 3
    elif domain == "cislunar":
        objects = ["observer"]
        member = correct_member(branch, z_offset_km=offset)
        period = member["data"]["period_s"]
        times = np.linspace(0.0, period * 1.15, 25)
        states = trajectory(member)(times + phase * period)
        settings = dict(branches=["L1_N", "L1_S", "L2_N", "L2_S"], refine_member=True)
        split = 12
        sigmas = [0.3] * 3 + [3e-6] * 3
    else:
        raise ValueError("Choose formation or cislunar")
    rng = np.random.default_rng(seed)
    covariance = np.diag(np.square(sigmas)).tolist()
    rows = [
        dict(
            id=f"pv-{i}",
            time_s=float(t),
            available_s=float(t),
            state=(state + rng.normal(size=6) * sigmas).tolist(),
            covariance=covariance,
        )
        for i, (t, state) in enumerate(zip(times, states, strict=True))
    ]
    metadata = dict(objects=objects, frame=FRAMES[domain], epoch_utc="2025-01-01T00:00:00Z", units=["km", "km/s"])
    request = dict(
        schema="oel.orbint.structure_request.v1",
        domain=domain,
        discovery=dict(metadata, rows=rows[:split]),
        cutoff_s=float(times[split - 1]),
        future_s=times[split:].tolist(),
        settings=settings,
        min_margin_nats=2.0,
        min_upper_tail=0.001,
    )
    return request, dict(metadata, rows=rows[split:])


def call(action, **inputs):
    response = execute(action, inputs=inputs, full=True)
    if not response["ok"]:
        raise ValueError(response["error"])
    return response["result"]


def run(domain, **settings):
    request, observations = example(domain, **settings)
    fit = call("fit_structure", request=request, expected_sha256=canonical_digest(request))
    comparison = call(
        "compare_structures",
        fit=fit,
        expected_sha256=fit["sha256"],
        observations=observations,
        observations_sha256=canonical_digest(observations),
    )
    return dict(request=request, fit=fit, observations=observations, comparison=comparison)


if __name__ == "__main__":
    for environment in ("formation", "cislunar"):
        study = run(environment)
        result = study["comparison"].get("data", study["comparison"])
        print(json.dumps({k: v for k, v in result.items() if k != "scores"}, indent=2))
