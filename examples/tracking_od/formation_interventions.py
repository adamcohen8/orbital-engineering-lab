"""Small O3 relative-formation intervention example.

Run with ``python examples/tracking_od/formation_interventions.py`` from the
repository root. The synthetic records are deliberately public and carry no
mission or operator interpretation.
"""

from __future__ import annotations

import numpy as np

from sim.estimation.formation_interventions import compare_intervention_hypotheses, simulate_feedback


def run(*, controlled: bool = True) -> dict:
    mean_motion = 1.1e-3
    target = np.zeros(6)
    seed = np.array([0.2, 0.5, 0.1, 0.0, 0.0, 0.0])
    discovery_times = np.array([0.0, 100.0, 200.0])
    confirmation_times = np.arange(300.0, 1301.0, 100.0)
    covariance = np.eye(6) * 1e-6
    discovery = {
        "times_s": discovery_times,
        "states": np.vstack((np.zeros(6), np.zeros(6), seed)),
        "covariance": covariance,
    }
    if controlled:
        states = simulate_feedback(
            seed,
            confirmation_times,
            mean_motion,
            target_state_ric=target,
            max_accel_km_s2=1e-5,
            navigation_bias=np.zeros(6),
            origin_s=200.0,
        )
        confirmation_states = states
    else:
        from sim.dynamics.orbit.relative_linear import RelativeLinearDynamics

        dynamics = RelativeLinearDynamics.hcw(mean_motion, numeric_backend="python")
        confirmation_states = np.asarray(
            [dynamics.state_transition_matrix(t - 200.0) @ seed for t in confirmation_times]
        )
    confirmation = {"times_s": confirmation_times, "states": confirmation_states, "covariance": covariance}
    return compare_intervention_hypotheses(
        discovery,
        confirmation,
        mean_motion_rad_s=mean_motion,
        target_state_ric=target,
        candidates=("natural_motion", "acquisition", "maintenance"),
        settings={
            "acquisition": {"max_accel_km_s2": 1e-5},
            "maintenance": {"max_accel_km_s2": 1e-5},
        },
    )


if __name__ == "__main__":
    answer = run(controlled=True)
    print({key: answer[key] for key in ("outcome", "ranking", "acquisition", "maintenance", "achieved")})
