"""Additive UKF measurement checks using native Earth–Moon and Mars dynamics."""

import numpy as np

from sim.dynamics.orbit.cr3bp import cr3bp_halo_seed_state_km_s
from sim.estimation.cislunar_od import CislunarCR3BP, CislunarObservation, filter_cislunar_joint_od
from sim.estimation.mars_od import (
    MarsTrackingObservation,
    filter_mars_tracking,
    mars_od_model,
    synthetic_earth_station_site,
)
from sim.estimation.od_dynamics import CartesianEstimate
from sim.estimation.sequential_od import SequentialProcessNoise


def test_cislunar_position_update_uses_process_covariance_across_spacecraft():
    model = CislunarCR3BP(10.0, integrator="rk4")
    state = np.hstack([cr3bp_halo_seed_state_km_s(family=f) for f in ("l1_large", "nrho")])
    position = model.propagate(state, 0.0, 1.0)[:3]
    row = CislunarObservation(
        time_s=1.0, kind="state_position", target="a", value=position + [1.0, 0.0, 0.0], sigma=1.0, clocked=False
    )
    q = np.zeros((12, 12))
    q[0, 0], q[6, 6], q[0, 6], q[6, 0] = 3.0, 1.0, 1.0, 1.0
    history = filter_cislunar_joint_od(model, state, np.eye(12), (row,), estimator="ukf", process_noise=q)
    record = history.records[-1]
    # Exact Gaussian conditioning for this linear Cartesian measurement,
    # independent of how the nonlinear forecast obtained the prior moments.
    p = record.predicted_covariance
    s = p[:3, :3] + np.eye(3)
    correction = p[:, :3] @ np.linalg.solve(s, row.value - record.predicted_state[:3])
    posterior = p - p[:, :3] @ np.linalg.solve(s, p[:3])
    np.testing.assert_allclose(record.innovation_covariance, s, rtol=0.0, atol=1e-9)
    np.testing.assert_allclose(record.filtered_state - record.predicted_state, correction, rtol=0.0, atol=3e-9)
    np.testing.assert_allclose(record.filtered_covariance, posterior, rtol=0.0, atol=1e-9)


def test_mars_radial_range_reduces_process_variance_in_same_update():
    state = np.array([5000.0, 0.0, 100.0, 0.0, 2.85, 0.05])
    model = mars_od_model(duration_s=10.0, gravity_model="point_mass", initial_state=state)
    reference = model.propagate(state, 0.0, 1.0)
    site = synthetic_earth_station_site(
        "receiver", position_km=reference[:3] + [15000.0, 0.0, 0.0],
        velocity_km_s=(0.0, 0.0, 0.0), coverage_s=(0.0, 10.0),
    )
    prior = CartesianEstimate(model.frame(0.0), state, np.eye(6) * 1e-12)
    row = MarsTrackingObservation("range", site.name, 1.0, "range", [15001.0], [[1.0]], light_time=False)
    noise = SequentialProcessNoise("state_random_walk", (3.0, 0.0, 0.0, 0.0, 0.0, 0.0))
    history = filter_mars_tracking(model, prior, (row,), (site,), estimator="ukf", process_noise=noise)
    # The receiver is on +x, so range decreases with x. In the negligible
    # prior-spread limit the gain is -3/(3+1), posterior variance 3/4.
    np.testing.assert_allclose(history.normalized_innovations[-1], [0.5], rtol=0.0, atol=1e-9)
    np.testing.assert_allclose(history.filtered[-1].state[0] - reference[0], -0.75, rtol=0.0, atol=1e-9)
    np.testing.assert_allclose(history.filtered[-1].covariance[0, 0], 0.75, rtol=0.0, atol=1e-9)
