"""Mars estimator branch-cut checks with a geometric J2000 sightline."""

import numpy as np
import pytest

from sim.estimation.mars_od import (
    MarsTrackingObservation,
    filter_mars_tracking,
    mars_od_model,
    synthetic_earth_station_site,
)
from sim.estimation.od_dynamics import CartesianEstimate


@pytest.mark.parametrize("mode", ["ukf", "ekf"])
@pytest.mark.parametrize("shift", [0.0, 1.0])
def test_mars_filter_uses_local_ra_differences_across_negative_x(mode, shift):
    # The receiver is on +x relative to the spacecraft. The nominal RA
    # is +pi and an infinitesimal negative y displacement crosses to -pi.
    distance = 15000.0
    state = np.array([5000.0, 0.0, 100.0, 0.0, 2.85, 0.05])
    model = mars_od_model(duration_s=10.0, gravity_model="point_mass", initial_state=state)
    site = synthetic_earth_station_site(
        "receiver", position_km=(state[0] + distance, 0.0, state[2]),
        velocity_km_s=(0.0, 0.0, 0.0), coverage_s=(0.0, 10.0),
    )
    prior = CartesianEstimate(model.frame(0.0), state, np.eye(6))
    row = MarsTrackingObservation(
        "ra-dec", site.name, 0.0, "angles", [-np.pi + shift / distance, 0.0],
        np.eye(2) / distance**2, light_time=False,
    )
    history = filter_mars_tracking(model, prior, (row,), (site,), estimator=mode)
    # The local derivative dRA/dy=-1/distance gives equal prior and
    # observation variance in angle space. The cubic arctan remainder
    # for a sub-km displacement changes the slope by less than 2e-9 relative.
    np.testing.assert_allclose(history.innovations[-1], [shift / distance, 0.0], rtol=0.0, atol=1e-13)
    np.testing.assert_allclose(history.filtered[-1].state[1], -0.5 * shift, rtol=0.0, atol=1e-8)
    np.testing.assert_allclose(history.filtered[-1].covariance[1, 1], 0.5, rtol=0.0, atol=1e-8)
