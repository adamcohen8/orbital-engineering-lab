import math

import numpy as np
import pytest

from sim.analysis.aero_mission import initial_state
from sim.dynamics.orbit.environment import EARTH_MU_KM3_S2 as MU
from sim.dynamics.orbit.environment import EARTH_RADIUS_KM as R
from sim.flight_software.entry_transfer import EquatorialTransfer
from sim.flight_software.orbit_recovery import circular_speed, transfer_speed


def test_j2_circular_state_and_unperturbed_transfer():
    r, target = R + 167, R + 500
    assert circular_speed(target) > circular_speed(target, j2=0)
    assert transfer_speed(r, target, 0, j2=0) == pytest.approx(math.sqrt(MU * (2 / r - 2 / (r + target))))
    with pytest.raises(ValueError):
        transfer_speed(target, target, 0)


def test_measured_apogee_throttle_and_reserve():
    s = initial_state(211.0)
    s.position_eci_km = np.array([R + 167.0, 0.0, 0.0])
    s.velocity_eci_km_s = np.array([0.01, 7.77, 0.0])
    law = EquatorialTransfer(800.0, 187.0, 1.0)
    assert law.step(s, 1.0)[0] == "coast"
    s.velocity_eci_km_s[0] = -0.001
    phase, f = law.step(s, 1.0)
    assert phase == "raise"
    assert f[1] == pytest.approx(800.0)
    s.mass_kg = 188.0
    assert law.step(s, 1.0)[0] == "failed"


def test_target_speed_coasts_with_no_thrust():
    s = initial_state(211.0)
    law = EquatorialTransfer(800.0, 187.0, 0.0)
    law.phase = "circularize"
    phase, force = law.step(s, 1.0)
    assert phase == "verify"
    assert not np.any(force)
