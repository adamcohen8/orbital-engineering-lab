"""Check ONP drag dispatch with the IAU-to-GMST fallback."""

import erfa
import numpy as np
import pytest

from sim.aero.core import atmosphere_relative_velocity_eci_km_s
from sim.dynamics.orbit.accelerations import OrbitContext
from sim.dynamics.orbit.environment import EARTH_ROT_RATE_RAD_S
from sim.dynamics.orbit.propagator import OrbitPropagator, drag_plugin
from sim.dynamics.orbit.rust_force_plan import make_plan

pytestmark = pytest.mark.filterwarnings("ignore:IAU76/80 Earth rotation is using the simple_gmst fallback:RuntimeWarning")


@pytest.mark.parametrize("spin", [EARTH_ROT_RATE_RAD_S, 7.2e-5, 0.0])
def test_iau_fallback_honors_atmosphere_spin_across_stage_adapters(spin):
    native = pytest.importorskip("oel_rust_orbit")
    state = np.array([7000.0, 300.0, 900.0, 0.1, 7.4, 0.8])
    # Co-rotation is relative to the specified atmosphere, whose spin
    # need not be the time derivative of the sidereal frame.
    expected = state[3:] - np.cross([0.0, 0.0, spin], state[:3])
    t = 4.0
    jd = 2460310.5
    cache = {}
    for _ in range(2):
        actual = atmosphere_relative_velocity_eci_km_s(
            state[:3], state[3:], t_s=t, frame_model="iau76_80_eop", jd_utc_start=jd,
            earth_rotation_rad_s=spin, _frame_cache=cache,
        )
        np.testing.assert_allclose(actual, expected, atol=4e-15, rtol=0)
    context = OrbitContext(398600.4418, 300.0, 1.0, 2.2, 1.2)
    for disabled in (False, True):
        env = {
            "density_kg_m3": 1e-12,
            "drag_frame_model": "iau76_80_eop",
            "jd_utc_start": jd,
            "drag_earth_rotation_rad_s": spin,
            "_rust_stage_preparation_disabled": disabled,
        }
        prop = OrbitPropagator(numeric_backend="rust", plugins=[drag_plugin])
        stage = make_plan(prop, state, 0.0, env, context)[5]
        assert isinstance(stage, native.ONPStageContext) is (not disabled)
        np.testing.assert_allclose(stage(t, state)[10:13], expected, atol=4e-15, rtol=0)


def test_zero_dut1_explicitly_selects_eop_even_when_atmosphere_spin_is_zero():
    relative = atmosphere_relative_velocity_eci_km_s(
        np.array([7000.0, 0.0, 0.0]), np.zeros(3), t_s=4.0, frame_model="iau76_80_eop",
        jd_utc_start=2460310.5, dut1_s=0.0, earth_rotation_rad_s=0.0,
    )
    # Explicit DUT1 selects the full frame derivative. This check uses
    # ERFA's independent IAU-76/80 chain with zero polar motion.
    def rotation(t):
        ut1 = (2460310.5, t / erfa.DAYSEC)
        tt = erfa.taitt(*erfa.utctai(*ut1))  # UTC equals UT1 for this case.
        polar = erfa.pom00(0.0, 0.0, erfa.sp00(*tt))
        return erfa.c2teqx(erfa.pnm80(*tt), erfa.gmst82(*ut1) + erfa.eqeq94(*tt), polar)

    rate = (rotation(5.0) - rotation(3.0)) / 2.0
    expected = rotation(4.0).T @ rate @ [7000.0, 0.0, 0.0]
    np.testing.assert_allclose(relative, expected, atol=1e-9, rtol=0)
