"""MSIS-86 density verification against A. Hedin's NSSDC MN-61C test driver.

NASA SPDF archive
https://spdf.gsfc.nasa.gov/pub/models/old_nonpublic/old_models_from_nssdc/atmospheric/msis/msis86/
m86tes.for supplies inputs including daily Ap. The two RHO rows of m86tes.dat
give four significant digits in g/cm³. Use the updated msis86.for (1987-10-14
oxygen mixing change) for the branch conditions, not the earlier tape listing.
This checks model implementation with prescribed inputs, not atmospheric accuracy.
"""

import math
from datetime import datetime, timedelta, timezone
from unittest.mock import patch

import numpy as np
import pytest

from sim.acceleration.settings import acceleration_context
from sim.dynamics.orbit import msis86_backend as msis
from sim.dynamics.orbit.atmosphere import density_from_model
from sim.dynamics.orbit.epoch import datetime_to_julian_date
from sim.dynamics.orbit.frames import ecef_to_eci
from sim.utils.geodesy import geodetic_to_ecef_km


@pytest.mark.parametrize("mode", ["off", "auto"])
@pytest.mark.parametrize(
    "day,ut_s,alt_km,lat_deg,lon_deg,lst_hr,f107a,f107,ap,rho_g_cm3",
    [
        (172, 29000, 400, 60, -70, 16, 150, 150, 4, 3.976e-15),
        (81, 29000, 400, 60, -70, 16, 150, 150, 4, 4.879e-15),
        (172, 75000, 400, 60, -70, 16, 150, 150, 4, 4.111e-15),
        (172, 29000, 100, 60, -70, 16, 150, 150, 4, 5.125e-10),
        (172, 29000, 400, 0, -70, 16, 150, 150, 4, 4.905e-15),
        (172, 29000, 400, 60, 0, 16, 150, 150, 4, 4.309e-15),
        (172, 29000, 400, 60, -70, 4, 150, 150, 4, 2.310e-15),
        (172, 29000, 400, 60, -70, 16, 70, 150, 4, 1.282e-15),
        (172, 29000, 400, 60, -70, 16, 150, 180, 4, 4.401e-15),
        (172, 29000, 400, 60, -70, 16, 150, 150, 40, 4.914e-15),
    ],
)
def test_m86tes_density(mode, day, ut_s, alt_km, lat_deg, lon_deg, lst_hr, f107a, f107, ap, rho_g_cm3):
    # The driver varies UT and apparent solar time independently.
    epoch = datetime(1986, 1, 1, tzinfo=timezone.utc) + timedelta(days=day - 1, seconds=ut_s)
    env = {"msis86_lst_hr": lst_hr, "f107a": f107a, "f107": f107, "ap": ap}
    with acceleration_context(mode):
        actual = msis.msis86_density(alt_km, lat_deg, lon_deg, epoch, env)
    # Compare at the resolution of the published FORTRAN 1PE12.3 output.
    assert f"{actual / 1000:.3e}" == f"{rho_g_cm3:.3e}"


def test_m86tes_low_altitude_via_model_selector():
    # The published site is Earth-fixed. The selector expects an inertial position.
    site = geodetic_to_ecef_km(lat_deg=60.0, lon_deg=-70.0, alt_km=100.0)
    env = {
        "geodetic_model": "wgs84",
        "atmo_epoch_utc": datetime(1986, 6, 21, 8, 3, 20, tzinfo=timezone.utc),
        "msis86_hpop_angle_compat": False,  # GTS5 takes degrees.
        "msis86_lst_hr": 16.0,
        "f107a": 150.0,
        "f107": 150.0,
        "ap": 4.0,
    }
    position = ecef_to_eci(site, 0.0, jd_utc_start=datetime_to_julian_date(env["atmo_epoch_utc"]))
    assert f"{density_from_model('msis86', position, 0.0, env):.3e}" == "5.125e-07"


@pytest.mark.parametrize("quiet_kernel", [False, True])
def test_globe5_terdiurnal_sine_at_equator(quiet_kernel):
    # The 4 h and 16 h M86TES samples lie near zeros of this sine.
    # Isolate P(40) in GLOBE5 T(14) at 2 h. The unnormalized degree/order
    # three Legendre factor is 15 at the equator, versus 3 for order two.
    model = msis._MSIS86()
    model._legendre_local_time(0.0, 2.0)
    model.ap_quiet = True
    coefficients = np.zeros(151)
    coefficients[40] = 1.0
    if quiet_kernel:
        value = msis._globe5_quiet_python(coefficients, 0.0, 0.0, 0.0, model.globe_context)
    else:
        value = model._globe5(0.0, 0.0, 0.0, 0.0, 2.0, 150.0, 150.0, (4.0,) * 8, coefficients)
    assert value == pytest.approx(15.0 * math.sin(3 * 0.2618 * 2), rel=1e-14)


@pytest.mark.parametrize("mass,limit_km", [(28, 150), (4, 200), (16, 400)])
def test_gts5_mixing_includes_limit_only_through_endpoint(mass, limit_km):
    # GTS5 branches to diffusive equilibrium only for ALT > ALTL(species).
    epoch = datetime(1986, 6, 21, tzinfo=timezone.utc)
    for altitude in (limit_km, math.nextafter(limit_km, math.inf)):
        with patch.object(msis._MSIS86, "_dnet", wraps=msis._MSIS86._dnet) as mix:
            msis.msis86_density(altitude, 60, -70, epoch, {"msis86_lst_hr": 16})
        mixed_masses = [call.args[-1] for call in mix.call_args_list]
        assert (mass in mixed_masses) == (altitude == limit_km)


@pytest.mark.parametrize("direct", [False, True])
def test_msis86_geodetic_input_uses_apparent_solar_hour(direct):
    # Reda & Andreas, NREL/TP-560-34302, Appendix A.5, Table A5.1.
    # https://docs.nlr.gov/docs/fy08osti/34302.pdf
    # Observer hour angle H (before topocentric parallax) is 11.105900°.
    epoch = datetime(2003, 10, 17, 19, 30, 30, tzinfo=timezone.utc)
    lat, lon = 39.742476, -105.1786
    env = {"geodetic_model": "wgs84", "atmo_epoch_utc": epoch, "msis86_hpop_angle_compat": False}
    model = msis._workspace_model()
    with patch.object(model, "density", wraps=model.density) as density:
        if direct:
            msis.msis86_density(350, lat, lon, epoch, env)
        else:
            site = geodetic_to_ecef_km(lat_deg=lat, lon_deg=lon, alt_km=350)
            position = ecef_to_eci(site, 0.0, jd_utc_start=datetime_to_julian_date(epoch))
            density_from_model("msis86", position, 0.0, env)
    # Allow one minute (0.25 degree) for the legacy solar ephemeris and
    # rotation approximation. This verifies the input convention only.
    inputs = density.call_args.args[0]
    assert inputs.stl == pytest.approx(12.0 + 11.105900 / 15.0, abs=1.0 / 60.0)
