from __future__ import annotations

from datetime import datetime, timezone
from unittest.mock import patch

import numpy as np
import pytest

from sim.dynamics.orbit import nrlmsise00_backend as backend
from sim.dynamics.orbit.nrlmsise00_backend import nrlmsise00_density


def test_native_nrlmsise_weather_parity_across_lower_and_upper_atmosphere() -> None:
    native = pytest.importorskip("oel_rust_orbit")
    if not hasattr(native, "environment_nrlmsise00_low_altitude_density"):
        pytest.skip("Rust orbit wheel predates NRLMSISE-00 density")

    def check_density(alt, lat, lon, when, env):
        # A missing binding silently falls back to the reference model.
        with patch.object(backend, "_thread_model", wraps=backend._thread_model) as reference:
            expected = nrlmsise00_density(
                alt, lat, lon, when, {**env, "_rust_numeric_backend": "python"}, lst_hr=14.0,
            )
            reference.assert_called_once()
            reference.reset_mock()
            actual = nrlmsise00_density(
                alt, lat, lon, when, {**env, "_rust_numeric_backend": "rust"}, lst_hr=14.0,
            )
            reference.assert_not_called()
        np.testing.assert_allclose(actual, expected, rtol=5.0e-14, atol=0.0)

    rng = np.random.default_rng(27)
    times = [datetime(2022, 4, 1, 12, tzinfo=timezone.utc),
             datetime(2024, 9, 20, 3, 15, tzinfo=timezone.utc)]
    for index in range(96):
        alt = (0.0, 72.5, 95.0, 120.0, 250.0, 300.0)[index] if index < 6 else float(rng.uniform(0.0, 950.0))
        lat = float(rng.uniform(-80.0, 80.0))
        lon = float(rng.uniform(-180.0, 180.0))
        env = {
            "f107a": float(rng.uniform(70.0, 230.0)),
            "f107": float(rng.uniform(70.0, 230.0)),
            "ap": float(rng.uniform(2.0, 80.0)),
            "nrlmsise00_ap_a": rng.uniform(2.0, 80.0, size=7).tolist(),
        }
        check_density(alt, lat, lon, times[index % len(times)], env)

    low_env = {"f107a": 150.0, "f107": 150.0, "ap": 40.0,
               "nrlmsise00_ap_a": [40.0] * 7}
    for alt in (0.0, 72.5, 95.0, 100.0, 250.0, 299.999999):
        check_density(alt, 20.0, 30.0, times[0], low_env)


def test_low_altitude_uses_python_when_wheel_lacks_capability(monkeypatch) -> None:
    when = datetime(2024, 9, 20, 3, 15, tzinfo=timezone.utc)
    env = {"f107a": 150.0, "f107": 150.0, "ap": 40.0}
    expected = nrlmsise00_density(95.0, 20.0, 30.0, when, env, lst_hr=14.0)
    monkeypatch.setattr(backend, "_native_low_altitude_density_kernel", lambda: None)
    with patch.object(backend, "_thread_model", wraps=backend._thread_model) as reference:
        actual = nrlmsise00_density(95.0, 20.0, 30.0, when,
                                    {**env, "_rust_numeric_backend": "rust"}, lst_hr=14.0)
        reference.assert_called_once()
    assert actual == expected


@pytest.mark.parametrize("model", ["nrlmsise00", "msis86"])
def test_nonfinite_solar_time_cannot_turn_drag_into_vacuum(model):
    from sim.dynamics.orbit.atmosphere import density_from_model

    with pytest.raises(ValueError, match="local solar time"):
        density_from_model(model, [6778.137, 0, 0], 0.0, {f"{model}_lst_hr": np.nan})


def test_native_density_checks_weather_and_result_before_clamping():
    native = pytest.importorskip("oel_rust_orbit")
    if not hasattr(native, "environment_nrlmsise00_density"):
        pytest.skip("Rust orbit wheel predates NRLMSISE-00 density")
    drivers = [90., 0., 400., 10., 20., 10., 150., 150.] + [4.] * 8
    for index, invalid in [(6, 0.), (7, -1.), (8, -1.), (10, -1.), (15, -1.)]:
        row = drivers.copy()
        row[index] = invalid
        with pytest.raises(ValueError, match="positive solar flux and nonnegative Ap"):
            native.environment_nrlmsise00_density(row)
    # A finite but extreme driver can overflow intermediate model terms.
    drivers[6] = 1e300
    with pytest.raises(ValueError, match="non-finite density"):
        native.environment_nrlmsise00_density(drivers)
