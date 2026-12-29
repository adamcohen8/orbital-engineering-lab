"""Dated SOLFSMY records in the Jacchia-Bowman atmosphere wrappers."""

from datetime import datetime, timezone

import numpy as np
import pytest

from sim.dynamics.orbit.jb2008_backend import jb2006_density, jb2008_density

# 2024-01-02 at noon UTC. The five-day lag crosses the year boundary.
_EPOCH = datetime(2024, 1, 2, 12, tzinfo=timezone.utc)
_DAY = 2460312
_FLUXES = [165, 150, 142, 137, 120, 118, 105, 104]


@pytest.fixture
def weather(tmp_path):
    ap, dtc = tmp_path / "ap", tmp_path / "dtc"
    np.savetxt(ap, [[2024, d, 0, 0, *([4] * 8)] for d in (1, 2)])
    np.savetxt(dtc, [[2024, d, *([0] * 24)] for d in (1, 2)])
    return {"jb2006_ap_path": str(ap), "jb2008_dtc_path": str(dtc)}


def _density(model, weather, path, rows):
    np.savetxt(path, rows)
    env = {**weather, "jb2008_sol_path": str(path)}
    return model(400.0, 10.0, 20.0, _EPOCH, env)


# Orekit JB2006InputParameters and JB2008InputParameters specify different
# tabular dates for F10, F10B, S10, S10B, XM10, XM10B, Y10 and Y10B.
@pytest.mark.parametrize("model,lags", [
    (jb2006_density, [1, 0, 1, 0, 0, 5]),
    (jb2008_density, [1, 1, 1, 1, 2, 2, 5, 5]),
])
def test_solar_lags_select_dates_across_year_boundary(model, lags, weather, tmp_path):
    path = tmp_path / "solar"
    rows = np.array([[0, 0, _DAY - lag, *_FLUXES] for lag in range(5, -1, -1)])
    expected = _density(model, weather, path, rows)
    # Only the required dates carry the reference values. Remove unneeded
    # days and reverse the table to exercise both lookup and cache refresh.
    for column, lag in enumerate(lags, start=3):
        rows[rows[:, 2] != _DAY - lag, column] = 70 + column
    sparse = rows[np.isin(rows[:, 2], _DAY - np.array(lags))]
    assert _density(model, weather, path, sparse[::-1]) == expected
    for lag in set(lags):
        with pytest.raises(RuntimeError, match=f"SOL data missing day {_DAY - lag}"):
            _density(model, weather, path, rows[rows[:, 2] != _DAY - lag])


@pytest.mark.parametrize("model", [jb2006_density, jb2008_density])
def test_conflicting_solar_records_are_ambiguous(model, weather, tmp_path):
    rows = [[0, 0, _DAY - lag, *_FLUXES] for lag in range(5, -1, -1)]
    rows.append([0, 0, _DAY - 1, 220, *_FLUXES[1:]])
    with pytest.raises(ValueError, match=f"conflicting.*{_DAY - 1}"):
        _density(model, weather, tmp_path / "solar", rows)


@pytest.mark.parametrize("model,key,column", [
    (jb2006_density, "jb2006_ap_path", 5),  # Noon minus 6.7 h, 03-06 UTC.
    (jb2008_density, "jb2008_dtc_path", 14),  # Noon UTC.
])
def test_daily_weather_accepts_one_day_and_rejects_conflicting_or_invalid_data(
    model, key, column, weather, tmp_path,
):
    path = tmp_path / "solar"
    rows = [[0, 0, _DAY - lag, *_FLUXES] for lag in range(5, -1, -1)]
    expected = _density(model, weather, path, rows)
    day = np.loadtxt(weather[key])[1]
    np.savetxt(weather[key], [day])
    assert _density(model, weather, path, rows) == expected
    np.savetxt(weather[key], [day, day])
    assert _density(model, weather, path, rows) == expected

    changed = day.copy()
    changed[column] += 1.0
    np.savetxt(weather[key], [day, changed])
    with pytest.raises(ValueError, match="conflicting indices"):
        _density(model, weather, path, rows)
    changed[column] = np.nan
    np.savetxt(weather[key], [changed])
    with pytest.raises(ValueError, match="finite"):
        _density(model, weather, path, rows)
    np.savetxt(weather[key], [day])
    rows[-2][3] = np.nan
    with pytest.raises(ValueError, match="finite solar indices"):
        _density(model, weather, path, rows)
