from __future__ import annotations

from datetime import datetime, timezone

import numpy as np
import pytest

from sim.dynamics.orbit.msis86_backend import _solar_geomagnetic_inputs as msis86_inputs
from sim.dynamics.orbit.nrlmsise00_backend import (
    _load_swdata as nrl_load_swdata,
)
from sim.dynamics.orbit.nrlmsise00_backend import (
    _solar_geomagnetic_inputs as nrlmsise00_inputs,
)


def _write_sw_table(path, *, days=(7, 8, 9, 10)):
    rows = []
    for day in days:
        row = np.zeros(33, dtype=float)
        row[:3] = (2024.0, 1.0, float(day))
        row[14:22] = [day * 100.0 + slot for slot in range(8)]
        row[22] = day * 10.0
        row[27] = 150.0 + day
        row[29] = 140.0 + day
        rows.append(row)
    np.savetxt(path, np.asarray(rows), fmt="%.6f")


@pytest.mark.parametrize("inputs, path_key, full_history", [
    (nrlmsise00_inputs, "nrlmsise00_sw_path", True),
    (msis86_inputs, "msis86_sw_path", False),
])
@pytest.mark.parametrize("hour, expected", [
    (0, (100.0, 1000.0, 907.0, 906.0, 905.0, 866.0, 766.0)),
    (12, (100.0, 1004.0, 1003.0, 1002.0, 1001.0, 916.0, 816.0)),
    (21, (100.0, 1007.0, 1006.0, 1005.0, 1004.0, 953.5, 853.5)),
])
def test_sw_table_ap_history_uses_current_utc_bin(inputs, path_key, full_history, hour, expected, tmp_path):
    path = tmp_path / "SW-All.txt"
    _write_sw_table(path)
    dt_utc = datetime(2024, 1, 10, hour, 30, tzinfo=timezone.utc)

    result = inputs(dt_utc, {path_key: str(path)})
    if len(result) == 4:
        f107a, f107, ap, ap_a = result
    else:
        f107a, f107, ap_a = result
        ap = ap_a[1]

    assert (f107a, f107, ap) == (160.0, 149.0, 100.0)
    expected_values = expected if full_history else (expected[0],) * 7
    np.testing.assert_allclose(np.asarray(ap_a[1:]), expected_values, rtol=0.0, atol=0.0)


@pytest.mark.parametrize("inputs, path_key, requires_history", [
    (nrlmsise00_inputs, "nrlmsise00_sw_path", True),
    (msis86_inputs, "msis86_sw_path", False),
])
def test_sw_table_history_requirement_matches_consuming_model(inputs, path_key, requires_history, tmp_path):
    path = tmp_path / "SW-All-gap.txt"
    _write_sw_table(path, days=(7, 8, 10, 11))

    if requires_history:
        with pytest.raises(RuntimeError, match="consecutive prior days"):
            inputs(datetime(2024, 1, 10, 12, tzinfo=timezone.utc), {path_key: str(path)})
    else:
        result = inputs(
            datetime(2024, 1, 10, 12, tzinfo=timezone.utc), {path_key: str(path), "f107": 149.0}
        )
        if len(result) == 4:
            _f107a, _f107, ap, ap_a = result
            assert ap == 100.0
        else:
            _f107a, _f107, ap_a = result
        assert ap_a[2] == 100.0


def test_nrl_history_uses_only_reached_calendar_dates(tmp_path):
    path = tmp_path / "SW-All-two-prior-days.txt"
    _write_sw_table(path, days=(8, 9, 10, 11))

    # At 12:30 UTC the oldest 36--57-hour bin reaches day -2, not day -3.
    f107a, f107, ap, ap_a = nrlmsise00_inputs(
        datetime(2024, 1, 10, 12, 30, tzinfo=timezone.utc),
        {"nrlmsise00_sw_path": str(path)},
    )
    assert (f107a, f107, ap) == (160.0, 149.0, 100.0)
    assert ap_a[2] == 1004.0

    # At 00:30 UTC the same history reaches day -3 and must fail closed.
    with pytest.raises(RuntimeError, match="consecutive prior days"):
        nrlmsise00_inputs(
            datetime(2024, 1, 10, 0, 30, tzinfo=timezone.utc),
            {"nrlmsise00_sw_path": str(path)},
        )


def test_sw_date_index_rebuilds_after_explicit_loader_clear(tmp_path):
    path = tmp_path / "SW-All-replaced.txt"
    _write_sw_table(path, days=(7, 8, 9, 10))
    env = {
        "nrlmsise00_sw_path": str(path),
        "nrlmsise00_f107": 149.0,
        "nrlmsise00_ap": 4.0,
        "nrlmsise00_ap_a": [4.0] * 7,
    }
    first = nrlmsise00_inputs(datetime(2024, 1, 10, 12, tzinfo=timezone.utc), env)
    assert first[0] == 160.0

    # Replace the file with the same dates in a different row order.  Clearing
    # the shared loader must clear the table and its date index together.
    replacement = np.loadtxt(path)
    replacement = replacement[[3, 0, 1, 2]]
    replacement[0, 27] = 260.0
    np.savetxt(path, replacement, fmt="%.6f")
    nrl_load_swdata.cache_clear()
    second = nrlmsise00_inputs(datetime(2024, 1, 10, 12, tzinfo=timezone.utc), env)
    assert second[0] == 260.0


@pytest.mark.parametrize("inputs, path_key, ap_key, history_key", [
    (nrlmsise00_inputs, "nrlmsise00_sw_path", "nrlmsise00_ap", "nrlmsise00_ap_a"),
    (msis86_inputs, "msis86_sw_path", "msis86_ap", "msis86_ap_a"),
])
def test_explicit_weather_overrides_do_not_require_unused_table_history(
    inputs, path_key, ap_key, history_key, tmp_path,
):
    path = tmp_path / "SW-All-current-day.txt"
    _write_sw_table(path, days=(10,))
    env = {
        path_key: str(path),
        "f107": 149.0,
        ap_key: 12.0,
        history_key: [12.0] * 7,
    }
    result = inputs(datetime(2024, 1, 10, 12, tzinfo=timezone.utc), env)
    assert result[0:2] == (160.0, 149.0)
    if len(result) == 4:
        _f107a, _f107, ap, ap_a = result
        assert ap == 12.0
        np.testing.assert_allclose(ap_a[1:], [12.0] * 7)
    else:
        _f107a, _f107, ap_a = result
        np.testing.assert_allclose(ap_a[1:], [12.0] * 7)


def test_msis86_daily_ap_override_wins_without_history_table(tmp_path):
    path = tmp_path / "SW-All-current-day-only.txt"
    _write_sw_table(path, days=(10,))
    f107a, f107, ap = msis86_inputs(
        datetime(2024, 1, 10, 12, tzinfo=timezone.utc),
        {"msis86_sw_path": str(path), "f107": 149.0, "msis86_ap": 12.0},
    )
    assert (f107a, f107) == (160.0, 149.0)
    assert ap[1] == 12.0


def test_msis86_daily_ap_ignores_unused_three_hour_bins(tmp_path):
    path = tmp_path / "SW-All-daily-only.txt"
    row = np.full(33, np.nan, dtype=float)
    row[:3] = (2024.0, 1.0, 10.0)
    row[22] = 12.0
    row[27] = 160.0
    row[29] = 149.0
    np.savetxt(path, row.reshape(1, -1), fmt="%.6f")
    f107a, f107, ap = msis86_inputs(
        datetime(2024, 1, 10, 12, tzinfo=timezone.utc),
        {"msis86_sw_path": str(path), "msis86_f107": 149.0},
    )
    assert (f107a, f107) == (160.0, 149.0)
    np.testing.assert_allclose(ap[1:], [12.0] * 7)


@pytest.mark.parametrize("inputs, field", [
    (nrlmsise00_inputs, "NRLMSISE-00"),
    (msis86_inputs, "MSIS-86"),
])
@pytest.mark.parametrize("key, value", [("f107", float("nan")), ("f107a", -1.0), ("ap", float("inf"))])
def test_direct_weather_drivers_reject_invalid_values(inputs, field, key, value):
    with pytest.raises(ValueError, match=field):
        inputs(datetime(2024, 1, 10, tzinfo=timezone.utc), {key: value})
