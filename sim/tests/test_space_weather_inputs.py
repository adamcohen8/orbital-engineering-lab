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


@pytest.mark.parametrize("model", ["msis86", "jacchia70"])
def test_standalone_weather_lookup_follows_retargeted_symlink(tmp_path, model):
    from sim.dynamics.orbit.jacchia70_backend import _solar_geomagnetic_inputs as jacchia_inputs

    inputs = msis86_inputs if model == "msis86" else jacchia_inputs
    a, b, link = tmp_path / "a", tmp_path / "b", tmp_path / "weather"
    _write_sw_table(a)
    rows = np.loadtxt(a)
    rows[:, 29] += 80.
    np.savetxt(b, rows)
    try:
        link.symlink_to(a)
    except OSError:
        pytest.skip("Creating symlinks is unavailable.")
    when = datetime(2024, 1, 10, 12, tzinfo=timezone.utc)
    env = {f"{model}_sw_path": str(link)}
    first = inputs(when, env)
    link.unlink()
    link.symlink_to(b)
    second = inputs(when, env)
    assert second != first
    assert second == inputs(when, {f"{model}_sw_path": str(b)})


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


@pytest.mark.parametrize("day", [8, 9])
def test_nrl_history_checks_each_ap_bin_before_averaging(day, tmp_path):
    path = tmp_path / "SW-All.txt"
    _write_sw_table(path)
    rows = np.loadtxt(path)
    # At noon, yesterday and the day before at 03 UTC fall in separate means.
    rows[rows[:, 2] == day, 15] = -1.0
    np.savetxt(path, rows)
    when = datetime(2024, 1, 10, 12, tzinfo=timezone.utc)
    with pytest.raises(ValueError, match="three-hour Ap"):
        nrlmsise00_inputs(when, {"nrlmsise00_sw_path": str(path)})
    # Explicit history leaves those bins unconsumed.
    out = nrlmsise00_inputs(when, {"nrlmsise00_sw_path": str(path), "nrlmsise00_ap_a": [4.0] * 7})
    assert out[:2] == (160.0, 149.0)


def test_nrl_bounded_history_tracks_bins_and_returns_independent_arrays(tmp_path):
    from sim.dynamics.orbit.space_weather_data import _HistoryWeather

    path = tmp_path / "SW-All.txt"
    _write_sw_table(path, days=(7, 8, 9, 10, 11))
    plain = {"msis_sw_path": str(path)}
    bounded = dict(plain, _history_sw_table=_HistoryWeather())
    for day, hour in [(10, 8), (10, 9), (11, 9), (10, 23), (11, 0), (10, 8)]:
        for minute in (0, 1, 59):
            when = datetime(2024, 1, day, hour, minute, tzinfo=timezone.utc)
            expected = nrlmsise00_inputs(when, plain)
            actual = nrlmsise00_inputs(when, bounded)
            assert actual[:3] == expected[:3]
            assert actual[3].tobytes() == expected[3].tobytes()
            actual[3][:] = -1.0

    with pytest.raises(RuntimeError, match="missing day"):
        nrlmsise00_inputs(datetime(2024, 1, 12, 8, tzinfo=timezone.utc), bounded)


def test_nrl_bounded_history_keeps_overrides_and_new_bin_errors_live(tmp_path):
    from sim.dynamics.orbit.space_weather_data import _HistoryWeather

    path = tmp_path / "SW-All.txt"
    _write_sw_table(path)
    rows = np.loadtxt(path)
    rows[-1, 15] = -1.0
    np.savetxt(path, rows)
    env = {"nrlmsise00_sw_path": str(path), "_history_sw_table": _HistoryWeather()}
    start = datetime(2024, 1, 10, tzinfo=timezone.utc)
    first = nrlmsise00_inputs(start, env)
    assert nrlmsise00_inputs(start, dict(env, f107=113.0))[1] == 113.0
    assert nrlmsise00_inputs(start, dict(env, nrlmsise00_ap=2.0))[2] == 2.0
    with pytest.raises(ValueError, match="adjusted F10.7"):
        nrlmsise00_inputs(start, dict(env, f107a=-1.0))
    assert nrlmsise00_inputs(start, env)[:3] == first[:3]
    later = start.replace(hour=3)
    for _ in range(2):
        with pytest.raises(ValueError, match="three-hour Ap"):
            nrlmsise00_inputs(later, env)
    override = dict(env, nrlmsise00_ap_a=[4.0] * 7)
    assert nrlmsise00_inputs(later, override)[3][1] == 4.0
    override["nrlmsise00_ap_a"][0] = -1.0
    with pytest.raises(ValueError, match="nrlmsise00_ap_a"):
        nrlmsise00_inputs(later, override)


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("day, column, override", [(10, 27, "f107a"), (9, 29, "f107")])
def test_conflicting_sw_flux_is_rejected_only_when_selected(tmp_path, reverse, day, column, override):
    from sim.dynamics.orbit.jacchia70_backend import _solar_geomagnetic_inputs as jacchia_inputs

    # A retained path identifies one standalone weather table. Pytest can
    # recycle a temporary directory between successful parameter cases.
    path = tmp_path / f"SW-All-{day}-{column}-{reverse}.txt"
    _write_sw_table(path)
    rows = np.loadtxt(path)
    duplicate = rows[day - 7].copy()
    duplicate[column] = 240.
    rows = np.vstack((rows, duplicate))
    np.savetxt(path, rows[::-1] if reverse else rows)
    when = datetime(2024, 1, 10, tzinfo=timezone.utc)
    for model, select in (("msis86", msis86_inputs), ("nrlmsise00", nrlmsise00_inputs), ("jacchia70", jacchia_inputs)):
        env = {f"{model}_sw_path": str(path)}
        with pytest.raises(ValueError, match=rf"Conflicting SW-All.*2024-01-{day:02d}.*index {column}"):
            select(when, env)
        assert 180. in select(when, {**env, override: 180.})[:2]


def test_sw_duplicates_respect_geomagnetic_selection(tmp_path):
    from sim.dynamics.orbit.jacchia70_backend import _solar_geomagnetic_inputs as jacchia_inputs

    path = tmp_path / "SW-All.txt"
    _write_sw_table(path)
    rows = np.loadtxt(path)
    rows[:, 23] = np.nan  # Missing unused values occur in acquisition tables.
    duplicate = rows[-1].copy()
    duplicate[[6, 15]] = [3., 90.]  # Only 03 UTC Kp and Ap conflict.
    np.savetxt(path, np.vstack((rows, rows, duplicate)))
    start = datetime(2024, 1, 10, tzinfo=timezone.utc)
    later = start.replace(hour=3)
    assert msis86_inputs(later, {"msis86_sw_path": str(path)})[2][1] == 100.
    env = {"jacchia70_sw_path": str(path)}
    assert jacchia_inputs(start, env)[2] == 1000.
    with pytest.raises(ValueError, match="index 15"):
        jacchia_inputs(later, env)
    with pytest.raises(ValueError, match="index 6"):
        jacchia_inputs(later, dict(env, jacchia70_geomagnetic_index_type=1))
    with pytest.raises(ValueError, match="index 15"):
        nrlmsise00_inputs(start.replace(hour=21), {"msis_sw_path": str(path)})


def test_jacchia_history_uses_earliest_date_only_for_precoverage_lags(tmp_path):
    from sim.dynamics.orbit.jacchia70_backend import _solar_geomagnetic_inputs as inputs
    from sim.dynamics.orbit.space_weather_data import _HistoryWeather

    path = tmp_path / "reordered.txt"
    _write_sw_table(path, days=(10, 7, 8, 11))
    env = {"jacchia70_sw_path": str(path), "_history_sw_table": _HistoryWeather()}
    start = datetime(2024, 1, 7, tzinfo=timezone.utc)
    # Both lags precede the earliest date on day one. The next day only
    # the 81-day lag does. Geomagnetic bins must still change within a day.
    assert inputs(start, env) == (147.0, 157.0, 700.0, 2)
    assert inputs(start.replace(hour=15), env) == (147.0, 157.0, 705.0, 2)
    assert inputs(start.replace(day=8, hour=15), env) == (147.0, 157.5, 805.0, 2)
    missing_prior = start.replace(day=10)
    with pytest.raises(RuntimeError, match="missing day 2024-01-09"):
        inputs(missing_prior, env)
    assert inputs(missing_prior, dict(env, f107=123.0)) == (123.0, 158.5, 1000.0, 2)
    # A new history at the same path must bind the replacement's start date.
    replacement = tmp_path / "new.txt"
    _write_sw_table(replacement, days=(10, 8, 9))
    replacement.replace(path)
    fresh = dict(env, _history_sw_table=_HistoryWeather())
    assert inputs(missing_prior, fresh) == (149.0, 159.0, 1000.0, 2)
