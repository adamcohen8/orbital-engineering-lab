"""Analytic checks of sampled ground access and the UTC report window."""

from datetime import datetime, timedelta, timezone
from math import acos, ceil, cos, radians

import numpy as np
import pytest

from sim.config import GroundStationSection
from sim.dynamics.orbit.environment import EARTH_ROT_RATE_RAD_S
from sim.ground_stations import evaluate_ground_station_access
from sim.reporting.ground_station_access_reports import (
    DEFAULT_ACCESS_REPORT_JD_UTC,
    build_ground_station_access_report_views,
    utc_iso_from_sim_time,
)


@pytest.mark.parametrize(
    ("mask_deg", "max_range_km", "blocked_by"),
    [(-10.0, None, "line_of_sight"), (10.0, None, "elevation"), (10.0, 1200.0, "range")],
)
def test_equatorial_pass_crossings_on_half_second_grid(mask_deg, max_range_km, blocked_by):
    # On the equator, WGS84 is exactly a circle. From the sine rule in the
    # Earth centre / site / target triangle, cos(phi + e) = a cos(e) / r.
    # The horizon clips negative masks. A tighter slant range cuts the arc
    # further, by the cosine rule. No crossing lies on a sample.
    a, r = 6378.137, 7000.0
    elevation = radians(max(mask_deg, 0.0))
    phi = acos(a * cos(elevation) / r) - elevation
    if max_range_km is not None:
        phi = min(phi, acos((a**2 + r**2 - max_range_km**2) / (2 * a * r)))

    # Synthetic constant angular sweep with the rising boundary at t = 4 s.
    # The elapsed-time frame uses uniform Earth rotation without a JD.
    rate = 0.001
    times = np.arange(0.5, 901.0)
    phase = EARTH_ROT_RATE_RAD_S * times + rate * (times - 4.0) - phi
    positions = np.column_stack((r * np.cos(phase), r * np.sin(phase), np.zeros_like(times)))
    station = GroundStationSection(
        id="site", lat_deg=0.0, lon_deg=0.0, min_elevation_deg=mask_deg, max_range_km=max_range_km
    )
    history, summary = evaluate_ground_station_access(
        ground_stations=[station], t_s=times, truth_hist={"sat": positions}
    )
    # Left-sample credit ends at the first excluded sample after setting.
    start = 4
    end = ceil(4.0 + 2 * phi / rate - 0.5)
    target = history["site"]["targets"]["sat"]
    np.testing.assert_array_equal(np.flatnonzero(target["access"]), np.arange(start, end))
    assert target["reason"][start - 1] == target["reason"][end] == blocked_by
    assert summary["site"]["sat"]["access_duration_s"] == end - start

    views = build_ground_station_access_report_views(
        ground_station_access=history, ground_station_access_summary=summary, t_s=times, initial_jd_utc=None
    )
    pair = views["by_ground_station"]["site"]["satellites"]["sat"]
    (window,) = pair["windows"]
    assert window["start_time_s"] == start + 0.5
    assert window["end_time_s"] == end + 0.5
    assert window["duration_s"] == end - start
    # Report timestamps use whole seconds, with ties rounded forward.
    epoch = datetime(2026, 1, 1, tzinfo=timezone.utc)
    assert window["aos_utc"] == pair["summary"]["first_access_utc"] == "2026-01-01T00:00:05Z"
    assert window["los_utc"] == (epoch + timedelta(seconds=end + 1)).strftime("%Y-%m-%dT%H:%M:%SZ")
    assert pair["summary"]["last_access_utc"] == (epoch + timedelta(seconds=end)).strftime("%Y-%m-%dT%H:%M:%SZ")


@pytest.mark.parametrize(
    ("seconds", "label"),
    [(4.499999, "2026-01-01T00:00:04Z"), (4.500001, "2026-01-01T00:00:05Z"), (86399.5, "2026-01-02T00:00:00Z")],
)
def test_access_utc_rounds_elapsed_seconds_without_large_jd_cancellation(seconds, label):
    assert utc_iso_from_sim_time(seconds, jd_utc_start=DEFAULT_ACCESS_REPORT_JD_UTC) == label


def test_network_report_keeps_censored_windows_and_independent_target_summaries():
    times = np.array([0.0, 2.0, 5.0, 7.0, 11.0, 13.0])
    inputs = {
        "north": {"targets": {
            "sat": {
                "access": [True, False, True, True, False, True, True],
                "range_km": [42.0, 0.0, None, 70.0, 0.0, 8.0],
                "elevation_deg": [11.0, 0.0, 24.0, 18.0],
            },
            "other": {"access": [False] * 6 + [True]},
        }},
        "south": {"targets": {"sat": {"access": [False, True, True]}}},
    }
    shared = {"first_access_time_s": 0.0, "last_access_time_s": 13.0}
    summaries = {"north": {"sat": shared}, "south": {"sat": shared}}
    views = build_ground_station_access_report_views(
        ground_station_access=inputs, ground_station_access_summary=summaries, t_s=times, initial_jd_utc=None
    )
    stations = views["by_ground_station"]
    north = stations["north"]["satellites"]
    south = stations["south"]["satellites"]
    assert north["other"]["windows"] == []

    def bounds(pair):
        return [(w["start_index"], w["end_index"], w["end_time_s"], w["duration_s"]) for w in pair["windows"]]

    assert bounds(north["sat"]) == [(0, 0, 2.0, 2.0), (2, 3, 11.0, 6.0), (5, 5, 13.0, 0.0)]
    assert bounds(south["sat"]) == [(1, 2, 5.0, 3.0)]
    assert [(w["min_range_km"], w["max_elevation_deg"]) for w in north["sat"]["windows"]] == [
        (42.0, 11.0), (70.0, 24.0), (8.0, None)
    ]
    assert "first_access_utc" not in shared
    assert north["sat"]["summary"] is not shared
    assert north["sat"]["summary"] is not south["sat"]["summary"]
    assert north["sat"]["summary"] is views["by_satellite"]["sat"]["stations"]["north"]["summary"]
