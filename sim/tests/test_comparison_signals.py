"""Regression tests for the native-observable comparison fixtures."""

from __future__ import annotations

import copy
import runpy
from pathlib import Path

import pytest

from sim.slr_tracking import C_LIGHT_KM_S

ROOT = Path(__file__).resolve().parents[2]
FIXTURE = runpy.run_path(str(ROOT / "examples/tracking_od/comparison_signals.py"))


def _rows():
    return FIXTURE["generate"]()


def test_generator_is_reproducible_and_covers_native_profiles():
    first, second = _rows(), _rows()
    assert first == second
    assert {row["profile"] for row in first} == {"radio", "gnss_code", "laser"}
    assert {row["component"] for row in first} >= {
        "range",
        "doppler",
        "G01_code_m",
        "two_way_time_of_flight",
        "two_way_range",
    }
    required = {
        "profile",
        "measurement_id",
        "component",
        "epoch_s",
        "frame",
        "time_system",
        "units",
        "observed",
        "sigma",
        "baseline",
        "alternate",
    }
    assert all(required <= row.keys() for row in first)
    assert len({row["measurement_id"] for row in first}) == len(first)


def test_one_way_radio_and_clock_bias_are_physical():
    row = next(item for item in _rows() if item["measurement_id"] == "radio-one-way-range")
    assert row["link"] == "one_way"
    assert len(row["baseline"]["participants"]) == 2
    baseline = row["baseline"]["values"][0]["value"]
    alternate = row["alternate"]["values"][0]["value"]
    # A positive receive-clock correction moves the inferred one-way range
    # earlier in the station frame.  The tiny residual is station rotation
    # during the light-time solve.
    assert alternate - baseline == pytest.approx(-299792.458 * 2.0e-6, abs=1.0e-5)
    assert "uplink" not in row["baseline"]["corrections"]["end"]["legs"]


def test_integrated_doppler_retains_count_timeline_and_bias_control():
    row = next(item for item in _rows() if item["component"] == "doppler")
    assert row["baseline"]["values"][0]["observable"] == "doppler"
    assert "start" in row["baseline"]["corrections"]
    assert row["alternate"]["values"][0]["value"] != row["baseline"]["values"][0]["value"]


def test_gnss_rows_retain_raw_code_and_clock_control():
    rows = [row for row in _rows() if row["profile"] == "gnss_code"]
    assert len(rows) == 5
    for row in rows:
        assert row["raw_observation"]
        assert row["transmitter"].startswith("G")
        assert row["component"] == f"{row['transmitter']}_code_m"
        base = row["baseline"]["values"]
        assert len(base) == 5
        value = next(item["value"] for item in base if item["sv"] == row["transmitter"])
        assert value == pytest.approx(row["observed"], abs=3.0e-3)
        alt = next(item["value"] for item in row["alternate"]["values"] if item["sv"] == row["transmitter"])
        assert alt - value == pytest.approx(15.0, abs=1.0e-9)
        assert row["baseline"]["corrections"]["product"] == row["product_receipt"]


def test_slr_time_and_range_rows_are_separate_and_light_time_consistent():
    rows = [row for row in _rows() if row["profile"] == "laser"]
    assert {row["component"] for row in rows} == {"two_way_time_of_flight", "two_way_range"}
    assert {row["source_id"] for row in rows} == {"slr-pass-420"}
    packets = {row["component"]: row["baseline"] for row in rows}
    tof = packets["two_way_time_of_flight"]["values"][0]["value"]
    distance = packets["two_way_range"]["values"][1]["value"]
    assert distance == pytest.approx(C_LIGHT_KM_S * tof / 2.0, rel=0.0, abs=1.0e-9)
    # The geometric horizon caps the slant range for this circular pass.
    assert 620.0 < distance < (7000.0**2 - 6378.0**2) ** 0.5
    for row in rows:
        base = row["baseline"]["values"]
        alt = row["alternate"]["values"]
        assert len(base) == len(alt) == 2
        assert row["alternate"]["sha256"] != row["baseline"]["sha256"]


def test_owner_forecasts_ignore_observed_values():
    for row in _rows():
        if row["profile"] == "gnss_code":
            continue
        request = copy.deepcopy(row["request"])
        if "observed" in request:
            request["observed"] = 123456.789
        if row["profile"] == "radio":
            from sim.estimation.measurement_signals import predict_radio_signal

            packet = predict_radio_signal(
                request,
                FIXTURE["_state_position"],
                epoch_jd_utc=FIXTURE["JD_UTC"],
                bind_schedule=True,
            )
        else:
            from sim.estimation.measurement_signals import predict_laser_signal

            packet = predict_laser_signal(
                request,
                state_at_offset_s=FIXTURE["_state_at_offset"],
                bind_schedule=True,
            )
        assert packet["values"] == row["baseline"]["values"]
