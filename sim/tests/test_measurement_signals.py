"""Held-out forecasts through the native radio, laser and GNSS owners."""

from __future__ import annotations

import copy
import runpy
from pathlib import Path

import numpy as np
import pytest

from sim.estimation.gnss_measurements import code_block
from sim.estimation.measurement_signals import (
    predict_gnss_code,
    predict_laser_signal,
    predict_radio_signal,
    predict_signal,
)
from sim.estimation.radiometric import C, predict_radio
from sim.slr_tracking import predict_slr_two_way_time_of_flight_s

ROOT = Path(__file__).resolve().parents[2]
RADIO = runpy.run_path(str(ROOT / "examples/tracking_od/radio_pass.py"))
GNSS = runpy.run_path(str(ROOT / "examples/tracking_od/spaceborne_gnss.py"))


def _has_native_measurement(value):
    """Check that a forecast packet contains no source measurement fields."""

    if isinstance(value, dict):
        return any(
            key in {"observed", "observed_time_of_flight_s", "observed_two_way_range_km", "native"}
            or _has_native_measurement(item)
            for key, item in value.items()
        )
    if isinstance(value, (list, tuple)):
        return any(_has_native_measurement(item) for item in value)
    return False


def _fixed_spacecraft(_time_s):
    return np.array([7000.0, 0.0, 0.0])


def test_radio_range_forecast_reuses_native_timing_and_ignores_observed_value():
    receiver = RADIO["station"]("A", [1.0, 0.16, 0.0])
    row = RADIO["observation"](0.0, receiver)
    row["observed"] = 123.456
    expected, _ = predict_radio(row, _fixed_spacecraft, epoch_jd_utc=RADIO["JD"])

    result = predict_radio_signal(row, _fixed_spacecraft, epoch_jd_utc=RADIO["JD"])
    altered = copy.deepcopy(row)
    altered["observed"] = -987.654
    changed = predict_radio_signal(altered, _fixed_spacecraft, epoch_jd_utc=RADIO["JD"])

    assert result["profile"] == "radio"
    assert result["values"][0]["observable"] == "range"
    assert result["values"][0]["units"] == "km"
    assert result["values"][0]["value"] == pytest.approx(expected, abs=1.0e-12)
    assert changed["values"] == result["values"]
    assert changed["request_sha256"] == result["request_sha256"]
    assert not _has_native_measurement(result)


def test_radio_static_range_has_independent_geometry_and_delay_check():
    receiver = {
        "id": "R",
        "frame": "inertial",
        "position_km": [100.0, 0.0, 0.0],
        "velocity_km_s": [0.0, 0.0, 0.0],
        "clock_correction_s": 0.0,
    }
    row = RADIO["observation"](0.0, receiver)
    packet = predict_radio_signal(row, _fixed_spacecraft)

    # One-way static geometry plus the declared spacecraft clock, 30 ns
    # hardware and 10 ns media terms.  This independent check does not call
    # the radio owner.
    expected_km = 6900.0 + C * (-1.0e-6 + 40.0e-9)
    assert packet["values"][0]["value"] == pytest.approx(expected_km, abs=1.0e-10)


def test_radio_doppler_forecast_preserves_count_owner_and_dispatches():
    receiver = RADIO["station"]("A", [1.0, 0.16, 0.0])
    row = RADIO["observation"](30.0, receiver, receiver, count=True)
    row["observed"] = 3.0
    expected, timeline = predict_radio(row, _fixed_spacecraft, epoch_jd_utc=RADIO["JD"])

    result = predict_signal(
        {**row, "profile": "radio"},
        spacecraft_position_km=_fixed_spacecraft,
        epoch_jd_utc=RADIO["JD"],
    )

    assert result["values"][0]["observable"] == "doppler"
    assert result["values"][0]["units"] == "Hz"
    assert result["values"][0]["value"] == pytest.approx(expected, abs=1.0e-12)
    assert result["corrections"]["count"] == timeline["count"]


def test_laser_forecast_reuses_two_way_light_time_and_omits_normal_point():
    request = {
        "profile": "laser",
        "epoch_jd_utc": 2460000.5,
        "epoch_event": 1,
        "station_ecef_km": [6378.0, 0.0, 0.0],
        "observed_time_of_flight_s": 0.042,
        "observed_two_way_range_km": 6296.0,
    }

    def state(_jd):
        return np.array([7000.0, 0.0, 0.0, 0.0, 7.5, 0.0])

    expected = predict_slr_two_way_time_of_flight_s(
        epoch_jd_utc=request["epoch_jd_utc"],
        epoch_event=request["epoch_event"],
        station_ecef_km=request["station_ecef_km"],
        state_at_jd_utc=state,
    )

    result = predict_laser_signal(request, state_at_jd_utc=state)
    normalized = copy.deepcopy(request)
    normalized.pop("epoch_jd_utc")
    normalized["time_jd_utc"] = request["epoch_jd_utc"]
    normalized.pop("station_ecef_km")
    normalized["station_metadata"] = {"ecef_km": request["station_ecef_km"]}
    normalized_result = predict_laser_signal(normalized, state_at_jd_utc=state)
    altered = copy.deepcopy(request)
    altered["observed_time_of_flight_s"] += 1.0
    changed = predict_laser_signal(altered, state_at_jd_utc=state)

    assert result["profile"] == "laser"
    assert result["values"][0]["value"] == pytest.approx(expected["predicted_time_of_flight_s"], abs=1.0e-14)
    assert result["values"][1]["value"] == pytest.approx(expected["predicted_two_way_range_km"], abs=1.0e-9)
    assert normalized_result["values"] == result["values"]
    assert changed["values"] == result["values"]
    assert changed["request_sha256"] == result["request_sha256"]
    assert not _has_native_measurement(result)


def test_laser_relative_timing_corrections_are_passed_to_owner():
    request = {
        "epoch_jd_utc": 2460000.5,
        "epoch_event": 2,
        "station_ecef_km": [6378.0, 0.0, 0.0],
        "epoch_offset_s": 4.0,
        "clock_offset_s": 2.0e-6,
        "aggregate_one_way_range_correction_km": 0.001,
        "earth_shapiro_mu_km3_s2": 398600.4415,
    }

    def state(time_s):
        return np.array([7000.0 + 0.01 * time_s, 0.0, 0.0, 0.01, 7.5, 0.0])

    expected = predict_slr_two_way_time_of_flight_s(
        epoch_jd_utc=request["epoch_jd_utc"],
        epoch_event=request["epoch_event"],
        station_ecef_km=request["station_ecef_km"],
        state_at_jd_utc=None,
        state_at_offset_s=state,
        epoch_offset_s=request["epoch_offset_s"],
        clock_offset_s=request["clock_offset_s"],
        aggregate_one_way_range_correction_km=request["aggregate_one_way_range_correction_km"],
        earth_shapiro_mu_km3_s2=request["earth_shapiro_mu_km3_s2"],
    )

    result = predict_laser_signal(request, state_at_offset_s=state)

    assert result["values"][0]["value"] == pytest.approx(expected["predicted_time_of_flight_s"], abs=1.0e-14)
    assert result["corrections"]["earth_shapiro_mu_km3_s2"] == request["earth_shapiro_mu_km3_s2"]
    assert result["corrections"]["clock_offset_s"] == request["clock_offset_s"]


def test_gnss_code_forecast_uses_product_availability_and_ignores_native_code():
    epochs, product, _, truth = GNSS["fixture"](("G",))
    epoch = copy.deepcopy(epochs[0])
    position = truth[0, :3] * 1000.0
    expected, rejected = code_block(epoch, product, position, 120.0)
    result = predict_gnss_code(epoch, product, position, 120.0)

    altered = copy.deepcopy(epoch)
    altered["signals"][0]["native"]["C1W"]["value"] += 500.0
    altered["signals"][0]["code_m"] += 500.0
    changed = predict_gnss_code(altered, product, position, 120.0)

    assert not rejected
    assert result["profile"] == "gnss_code"
    assert len(result["values"]) == len(expected)
    assert [item["sv"] for item in result["values"]] == [item[0]["sv"] for item in expected]
    np.testing.assert_allclose(
        [item["value"] for item in result["values"]], [item[1] for item in expected], rtol=0.0, atol=1.0e-9
    )
    assert changed["values"] == result["values"]
    assert changed["request_sha256"] == result["request_sha256"]
    assert result["available_through_gps_s"] == getattr(product, "cutoff", None)
    assert not _has_native_measurement(result)


def test_signal_validation_rejects_ambiguous_or_unsupported_requests():
    with pytest.raises(ValueError, match="exactly one laser state"):
        predict_laser_signal(
            {"epoch_jd_utc": 2460000.5, "epoch_event": 1, "station_ecef_km": [6378.0, 0.0, 0.0]},
            state_at_offset_s=lambda _t: [7000.0, 0.0, 0.0],
            state_at_jd_utc=lambda _t: [7000.0, 0.0, 0.0],
        )
    with pytest.raises(ValueError, match="eop_path"):
        predict_laser_signal(
            {
                "epoch_jd_utc": 2460000.5,
                "epoch_event": 1,
                "station_ecef_km": [6378.0, 0.0, 0.0],
                "frame_model": "hpop_like",
            },
            state_at_jd_utc=lambda _t: [7000.0, 0.0, 0.0],
        )
    with pytest.raises(ValueError, match="receiver_ecef_m"):
        predict_gnss_code({}, object(), [1.0, 2.0], 0.0)
    with pytest.raises(ValueError, match="unsupported signal profile"):
        predict_signal({"profile": "phase"})


def test_retarded_camera_moving_receiver_and_pointing():
    from sim.estimation.deep_space_tracking import endpoint_from_callable

    observer = endpoint_from_callable("receiver", lambda t: [t, 0, 0, 1, 0, 0], coverage_s=(-10, 50))
    target = endpoint_from_callable("beacon", lambda t: [100, 0, 1000, 0, 0, 0], coverage_s=(-10, 50))
    request = dict(profile="camera", receive_s=40, rotation=np.eye(3).tolist(), available_s=1, issue_cutoff_s=1)
    result = predict_signal(request, target=target, observer=observer)
    assert result["values"][0]["value"] == pytest.approx(np.arctan2(60, 1000))
    assert result["corrections"]["legs"][0]["transmit_s"] == pytest.approx(40 - np.hypot(60, 1000) / C, abs=1e-10)
    rotated = predict_signal(
        dict(request, rotation=[[0, 1, 0], [-1, 0, 0], [0, 0, 1]]), target=target, observer=observer
    )
    assert rotated["values"][1]["value"] == pytest.approx(-np.arctan2(60, 1000))
    for update in [dict(available_s=2), dict(rotation=np.diag([1, 1, -1]).tolist())]:
        with pytest.raises(ValueError):
            predict_signal(dict(request, **update), target=target, observer=observer)


def test_unavailable_gnss_transmitter_before_observation():
    epochs, product, _, truth = GNSS["fixture"](("G",))
    position = truth[0, :3] * 1000
    epoch = dict(tag=epochs[0]["tag"], receiver_clock_applied=True, signals=[dict(sv="G99", code_bias_m=[0.0, 0.0])])
    result = predict_gnss_code(epoch, product, position, 120.0, allow_missing=True)
    assert result["values"] == []
    assert result["corrections"]["rejected"][0]["sv"] == "G99"
    assert not _has_native_measurement(result)
    with pytest.raises(ValueError, match="ephemeris"):
        predict_gnss_code(epoch, product, position, 120.0)
    with pytest.raises(ValueError, match="clock convention"):
        predict_gnss_code(dict(epoch, receiver_clock_applied=None), product, position, 120.0)
    with pytest.raises(ValueError, match="unique"):
        predict_gnss_code(dict(epoch, signals=epoch["signals"] * 2), product, position, 120.0)


def test_moving_receiver_clock_step_matches_independent_fixture():
    epochs, product, _, truth = GNSS["fixture"](("G",), clock_step=True)
    for i in (0, 9, 10, 14):
        epoch = epochs[i]
        position = GNSS["rotation"](i * 10.0) @ truth[i, :3] * 1000
        clock = 120.0 + 0.5 * i + (299792.458 if i >= 10 else 0.0)
        forecast = predict_gnss_code(epoch, product, position, clock)
        expected = [r["code_m"] for r in epoch["signals"]]
        np.testing.assert_allclose([r["value"] for r in forecast["values"]], expected, rtol=0, atol=0.003)
        altered = copy.deepcopy(epoch)
        altered.update(source="different file", clock_hint_s=99.0, excluded=[{"reason": "missing"}])
        altered["signals"][0].update(native={}, loss=True, code_m=0.0)
        assert predict_gnss_code(altered, product, position, clock) == forecast


def test_radio_rejects_change_inside_count():
    receiver = RADIO["station"]("A", [1.0, 0.16, 0.0])
    row = RADIO["observation"](30.0, receiver, receiver, count=True)
    with pytest.raises(ValueError, match="parameter change"):
        predict_radio_signal(
            row,
            _fixed_spacecraft,
            epoch_jd_utc=RADIO["JD"],
            events=[dict(time_s=30.0 - row["integration_interval_s"] / 2, parameters={"clock": 1.0})],
        )


@pytest.mark.parametrize("receipt", [{"observed": 999, "source_record": {"code_m": 123}}, "/private/input.json"])
def test_forecast_rejects_observation_bearing_product_receipts(receipt):
    epochs, product, _, truth = GNSS["fixture"](("G",))
    product.receipt = receipt
    with pytest.raises(ValueError, match="product identifier"):
        predict_gnss_code(epochs[0], product, truth[0, :3] * 1000, 120.0, allow_missing=True)
