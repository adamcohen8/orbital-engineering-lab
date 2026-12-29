"""ILRS CRD 2.01c §3.4 meteorology binding at normal-point epochs.

https://ilrs.gsfc.nasa.gov/docs/2021/crd_v2.01c.pdf
"""

import pytest

from sim.pro_slr_od.media import attach_slr_media_inputs
from sim.slr_tracking import adapt_ilrs_crd_normal_points, parse_ilrs_crd_v2_normal_points


def _weather(tmp_path, seconds, weather):
    path = tmp_path / "weather.np2"
    path.write_text(
        "H1 CRD 2 2024 01 02 01\nH2 TEST 1001 01 01 3 ILRS\nH3 lageos1 7603901 1155 8820 0 1 0\n"
        "H4 1 2024 01 01 23 59 59 2024 01 02 01 00 01 0 0 1 1 1 0 2 0\nC0 0 532 std\n"
        + "".join(f"20 {time} {p} 280.00 50 0\n" for time, p in weather)
        + f"11 {seconds} 0.05 std 2 5.0 20 80.0 na na na 50.0 0 20.0\nH8\nH9\n"
    )
    packet = parse_ilrs_crd_v2_normal_points(path)
    catalog = {"TEST": {"ecef_m": [6378137, 0, 0], "source_url": "https://example.org/"}}
    rows = adapt_ilrs_crd_normal_points(packet, station_catalog=catalog, minimum_normal_points=1)["measurement_rows"]
    return rows, packet


def test_interpolate_across_midnight_without_rounding_to_julian_days(tmp_path):
    rows, packet = _weather(tmp_path, "0.000250", [("0.001", 1002), ("86399.999", 1000)])
    media = attach_slr_media_inputs(rows, packet, maximum_weather_age_s=1.5)[0]["slr_media"]
    # 1.25 ms into a 2 ms interval. Nanosecond allowance for large seconds-of-day.
    assert media["pressure_mbar"] == pytest.approx(1001.25, abs=1e-6)
    assert media["nearest_weather_age_s"] == pytest.approx(0.00075, abs=1e-9)
    assert media["weather_policy"].endswith("maximum_age_1.5s")


def test_weather_maximum_age_is_inclusive_and_rejects_one_microsecond_older(tmp_path):
    exact = _weather(tmp_path, "3600", [(0, 1000)])
    media = attach_slr_media_inputs(*exact)[0]["slr_media"]
    assert media["nearest_weather_age_s"] == 3600
    assert media["weather_policy"].endswith("maximum_age_3600s")
    stale = _weather(tmp_path, "3600.000001", [(0, 1000)])
    with pytest.raises(ValueError, match="fresh"):
        attach_slr_media_inputs(*stale)


@pytest.mark.parametrize("time", ["nan", "-1", "86400"])
def test_invalid_meteorology_time_cannot_wrap_to_a_fresh_day(tmp_path, time):
    with pytest.raises(ValueError, match="seconds-of-day"):
        attach_slr_media_inputs(*_weather(tmp_path, "0", [(time, 1000)]))


def test_weather_cannot_be_substituted_from_another_source_at_the_same_epoch(tmp_path):
    rows, _ = _weather(tmp_path, "0", [(0, 1000)])
    _, other = _weather(tmp_path, "0", [(0, 1010)])
    with pytest.raises(ValueError, match="source"):
        attach_slr_media_inputs(rows, other)


def test_valid_final_picosecond_weather_record_retains_its_day(tmp_path):
    final = "86399.999999999999"
    media = attach_slr_media_inputs(*_weather(tmp_path, final, [(final, 1000)]))[0]["slr_media"]
    assert media["nearest_weather_age_s"] == 0.0


@pytest.mark.parametrize(
    "start,end,stale",
    [
        ("1000.002", "4600.002", "4600.002000000001"),
        ("83800.002", "1000.002", "1000.002000000001"),
        ("76399.999999999999", "79999.999999999999", "80000"),
    ],
)
def test_weather_age_respects_decimal_crd_boundary(tmp_path, start, end, stale):
    exact = _weather(tmp_path, end, [(start, 1000)])
    assert attach_slr_media_inputs(*exact)[0]["slr_media"]["nearest_weather_age_s"] == 3600
    with pytest.raises(ValueError, match="fresh"):
        attach_slr_media_inputs(*_weather(tmp_path, stale, [(start, 1000)]))
