"""ILRS CRD v2.01 §§1.1–1.7 and 3.2, https://ilrs.gsfc.nasa.gov/docs/2026/crd_v2.01e5.pdf."""

import pytest

from sim.slr_tracking import adapt_ilrs_crd_normal_points, parse_ilrs_crd_v2_normal_points

_STATION = {"ecef_m": [6378137.0, 0, 0], "source_url": "https://example.org/site"}
_FILE = """00 test
h1 crd 2 2024 01 01 01
h2 test 1234 05 13 3 ILRS
h3 target 7603901 1155 08820 0 1 1
h4 1 2024 1 1 0 0 0 2024 1 1 0 2 0 0 0 1 0 1 0 2 1
11 60 0.05 std 2 120 100 80.0 na na na 50.0 0 na
h8
h9
"""


def _parse(tmp_path, text=_FILE):
    path = tmp_path / "pass.np2"
    path.write_text(text)
    return parse_ilrs_crd_v2_normal_points(path)


def _adapt(packet, **metadata):
    return adapt_ilrs_crd_normal_points(
        packet, station_catalog={"TEST": {**_STATION, **metadata}}, minimum_normal_points=1
    )["measurement_rows"][0]


@pytest.mark.parametrize("scale", ["3", "4", "7", "10"])
def test_station_and_correction_flags_survive_free_format_headers(tmp_path, scale):
    packet = _parse(tmp_path, _FILE.replace("3 ILRS", f"{scale} ILRS"))
    station = packet["sessions"][0]["station"]
    assert station["timescale"] == scale
    assert station["network"] == "ILRS"
    row = _adapt(packet, cdp_pad_id="1234", srp_system_number=5, srp_occupation_number="13")
    assert row["station_id"] == "TEST"
    assert row["data_quality_alert"] == 1
    assert row["correction_flags"] == {
        "tropospheric_refraction_applied": False,
        "center_of_mass_applied": True,
        "receive_amplitude_applied": False,
        "station_system_delay_applied": True,
        "spacecraft_system_delay_applied": False,
    }


@pytest.mark.parametrize("index", range(15, 20))
@pytest.mark.parametrize("value", ["-1", "2"])
def test_invalid_correction_is_never_treated_as_applied(tmp_path, index, value):
    lines = _FILE.splitlines()
    fields = lines[4].split()
    fields[index] = value
    lines[4] = " ".join(fields)
    with pytest.raises(ValueError, match="correction"):
        _parse(tmp_path, "\n".join(lines))


@pytest.mark.parametrize(
    "old,new",
    [
        ("3 ILRS", "5 ILRS"),  # obsolete time scale
        ("0 2 1\n11", "0 2 3\n11"),  # undefined quality code
        ("0 2 1\n11", "0 5 1\n11"),  # undefined range type
        ("h8\n", ""),
        ("h9\n", ""),
        ("h8\n", "h8\n11 61 0.05 std 2 120 100 80.0 na na na 50.0 0 na\n"),
        ("h9\n", "h9\nh2 test 1234 05 13 3 ILRS\n"),
        ("h2 test", "h1 crd 2 2024 01 01 01\nh2 test"),
        ("11 60", "h2 other 4321 01 01 3 ILRS\n11 60"),
    ],
)
def test_ambiguous_or_truncated_crd_cannot_yield_observations(tmp_path, old, new):
    with pytest.raises(ValueError, match="CRD"):
        _parse(tmp_path, _FILE.replace(old, new))


def test_quality_two_is_inspectable_but_cannot_enter_scientific_measurements(tmp_path):
    packet = _parse(tmp_path, _FILE.replace("0 2 1\n11", "0 2 2\n11"))
    assert packet["sessions"][0]["data_quality_alert"] == 2
    with pytest.raises(ValueError, match="quality"):
        _adapt(packet)


@pytest.mark.parametrize(
    "metadata",
    [
        {"cdp_pad_id": "9999"},
        {"srp_system_number": 4},
        {"srp_occupation_number": 12},
        {"srp_system_number": 5.5},
        {"source_url": None},
        {"ecef_m": [[6378137, 0, 0]]},
    ],
)
def test_invalid_or_conflicting_governed_metadata_fails_closed(tmp_path, metadata):
    with pytest.raises(ValueError):
        _adapt(_parse(tmp_path), **metadata)


def test_in_memory_packet_cannot_inject_truthy_correction(tmp_path):
    packet = _parse(tmp_path)
    packet["sessions"][0]["correction_flags"]["tropospheric_refraction_applied"] = "0"
    with pytest.raises(ValueError, match="correction"):
        _adapt(packet)


@pytest.mark.parametrize("first", [_FILE.removesuffix("h9\n"), _FILE], ids=["monthly", "daily"])
def test_repeated_h1_starts_fresh_station_identity(tmp_path, first):
    # As in https://ilrs.gsfc.nasa.gov/docs/2019/testcrd_for_2.01.tgz
    second = _FILE.replace("test 1234", "next 2345")
    packet = _parse(tmp_path, first + second)
    assert [s["station"]["code"] for s in packet["sessions"]] == ["TEST", "NEXT"]
    with pytest.raises(ValueError, match="H1/H2/H3"):
        _parse(tmp_path, first + second.replace("h2 next 2345 05 13 3 ILRS\n", ""))
