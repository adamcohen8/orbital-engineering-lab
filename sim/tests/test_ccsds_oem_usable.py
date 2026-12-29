"""Usable ephemeris spans in CCSDS 502.0-B-3, table 5-3 and §5.2.4.4."""

from pathlib import Path

import pytest

from sim.data_io.contracts import DataIOError
from sim.data_io.navigation import encode_navigation, parse_navigation, trajectory_from_oem
from sim.interchange.ccsds_oem import (
    CcsdsOemError,
    compare_oem,
    inspect_oem,
    oem_to_mission_input_packet,
    parse_oem_kvn,
    serialize_oem_kvn,
)

EXAMPLES = Path(__file__).resolve().parents[1] / "interchange/examples"
EARTH = (EXAMPLES / "oel_earth_eme2000_utc_v3.oem").read_text(encoding="utf-8")


def _bounds(text: str, fields: str) -> str:
    return text.replace("\nSTOP_TIME =", f"\n{fields}\nSTOP_TIME =")


def test_annex_g13_usable_bounds_survive_exchange_but_padding_is_not_a_trajectory():
    # Restore the published bounds omitted in the shortened covariance fixture.
    excerpt = (EXAMPLES / "ccsds_502_0_b_3_g13_covariance_excerpt.oem").read_text(encoding="utf-8")
    message = parse_oem_kvn(
        _bounds(excerpt, "USEABLE_START_TIME = 2019-12-28T22:08:02.5\nUSEABLE_STOP_TIME = 2019-12-30T01:18:02.5")
    )
    xml = encode_navigation(message, format="oem-xml")
    recovered = parse_navigation(xml.decode(), format="oem-xml")
    assert compare_oem(message, recovered)["status"] == "equivalent"
    assert len(recovered.segments[0].states) == 4
    with pytest.raises(DataIOError, match="padding"):
        trajectory_from_oem(recovered)


@pytest.mark.parametrize(
    "field",
    ["USEABLE_START_TIME = 2026-08-29T12:00:00.000001", "USEABLE_STOP_TIME = 2026-08-29T12:01:59.999999"],
)
def test_one_sided_padding_cannot_become_mission_samples(field):
    message = parse_oem_kvn(_bounds(EARTH, field))
    report = inspect_oem(message)
    assert report["valid_oem"]
    assert not report["oel_import_ready"]
    assert report["profile_issues"][0]["code"] == "interpolation_padding"
    with pytest.raises(CcsdsOemError, match="padding"):
        oem_to_mission_input_packet(message)
    with pytest.raises(DataIOError, match="padding"):
        trajectory_from_oem(message)


def test_usable_bounds_equal_to_state_epochs_still_allow_import():
    message = parse_oem_kvn(
        _bounds(EARTH, "USEABLE_START_TIME = 2026-241T12:00:00.000\nUSEABLE_STOP_TIME = 2026-241T12:02:00")
    )
    assert inspect_oem(message)["oel_import_ready"]
    assert trajectory_from_oem(message).states.shape == (3, 6)
    assert oem_to_mission_input_packet(message).to_dict()["objects"]["2026-001A"]["ephemeris"]["last_time_s"] == 120


@pytest.mark.parametrize(
    "field",
    ["USEABLE_START_TIME = 2026-08-29T12:02:00.000001", "USEABLE_STOP_TIME = 2026-08-29T11:59:59.999999"],
)
def test_one_sided_usable_bounds_cannot_exclude_the_entire_segment(field):
    with pytest.raises(CcsdsOemError, match="USEABLE"):
        parse_oem_kvn(_bounds(EARTH, field))


def test_consecutive_segments_can_share_padding_and_one_usable_endpoint():
    first = _bounds(EARTH, "USEABLE_STOP_TIME = 2026-08-29T12:01:00")
    second = _bounds(EARTH[EARTH.index("META_START") :], "USEABLE_START_TIME = 2026-241T12:01:00")
    message = parse_oem_kvn(first + second)
    assert len(parse_oem_kvn(serialize_oem_kvn(message)).segments) == 2
    with pytest.raises(CcsdsOemError, match="overlap"):
        parse_oem_kvn(first + second.replace("2026-241T12:01:00", "2026-241T12:00:59.999999"))
    with pytest.raises(CcsdsOemError, match="overlap"):
        parse_oem_kvn(EARTH + second)


def test_separate_arcs_cannot_mix_object_ids():
    second = EARTH[EARTH.index("META_START") :].replace("T12:", "T13:")
    assert len(parse_oem_kvn(EARTH + second).segments) == 2
    with pytest.raises(CcsdsOemError, match="OBJECT_ID"):
        parse_oem_kvn(EARTH + second.replace("2026-001A", "2026-001B"))


@pytest.mark.parametrize("boundary", ["valid_from_utc", "valid_through_utc"])
def test_inspection_checks_the_entire_utc_state_span_before_import(boundary):
    from datetime import datetime, timedelta

    from sim.frame_time import leap_second_table_receipt

    # The NASA ISS OEM dated 2026-12-18 crossed the packaged UTC horizon.
    # Exercise both edges without hard-coding that edition of the table.
    edge = datetime.fromisoformat(leap_second_table_receipt()[boundary])
    raw = EARTH
    for minute in range(3):
        epoch = (edge + timedelta(minutes=minute - 1)).isoformat()
        raw = raw.replace(f"2026-08-29T12:0{minute}:00", epoch)
    message = parse_oem_kvn(raw)
    report = inspect_oem(message)
    assert report["valid_oem"]
    assert not report["oel_import_ready"]
    assert report["profile_issues"][0]["code"] == "unsupported_utc_epoch"
    with pytest.raises(CcsdsOemError, match="bounded UTC"):
        oem_to_mission_input_packet(message)
