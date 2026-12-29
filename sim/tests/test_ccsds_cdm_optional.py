"""CCSDS 508.0-B-1 Tables 3-2 and 3-4, §§3.6.2, 4.4, 5.2.1 and 6.2.4.

https://ccsds.org/Pubs/508x0b1e2c2.pdf
Use OEL's positive-semidefinite test objects to isolate metadata validation.
The first covariance in the book's §3.6.2 is itself indefinite.
"""

from __future__ import annotations

import re

import pytest

from sim.analysis.conjunction_workflow import assess_cdm_message
from sim.data_io.navigation import encode_navigation, xml_to_kvn
from sim.interchange.ccsds_cdm import CcsdsCdmError, inspect_cdm, parse_cdm_kvn, serialize_cdm_kvn
from sim.tests.test_ccsds_cdm import _cdm


def _minimal() -> str:
    # Only obligatory relative data, as in §3.6.2.
    return re.sub(r"(?m)^RELATIVE_.*\n", "", _cdm()).replace("TCA =", "MESSAGE_ID = 201113719185\nTCA =")


def test_only_obligatory_relative_data_does_not_invent_measurements() -> None:
    message = parse_cdm_kvn(_minimal())
    assert message.relative.relative_speed_m_s is None
    assert message.relative.relative_position_rtn_m is None
    assert message.relative.relative_velocity_rtn_m_s is None
    kvn = serialize_cdm_kvn(message)
    assert "RELATIVE_" not in kvn
    assert parse_cdm_kvn(kvn) == message
    xml = encode_navigation(message, format="cdm-xml").decode()
    assert "relativeStateVector" not in xml
    assert parse_cdm_kvn(xml_to_kvn(xml, "cdm")) == message
    result = assess_cdm_message(message, primary_radius_m=5.0, secondary_radius_m=5.0)
    assert result["computed"]["relative_speed_m_s"] == pytest.approx(10.0)
    assert result["reported_minus_computed"]["relative_speed_m_s"] is None
    assert result["inspection"]["reported"]["relative_speed_m_s"] is None
    assert result["inspection"]["semantic_checks"] == {
        "relative_position_norm_m": None,
        "miss_distance_minus_position_norm_m": None,
    }


def test_optional_relative_fields_are_independent_but_vectors_must_be_complete() -> None:
    partial = re.sub(r"(?m)^RELATIVE_POSITION_.*\n", "", _cdm()).replace("RELATIVE_SPEED = 10", "RELATIVE_SPEED = 0")
    message = parse_cdm_kvn(partial)
    assert message.relative.relative_velocity_rtn_m_s == (0, -10, 0)
    assert inspect_cdm(message)["reported"]["relative_speed_m_s"] == 0
    assert parse_cdm_kvn(serialize_cdm_kvn(message)) == message
    with pytest.raises(CcsdsCdmError, match="RELATIVE_VELOCITY_T"):
        parse_cdm_kvn(partial.replace("RELATIVE_VELOCITY_T = -10 [m/s]\n", ""))


def test_ccsds_obligatory_example_indefinite_minor_still_fails() -> None:
    # §3.6.2 OBJECT1. This T/Rdot principal minor is negative independently
    # of every other entry, so accepting missing reports must not admit it.
    assert 2.533e3 * 5.744e-3 - (-5.476) ** 2 < 0
    text = _minimal().replace("CT_T = 100.0", "CT_T = 2.533E+03 [m**2]", 1)
    text = text.replace("CRDOT_T = 0.0", "CRDOT_T = -5.476E+00 [m**2/s]", 1)
    text = text.replace("CRDOT_RDOT = 100.0", "CRDOT_RDOT = 5.744E-03 [m**2/s**2]", 1)
    with pytest.raises(CcsdsCdmError, match="positive semidefinite"):
        parse_cdm_kvn(text)


def test_screening_metadata_and_units_survive_kvn_and_xml() -> None:
    # §4.4 screening fields (use its normative decimal time separators).
    screening = (
        "START_SCREEN_PERIOD = 2010-03-12T18:29:32.212\n"
        "STOP_SCREEN_PERIOD = 2010-03-15T18:29:32.212\n"
        "SCREEN_VOLUME_FRAME = RTN\n"
        "SCREEN_VOLUME_SHAPE = ELLIPSOID\n"
        "SCREEN_VOLUME_X = 200 [m]\n"
        "SCREEN_VOLUME_Y = 1000 [m]\n"
        "SCREEN_VOLUME_Z = 1000 [m]\n"
        "SCREEN_ENTRY_TIME = 2010-03-13T20:25:43.222\n"
        "SCREEN_EXIT_TIME = 2010-03-13T23:44:29.324\n"
    )
    message = parse_cdm_kvn(
        _cdm().replace("OBJECT = OBJECT1", screening + "COLLISION_PROBABILITY = 0\nOBJECT = OBJECT1")
    )
    assert screening + "COLLISION_PROBABILITY = 0" in serialize_cdm_kvn(message)
    xml = encode_navigation(message, format="cdm-xml").decode()
    assert '<SCREEN_VOLUME_X units="m">200</SCREEN_VOLUME_X>' in xml
    assert parse_cdm_kvn(xml_to_kvn(xml, "cdm")) == message


def test_nasa_cara_optional_unit_labels_survive_kvn_and_xml() -> None:
    # NASA CARA_Analysis_Tools ce0f0072, DataFiles/PcTestCaseCDMs/
    # 000020580_conj_000002017_20230613_001923_20230608_063715.cdm, HST.
    metadata = (
        "RECOMMENDED_OD_SPAN = 3.58 [d]\n"
        "ACTUAL_OD_SPAN = 3.59 [d]\n"
        "RESIDUALS_ACCEPTED = 98.1 [%]\n"
        "CD_AREA_OVER_MASS = 0.013236 [m**2/kg]\n"
        "CR_AREA_OVER_MASS = 0.007799 [m**2/kg]\n"
        "SEDR = 0.001250 [W/kg]\n"
    )
    message = parse_cdm_kvn(_cdm().replace("X = 7001", metadata + "X = 7001"))
    assert metadata in serialize_cdm_kvn(message)
    xml = encode_navigation(message, format="cdm-xml").decode()
    assert '<ACTUAL_OD_SPAN units="d">3.59</ACTUAL_OD_SPAN>' in xml
    assert '<SEDR units="W/kg">0.001250</SEDR>' in xml
    assert parse_cdm_kvn(xml_to_kvn(xml, "cdm")) == message


@pytest.mark.parametrize(
    "line",
    [
        "SCREEN_VOLUME_X = 1 [km]",
        "SCREEN_VOLUME_Y = NaN [m]",
        "START_SCREEN_PERIOD = 2010-03-12T18:29:32:212",
        "COLLISION_PROBABILITY = 0.1 [%]",
        "MISS_DISTANCE = 1 [M]",
    ],
)
def test_invalid_relative_metadata_fails(line: str) -> None:
    text = _cdm().replace(
        "MISS_DISTANCE = 1000 [m]", line if line.startswith("MISS") else "MISS_DISTANCE = 1000 [m]\n" + line
    )
    reason = "valid UTC" if line.startswith("START_SCREEN_PERIOD") else ""
    with pytest.raises(CcsdsCdmError, match=line.split()[0] + ".*" + reason):
        parse_cdm_kvn(text)


@pytest.mark.parametrize(
    "line",
    [
        "ACTUAL_OD_SPAN = 3.59 [s]",
        "MASS = 11 [g]",
        "CD_AREA_OVER_MASS = 0.01 [m**2/g]",
        "THRUST_ACCELERATION = 1 [km/s**2]",
        "SEDR = 1 [w/kg]",
        "OBS_USED = 1.2",
        "OBS_AVAILABLE = 2147483648",
        "RESIDUALS_ACCEPTED = 101 [%]",
        "TIME_LASTOB_START = 2010-02-30T02:14:12.746",
        "WEIGHTED_RMS = NaN",
    ],
)
def test_invalid_optional_object_data_fails(line: str) -> None:
    with pytest.raises(CcsdsCdmError, match=line.split()[0]):
        parse_cdm_kvn(_cdm().replace("X = 7001", line + "\nX = 7001"))
