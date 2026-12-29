"""CCSDS 502.0-B-3 figure G-2 numerical data and tables 8-2 and 8-3.

https://ccsds.org/Pubs/502x0b3e1.pdf
Only interchange is checked. The two maneuvers are never executed.
"""

import xml.etree.ElementTree as ET

import pytest

from sim.ccsds import CcsdsOdmError, OpmMessage, parse_odm_kvn, serialize_odm_kvn
from sim.data_io.navigation import encode_navigation, parse_navigation

# Figure G-2 with comments omitted.
_EUTELSAT = """CCSDS_OPM_VERS = 3.0
CREATION_DATE = 2021-06-03T05:33:00.000
ORIGINATOR = GSOC
OBJECT_NAME = EUTELSAT W4
OBJECT_ID = 2021-028A
CENTER_NAME = EARTH
REF_FRAME = TOD
TIME_SYSTEM = UTC
EPOCH = 2021-06-03T00:00:00.000
X = 6655.9942 [km]
Y = -40218.5751 [km]
Z = -82.9177 [km]
X_DOT = 3.11548208 [km/s]
Y_DOT = 0.47042605 [km/s]
Z_DOT = -0.00101495 [km/s]
SEMI_MAJOR_AXIS = 41399.5123 [km]
ECCENTRICITY = 0.020842611
INCLINATION = 0.117746 [deg]
RA_OF_ASC_NODE = 17.604721 [deg]
ARG_OF_PERICENTER = 218.242943 [deg]
TRUE_ANOMALY = 41.922339 [deg]
GM = 398600.4415 [km**3/s**2]
MASS = 1913.000 [kg]
SOLAR_RAD_AREA = 10.000 [m**2]
SOLAR_RAD_COEFF = 1.300
DRAG_AREA = 10.000 [m**2]
DRAG_COEFF = 2.300
MAN_EPOCH_IGNITION = 2021-06-03T09:00:34.1
MAN_DURATION = 132.60 [s]
MAN_DELTA_MASS = -18.418 [kg]
MAN_REF_FRAME = EME2000
MAN_DV_1 = -0.02325700 [km/s]
MAN_DV_2 = 0.01683160 [km/s]
MAN_DV_3 = -0.00893444 [km/s]
MAN_EPOCH_IGNITION = 2021-06-05T18:59:21.0
MAN_DURATION = 0.00 [s]
MAN_DELTA_MASS = -1.469 [kg]
MAN_REF_FRAME = RTN
MAN_DV_1 = 0.00101500 [km/s]
MAN_DV_2 = -0.00187300 [km/s]
MAN_DV_3 = 0.00000000 [km/s]
"""


def test_eutelsat_g2_xml_preserves_both_maneuver_blocks_and_explicit_units() -> None:
    message = parse_odm_kvn(_EUTELSAT)
    assert isinstance(message, OpmMessage)
    xml = encode_navigation(message, format="opm-xml")
    data = ET.fromstring(xml).find("body/segment/data")
    assert data.findtext("keplerianElements/TRUE_ANOMALY") == "41.922339"
    assert data.findtext("spacecraftParameters/MASS") == "1913.000"
    maneuvers = data.findall("maneuverParameters")
    assert [block.findtext("MAN_REF_FRAME") for block in maneuvers] == ["EME2000", "RTN"]
    assert [block.findtext("MAN_DURATION") for block in maneuvers] == ["132.60", "0.00"]
    for block in maneuvers:
        assert {child.tag: child.get("units") for child in block if "units" in child.attrib} == {
            "MAN_DURATION": "s",
            "MAN_DELTA_MASS": "kg",
            "MAN_DV_1": "km/s",
            "MAN_DV_2": "km/s",
            "MAN_DV_3": "km/s",
        }
    recovered = parse_navigation(xml.decode(), format="opm-xml")
    assert [line for line in serialize_odm_kvn(recovered).splitlines() if line] == _EUTELSAT.splitlines()


def test_each_xml_maneuver_uses_its_own_unit_annotations() -> None:
    mixed = _EUTELSAT.replace("132.60 [s]", "132.60").replace("-1.469 [kg]", "-1.469")
    wire = encode_navigation(parse_odm_kvn(mixed), format="opm-xml")
    root = ET.fromstring(wire)
    first, second = root.findall("body/segment/data/maneuverParameters")
    assert first.find("MAN_DURATION").get("units") is None
    assert second.find("MAN_DURATION").get("units") == "s"
    assert first.find("MAN_DELTA_MASS").get("units") == "kg"
    assert second.find("MAN_DELTA_MASS").get("units") is None
    second.find("MAN_DV_1").set("units", "m/s")
    invalid = ET.tostring(root, encoding="unicode")
    with pytest.raises(CcsdsOdmError, match="MAN_DV_1 unit must be km/s"):
        parse_navigation(invalid, format="opm-xml")
