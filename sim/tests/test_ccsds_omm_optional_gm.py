"""CCSDS 502.0-B-3 table 4-3 and figure G-21, https://ccsds.org/Pubs/502x0b3e1.pdf."""

from dataclasses import replace

import pytest

from sim.ccsds import CcsdsOdmError, OmmMessage, compare_odm, parse_odm_kvn, serialize_odm_kvn
from sim.data_io.catalog import parse_catalog
from sim.data_io.navigation import encode_navigation, parse_navigation

# First single OMM from G-21, omitting optional comments and user-defined TLE copies.
_STARLINK_XML = """<omm id="CCSDS_OMM_VERS" version="3.0">
<header>
  <CREATION_DATE>2020-05-16T14:00:01</CREATION_DATE>
  <ORIGINATOR>18 SPCS</ORIGINATOR>
</header>
<body><segment>
<metadata>
  <OBJECT_NAME>STARLINK-1073</OBJECT_NAME>
  <OBJECT_ID>2020-001A</OBJECT_ID>
  <CENTER_NAME>EARTH</CENTER_NAME>
  <REF_FRAME>TEME</REF_FRAME>
  <TIME_SYSTEM>UTC</TIME_SYSTEM>
  <MEAN_ELEMENT_THEORY>SGP4</MEAN_ELEMENT_THEORY>
</metadata>
<data>
<meanElements>
  <EPOCH>2020-05-16T14:00:01</EPOCH>
  <MEAN_MOTION>15.05566242</MEAN_MOTION>
  <ECCENTRICITY>0.0001225</ECCENTRICITY>
  <INCLINATION>52.9981</INCLINATION>
  <RA_OF_ASC_NODE>157.6133</RA_OF_ASC_NODE>
  <ARG_OF_PERICENTER>93.35</ARG_OF_PERICENTER>
  <MEAN_ANOMALY>295.8599</MEAN_ANOMALY>
</meanElements>
<tleParameters>
  <EPHEMERIS_TYPE>0</EPHEMERIS_TYPE>
  <CLASSIFICATION_TYPE>U</CLASSIFICATION_TYPE>
  <NORAD_CAT_ID>44914</NORAD_CAT_ID>
  <ELEMENT_SET_NO>999</ELEMENT_SET_NO>
  <REV_AT_EPOCH>176</REV_AT_EPOCH>
  <BSTAR>0.00057678</BSTAR>
  <MEAN_MOTION_DOT>0.00008131</MEAN_MOTION_DOT>
  <MEAN_MOTION_DDOT>0</MEAN_MOTION_DDOT>
</tleParameters>
</data>
</segment></body></omm>"""


def test_starlink_g21_preserves_omitted_gm_through_navigation_and_catalog_import() -> None:
    message = parse_navigation(_STARLINK_XML, format="omm-xml")
    assert isinstance(message, OmmMessage)
    assert message.mean_elements["MEAN_MOTION"] == "15.05566242"
    assert "GM" not in message.mean_elements
    kvn = serialize_odm_kvn(message)
    assert "GM =" not in kvn
    recovered = parse_odm_kvn(kvn)
    xml = encode_navigation(recovered, format="omm-xml").decode()
    assert "<GM" not in xml
    assert compare_odm(message, parse_navigation(xml, format="omm-xml"))["status"] == "equivalent"
    for raw, syntax in [(_STARLINK_XML, "omm-xml"), (kvn, "omm-kvn")]:
        (record,) = parse_catalog(raw, format=syntax)
        assert record.object_id == "44914"
        assert "GM" not in record.fields
        assert record.elements.mean_motion_rev_per_day == 15.05566242


def test_optional_gm_does_not_relax_required_elements_or_supplied_gm_validation() -> None:
    message = parse_navigation(_STARLINK_XML, format="omm-xml")
    for field in message.mean_elements:
        incomplete = dict(message.mean_elements)
        del incomplete[field]
        with pytest.raises(CcsdsOdmError, match=field):
            serialize_odm_kvn(replace(message, mean_elements=incomplete))
    with pytest.raises(CcsdsOdmError, match="GM"):
        parse_navigation(_STARLINK_XML.replace("</meanElements>", "<GM>NaN</GM></meanElements>"), format="omm-xml")
    with pytest.raises(CcsdsOdmError, match="GM"):
        serialize_odm_kvn(replace(message, mean_elements={**message.mean_elements, "GM": "NaN"}))
