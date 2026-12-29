"""OMM field checks from CCSDS 502.0-B-3, table 4-3 and figures G-8 and G-9.

Numerical GOES 9 examples from https://ccsds.org/Pubs/502x0b3e1.pdf.
These exercise interchange only. No propagation or covariance calibration.
"""

from dataclasses import replace

import pytest

from sim.ccsds import CcsdsOdmError, OmmMessage, parse_odm_kvn, serialize_odm_kvn
from sim.data_io.navigation import encode_navigation, parse_navigation

_GOES = """CCSDS_OMM_VERS = 3.0
CREATION_DATE = 2020-065T16:00:00
ORIGINATOR = NOAA
OBJECT_NAME = GOES 9
OBJECT_ID = 1995-025A
CENTER_NAME = EARTH
REF_FRAME = TEME
TIME_SYSTEM = UTC
MEAN_ELEMENT_THEORY = SGP/SGP4
EPOCH = 2020-064T10:34:41.4264
MEAN_MOTION = 1.00273272 [rev/day]
ECCENTRICITY = 0.0005013
INCLINATION = 3.0539 [deg]
RA_OF_ASC_NODE = 81.7939 [deg]
ARG_OF_PERICENTER = 249.2363 [deg]
MEAN_ANOMALY = 150.1602 [deg]
GM = 398600.8 [km**3/s**2]
EPHEMERIS_TYPE = 0
CLASSIFICATION_TYPE = U
NORAD_CAT_ID = 23581
ELEMENT_SET_NO = 0925
REV_AT_EPOCH = 4316
BSTAR = 0.0001 [1/ER]
MEAN_MOTION_DOT = -0.00000113 [rev/day**2]
MEAN_MOTION_DDOT = 0.0 [rev/day**3]
USER_DEFINED_EARTH_MODEL = WGS-84
"""


def test_goes_g9_preserves_ordinal_epoch_tle_fields_and_units() -> None:
    message = parse_odm_kvn(_GOES)
    assert isinstance(message, OmmMessage)
    assert message.metadata.mean_element_theory == "SGP/SGP4"
    assert message.mean_elements["EPOCH"] == "2020-064T10:34:41.4264"
    assert message.tle_parameters == {
        "EPHEMERIS_TYPE": "0",
        "CLASSIFICATION_TYPE": "U",
        "NORAD_CAT_ID": "23581",
        "ELEMENT_SET_NO": "0925",
        "REV_AT_EPOCH": "4316",
        "BSTAR": "0.0001",
        "MEAN_MOTION_DOT": "-0.00000113",
        "MEAN_MOTION_DDOT": "0.0",
    }
    assert message.user_defined == {"USER_DEFINED_EARTH_MODEL": "WGS-84"}
    # Compare the entire wire representation to G-9, allowing blank separator lines.
    wire = serialize_odm_kvn(message)
    assert [line for line in wire.splitlines() if line] == _GOES.splitlines()
    xml = encode_navigation(message, format="omm-xml").decode()
    recovered = parse_navigation(xml, format="omm-xml")
    assert recovered.tle_parameters == message.tle_parameters
    assert recovered.units == message.units


def test_goes_g8_covariance_uses_published_cartesian_axis_order() -> None:
    # Use the G-8 lower triangle. Derive keywords from the physical axes
    # independently of the parser's key and matrix index tables.
    lower = (
        (3.331349476038534e-04,),
        (4.618927349220216e-04, 6.782421679971363e-04),
        (-3.070007847730449e-04, -4.221234189514228e-04, 3.231931992380369e-04),
        (-3.349365033922630e-07, -4.686084221046758e-07, 2.484949578400095e-07, 4.296022805587290e-10),
        (-2.211832501084875e-07, -2.864186892102733e-07, 1.798098699846038e-07, 2.608899201686016e-10,
         1.767514756338532e-10),
        (-3.041346050686871e-07, -4.989496988610662e-07, 3.540310904497689e-07, 1.869263192954590e-10,
         1.008862586240695e-10, 6.224444338635500e-10),
    )
    axes = ("X", "Y", "Z", "X_DOT", "Y_DOT", "Z_DOT")
    rows = [
        f"C{axes[i]}_{axes[j]} = {value}"
        for i, row in enumerate(lower)
        for j, value in enumerate(row)
    ]
    base = [line.split(" [")[0] for line in _GOES.splitlines() if not line.startswith("USER_DEFINED_")]
    message = parse_odm_kvn("\n".join([*base, "COV_REF_FRAME = TEME", *rows]))
    assert message.covariance.ref_frame == "TEME"
    for i, row in enumerate(lower):
        for j, value in enumerate(row):
            assert message.covariance.matrix[i][j] == message.covariance.matrix[j][i] == value


@pytest.mark.parametrize(
    ("field", "bad"),
    [
        ("BSTAR", "NaN"),
        ("MEAN_MOTION_DOT", "-Infinity"),
        ("MEAN_MOTION_DDOT", "1.0e999"),
        ("NORAD_CAT_ID", "1234567890"),
        ("NORAD_CAT_ID", "2.3581e4"),
        ("EPHEMERIS_TYPE", "false"),
        ("ELEMENT_SET_NO", "92.5"),
        ("REV_AT_EPOCH", "2147483648"),
    ],
)
def test_invalid_tle_numbers_fail_on_parse_and_direct_serialization(field: str, bad: str) -> None:
    message = parse_odm_kvn(_GOES)
    updated = _GOES.replace(f"{field} = {message.tle_parameters[field]}", f"{field} = {bad}")
    with pytest.raises(CcsdsOdmError, match=field):
        parse_odm_kvn(updated)
    invalid = replace(message, tle_parameters={**message.tle_parameters, field: bad})
    with pytest.raises(CcsdsOdmError, match=field):
        serialize_odm_kvn(invalid)


def test_omm_integer_boundaries_preserve_explicit_sign_and_zero_padding() -> None:
    raw = _GOES.replace("23581", "+999999999").replace("4316", "2147483647")
    message = parse_odm_kvn(raw)
    assert message.tle_parameters["NORAD_CAT_ID"] == "+999999999"
    assert message.tle_parameters["REV_AT_EPOCH"] == "2147483647"
    assert message.tle_parameters["ELEMENT_SET_NO"] == "0925"
