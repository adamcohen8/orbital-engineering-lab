"""CelesTrak NOAA 14, Kelso's field conventions and Space-Track Alpha-5.

https://celestrak.org/NORAD/documentation/tle-fmt.php
https://celestrak.org/columns/v04n03/
https://www.space-track.org/documentation#/tle-alpha5
"""

import pytest

from sim.dynamics.orbit.tle import parse_tle_lines, tle_checksum_digit, with_tle_checksum

LINE1 = "1 23455U 94089A   97320.90946019  .00000140  00000-0  10191-3 0  2621"
LINE2 = "2 23455  99.0090 272.6745 0008546 223.1686 136.8816 14.11711747148495"


def test_checksum_column_weights_and_boundary():
    for code in range(128):
        ch = chr(code)
        expected = int(ch) if ch.isdigit() else int(ch == "-")
        assert tle_checksum_digit(" " * 67 + ch + "9") == expected
    assert tle_checksum_digit("9" * 68 + "-") == 2
    assert tle_checksum_digit("-９+٣") == 3
    with pytest.raises(ValueError):
        tle_checksum_digit("²")


@pytest.mark.parametrize("digits", ["0008546", " 008546", "   8546"])
def test_implied_decimal_retains_each_eccentricity_column(digits):
    # Spaces and zeroes have identical checksum weights.
    line2 = LINE2.replace("0008546", digits)
    elements = parse_tle_lines(LINE1, line2, require_checksum=True)
    assert elements.eccentricity == 0.0008546
    assert elements.line2 == line2
    assert elements.epoch_jd_utc == 2450769.40946019
    assert elements.bstar == pytest.approx(0.00010191, rel=1e-15, abs=0)


@pytest.mark.parametrize(
    ("epoch", "jd"),
    [("98000.00000000", 2450813.5), ("98000.50000000", 2450814.0), ("98001.00000000", 2450814.5)],
)
def test_kelso_epoch_day_zero_starts_on_previous_december_31(epoch, jd):
    line1 = with_tle_checksum(LINE1.replace("97320.90946019", epoch))
    assert parse_tle_lines(line1, LINE2, require_checksum=True).epoch_jd_utc == jd


@pytest.mark.parametrize("number", ["A0000", "E8493", "J2931", "P4018", "W1928", "Z9999", "    5"])
def test_parser_preserves_valid_catalog_tokens(number):
    lines = [with_tle_checksum(line.replace("23455", number)) for line in (LINE1, LINE2)]
    assert parse_tle_lines(*lines, require_checksum=True).norad_number == number.strip()


@pytest.mark.parametrize("number", ["I8493", "O8493", "1234Z", "     ", "E84 3", "２3455"])
def test_matching_checksum_and_catalog_tokens_do_not_allow_invalid_identifiers(number):
    lines = [with_tle_checksum(line.replace("23455", number)) for line in (LINE1, LINE2)]
    with pytest.raises(ValueError, match="NORAD|ASCII"):
        parse_tle_lines(*lines, require_checksum=True)


@pytest.mark.parametrize("compact", ["  0191-3", " 10191 3", " 10 91-3", " 1019e-3"])
def test_malformed_compact_fields_cannot_shift_digits(compact):
    line1 = with_tle_checksum(LINE1.replace(" 10191-3", compact))
    with pytest.raises(ValueError, match="compact"):
        parse_tle_lines(line1, LINE2, require_checksum=True)


def test_kelso_blank_and_signed_compact_fields():
    line1 = with_tle_checksum(LINE1.replace(" 00000-0", "-12345-6").replace(" 10191-3", "        "))
    elements = parse_tle_lines(line1, LINE2, require_checksum=True)
    assert elements.mean_motion_second_derivative_rev_per_day3 == pytest.approx(-0.12345e-6, rel=1e-15, abs=0)
    assert elements.bstar == 0


def test_vallado_cross_read_day_zero_and_space_padded_eccentricity():
    api = pytest.importorskip("sgp4.api")
    line1 = with_tle_checksum(LINE1.replace("97320.90946019", "98000.25000000"))
    line2 = LINE2.replace("0008546", "   8546")
    reference = api.Satrec.twoline2rv(line1, line2)
    elements = parse_tle_lines(line1, line2, require_checksum=True)
    assert elements.epoch_jd_utc == reference.jdsatepoch + reference.jdsatepochF
    assert elements.eccentricity == reference.ecco


@pytest.mark.parametrize(
    ("ddot", "bstar"),
    [
        (" 00001-9", "-00001-9"),
        ("-09999-9", " 09999-9"),
        (" 10000-9", " 00001-9"),
        (" 00012-9", " 10191-3"),
        (" 00000-0", "-01000-9"),
    ],
)
def test_minimum_exponent_roundtrips_with_vallado(ddot, bstar):
    api = pytest.importorskip("sgp4.api")
    from sgp4.io import fix_checksum, verify_checksum

    from sim.data_io.catalog import encode_tle, parse_catalog

    line1 = fix_checksum(LINE1[:44] + ddot + " " + bstar + LINE1[61:])
    reference = api.Satrec.twoline2rv(line1, LINE2)
    record = parse_catalog(f"{line1}\n{LINE2}", format="tle")[0]
    pair = encode_tle(record).splitlines()
    verify_checksum(*pair)
    assert pair == [line1, LINE2]
    recovered = api.Satrec.twoline2rv(*pair)
    assert (recovered.nddot, recovered.bstar) == (reference.nddot, reference.bstar)


@pytest.mark.parametrize("key", ["BSTAR", "MEAN_MOTION_DDOT"])
@pytest.mark.parametrize("value", [-1e-15, 1e9])
def test_unrepresentable_compact_fields_still_fail(key, value):
    pytest.importorskip("sgp4.api")
    from sim.data_io.catalog import encode_tle, from_gp_fields, parse_catalog
    from sim.data_io.contracts import DataIOError

    record = parse_catalog(f"{LINE1}\n{LINE2}", format="tle")[0]
    with pytest.raises(DataIOError):
        encode_tle(from_gp_fields({**record.fields, key: value}))


@pytest.mark.parametrize(
    "epoch",
    ["98   .25000000", "98-00.00000000", "98   .2_000000", "98  0.2_000000", "98 1 .00000000", "9800.100000000"],
)
def test_day_zero_requires_a_complete_unsigned_epoch(epoch):
    line1 = with_tle_checksum(LINE1.replace("97320.90946019", epoch))
    with pytest.raises(ValueError, match="day-of-year"):
        parse_tle_lines(line1, LINE2, require_checksum=True)


@pytest.mark.parametrize(
    ("epoch", "jd"),
    [("98  0.25000000", 2450813.75), ("98  1.00000000", 2450814.5), ("98 12.50000000", 2450826.0)],
)
def test_epoch_day_accepts_leading_spaces(epoch, jd):
    line1 = with_tle_checksum(LINE1.replace("97320.90946019", epoch))
    elements = parse_tle_lines(line1, LINE2, require_checksum=True)
    assert elements.epoch_text == epoch
    assert elements.epoch_jd_utc == jd


@pytest.mark.parametrize(
    "original,shifted",
    [
        (" 99.0090", " 9.90090"),
        ("272.6745", "27.26745"),
        ("223.1686", "22.31686"),
        ("136.8816", "13.68816"),
        ("14.11711747", "1.411711747"),
    ],
)
def test_line2_rejects_shifted_decimal_with_unchanged_checksum(original, shifted):
    line2 = LINE2.replace(original, shifted)
    assert tle_checksum_digit(line2) == int(LINE2[68])
    for require_checksum in (True, False):
        with pytest.raises(ValueError, match="fixed decimal"):
            parse_tle_lines(LINE1, line2, require_checksum=require_checksum)


def test_line2_accepts_signed_zero_from_catalog_export():
    line2 = with_tle_checksum(LINE2.replace(" 99.0090", " -0.0000"))
    assert parse_tle_lines(LINE1, line2, require_checksum=True).inclination_deg == 0.0


def test_line2_rejects_digit_spilling_into_separator():
    line2 = with_tle_checksum(LINE2[:51] + "1" + LINE2[52:])
    with pytest.raises(ValueError, match="spaces"):
        parse_tle_lines(LINE1, line2, require_checksum=True)


def test_line1_rejects_misplaced_bstar_sign_with_unchanged_checksum():
    signed = with_tle_checksum(LINE1.replace(" 10191-3", "-10191-3"))
    assert parse_tle_lines(signed, LINE2, require_checksum=True).bstar == pytest.approx(-0.00010191)
    shifted = signed.replace(" -10191-3", "- 10191-3")
    assert tle_checksum_digit(shifted) == int(signed[68])
    for require_checksum in (True, False):
        with pytest.raises(ValueError, match="line1.*spaces"):
            parse_tle_lines(shifted, LINE2, require_checksum=require_checksum)


def test_line1_rejects_shifted_derivative_decimal_with_unchanged_checksum():
    shifted = LINE1.replace(" .00000140", " 0.0000140")
    assert tle_checksum_digit(shifted) == int(LINE1[68])
    for require_checksum in (True, False):
        with pytest.raises(ValueError, match="derivative"):
            parse_tle_lines(shifted, LINE2, require_checksum=require_checksum)


@pytest.mark.parametrize("field,expected", [("          ", 0.0), ("-.00000140", -0.0000014), ("+.00000140", 0.0000014)])
def test_line1_retains_blank_and_signed_derivatives(field, expected):
    line1 = with_tle_checksum(LINE1.replace(" .00000140", field))
    elements = parse_tle_lines(line1, LINE2, require_checksum=True)
    assert elements.mean_motion_derivative_rev_per_day2 == expected
