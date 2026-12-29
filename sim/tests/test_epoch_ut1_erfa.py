"""Direct UT1 conversion at real leap transitions, independent of EOP inversion."""

import math
from datetime import date, timedelta

import erfa
import pytest

from sim.frame_time import epoch_julian_date, format_epoch, parse_epoch, tai_minus_utc


@pytest.mark.parametrize(
    ("day", "dut1"),
    [
        # Bulletin A, then B for each midnight, MJD 57204 and 57754.
        # https://maia.usno.navy.mil/ser7/finals2000A.all
        (date(2015, 7, 1), 0.3233682),
        (date(2015, 7, 1), 0.3233627),
        (date(2017, 1, 1), 0.5912821),
        (date(2017, 1, 1), 0.5912975),
    ],
)
@pytest.mark.parametrize("us", [0, 1, 2])
def test_direct_ut1_labels_at_post_leap_midnight(day, dut1, us):
    # Hold the sampled correction fixed over the first two microseconds.
    utc = erfa.dtf2d("UTC", day.year, day.month, day.day, 0, 0, us / 1e6)
    ut1 = erfa.utcut1(*utc, dut1)
    clock = erfa.d2dtf("UT1", 6, *ut1)[3]
    label = f"{day}T00:00:00.{clock['f']:06d}".rstrip("0")
    expected = f"{day}T00:00:00" + (f".{us:06d}" if us else "")
    epoch = parse_epoch(label, "UT1", dut1_s=dut1)
    assert tai_minus_utc(epoch) == erfa.dat(day.year, day.month, day.day, 0.0)
    assert format_epoch(epoch, "UTC") == expected
    assert format_epoch(parse_epoch(expected, "UTC"), "UT1", dut1_s=dut1) == label
    assert epoch_julian_date(epoch, "UT1", dut1_s=dut1) == sum(ut1)


@pytest.mark.parametrize(
    "utc_fields",
    [
        (2017, 1, 1, 0, 0, 0.000008),  # TT subtraction can lose a clock tick.
        (2004, 1, 10, 13, 37, 3.000003),  # UTC and TAI straddle 2**30 seconds.
    ],
)
def test_all_input_scales_preserve_the_same_microsecond_at_dut1_rounding(utc_fields):
    # Use the 2017 Bulletin B value as a synthetic rounding stressor in 2004.
    dut1 = 0.5912975
    utc = erfa.dtf2d("UTC", *utc_fields)
    tai = erfa.utctai(*utc)
    labels = {}
    for scale, parts in (("UTC", utc), ("TAI", tai), ("TT", erfa.taitt(*tai)), ("UT1", erfa.utcut1(*utc, dut1))):
        year, month, day, (h, m, s, us) = erfa.d2dtf(scale, 6, *parts)
        labels[scale] = f"{date(year, month, day)}T{h:02d}:{m:02d}:{s:02d}.{us:06d}"
    expected = parse_epoch(labels["TAI"], "TAI")
    for scale, label in labels.items():
        epoch = parse_epoch(label, scale, dut1_s=dut1)
        assert format_epoch(epoch, "UT1", dut1_s=dut1) == labels["UT1"]
        assert epoch.tai_seconds == expected.tai_seconds


def test_continuous_julian_dates_inside_each_erfa_positive_leap():
    for year, month, _ in erfa.leap_seconds.get():
        if not (1972, 1) < (year, month) <= (2026, 12):
            continue
        day = date(year, month, 1) - timedelta(days=1)
        epoch = parse_epoch(f"{day}T23:59:60.125", "UTC")
        utc = erfa.dtf2d("UTC", day.year, day.month, day.day, 23, 59, 60.125)
        tai = erfa.utctai(*utc)
        for scale, parts in (("TAI", tai), ("TT", erfa.taitt(*tai))):
            # Compare to ERFA's split JD without rounding the reference to
            # one float. Allow half a scalar JD ulp plus 0.5 us clock error.
            jd = epoch_julian_date(epoch, scale)
            assert abs((jd - parts[0]) - parts[1]) <= math.ulp(jd) / 2 + 0.5e-6 / erfa.DAYSEC
