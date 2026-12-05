from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest

from sim.data_io.contracts import DataIOError
from sim.data_io.time import parse_time, require_continuous_review_utc_span, review_elapsed_si_seconds
from sim.dynamics.orbit.epoch import datetime_to_julian_date, julian_date_to_datetime
from sim.frame_time import Epoch, FrameTimeError, TimeScale, epoch_julian_date, format_epoch, parse_epoch, tai_minus_utc


def test_gps_parse_failures_use_the_data_io_error_contract() -> None:
    with pytest.raises(DataIOError, match="invalid GPS epoch"):
        parse_time("not-an-epoch", "GPS")
    assert parse_time("2024-01-01T00:00:00", TimeScale.UTC).source_scale is TimeScale.UTC


def test_review_span_normalizes_non_utc_aware_datetimes_before_leap_check() -> None:
    mountain = timezone(timedelta(hours=-7))
    start = datetime(2016, 12, 31, 16, 59, 59, tzinfo=mountain)
    stop = datetime(2016, 12, 31, 17, 0, 1, tzinfo=mountain)

    with pytest.raises(DataIOError, match="cannot span a UTC leap second"):
        require_continuous_review_utc_span(start, stop)


def test_review_elapsed_flooring_does_not_advance_a_fractional_offset_across_a_leap() -> None:
    origin = parse_time("2016-12-31T23:59:59.500000")
    assert review_elapsed_si_seconds(origin, [0.4999998, 0.5]) == [0.4999998, 1.5]


def test_leap_second_formatting_rounds_across_both_civil_boundaries() -> None:
    before = parse_epoch("2016-12-31T23:59:59", TimeScale.UTC)
    leap = parse_epoch("2016-12-31T23:59:60", TimeScale.UTC)
    entering = Epoch(before.tai_seconds + 0.9999998, TimeScale.TAI, "synthetic")
    leaving = Epoch(leap.tai_seconds + 0.9999998, TimeScale.TAI, "synthetic")

    assert format_epoch(entering, TimeScale.UTC) == "2016-12-31T23:59:60"
    assert tai_minus_utc(entering) == 36
    assert epoch_julian_date(entering, TimeScale.UTC) == pytest.approx(2457754.5)
    assert format_epoch(leaving, TimeScale.UTC) == "2017-01-01T00:00:00"
    assert tai_minus_utc(leaving) == 36
    with pytest.raises(FrameTimeError, match="outside the v1 contract"):
        epoch_julian_date(leaving, TimeScale.UTC)


def test_julian_calendar_round_trip_uses_proleptic_gregorian_dates() -> None:
    for value in (
        datetime(1, 1, 1, tzinfo=timezone.utc),
        datetime(1582, 10, 4, 12, tzinfo=timezone.utc),
    ):
        recovered = julian_date_to_datetime(datetime_to_julian_date(value))
        assert recovered == value

    assert julian_date_to_datetime(1721425.5) == datetime(1, 1, 1, tzinfo=timezone.utc)
