from __future__ import annotations

import math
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


def test_review_elapsed_groups_multiple_leaps_without_rounding_or_reordering() -> None:
    origin = parse_time("2015-06-30T23:59:59.500000")
    second = (datetime(2017, 1, 1) - datetime(2015, 7, 1)).total_seconds() + 0.5
    offsets = [-1.0, 0.4999998, 0.5, 0.5, second - 1e-7, second, second + 1]
    expected = [-1.0, 0.4999998, 1.5, 1.5, offsets[4] + 1, second + 2, second + 3]
    original = offsets.copy()

    assert review_elapsed_si_seconds(origin, offsets) == expected
    assert offsets == original
    assert review_elapsed_si_seconds(origin, offsets[::-1]) == expected[::-1]
    assert review_elapsed_si_seconds(origin, [offsets[0], second]) == [expected[0], second + 2]


def test_review_elapsed_checks_interior_offsets_with_equal_endpoints() -> None:
    origin = parse_time("2016-12-31T23:59:59")
    assert review_elapsed_si_seconds(origin, [0.0, 1.0, 0.0]) == [0.0, 2.0, 0.0]
    with pytest.raises(DataIOError, match="invalid UTC epoch"):
        review_elapsed_si_seconds(origin, [0.0, -2_000_000_000.0, 0.0])


def test_review_elapsed_preserves_invalid_interior_epoch_error() -> None:
    origin = parse_time("2016-12-31T23:59:59")
    with pytest.raises(DataIOError, match="invalid UTC epoch"):
        review_elapsed_si_seconds(origin, [0.0, -2_000_000_000.0, 1.0])


def test_review_elapsed_matches_exact_fractional_midnight_after_multiple_seconds(tmp_path) -> None:
    from sim.data_io.review import read_review, trajectory_for_review_oem
    from sim.data_io.time import at, format_time
    from sim.tests.data_io_helpers import make_review

    # Recorded JD resolves to 23:59:58.600008. Splitting the elapsed float
    # into seconds and fraction rounds the fraction below 0.399992.
    run = make_review(tmp_path / "run", initial_jd_utc=2457754.4999837964, times=[0.0, 1.399992])
    trajectory = read_review(run).trajectory
    assert format_time(at(trajectory.epoch, trajectory.times_s[-1])) == "2017-01-01T00:00:00"
    with pytest.raises(DataIOError, match="cannot span a UTC leap second"):
        trajectory_for_review_oem(trajectory)
    assert review_elapsed_si_seconds(trajectory.epoch, [1.3999918, 1.399992]) == [1.3999918, 2.399992]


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


@pytest.mark.parametrize(
    "day,following_day,old_offset",
    [
        ("1972-06-30", "1972-07-01", 10),
        ("1990-12-31", "1991-01-01", 25),
        ("2016-12-31", "2017-01-01", 36),
    ],
)
def test_neighboring_tai_values_preserve_civil_rounding_and_physical_offset(day, following_day, old_offset):
    leap = parse_epoch(f"{day}T23:59:60", TimeScale.UTC)
    midnight = parse_epoch(f"{following_day}T00:00:00", TimeScale.UTC)
    entering = Epoch(math.nextafter(leap.tai_seconds, -math.inf), TimeScale.TAI, "before leap")
    leaving = Epoch(math.nextafter(midnight.tai_seconds, -math.inf), TimeScale.TAI, "inside leap")

    assert format_epoch(entering, TimeScale.UTC) == format_epoch(leap, TimeScale.UTC) == f"{day}T23:59:60"
    assert format_epoch(leaving, TimeScale.UTC) == format_epoch(midnight, TimeScale.UTC) == f"{following_day}T00:00:00"
    assert [tai_minus_utc(e) for e in (entering, leap, leaving, midnight)] == [old_offset] * 3 + [old_offset + 1]
    assert epoch_julian_date(entering, TimeScale.UTC) == epoch_julian_date(midnight, TimeScale.UTC)
    for epoch in (leap, leaving):
        with pytest.raises(FrameTimeError, match="outside the v1 contract"):
            epoch_julian_date(epoch, TimeScale.UTC)


def test_numeric_utc_lookups_check_both_coverage_limits_without_formatting(monkeypatch):
    import sim.dynamics.orbit.frame_time as owner

    def unexpected_label(*args, **kwargs):
        pytest.fail("Numeric lookups should not format ordinary UTC dates")

    monkeypatch.setattr(owner, "_format_calendar_seconds", unexpected_label)
    start = parse_epoch("1972-01-01T00:00:10", TimeScale.TAI).tai_seconds
    stop = parse_epoch("2027-01-01T00:00:37", TimeScale.TAI).tai_seconds
    for seconds, offset in ((start, 10), (math.nextafter(stop, -math.inf), 37)):
        epoch = Epoch(seconds, TimeScale.TAI, "inside coverage")
        assert tai_minus_utc(epoch) == offset
        assert epoch_julian_date(epoch, TimeScale.UTC) == 2440587.5 + (seconds - offset) / 86400.0
    for seconds in (math.nextafter(start, -math.inf), stop):
        epoch = Epoch(seconds, TimeScale.TAI, "outside coverage")
        with pytest.raises(FrameTimeError, match="TAI instant cannot be represented"):
            tai_minus_utc(epoch)
        with pytest.raises(FrameTimeError, match="TAI instant cannot be represented"):
            epoch_julian_date(epoch, TimeScale.UTC)
