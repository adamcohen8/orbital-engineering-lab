"""Interchange epoch helpers; reuse the canonical OEL time owner."""

from __future__ import annotations

import math
from bisect import bisect_right
from collections.abc import Sequence
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from itertools import pairwise

from sim.frame_time import Epoch, TimeScale, format_epoch, leap_second_table_receipt, parse_epoch, tai_minus_utc

from .contracts import DataIOError


def parse_time(value: str, scale: str = "UTC") -> Epoch:
    resolved_scale = scale.value if isinstance(scale, TimeScale) else str(scale or "").strip().upper()
    try:
        if resolved_scale == "GPS":
            # GPS = TAI - 19 SI seconds, with no leap seconds in GPS.
            result = parse_epoch(value, TimeScale.TAI)
            return replace(result, tai_seconds=result.tai_seconds + 19.0)
        return parse_epoch(value, resolved_scale)
    except (ValueError, TypeError, OverflowError) as exc:
        raise DataIOError(f"Unsupported or invalid {resolved_scale} epoch: {value}.") from exc


def at(epoch: Epoch, seconds: float) -> Epoch:
    return replace(epoch, tai_seconds=epoch.tai_seconds + float(seconds))


def format_time(epoch: Epoch, scale: str = "UTC") -> str:
    if scale.upper() == "GPS":
        return format_epoch(at(epoch, -19.0), TimeScale.TAI)
    return format_epoch(epoch, scale)


def creation_time() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="microseconds").replace("+00:00", "Z")


def review_elapsed_si_seconds(epoch: Epoch, times_s: Sequence[float]) -> list[float]:
    """Translate the review store's scalar UTC offsets to elapsed SI seconds."""
    times = [float(value) for value in times_s]
    if not times:
        return times
    if not all(math.isfinite(value) for value in times):
        raise DataIOError("Review time offsets must be finite.")
    origin = datetime.fromisoformat(format_time(epoch))
    origin_second = origin.replace(microsecond=0)
    until_next_second_us = 1_000_000 - origin.microsecond
    origin_offset = tai_minus_utc(epoch)

    def offset_change(seconds: float) -> int:
        # Leap offsets change on whole UTC seconds. Floor the lookup so
        # rounding a fractional sample cannot move it across a leap boundary.
        # Compare whole offsets. Extracting a fractional remainder can put
        # an exact decimal boundary one float below its expected fraction.
        whole = math.floor(seconds)
        boundary = (whole * 1_000_000 + until_next_second_us) / 1_000_000
        utc_second = origin_second + timedelta(seconds=whole + (seconds >= boundary))
        return tai_minus_utc(parse_time(utc_second.isoformat())) - origin_offset

    first_change = offset_change(times[0])
    last_change = offset_change(times[-1])
    # Equal endpoint offsets only rule out intervening leaps on ordered samples.
    if any(right < left for left, right in pairwise(times)):
        return [value + offset_change(value) for value in times]
    if first_change == last_change:
        return [value + first_change for value in times] if first_change else times

    # The canonical leap table requires strictly positive steps. On ordered
    # samples, find the first different offset with the same fractional-second
    # lookup as above. Only mutate the private copy behind the search range.
    start = 0
    while start < len(times):
        change = first_change if start == 0 else offset_change(times[start])
        stop = len(times) if change == last_change else bisect_right(times, change, lo=start + 1, key=offset_change)
        for index in range(start, stop):
            times[index] += change
        start = stop
    return times


def require_continuous_review_utc_span(start: datetime, stop: datetime) -> None:
    """Reject known leap boundaries in the simulator's scalar UTC timeline."""
    # Datetime comparisons correctly account for offsets, but stripping an
    # offset without first normalizing it changes the represented instant. A
    # review span may arrive with any aware timezone (or as a naive UTC value),
    # so bind both endpoints to UTC before consulting the leap table.
    start = _as_utc(start)
    stop = _as_utc(stop)
    if start == stop:
        return
    # The legacy OEM writer also accepts calendar epochs outside the
    # frame-time table. Only inspect transitions covered by that table.
    coverage = leap_second_table_receipt()
    covered_start = datetime.fromisoformat(coverage["valid_from_utc"]).replace(tzinfo=timezone.utc)
    covered_stop = datetime.fromisoformat(coverage["valid_through_utc"]).replace(tzinfo=timezone.utc)
    first = max(start, covered_start)
    last = min(stop, covered_stop)
    if first >= last:
        return
    first_offset = tai_minus_utc(parse_time(first.replace(tzinfo=None).isoformat()))
    last_offset = tai_minus_utc(parse_time(last.replace(tzinfo=None).isoformat()))
    if first_offset != last_offset:
        raise DataIOError(
            "OEM export cannot span a UTC leap second in a review timeline. "
            "Use oel io export-review to select samples before or after the leap second."
        )


def _as_utc(value: datetime) -> datetime:
    if value.tzinfo is None:
        return value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc)
