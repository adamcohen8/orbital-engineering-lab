"""Canonical UTC conversion shared by imaging derivation and review queries."""

from __future__ import annotations

import math
from dataclasses import replace
from typing import Any

from sim.dynamics.orbit.epoch import julian_date_to_datetime
from sim.dynamics.orbit.frame_time import Epoch, TimeScale, format_epoch, parse_epoch, tai_minus_utc

IMAGING_UTC_CONTRACT = "oel.imaging.utc.v1"


def epoch_from_jd_utc(initial_jd_utc: Any) -> Epoch:
    """Resolve a recorded scalar UTC JD through OEL's leap-second contract.

    The frame-time contract intentionally has no pre-1972 UTC drift model.  A
    product with only a pre-1972 JD therefore fails closed instead of inventing
    a historical TAI offset.
    """

    if isinstance(initial_jd_utc, bool) or not isinstance(initial_jd_utc, (int, float)):
        raise ValueError("initial_jd_utc must be a finite number.")
    if not math.isfinite(float(initial_jd_utc)):
        raise ValueError("initial_jd_utc must be a finite number.")
    try:
        parsed = julian_date_to_datetime(float(initial_jd_utc))
        text = parsed.isoformat(timespec="microseconds").replace("+00:00", "Z")
        return parse_epoch(text, TimeScale.UTC)
    except (OverflowError, OSError, ValueError) as exc:
        raise ValueError(
            "initial_jd_utc is outside OEL's supported UTC/leap-second contract; "
            "provide an explicit supported UTC epoch or use elapsed seconds."
        ) from exc


def epoch_from_utc_text(value: str) -> Epoch:
    """Parse one supported UTC selector using the canonical frame-time owner."""

    if not isinstance(value, str) or not value.strip():
        raise ValueError("UTC selector must be a non-empty ISO-8601 string.")
    try:
        return parse_epoch(value.strip(), TimeScale.UTC)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"Invalid or unsupported UTC selector: {value!r}.") from exc


def elapsed_seconds_from_utc(value: str, *, initial_epoch: Epoch) -> float:
    """Return elapsed physical seconds from one declared source epoch."""

    return float(epoch_from_utc_text(value).tai_seconds - initial_epoch.tai_seconds)


def resolve_opportunity_epoch(request, history) -> float | None:
    """Bind an independent imaging epoch to the retained trajectory timeline."""
    if "opportunity_epoch_utc" in request:
        if "opportunity_epoch_s" in request:
            raise ValueError("Specify one opportunity epoch in elapsed seconds or UTC.")
        initial = epoch_from_jd_utc(history.initial_jd_utc)
        seconds = elapsed_seconds_from_utc(request["opportunity_epoch_utc"], initial_epoch=initial)
        format_utc_interval(min(0.0, seconds), max(0.0, seconds), initial_epoch=initial)
    elif "opportunity_epoch_s" in request:
        seconds = request["opportunity_epoch_s"]
        if isinstance(seconds, bool) or not isinstance(seconds, (int, float)) or not math.isfinite(seconds):
            raise ValueError("opportunity_epoch_s must be finite elapsed seconds.")
    else:
        return None
    if not float(history.times_s[0]) <= seconds <= float(history.times_s[-1]):
        raise ValueError("The requested opportunity epoch is outside the retained trajectory.")
    return float(seconds)


def format_utc_at(seconds: float, *, initial_epoch: Epoch) -> str:
    """Format a simulation elapsed instant as canonical UTC (including leap labels)."""

    if isinstance(seconds, bool) or not isinstance(seconds, (int, float)) or not math.isfinite(float(seconds)):
        raise ValueError("elapsed seconds must be finite.")
    try:
        epoch = replace(initial_epoch, tai_seconds=initial_epoch.tai_seconds + float(seconds))
        return format_epoch(epoch, TimeScale.UTC, include_z=True)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(
            "The requested interval is outside OEL's supported UTC/leap-second contract."
        ) from exc


def format_utc_interval(start_s: float, end_s: float, *, initial_epoch: Epoch) -> tuple[str, str]:
    """Format one interval and reject leap crossings not represented by JD time.

    OEL's retained trajectory seconds advance on the scalar UTC-JD timeline.
    A collection that enters a UTC leap second would therefore not have a
    faithful civil interval in that source convention.  Reject that interval
    explicitly rather than silently changing its duration by one SI second.
    """

    if isinstance(start_s, bool) or isinstance(end_s, bool):
        raise ValueError("interval seconds must be finite numbers.")
    try:
        start_value, end_value = float(start_s), float(end_s)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("interval seconds must be finite numbers.") from exc
    if not math.isfinite(start_value) or not math.isfinite(end_value) or end_value < start_value:
        raise ValueError("interval seconds must be finite and ordered.")
    start_epoch = replace(initial_epoch, tai_seconds=initial_epoch.tai_seconds + start_value)
    end_epoch = replace(initial_epoch, tai_seconds=initial_epoch.tai_seconds + end_value)
    start_text = format_utc_at(start_value, initial_epoch=initial_epoch)
    end_text = format_utc_at(end_value, initial_epoch=initial_epoch)
    if ":60" in start_text or ":60" in end_text or tai_minus_utc(start_epoch) != tai_minus_utc(end_epoch):
        raise ValueError(
            "Imaging UTC intervals that enter or cross a leap second are unsupported for the scalar UTC-JD source timeline."
        )
    return start_text, end_text


def initial_epoch_text_from_jd(initial_jd_utc: Any) -> str:
    """Return the exact canonical source epoch text retained in product metadata."""

    return format_epoch(epoch_from_jd_utc(initial_jd_utc), TimeScale.UTC, include_z=True)


__all__ = [
    "IMAGING_UTC_CONTRACT",
    "elapsed_seconds_from_utc",
    "epoch_from_jd_utc",
    "epoch_from_utc_text",
    "format_utc_at",
    "format_utc_interval",
    "initial_epoch_text_from_jd",
    "resolve_opportunity_epoch",
]
