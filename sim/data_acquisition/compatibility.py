"""Explicit study requirements; no downloaded artifact authorizes execution."""
from __future__ import annotations

from bisect import bisect_left, bisect_right
from collections.abc import Mapping
from datetime import timedelta

from .contracts import AcquisitionError, epoch
from .inspection import _DEFAULT_INSPECT, _inspect_with_weather, inspect_bytes, require_compatible

REQUIREMENTS = {"consumer", "start", "stop", "allow_predictions", "degree", "order", "tide_system", "normalization"}


def coverage_contains(kind: str, coverage: Mapping[str, object] | None, start: str, stop: str) -> bool:
    """Return whether a source coverage interval contains the requested samples."""

    if not isinstance(coverage, Mapping):
        return False
    try:
        requested_start = epoch(start)
        requested_stop = epoch(stop)
        covered_start = epoch(coverage["start"])
        covered_stop = epoch(coverage["stop"])
    except (AcquisitionError, KeyError, TypeError):
        return False
    if requested_stop <= requested_start:
        return False
    if requested_start < covered_start or requested_stop > covered_stop:
        return False
    # Daily weather coverage is represented by the day after the final row;
    # that boundary is not itself a sample.
    return not (kind == "space-weather" and requested_stop == covered_stop)


def check(raw, receipt, requirements):
    return _check_with_weather(raw, receipt, requirements)[0]


def _check_with_weather(raw, receipt, requirements):
    if not isinstance(requirements, dict) or set(requirements) - REQUIREMENTS:
        raise AcquisitionError("INVALID_REQUIREMENTS", "Use documented study requirement fields only.")
    # Only share rows within this operation on an immutable source. Retain
    # the ordinary inspection path for mutable inputs and custom inspectors.
    weather_rows = None
    source_kind = receipt["kind"]
    if (
        type(raw) is bytes and inspect_bytes is _DEFAULT_INSPECT
        and type(source_kind) is str and source_kind == "space-weather"
    ):
        value, weather_rows = _inspect_with_weather(
            raw, kind=source_kind, format=receipt["format"], provider=receipt["provider"]
        )
    else:
        value = inspect_bytes(raw, kind=source_kind, format=receipt["format"], provider=receipt["provider"])
    require_compatible(value)
    consumer = requirements.get("consumer")
    kind = receipt["kind"]
    if "allow_predictions" in requirements and type(requirements["allow_predictions"]) is not bool:
        raise AcquisitionError("INVALID_REQUIREMENTS", "allow_predictions must be a boolean.")
    if kind == "gravity":
        if consumer != "earth-gravity":
            raise AcquisitionError("INVALID_REQUIREMENTS", "Gravity requires consumer=earth-gravity.")
        degree, order = requirements.get("degree"), requirements.get("order")
        if type(degree) is not int or type(order) is not int or not 2 <= degree <= value["max_degree"] or not 0 <= order <= degree:
            raise AcquisitionError("INCOMPATIBLE_DATA", "Specify an available degree >= 2 and order in 0..degree.")
        if any(value["contiguous_order_by_degree"].get(str(n), -1) < min(n, order) for n in range(2, degree + 1)):
            raise AcquisitionError("INCOMPATIBLE_DATA", "Source is missing coefficients required by this degree/order selection.")
        if requirements.get("tide_system") != value["tide_system"] or requirements.get("normalization") != value["normalization"]:
            raise AcquisitionError("INCOMPATIBLE_DATA", "Select the source tide convention and normalization explicitly.")
    elif kind in {"eop", "space-weather"}:
        start, stop = epoch(requirements.get("start")), epoch(requirements.get("stop"))
        if stop <= start:
            raise AcquisitionError("INVALID_REQUIREMENTS", "Requirements need start before stop.")
        # Simulation outputs include the final sample, so stop must itself be covered.
        coverage = value["coverage"]
        if not coverage_contains(kind, coverage, requirements["start"], requirements["stop"]):
            raise AcquisitionError("COVERAGE_MISSING", "Dataset does not cover every requested simulation sample, including stop.")
        if kind == "space-weather":
            if consumer not in {"nrlmsise00", "msis86"}:
                raise AcquisitionError("INCOMPATIBLE_DATA", "This weather profile supports only the existing NRLMSISE-00 and MSIS-86 consumers.")
            from sim.dynamics.orbit.space_weather_data import check_msis_coverage, parse_celestrak_weather
            try:
                rows = weather_rows if weather_rows is not None else parse_celestrak_weather(raw.decode())
                check_msis_coverage(rows, start.date(), stop.date(),
                                    allow_predictions=requirements.get("allow_predictions", False))
            except ValueError as exc:
                raise AcquisitionError("COVERAGE_MISSING", str(exc)) from exc
        else:
            if consumer not in {"runtime-frames", "frame-time"} or (consumer == "runtime-frames" and not value.get("runtime_frames_compatible")):
                raise AcquisitionError("INCOMPATIBLE_DATA", "This EOP format requires a compatible frame consumer; runtime frames require explicit DAT.")
            from sim.dynamics.orbit.eop import _parse_c04_csv, _parse_finals2000a, parse_celestrak_eop
            if receipt["format"] == "celestrak-eop-csv":
                rows = parse_celestrak_eop(raw.decode(), source_label="acquired-eop", source_sha256=receipt["sha256"]).records
            else:
                rows = tuple(_parse_c04_csv(raw.decode()) if receipt["format"] == "c04_csv" else _parse_finals2000a(raw.decode().splitlines()))
            # C04 epochs may be fractional days. Include exactly the records
            # bracketing the requested interval, including both sampled ends.
            grid = [row.mjd_utc for row in rows]
            lo = max(0, bisect_right(grid, start.timestamp() / 86400 + 40587) - 1)
            hi = bisect_left(grid, stop.timestamp() / 86400 + 40587)
            if not requirements.get("allow_predictions", False) and any(
                row.quality == "predicted" for row in rows[lo : hi + 1]
            ):
                raise AcquisitionError("PREDICTED_DATA", "Predicted EOP requires allow_predictions=true.")
    elif kind == "catalog":
        if consumer != "ogp":
            raise AcquisitionError("INCOMPATIBLE_DATA", "Catalog mean elements require explicit OGP selection; they are not osculating ONP elements.")
        raise AcquisitionError("SELECTION_REQUIRED", "Select exact catalog records with data select before binding a propagation study.")
    else:
        raise AcquisitionError("INCOMPATIBLE_DATA", "No executable study consumer is available for this product.")
    return {"compatible": True, "requirements": requirements, "inspection": value}, weather_rows


_DEFAULT_CHECK = check


def consumer_bytes(raw, receipt, requirements):
    if check is _DEFAULT_CHECK:
        _, weather_rows = _check_with_weather(raw, receipt, requirements)
    else:
        check(raw, receipt, requirements)
        weather_rows = None
    if receipt["kind"] == "eop" and requirements["consumer"] == "runtime-frames":
        from sim.dynamics.orbit.eop import encode_eop_all, parse_celestrak_eop
        return encode_eop_all(parse_celestrak_eop(raw.decode(), source_label="acquired-eop", source_sha256=receipt["sha256"])), "eop-all"
    if receipt["kind"] == "space-weather":
        from sim.dynamics.orbit.space_weather_data import encode_msis_table, parse_celestrak_weather
        start, stop = epoch(requirements["start"]).date() - timedelta(days=3), epoch(requirements["stop"]).date()
        if weather_rows is None:
            weather_rows = parse_celestrak_weather(raw.decode())
        rows = [r for r in weather_rows if start <= r["date"] <= stop]
        return encode_msis_table(rows), "msis-sw"
    return raw, receipt["format"]
