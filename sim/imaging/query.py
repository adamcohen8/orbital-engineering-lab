"""Typed, read-only queries over derived imaging review evidence."""

from __future__ import annotations

import hashlib
import json
import math
from typing import Any, Mapping

from .store import IMAGING_REVIEW_CONTRACT, ImagingReviewStore, ImagingStoreError
from .time import elapsed_seconds_from_utc, epoch_from_jd_utc, epoch_from_utc_text

_METRICS = {
    "coarser_axis_m": "coarser_axis_m",
    "resolution_axis_1_m": "resolution_axis_1_m",
    "resolution_axis_2_m": "resolution_axis_2_m",
    "ground_range_m": "ground_range_m",
    "azimuth_m": "azimuth_m",
    "ground_azimuth_m": "ground_azimuth_m",
    "slant_azimuth_m": "slant_azimuth_m",
    "range_projection_m": "range_projection_m",
    "ground_range_resolution_m": "ground_range_m",
    "azimuth_resolution_m": "azimuth_m",
    "ground_azimuth_resolution_m": "ground_azimuth_m",
    "slant_azimuth_resolution_m": "slant_azimuth_m",
    "range_projection_resolution_m": "range_projection_m",
    "gsd_axis_1_m": "gsd_axis_1_m",
    "gsd_axis_2_m": "gsd_axis_2_m",
    "snr": "snr_db",
    "snr_db": "snr_db",
    "cnr": "cnr_db",
    "cnr_db": "cnr_db",
    "scr": "scr_db",
    "scr_db": "scr_db",
    "nesz": "nesz_db",
    "nesz_db": "nesz_db",
}
_OPTIONAL_QUALITY = {"snr_db", "cnr_db", "scr_db"}
_DEFAULT_RANK_DIRECTIONS = {
    "snr": "max", "snr_db": "max",
    "cnr": "max", "cnr_db": "max",
    "scr": "max", "scr_db": "max",
    "nesz": "min", "nesz_db": "min",
}
_METRIC_GROUPS = {
    "ground_resolution": {
        "coarser_axis_m",
        "resolution_axis_1_m",
        "resolution_axis_2_m",
        "ground_range_m",
        "azimuth_m",
        "ground_azimuth_m",
        "ground_azimuth_resolution_m",
        "slant_azimuth_m",
        "slant_azimuth_resolution_m",
        "range_projection_m",
        "range_projection_resolution_m",
        "ground_range_resolution_m",
        "azimuth_resolution_m",
    },
    "gsd": {"gsd_axis_1_m", "gsd_axis_2_m"},
    "radiometry": {"snr", "snr_db", "cnr", "cnr_db", "scr", "scr_db", "nesz", "nesz_db"},
}
# A ground-resolution number is not a single comparable quantity merely
# because two rows use the same SQL column or resolution criterion. The
# directional-half-power evaluator and the historical range-projection path
# intentionally persist both into the same typed review schema. Keep the
# convention-sensitive subset explicit so named slant axes and radiometric
# quality metrics can still be ranked across products.
SUPPORTED_GROUND_RESOLUTION_CONVENTIONS = (
    "directional_half_power",
    "range_projection",
)
_CONVENTION_SENSITIVE_GROUND_METRICS = frozenset(
    {
        "coarser_axis_m",
        "resolution_axis_1_m",
        "resolution_axis_2_m",
        "ground_range_m",
        "azimuth_m",
        "ground_azimuth_m",
        "ground_range_resolution_m",
        "azimuth_resolution_m",
        "ground_azimuth_resolution_m",
        "range_projection_m",
        "range_projection_resolution_m",
    }
)
_CONVENTION_INDEPENDENT_METRICS = frozenset(
    {
        # These are explicit physical axes/quality values, not the selected
        # ground-direction aggregate. Range projection remains a ground axis
        # and is therefore intentionally absent: its persisted value can be
        # a different physical definition across SAR conventions.
        "slant_azimuth_m",
        "slant_azimuth_resolution_m",
        "snr",
        "snr_db",
        "cnr",
        "cnr_db",
        "scr",
        "scr_db",
        "nesz",
        "nesz_db",
    }
)
_INCOMPLETE_DISPOSITIONS = {
    "source_gap",
    "source_unavailable",
    "incomplete",
    "incomplete_source",
    "incomplete_history",
    "history_gap",
    "geometry_unavailable",
    "metric_unavailable",
    "quality_threshold_unavailable",
    "not_evaluated",
}


def _sha(value: Any) -> str:
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _number(value: Any, *, name: str, required: bool = False) -> float | None:
    if value is None and not required:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
        raise ValueError(f"{name} must be finite.")
    return float(value)


def imaging_point_query_schema() -> dict[str, Any]:
    """Return the JSON schema shared by review, CLI, and MCP adapters."""
    number = {"type": "number", "finite": True}
    return {
        "type": "object",
        "additionalProperties": False,
        "required": ["latitude_deg", "longitude_deg"],
        "properties": {
            "analysis_id": {"type": "string", "minLength": 1},
            "point_product_id": {"type": "string", "minLength": 1},
            "latitude_deg": {"type": "number", "minimum": -90, "maximum": 90},
            "longitude_deg": {"type": "number", "minimum": -180, "maximum": 180},
            "point_tolerance_deg": {"type": "number", "minimum": 0},
            "point_height_km": {"type": "number"},
            "point_height_tolerance_km": {"type": "number", "minimum": 0},
            "view_kind": {"type": "string", "enum": ["simulated_acquisitions", "collection_opportunities"]},
            "mode": {"type": "string", "minLength": 1},
            "payload_id": {"type": "string", "minLength": 1},
            "spacecraft_id": {"type": "string", "minLength": 1},
            "time_selector": {"type": "string", "enum": ["whole_run", "at_time", "completed_by", "range", "overlap"]},
            "time_s": number,
            "time_utc": {"type": "string", "minLength": 1},
            "from_s": number,
            "to_s": number,
            "from_utc": {"type": "string", "minLength": 1},
            "to_utc": {"type": "string", "minLength": 1},
            "at_time_s": number,
            "completed_by_s": number,
            "rank_metric": {"type": "string", "enum": sorted(_METRICS)},
            "rank_direction": {"type": "string", "enum": ["min", "max"]},
            "ranking_metric": {"type": "string", "enum": sorted(_METRICS)},
            "metric_group": {"type": "string", "enum": ["ground_resolution", "gsd", "radiometry", "all"]},
            "resolution_criterion": {"type": "string", "minLength": 1},
            "ground_resolution_convention": {
                "type": "string",
                "enum": list(SUPPORTED_GROUND_RESOLUTION_CONVENTIONS),
            },
            "group_incompatible_criteria": {"type": "boolean"},
            "min_snr_db": number,
            "min_cnr_db": number,
            "min_scr_db": number,
            "max_resolution_m": number,
            "require_complete": {"type": "boolean"},
        },
    }


def _normalise_request(request: Mapping[str, Any]) -> dict[str, Any]:
    if not isinstance(request, Mapping):
        raise ValueError("Imaging point request must be a mapping.")
    allowed = set(imaging_point_query_schema()["properties"])
    unknown = set(request) - allowed
    if unknown:
        raise ValueError(f"Unknown imaging point query field(s): {', '.join(sorted(unknown))}.")
    result = dict(request)
    result["latitude_deg"] = _number(result.get("latitude_deg"), name="latitude_deg", required=True)
    result["longitude_deg"] = _number(result.get("longitude_deg"), name="longitude_deg", required=True)
    if not -90 <= result["latitude_deg"] <= 90 or not -180 <= result["longitude_deg"] <= 180:
        raise ValueError("latitude_deg or longitude_deg is outside WGS84 bounds.")
    tolerance = _number(result.get("point_tolerance_deg", 0.0), name="point_tolerance_deg", required=True)
    if tolerance < 0.0:
        raise ValueError("point_tolerance_deg must be non-negative.")
    result["point_tolerance_deg"] = tolerance
    height = _number(result.get("point_height_km"), name="point_height_km")
    height_tolerance = _number(result.get("point_height_tolerance_km", 0.0), name="point_height_tolerance_km", required=True)
    if height_tolerance < 0.0:
        raise ValueError("point_height_tolerance_km must be non-negative.")
    if height is None and height_tolerance != 0.0:
        raise ValueError("point_height_tolerance_km requires point_height_km.")
    result["point_height_km"] = height
    result["point_height_tolerance_km"] = height_tolerance
    result["view_kind"] = result.get("view_kind", "simulated_acquisitions")
    if not isinstance(result["view_kind"], str) or result["view_kind"] not in {"simulated_acquisitions", "collection_opportunities"}:
        raise ValueError("view_kind is invalid.")
    selector = result.get("time_selector")
    if selector is None:
        # A temporal field is itself an unambiguous request for a narrower
        # review selection. This keeps point and map review consistent while
        # preserving whole-run as the default when no bound is supplied.
        if any(key in result for key in ("time_s", "at_time_s", "time_utc")):
            selector = "at_time"
        elif any(key in result for key in ("completed_by_s",)):
            selector = "completed_by"
        elif any(key in result for key in ("from_s", "to_s", "from_utc", "to_utc")):
            selector = "range"
        else:
            selector = "whole_run"
    if selector == "at":
        selector = "at_time"
    result["time_selector"] = selector
    if selector not in {"whole_run", "at_time", "completed_by", "range", "overlap"}:
        raise ValueError("time_selector is invalid.")
    aliases = {"at_time_s": "time_s", "completed_by_s": "time_s", "rank_metric": "ranking_metric"}
    for source, destination in aliases.items():
        if source in result:
            if destination in result:
                raise ValueError(f"Specify only one of {source} and {destination}.")
            result[destination] = result.pop(source)
    elapsed_fields = {"time_s", "at_time_s", "completed_by_s", "time_utc"}
    range_fields = {"from_s", "to_s", "from_utc", "to_utc"}
    if selector == "whole_run" and (set(result) & (elapsed_fields | range_fields)):
        raise ValueError("whole_run does not accept a time bound; select at_time, completed_by, range, or overlap.")
    if selector in {"at_time", "completed_by"} and (set(result) & range_fields):
        raise ValueError(f"{selector} accepts only one time_s or time_utc value.")
    if selector in {"range", "overlap"} and (set(result) & elapsed_fields):
        raise ValueError(f"{selector} accepts only from/to elapsed or UTC bounds.")
    if selector in {"at_time", "completed_by"}:
        if "time_s" in result and "time_utc" in result:
            raise ValueError("Specify either time_s or time_utc, not both.")
        if "time_utc" not in result:
            result["time_s"] = _number(result.get("time_s"), name="time_s", required=True)
    if selector in {"range", "overlap"}:
        if ("from_s" in result and "from_utc" in result) or ("to_s" in result and "to_utc" in result):
            raise ValueError("Specify either elapsed or UTC bounds for each range endpoint.")
        if "from_utc" not in result:
            result["from_s"] = _number(result.get("from_s"), name="from_s", required=True)
        if "to_utc" not in result:
            result["to_s"] = _number(result.get("to_s"), name="to_s", required=True)
        if "from_s" in result and "to_s" in result and result["from_s"] > result["to_s"]:
            raise ValueError("from_s must be at or before to_s.")
    result["ranking_metric"] = result.get("ranking_metric", "coarser_axis_m")
    if result["ranking_metric"] not in _METRICS:
        raise ValueError(f"Unsupported ranking metric: {result['ranking_metric']!r}.")
    requested_group = result.get("metric_group")
    if requested_group is None:
        if result["ranking_metric"] in _METRIC_GROUPS["gsd"]:
            requested_group = "gsd"
        elif result["ranking_metric"] in _METRIC_GROUPS["radiometry"]:
            requested_group = "radiometry"
        else:
            requested_group = "ground_resolution"
    if requested_group not in (*_METRIC_GROUPS, "all"):
        raise ValueError(f"Unsupported metric group: {requested_group!r}.")
    if requested_group != "all":
        compatible = result["ranking_metric"] in _METRIC_GROUPS[requested_group]
        if not compatible:
            raise ValueError(
                f"ranking_metric {result['ranking_metric']!r} is incompatible with metric_group {requested_group!r}."
            )
    result["metric_group"] = requested_group
    if "resolution_criterion" in result:
        if not isinstance(result["resolution_criterion"], str) or not result["resolution_criterion"].strip():
            raise ValueError("resolution_criterion must be a non-empty string.")
        result["resolution_criterion"] = result["resolution_criterion"].strip()
    if "ground_resolution_convention" in result:
        convention = result["ground_resolution_convention"]
        if not isinstance(convention, str) or not convention.strip():
            raise ValueError("ground_resolution_convention must be a non-empty string.")
        convention = convention.strip().lower().replace("-", "_").replace(" ", "_")
        if convention not in SUPPORTED_GROUND_RESOLUTION_CONVENTIONS:
            raise ValueError(
                "ground_resolution_convention must be one of "
                f"{list(SUPPORTED_GROUND_RESOLUTION_CONVENTIONS)!r}."
            )
        result["ground_resolution_convention"] = convention
    result["group_incompatible_criteria"] = result.get("group_incompatible_criteria", False)
    if type(result["group_incompatible_criteria"]) is not bool:
        raise ValueError("group_incompatible_criteria must be boolean.")
    for key in ("min_snr_db", "min_cnr_db", "min_scr_db", "max_resolution_m"):
        if key in result:
            result[key] = _number(result[key], name=key, required=True)
    if "max_resolution_m" in result and result["max_resolution_m"] < 0.0:
        raise ValueError("max_resolution_m must be non-negative.")
    result["rank_direction"] = result.get(
        "rank_direction", _DEFAULT_RANK_DIRECTIONS.get(result["ranking_metric"], "min")
    )
    if result["rank_direction"] not in {"min", "max"}:
        raise ValueError("rank_direction must be min or max.")
    result["require_complete"] = result.get("require_complete", True)
    if type(result["require_complete"]) is not bool:
        raise ValueError("require_complete must be boolean.")
    for key in ("mode", "payload_id", "spacecraft_id", "analysis_id", "point_product_id"):
        if key in result and (not isinstance(result[key], str) or not result[key].strip()):
            raise ValueError(f"{key} must be a non-empty string.")
    return result


def _parse_utc_epoch(value: str) -> Any:
    return epoch_from_utc_text(value)


def _initial_epoch_from_jd(initial_jd_utc: Any) -> Any:
    """Resolve legacy scalar-JD provenance through the shared UTC contract."""
    try:
        return epoch_from_jd_utc(initial_jd_utc)
    except ValueError as exc:
        raise ValueError("UTC selector requires supported initial UTC provenance.") from exc


def _resolve_time_request(
    request: dict[str, Any], *, initial_epoch_utc: Any = None, initial_jd_utc: Any = None,
) -> dict[str, Any]:
    result = dict(request)
    utc_keys = [key for key in ("time_utc", "from_utc", "to_utc") if key in result]
    if not utc_keys:
        result["time_basis"] = "elapsed_seconds"
        return result
    initial_epoch = (
        _parse_utc_epoch(str(initial_epoch_utc)) if isinstance(initial_epoch_utc, str) and initial_epoch_utc.strip()
        else _initial_epoch_from_jd(initial_jd_utc)
    )
    result["time_basis"] = "utc"
    if "time_utc" in result:
        result["time_s"] = elapsed_seconds_from_utc(result["time_utc"], initial_epoch=initial_epoch)
    if "from_utc" in result:
        result["from_s"] = elapsed_seconds_from_utc(result["from_utc"], initial_epoch=initial_epoch)
    if "to_utc" in result:
        result["to_s"] = elapsed_seconds_from_utc(result["to_utc"], initial_epoch=initial_epoch)
    if result["time_selector"] in {"range", "overlap"} and result["from_s"] > result["to_s"]:
        raise ValueError("UTC from_utc must be at or before to_utc.")
    return result


def _row_matches_point(row: Mapping[str, Any], request: Mapping[str, Any]) -> bool:
    longitude_delta = ((float(row["point_lon_deg"]) - float(request["longitude_deg"]) + 180.0) % 360.0) - 180.0
    height = request.get("point_height_km")
    height_matches = (
        height is None
        or abs(float(row["point_height_km"]) - float(height)) <= request["point_height_tolerance_km"]
    )
    return (
        abs(float(row["point_lat_deg"]) - float(request["latitude_deg"])) <= request["point_tolerance_deg"]
        and abs(longitude_delta) <= request["point_tolerance_deg"]
        and height_matches
    )


def _longitude_intervals(longitude: float, tolerance: float) -> tuple[tuple[float, float], ...] | None:
    """Return indexed longitude intervals for a circular WGS84 coordinate.

    ``None`` denotes a tolerance covering every longitude.  At the
    antimeridian, retain both -180 and +180 representations without widening
    an exact lookup into an accidental half-globe interval.
    """

    if tolerance >= 180.0:
        return None
    low, high = longitude - tolerance, longitude + tolerance
    if longitude == -180.0:
        return ((-180.0, high), (low + 360.0, 180.0))
    if longitude == 180.0:
        return ((low, 180.0), (-180.0, high - 360.0))
    if low < -180.0:
        return ((-180.0, high), (low + 360.0, 180.0))
    if high > 180.0:
        return ((low, 180.0), (-180.0, high - 360.0))
    return ((low, high),)


def _append_longitude_predicate(
    predicates: list[str],
    parameters: list[Any],
    *,
    longitude: float,
    tolerance: float,
    column: str = "point_lon_deg",
) -> None:
    """Add one bounded SQL longitude predicate and its parameters."""

    intervals = _longitude_intervals(longitude, tolerance)
    if intervals is None:
        return
    if len(intervals) == 1:
        predicates.append(f"{column} BETWEEN ? AND ?")
        parameters.extend(intervals[0])
        return
    predicates.append(f"({column} BETWEEN ? AND ? OR {column} BETWEEN ? AND ?)")
    parameters.extend((*intervals[0], *intervals[1]))


def _location_key(row: Mapping[str, Any]) -> tuple[float, float, float]:
    """Canonicalize longitude so -180 and +180 represent one surface point."""
    longitude = ((float(row["point_lon_deg"]) + 180.0) % 360.0) - 180.0
    if longitude == -180.0:
        longitude = 180.0
    return float(row["point_lat_deg"]), longitude, float(row["point_height_km"])


def _unique_locations(rows: list[Mapping[str, Any]], request: Mapping[str, Any]) -> list[tuple[float, float, float]]:
    """Return distinct materialized locations, not tolerance-sized buckets.

    Tolerance controls whether a row is a literal-point candidate.  It must
    not merge two different materialized points merely because both happen to
    fall inside that tolerance; doing so would make the winner depend on row
    order.  Only the two longitude representations at the antimeridian are
    canonicalized as one physical location.
    """
    locations: list[tuple[float, float, float]] = []
    seen: set[tuple[float, float, float]] = set()
    for row in rows:
        location = _location_key(row)
        if location in seen:
            continue
        seen.add(location)
        locations.append(location)
    return locations


def _row_supports_group(row: Mapping[str, Any], group: str) -> bool:
    if group == "all":
        return True
    return any(row.get(_METRICS[name]) is not None for name in _METRIC_GROUPS[group])


def _row_has_any_metric(row: Mapping[str, Any]) -> bool:
    return any(row.get(column) is not None for column in set(_METRICS.values()))


def _metric_group_counts(rows: list[Mapping[str, Any]]) -> dict[str, int]:
    """Count rows in each semantic metric family without mixing families."""
    counts = {"ground_resolution": 0, "gsd": 0, "radiometry": 0, "other": 0}
    for row in rows:
        matched = False
        for group in _METRIC_GROUPS:
            if _row_supports_group(row, group):
                counts[group] += 1
                matched = True
        if not matched:
            counts["other"] += 1
    return counts


def _criterion_value(row: Mapping[str, Any]) -> str | None:
    value = row.get("resolution_criterion")
    if value is None:
        return None
    text = str(value).strip()
    return text or None


def _resolution_criteria(rows: list[Mapping[str, Any]]) -> list[str | None]:
    """Return distinct ground-resolution definitions in stable order."""
    values = {
        _criterion_value(row)
        for row in rows
        if _row_supports_group(row, "ground_resolution")
    }
    return sorted(values, key=lambda value: "" if value is None else value)


def _normalise_ground_resolution_convention(value: Any) -> str | None:
    """Normalize a stored/requested convention without inventing aliases."""

    if value is None:
        return None
    text = str(value).strip().lower().replace("-", "_").replace(" ", "_")
    return text or None


def _nested_ground_resolution_convention(value: Any, *, depth: int = 0) -> str | None:
    """Read convention provenance from legacy JSON ledgers.

    Early products did not flatten the convention into a SQL column. Their
    quality/provenance JSON is still immutable evidence, so a point query must
    inspect it before falling back to the historical range-projection meaning.
    The depth bound keeps malformed or unexpectedly nested values bounded.
    """

    if depth > 4 or value is None:
        return None
    if isinstance(value, str):
        try:
            decoded = json.loads(value)
        except (TypeError, ValueError):
            return None
        return _nested_ground_resolution_convention(decoded, depth=depth + 1)
    if not isinstance(value, Mapping):
        return None
    for key in ("ground_resolution_convention", "groundResolutionConvention"):
        candidate = value.get(key)
        if candidate is not None and not isinstance(candidate, Mapping):
            normalized = _normalise_ground_resolution_convention(candidate)
            if normalized is not None:
                return normalized
    # ``convention`` is intentionally searched only inside a ground-response
    # container; generic payload metadata can use that word for another axis.
    for key in (
        "ground_resolution", "ground_response", "ground_resolution_provenance",
        "quality", "quality_json", "provenance", "provenance_json", "extra_json",
    ):
        if key not in value:
            continue
        nested = value[key]
        if isinstance(nested, Mapping):
            candidate = nested.get("convention")
            if candidate is not None and not isinstance(candidate, Mapping):
                normalized = _normalise_ground_resolution_convention(candidate)
                if normalized is not None:
                    return normalized
        found = _nested_ground_resolution_convention(nested, depth=depth + 1)
        if found is not None:
            return found
    return None


def ground_resolution_convention_for_row(row: Mapping[str, Any]) -> str | None:
    """Return the effective convention carried by one review row.

    Rows from the legacy typed store have a null convention column. For rows
    with a ground-resolution metric, that null is the historical
    ``range_projection`` contract—not an invitation to mix it with a newer
    directional row. Rows without any ground metric remain unspecified.
    """

    direct = _normalise_ground_resolution_convention(row.get("ground_resolution_convention"))
    if direct is not None:
        return direct
    for key in ("quality_json", "provenance_json", "extra_json", "quality", "provenance", "extra"):
        found = _nested_ground_resolution_convention(row.get(key))
        if found is not None:
            return found
    if any(
        row.get(_METRICS[name]) is not None
        for name in _METRIC_GROUPS["ground_resolution"]
        if name in _METRICS
    ):
        return "range_projection"
    return None


def _ground_resolution_conventions(rows: list[Mapping[str, Any]]) -> list[str]:
    """Return effective conventions for qualifying ground-resolution rows."""

    values = {
        ground_resolution_convention_for_row(row)
        for row in rows
        if _row_supports_group(row, "ground_resolution")
    }
    return sorted(value for value in values if value is not None)


def _request_requires_ground_convention(request: Mapping[str, Any]) -> bool:
    """Whether this request would compare convention-dependent ground values."""

    metric = str(request.get("ranking_metric", "")).strip().lower()
    return metric in _CONVENTION_SENSITIVE_GROUND_METRICS or "max_resolution_m" in request


def _row_disposition(row: Mapping[str, Any]) -> tuple[str, str]:
    disposition = str(row.get("disposition") or "").strip().lower()
    reason = str(row.get("reason_code") or "").strip().lower()
    return disposition, reason


def _row_is_incomplete(row: Mapping[str, Any], metric: str) -> bool:
    disposition, reason = _row_disposition(row)
    if disposition in _INCOMPLETE_DISPOSITIONS or reason in _INCOMPLETE_DISPOSITIONS:
        return True
    # A complete geometric miss is evidence that the point was evaluated, not
    # an incomplete metric.  Only a row that claims a usable/threshold ledger
    # should make a missing requested metric an incomplete-point disposition.
    if disposition in {"qualifying", "quality_threshold_failed"}:
        return row.get(metric) is None
    return False


def _quality_failure_codes(row: Mapping[str, Any], request: Mapping[str, Any]) -> list[str]:
    """Classify quality failures so missing evidence is not a threshold miss."""
    failures: list[str] = []
    disposition, _reason = _row_disposition(row)
    if disposition == "quality_threshold_failed":
        failures.append("quality_threshold_failed")
    for key, column, code in (
        ("min_snr_db", "snr_db", "snr_threshold_failed"),
        ("min_cnr_db", "cnr_db", "cnr_threshold_failed"),
        ("min_scr_db", "scr_db", "scr_threshold_failed"),
    ):
        if key not in request:
            continue
        value = row.get(column)
        if value is None or not math.isfinite(float(value)):
            failures.append("metric_unavailable")
        elif float(value) < request[key]:
            failures.append(code)
    if "max_resolution_m" in request:
        value = row.get("coarser_axis_m")
        if value is None or not math.isfinite(float(value)):
            failures.append("metric_unavailable")
        elif float(value) > request["max_resolution_m"]:
            failures.append("coarser_resolution_threshold_failed")
    return failures


def _time_matches(row: Mapping[str, Any], request: Mapping[str, Any]) -> bool:
    selector = request["time_selector"]
    start, end = float(row["start_s"]), float(row["end_s"])
    if selector == "whole_run":
        return True
    if selector == "at_time":
        return start <= request["time_s"] < end
    if selector == "completed_by":
        return end <= request["time_s"]
    if selector == "range":
        return start >= request["from_s"] and end <= request["to_s"]
    if selector == "overlap":
        return start < request["to_s"] and request["from_s"] < end
    raise ValueError(f"Unsupported time selector: {selector!r}.")


def _quality_matches(row: Mapping[str, Any], request: Mapping[str, Any]) -> bool:
    return not _quality_failure_codes(row, request)


def _ranked_winner(
    rows: list[Mapping[str, Any]], metric: str, direction: str,
) -> Mapping[str, Any] | None:
    """Select one observation with the map's deterministic tie policy.

    Both minimum and maximum rankings use earliest completion and then the
    lexicographically smallest observation ID as tie breakers.  Negating the
    primary value for a maximum keeps the complete ordering in one ``min``
    call and avoids the historical max-path bug that selected the largest ID.
    """

    usable = [
        row for row in rows
        if row.get(metric) is not None and math.isfinite(float(row[metric]))
    ]
    if not usable:
        return None
    if direction == "max":
        return min(usable, key=lambda row: (-float(row[metric]), float(row["end_s"]), str(row["observation_id"])))
    return min(usable, key=lambda row: (float(row[metric]), float(row["end_s"]), str(row["observation_id"])))


def _point_was_evaluated(
    manifest: Mapping[str, Any],
    request: Mapping[str, Any],
    evaluated_points: list[Mapping[str, Any]] | None = None,
    *,
    store: ImagingReviewStore | None = None,
) -> bool:
    """Distinguish a materialized point with no hits from an unmaterialized point."""
    if evaluated_points is None and store is not None and store.has_table("imaging_evaluated_points"):
        latitude = float(request["latitude_deg"])
        longitude = float(request["longitude_deg"])
        tolerance = float(request["point_tolerance_deg"])
        lat_low, lat_high = max(-90.0, latitude - tolerance), min(90.0, latitude + tolerance)
        predicates = ["analysis_id = ?", "point_lat_deg BETWEEN ? AND ?"]
        parameters: list[Any] = [manifest.get("analysis_id"), lat_low, lat_high]
        _append_longitude_predicate(
            predicates,
            parameters,
            longitude=longitude,
            tolerance=tolerance,
        )
        if request.get("point_product_id"):
            predicates.append("point_product_id = ?")
            parameters.append(request["point_product_id"])
        if request.get("point_height_km") is not None:
            height = float(request["point_height_km"])
            tolerance_km = float(request.get("point_height_tolerance_km", 0.0))
            predicates.append("point_height_km BETWEEN ? AND ?")
            parameters.extend((height - tolerance_km, height + tolerance_km))
        rows = store.query(
            "SELECT point_product_id, point_lat_deg, point_lon_deg, point_height_km "
            f"FROM imaging_evaluated_points WHERE {' AND '.join(predicates)} "
            "ORDER BY point_lat_deg, point_lon_deg, point_height_km, point_product_id",
            tuple(parameters),
        )
        return any(_row_matches_point(row, request) for row in rows)
    if evaluated_points is None:
        metadata = manifest.get("metadata")
        if not isinstance(metadata, Mapping):
            return False
        evaluated = metadata.get("evaluated_points")
    else:
        evaluated = evaluated_points
    if not isinstance(evaluated, list):
        return False
    tolerance = float(request["point_tolerance_deg"])
    for value in evaluated:
        if not isinstance(value, Mapping):
            continue
        try:
            lat_raw = value.get("latitude_deg")
            lon_raw = value.get("longitude_deg")
            if lat_raw is None:
                lat_raw = value["point_lat_deg"]
            if lon_raw is None:
                lon_raw = value["point_lon_deg"]
            lat = float(lat_raw)
            lon = float(lon_raw)
        except (KeyError, TypeError, ValueError):
            continue
        try:
            height = float(value.get("point_height_km", value.get("altitude_km", 0.0)))
        except (TypeError, ValueError):
            continue
        row_like = {
            "point_lat_deg": lat,
            "point_lon_deg": lon,
            "point_height_km": height,
        }
        if _row_matches_point(row_like, request):
            if request.get("point_product_id") is None or value.get("point_product_id") in (None, "", request["point_product_id"]):
                return True
    return False


def _opportunity_receipt_summary(rows: list[Mapping[str, Any]] | None) -> list[dict[str, Any]]:
    """Expose bounded free-start search status without replaying all candidates.

    Candidate windows remain in the product's evaluated-point evidence.  A
    point query only needs the receipt needed to tell a caller whether that
    search was complete, partial, or found no support; returning the full
    candidate ledger here would make a bounded review query proportional to
    the search budget.
    """
    summaries: list[dict[str, Any]] = []
    for row in rows or ():
        raw = row.get("extra_json")
        if not isinstance(raw, str) or not raw:
            continue
        try:
            record = json.loads(raw)
        except (TypeError, ValueError):
            continue
        if not isinstance(record, Mapping):
            continue
        receipt = record.get("opportunity_search")
        if not isinstance(receipt, Mapping):
            continue
        summary: dict[str, Any] = {
            "status": receipt.get("status"),
            "partial": bool(receipt.get("partial", receipt.get("status") == "partial")),
            "searched_start_s": receipt.get("searched_start_s"),
            "searched_end_s": receipt.get("searched_end_s"),
            "required_duration_s": receipt.get("required_duration_s"),
            "candidate_cadence_s": receipt.get("candidate_cadence_s"),
            "maximum_sample_gap_s": receipt.get("maximum_sample_gap_s"),
            "interval_count": len(receipt.get("intervals", ())) if isinstance(receipt.get("intervals"), (list, tuple)) else 0,
            "candidate_count": len(receipt.get("candidates", ())) if isinstance(receipt.get("candidates"), (list, tuple)) else 0,
            "rejected_intervals": receipt.get("rejected_intervals", 0),
            "budget": receipt.get("budget"),
            "provenance": receipt.get("provenance"),
        }
        summaries.append(summary)
    return summaries


def _result_base(request: Mapping[str, Any], store: ImagingReviewStore) -> dict[str, Any]:
    manifest = store.manifest
    # Keep the receipt content-bound without copying potentially large product
    # metadata such as ground tracks or evaluated-point lists into every query
    # response.  The manifest and database digests are sufficient to retrieve
    # and verify the complete evidence later.
    source = {
        "contract": manifest.get("schema"),
        "schema_version": manifest.get("schema_version"),
        "analysis_id": manifest.get("analysis_id"),
        "source_run_id": manifest.get("source_run_id"),
        "source_database_sha256": manifest.get("source_database_sha256"),
        "source_config_sha256": manifest.get("source_config_sha256"),
        "request_sha256": manifest.get("request_sha256"),
        "model_version": manifest.get("model_version"),
        "product_content_sha256": manifest.get("product_content_sha256"),
        "database_sha256": manifest.get("database_sha256"),
        "manifest_sha256": manifest.get("manifest_sha256"),
        "resolution_criterion_state": store.resolution_criterion_state,
    }
    result = {
        "schema": IMAGING_REVIEW_CONTRACT,
        "request": dict(request),
        "status": "available",
        "source": source,
    }
    metadata = manifest.get("metadata")
    if isinstance(metadata, Mapping):
        bound_epoch = metadata.get("opportunity_epoch_s")
        if isinstance(bound_epoch, (int, float)) and not isinstance(bound_epoch, bool) and math.isfinite(float(bound_epoch)):
            # A product derived at one independent-target epoch is still a
            # valid immutable review product, but whole-run wording must not
            # imply that the target was searched at every time in the source
            # trajectory.
            result["bound_opportunity_epoch_s"] = float(bound_epoch)
    return result


def _time_excludes_bound_epoch(request: Mapping[str, Any], bound_epoch_s: float) -> bool:
    """Return whether a requested time window cannot contain a bound epoch."""

    selector = request.get("time_selector", "whole_run")
    if selector == "at_time":
        # Do not reject an instant inside the stored aperture merely because
        # it differs slightly from the solver's target-center epoch. The
        # caller reaches this helper only after the indexed search found no
        # row, so a different instant is outside this product's evidence.
        return abs(float(request["time_s"]) - bound_epoch_s) > 1.0e-9
    if selector == "completed_by":
        return float(request["time_s"]) < bound_epoch_s
    if selector in {"range", "overlap"}:
        return float(request["to_s"]) <= bound_epoch_s or float(request["from_s"]) > bound_epoch_s
    return False


def _optional_point_column(store: ImagingReviewStore, column: str) -> str:
    """Select a typed point column while preserving older products.

    Imaging products remain immutable and are not migrated during review.  A
    newly introduced metric/provenance column therefore becomes ``NULL`` for
    a legacy product rather than making the whole point query fail.
    """

    has_column = getattr(store, "has_point_observation_column", None)
    if callable(has_column) and has_column(column):
        return column
    return f"NULL AS {column}"


def best_point_resolution(
    path: str,
    request: Mapping[str, Any],
    *,
    protected: bool | None = None,
    max_value_bytes: int | None = None,
    max_result_bytes: int | None = None,
) -> dict[str, Any]:
    """Return the best qualifying observation at one literal WGS84 point.

    Time membership is point-specific. ``at_time`` is half-open, with the end
    of an aperture excluded. ``range`` requires the whole aperture to fit in
    the requested interval. The function only reads a verified product.
    """
    normalized = _normalise_request(request)
    view_kind_explicit = "view_kind" in request
    try:
        store_options: dict[str, Any] = {}
        if max_value_bytes is not None:
            store_options["max_value_bytes"] = max_value_bytes
        if max_result_bytes is not None:
            store_options["max_result_bytes"] = max_result_bytes
        with ImagingReviewStore(path, protected=protected, **store_options) as store:
            # Point queries need only the epoch provenance.  Do not pull
            # unrelated discovery/grid descriptors into every review result;
            # those may be intentionally large and are available through the
            # typed product tables or map reader when requested.
            metadata_rows = store.query(
                "SELECT key, value_json FROM imaging_product_metadata "
                "WHERE key IN ('initial_epoch_utc', 'epoch_utc', 'initial_jd_utc', 'epoch_jd_utc', "
                "'opportunity_epoch_s', 'opportunity_epoch_utc') "
                "ORDER BY key"
            )
            metadata: dict[str, Any] = {}
            for item in metadata_rows:
                try:
                    metadata[str(item["key"])] = json.loads(str(item["value_json"]))
                except (TypeError, ValueError) as exc:
                    raise ImagingStoreError("Imaging product metadata contains invalid JSON.") from exc
            initial_epoch_utc = metadata.get("initial_epoch_utc", metadata.get("epoch_utc"))
            initial_jd = metadata.get("initial_jd_utc", metadata.get("epoch_jd_utc"))
            bound_opportunity_epoch = metadata.get("opportunity_epoch_s")
            if bound_opportunity_epoch is None and metadata.get("opportunity_epoch_utc") is not None:
                try:
                    initial_epoch = (
                        _parse_utc_epoch(str(initial_epoch_utc))
                        if initial_epoch_utc is not None
                        else _initial_epoch_from_jd(initial_jd)
                    )
                    bound_opportunity_epoch = elapsed_seconds_from_utc(
                        str(metadata["opportunity_epoch_utc"]), initial_epoch=initial_epoch
                    )
                except ValueError as exc:
                    raise ImagingStoreError("Imaging opportunity epoch contains invalid UTC provenance.") from exc
            if bound_opportunity_epoch is not None:
                try:
                    bound_opportunity_epoch = float(bound_opportunity_epoch)
                except (TypeError, ValueError, OverflowError) as exc:
                    raise ImagingStoreError("Imaging opportunity epoch must be finite.") from exc
                if not math.isfinite(bound_opportunity_epoch):
                    raise ImagingStoreError("Imaging opportunity epoch must be finite.")
            try:
                normalized = _resolve_time_request(
                    normalized, initial_epoch_utc=initial_epoch_utc, initial_jd_utc=initial_jd
                )
            except ValueError as exc:
                result = _result_base(normalized, store)
                result.update(status="unavailable", candidates=[], winner=None, blocker={"code": "time_provenance_unavailable", "action": "Select a product with an absolute initial UTC epoch or use elapsed seconds.", "facts": {"error": str(exc)}})
                result["receipt_sha256"] = _sha(result)
                return result
            analysis_rows = store.query(
                "SELECT analysis_id, time_start_s, time_end_s, completeness_disposition, request_json "
                "FROM imaging_analyses LIMIT 2"
            )
            if len(analysis_rows) != 1:
                raise ImagingStoreError("Imaging product must contain one analysis row.")
            analysis = analysis_rows[0]
            if not view_kind_explicit:
                # Point review is a selector over the product's shared
                # imaging capability. Infer whether its rows represent
                # simulated acquisitions or searched opportunities from the
                # immutable analysis request. Legacy products without that
                # field retain the historical simulated-acquisition default.
                try:
                    product_request = json.loads(str(analysis.get("request_json") or "{}"))
                except (TypeError, ValueError) as exc:
                    raise ImagingStoreError("Imaging analysis request contains invalid JSON.") from exc
                if isinstance(product_request, Mapping) and product_request.get("view_kind") in {
                    "simulated_acquisitions", "collection_opportunities",
                }:
                    normalized["view_kind"] = product_request["view_kind"]
            query_analysis_id = normalized.get("analysis_id") or analysis["analysis_id"]
            evaluated_points: list[dict[str, Any]] | None = None
            if getattr(store, "has_table", lambda _name: False)("imaging_evaluated_points"):
                epredicates = ["analysis_id = ?"]
                eparameters: list[Any] = [query_analysis_id]
                elatitude, etolerance = normalized["latitude_deg"], normalized["point_tolerance_deg"]
                epredicates.append("point_lat_deg BETWEEN ? AND ?")
                eparameters.extend((max(-90.0, elatitude - etolerance), min(90.0, elatitude + etolerance)))
                elongitude = normalized["longitude_deg"]
                _append_longitude_predicate(
                    epredicates,
                    eparameters,
                    longitude=elongitude,
                    tolerance=etolerance,
                )
                if normalized.get("point_product_id"):
                    epredicates.append("point_product_id = ?")
                    eparameters.append(normalized["point_product_id"])
                if normalized.get("point_height_km") is not None:
                    height = normalized["point_height_km"]
                    htol = normalized["point_height_tolerance_km"]
                    epredicates.append("point_height_km BETWEEN ? AND ?")
                    eparameters.extend((height - htol, height + htol))
                evaluated_points = store.query(
                    "SELECT point_product_id, point_lat_deg, point_lon_deg, point_height_km, extra_json "
                    f"FROM imaging_evaluated_points WHERE {' AND '.join(epredicates)}",
                    tuple(eparameters),
                )
            run_start, run_end = analysis.get("time_start_s"), analysis.get("time_end_s")
            out_of_run = False
            partially_outside = False
            if normalized["time_selector"] in {"at_time", "completed_by"} and run_start is not None and run_end is not None:
                value = normalized["time_s"]
                if normalized["time_selector"] == "at_time":
                    # The run interval follows the same half-open convention
                    # as point apertures: [run_start_s, run_end_s).
                    out_of_run = value < run_start or value >= run_end
                else:
                    out_of_run = value < run_start or value > run_end
            elif normalized["time_selector"] in {"range", "overlap"} and run_start is not None and run_end is not None:
                start, end = normalized["from_s"], normalized["to_s"]
                # A range has no intersection with the half-open run when its
                # upper edge is at/before run start or its lower edge is at/
                # after run end.
                out_of_run = end <= run_start or start >= run_end
                partially_outside = not out_of_run and (start < run_start or end > run_end)
            result = _result_base(normalized, store)
            if out_of_run:
                result.update(status="time_outside_run", candidates=[], winner=None, search={"completeness_disposition": analysis["completeness_disposition"], "run_start_s": run_start, "run_end_s": run_end, "time_basis": normalized.get("time_basis", "elapsed_seconds")})
                result["receipt_sha256"] = _sha(result)
                return result
            criterion_column = (
                "resolution_criterion"
                if store.has_resolution_criterion
                else "NULL AS resolution_criterion"
            )
            columns = (
                "observation_id, analysis_id, point_product_id, acquisition_id, spacecraft_id, payload_id, mode, view_kind, "
                "point_lat_deg, point_lon_deg, point_height_km, start_s, end_s, start_utc, end_utc, resolution_axis_1_m, "
                "resolution_axis_2_m, coarser_axis_m, ground_range_m, azimuth_m, "
                f"{_optional_point_column(store, 'ground_azimuth_m')}, "
                f"{_optional_point_column(store, 'slant_azimuth_m')}, "
                f"{_optional_point_column(store, 'range_projection_m')}, "
                "gsd_axis_1_m, gsd_axis_2_m, snr_db, cnr_db, "
                f"scr_db, nesz_db, {criterion_column}, "
                f"{_optional_point_column(store, 'ground_resolution_convention')}, "
                f"{_optional_point_column(store, 'ground_resolution_disposition')}, "
                f"{_optional_point_column(store, 'ground_resolution_reason')}, "
                "disposition, reason_code, quality_json, provenance_json, extra_json"
            )
            latitude, tolerance = normalized["latitude_deg"], normalized["point_tolerance_deg"]
            longitude = normalized["longitude_deg"]
            lat_low, lat_high = max(-90.0, latitude - tolerance), min(90.0, latitude + tolerance)
            predicates = ["analysis_id = ?", "view_kind = ?", "point_lat_deg BETWEEN ? AND ?"]
            parameters: list[Any] = [query_analysis_id, normalized["view_kind"], lat_low, lat_high]
            # SQL's longitude interval is split at the antimeridian.  Include
            # both representations when the literal request is exactly +/-
            # 180 degrees; Python then canonicalizes them to one location.
            _append_longitude_predicate(
                predicates,
                parameters,
                longitude=longitude,
                tolerance=tolerance,
            )
            if normalized.get("point_product_id"):
                predicates.append("point_product_id = ?")
                parameters.append(normalized["point_product_id"])
            for key in ("mode", "payload_id", "spacecraft_id"):
                if normalized.get(key):
                    predicates.append(f"{key} = ?")
                    parameters.append(normalized[key])
            selector = normalized["time_selector"]
            if selector == "at_time":
                predicates.append("start_s <= ? AND ? < end_s")
                parameters.extend((normalized["time_s"], normalized["time_s"]))
            elif selector == "completed_by":
                predicates.append("end_s <= ?")
                parameters.append(normalized["time_s"])
            elif selector == "range":
                predicates.append("start_s >= ? AND end_s <= ?")
                parameters.extend((normalized["from_s"], normalized["to_s"]))
            elif selector == "overlap":
                predicates.append("start_s < ? AND ? < end_s")
                parameters.extend((normalized["to_s"], normalized["from_s"]))
            indexed_rows = store.query(
                f"SELECT {columns} FROM imaging_point_observations WHERE {' AND '.join(predicates)} ORDER BY start_s ASC, observation_id ASC",
                tuple(parameters),
            )
            # SQL performs the indexed bounding-box/time search.  Apply the
            # literal geodetic predicate afterward for antimeridian wrapping
            # and height identity, both of which are awkward to express as a
            # single portable indexed range.
            rows = [dict(row) for row in indexed_rows if _row_matches_point(row, normalized)]
            if (
                not rows
                and bound_opportunity_epoch is not None
                and _time_excludes_bound_epoch(normalized, bound_opportunity_epoch)
            ):
                evaluated = _point_was_evaluated(
                    store.manifest,
                    normalized,
                    evaluated_points,
                    store=store,
                )
                if evaluated:
                    result = _result_base(normalized, store)
                    result["status"] = "unavailable"
                    result["disposition"] = "opportunity_epoch_outside_product"
                    result["search"] = {
                        "point": {
                            "latitude_deg": normalized["latitude_deg"],
                            "longitude_deg": normalized["longitude_deg"],
                        },
                        "time_selector": normalized["time_selector"],
                        "time_basis": normalized.get("time_basis", "elapsed_seconds"),
                        "bound_opportunity_epoch_s": bound_opportunity_epoch,
                    }
                    result["blocker"] = {
                        "code": "opportunity_epoch_outside_product",
                        "action": "Derive or query a product whose independent-target opportunity epoch covers the requested time.",
                        "facts": {
                            "bound_opportunity_epoch_s": bound_opportunity_epoch,
                            "requested_time_selector": normalized["time_selector"],
                        },
                    }
                    result["candidates"] = []
                    result["winner"] = None
                    result["receipt_sha256"] = _sha(result)
                    return result
            # Materialize the effective convention once so legacy rows whose
            # column is NULL still carry their historical range-projection
            # identity in the returned winner/candidate evidence.
            for row in rows:
                row["ground_resolution_convention"] = ground_resolution_convention_for_row(row)
            # Disposition is evaluated before resolution-criterion grouping.
            # A complete geometric miss (or a source-gap row) is evidence
            # about the point, not a competing resolution definition.  Letting
            # such rows create groups would report an incompatible-criteria
            # blocker instead of the more useful no-observation/incomplete
            # result.
            criterion_rows = [
                row for row in rows
                if _row_disposition(row)[0] in {"qualifying", "quality_threshold_failed"}
            ]
            criterion_values = _resolution_criteria(criterion_rows) if normalized["metric_group"] in {"ground_resolution", "all"} else []
            requested_criterion = normalized.get("resolution_criterion")
            if requested_criterion is not None:
                rows = [row for row in rows if _criterion_value(row) == requested_criterion]
                criterion_rows = [
                    row for row in rows
                    if _row_disposition(row)[0] in {"qualifying", "quality_threshold_failed"}
                ]
                criterion_values = _resolution_criteria(criterion_rows) if normalized["metric_group"] in {"ground_resolution", "all"} else []
            requested_convention = normalized.get("ground_resolution_convention")
            conventions_before_filter = _ground_resolution_conventions(criterion_rows)
            convention_filter_rejected_count = 0
            if requested_convention is not None:
                before_count = len(rows)
                rows = [
                    row for row in rows
                    if ground_resolution_convention_for_row(row) == requested_convention
                ]
                convention_filter_rejected_count = before_count - len(rows)
                criterion_rows = [
                    row for row in rows
                    if _row_disposition(row)[0] in {"qualifying", "quality_threshold_failed"}
                ]
                criterion_values = _resolution_criteria(criterion_rows) if normalized["metric_group"] in {"ground_resolution", "all"} else []
            convention_values = _ground_resolution_conventions(criterion_rows)
            if requested_convention is not None and conventions_before_filter and not convention_values:
                result = _result_base(normalized, store)
                result["search"] = {
                    "point": {"latitude_deg": normalized["latitude_deg"], "longitude_deg": normalized["longitude_deg"]},
                    "point_tolerance_deg": normalized["point_tolerance_deg"],
                    "time_selector": normalized["time_selector"],
                    "searched_rows": len(indexed_rows),
                    "literal_match_count": len(rows),
                    "convention_filter_rejected_count": convention_filter_rejected_count,
                    "resolution_criteria": criterion_values,
                    "ground_resolution_conventions": conventions_before_filter,
                    "ground_resolution_convention": requested_convention,
                    "time_basis": normalized.get("time_basis", "elapsed_seconds"),
                }
                result["status"] = "unavailable"
                result["disposition"] = "incompatible_ground_resolution_convention"
                result["blocker"] = {
                    "code": "ground_resolution_convention_unavailable",
                    "action": (
                        "Select a recorded ground_resolution_convention or remove the filter; "
                        "the query will not fall back to another convention."
                    ),
                    "facts": {
                        "requested_ground_resolution_convention": requested_convention,
                        "available_ground_resolution_conventions": conventions_before_filter,
                        "ranking_metric": normalized["ranking_metric"],
                        "resolution_criterion": requested_criterion,
                    },
                }
                result["winner"] = None
                result["candidates"] = []
                result["receipt_sha256"] = _sha(result)
                return result
            if _request_requires_ground_convention(normalized) and len(convention_values) > 1:
                result = _result_base(normalized, store)
                result["search"] = {
                    "point": {"latitude_deg": normalized["latitude_deg"], "longitude_deg": normalized["longitude_deg"]},
                    "point_tolerance_deg": normalized["point_tolerance_deg"],
                    "time_selector": normalized["time_selector"],
                    "searched_rows": len(indexed_rows),
                    "literal_match_count": len(rows),
                    "convention_filter_rejected_count": convention_filter_rejected_count,
                    "resolution_criteria": criterion_values,
                    "ground_resolution_conventions": convention_values,
                    "ground_resolution_convention": requested_convention,
                    "time_basis": normalized.get("time_basis", "elapsed_seconds"),
                }
                result["status"] = "unavailable"
                result["disposition"] = "incompatible_ground_resolution_conventions"
                result["blocker"] = {
                    "code": "ground_resolution_convention_required",
                    "action": (
                        "Specify ground_resolution_convention to select one physical ground metric, "
                        "or rank an explicitly comparable slant/radiometric metric."
                    ),
                    "facts": {
                        "ground_resolution_conventions": convention_values,
                        "ranking_metric": normalized["ranking_metric"],
                        "resolution_criterion": requested_criterion,
                        "comparable_metric": normalized["ranking_metric"] in _CONVENTION_INDEPENDENT_METRICS,
                    },
                }
                result["winner"] = None
                result["candidates"] = []
                result["receipt_sha256"] = _sha(result)
                return result
            if len(criterion_values) > 1:
                result = _result_base(normalized, store)
                result["search"] = {
                    "point": {"latitude_deg": normalized["latitude_deg"], "longitude_deg": normalized["longitude_deg"]},
                    "point_tolerance_deg": normalized["point_tolerance_deg"],
                    "time_selector": normalized["time_selector"],
                    "searched_rows": len(indexed_rows),
                    "literal_match_count": len(rows),
                    "resolution_criteria": criterion_values,
                    "ground_resolution_conventions": convention_values,
                    "ground_resolution_convention": requested_convention,
                    "time_basis": normalized.get("time_basis", "elapsed_seconds"),
                }
                if normalized["group_incompatible_criteria"]:
                    metric = _METRICS[normalized["ranking_metric"]]
                    groups: dict[str, dict[str, Any]] = {}
                    for criterion in criterion_values:
                        criterion_rows = [row for row in rows if _criterion_value(row) == criterion]
                        complete_rows = [
                            row for row in criterion_rows
                            if not normalized["require_complete"] or row.get("disposition") in {"qualifying", "quality_threshold_failed"}
                        ]
                        qualifying_rows = [row for row in complete_rows if not _quality_failure_codes(row, normalized)]
                        usable = [
                            row for row in qualifying_rows
                            if row.get(metric) is not None and math.isfinite(float(row[metric]))
                        ]
                        if usable:
                            winner = _ranked_winner(usable, metric, normalized["rank_direction"])
                            group_status = "available"
                        elif complete_rows and not qualifying_rows:
                            winner = None
                            group_status = "no_qualifying_observation"
                        elif criterion_rows:
                            winner = None
                            group_status = "unavailable"
                        else:
                            winner = None
                            group_status = "no_qualifying_observation"
                        key = criterion if criterion is not None else "<unspecified>"
                        groups[key] = {
                            "resolution_criterion": criterion,
                            "status": group_status,
                            "candidate_count": len(criterion_rows),
                            "qualifying_count": len(qualifying_rows),
                            "winner": winner,
                        }
                    result["status"] = "grouped"
                    result["disposition"] = "incompatible_criteria_grouped"
                    result["groups"] = groups
                    result["winner"] = None
                else:
                    result["status"] = "unavailable"
                    result["disposition"] = "incompatible_criteria"
                    result["blocker"] = {
                        "code": "resolution_criterion_required",
                        "action": "Select resolution_criterion or set group_incompatible_criteria=true.",
                        "facts": {"resolution_criteria": criterion_values},
                    }
                    result["winner"] = None
                result["receipt_sha256"] = _sha(result)
                return result
            locations = _unique_locations(rows, normalized)
            result["search"] = {
                "point": {"latitude_deg": normalized["latitude_deg"], "longitude_deg": normalized["longitude_deg"]},
                "point_tolerance_deg": normalized["point_tolerance_deg"],
                "point_height_km": normalized.get("point_height_km"),
                "point_height_tolerance_km": normalized["point_height_tolerance_km"],
                "time_selector": normalized["time_selector"],
                "searched_rows": len(indexed_rows),
                "literal_match_count": len(rows),
                "candidate_count": len(rows),
                "qualifying_count": 0,
                "location_count": len(locations),
                "metric_group": normalized["metric_group"],
                "metric_groups": _metric_group_counts(rows),
                "resolution_criteria": criterion_values,
                "ground_resolution_conventions": convention_values,
                "ground_resolution_convention": requested_convention,
                "convention_filter_rejected_count": convention_filter_rejected_count,
                "completeness_disposition": analysis["completeness_disposition"],
                "run_start_s": run_start,
                "run_end_s": run_end,
                "time_basis": normalized.get("time_basis", "elapsed_seconds"),
            }
            opportunity_receipts = _opportunity_receipt_summary(evaluated_points)
            if len(opportunity_receipts) == 1:
                result["search"]["opportunity_search"] = opportunity_receipts[0]
            elif opportunity_receipts:
                result["search"]["opportunity_searches"] = opportunity_receipts
            if partially_outside:
                result["search"]["time_disposition"] = "partially_outside_run"
            if len(locations) > 1:
                result["status"] = "ambiguous_point"
                result["blocker"] = {
                    "code": "ambiguous_point",
                    "action": "Use zero tolerance, an explicit point height, or a smaller tolerance that identifies one location.",
                    "facts": {
                        "location_count": len(locations),
                        "locations": [
                            {"latitude_deg": lat, "longitude_deg": lon, "height_km": height}
                            for lat, lon, height in locations
                        ],
                    },
                }
                result["search"]["point_disposition"] = "ambiguous"
                result["candidates"] = rows if normalized["time_selector"] in {"overlap", "at_time"} else []
                result["winner"] = None
                result["receipt_sha256"] = _sha(result)
                return result

            metric_group = normalized["metric_group"]
            # Preserve disposition-only rows (for example a complete
            # no_observation geometric miss) for status classification.  A
            # row with a different numeric metric family is the only kind that
            # should be rejected by an explicit group choice.
            group_rows = rows if metric_group == "all" else [
                row for row in rows
                if _row_supports_group(row, metric_group) or not _row_has_any_metric(row)
            ]
            numeric_group_rows = [row for row in group_rows if metric_group == "all" or _row_supports_group(row, metric_group)]
            metric = _METRICS[normalized["ranking_metric"]]
            complete_rows = [
                row for row in group_rows
                if row.get("disposition") in {"qualifying", "quality_threshold_failed"}
            ]
            eligible_rows = group_rows if not normalized["require_complete"] else complete_rows
            incomplete_rows = [row for row in group_rows if _row_is_incomplete(row, metric)]
            failure_codes = {
                str(row["observation_id"]): _quality_failure_codes(row, normalized)
                for row in eligible_rows
            }
            qualifying_rows = [row for row in eligible_rows if not failure_codes[str(row["observation_id"])] ]
            threshold_failed_rows = [
                row for row in eligible_rows
                if any(code.endswith("threshold_failed") for code in failure_codes[str(row["observation_id"])])
            ]
            metric_unavailable_rows = [
                row for row in eligible_rows
                if (
                    metric not in row
                    or row.get(metric) is None
                    or not math.isfinite(float(row[metric]))
                    or "metric_unavailable" in failure_codes[str(row["observation_id"])]
                )
            ]
            result["search"]["candidate_count"] = len(numeric_group_rows)
            result["search"]["group_rejected_count"] = len(rows) - len(group_rows)
            result["search"]["qualifying_count"] = len(qualifying_rows)
            result["search"]["incomplete_count"] = len(incomplete_rows)
            result["search"]["threshold_failed_count"] = len(threshold_failed_rows)
            result["search"]["metric_unavailable_count"] = len(metric_unavailable_rows)
            result["candidates"] = qualifying_rows if normalized["time_selector"] in {"overlap", "at_time"} else []
            evaluated = _point_was_evaluated(store.manifest, normalized, evaluated_points, store=store)
            source_incomplete = str(analysis.get("completeness_disposition") or "complete").lower() != "complete"
            group_metric_unavailable = (
                metric_group != "all"
                and any(_row_has_any_metric(row) for row in rows)
                and not numeric_group_rows
            )
            has_incomplete_evidence = bool(incomplete_rows) or bool(metric_unavailable_rows) or group_metric_unavailable or (source_incomplete and bool(group_rows or evaluated))
            if not qualifying_rows:
                if has_incomplete_evidence:
                    result["status"] = "unavailable"
                    result["disposition"] = "incomplete_point"
                    incomplete_code = "source_gap" if source_incomplete or any(
                        _row_disposition(row)[0] in {
                            "source_gap", "source_unavailable", "incomplete", "incomplete_source", "incomplete_history",
                        }
                        or _row_disposition(row)[1] == "history_gap"
                        for row in incomplete_rows
                    ) else "metric_unavailable"
                    result["blocker"] = {
                        "code": incomplete_code,
                        "action": "Supply a complete source interval and the requested metric before ranking this point.",
                        "facts": {
                            "ranking_metric": normalized["ranking_metric"],
                            "metric_group": metric_group,
                            "candidate_count": len(numeric_group_rows),
                            "incomplete_count": len(incomplete_rows),
                            "metric_unavailable_count": len(metric_unavailable_rows),
                            "threshold_failed_count": len(threshold_failed_rows),
                        },
                    }
                elif threshold_failed_rows:
                    result["status"] = "no_qualifying_observation"
                    result["blocker"] = {
                        "code": "quality_threshold_failed",
                        "action": "Relax the requested quality threshold or inspect the recorded quality values.",
                        "facts": {
                            "failed_rows": len(threshold_failed_rows),
                            "failure_codes": sorted({code for codes in failure_codes.values() for code in codes if code.endswith("threshold_failed")}),
                        },
                    }
                elif (group_rows and metric_unavailable_rows) or group_metric_unavailable:
                    result["status"] = "unavailable"
                    result["disposition"] = "incomplete_point"
                    result["blocker"] = {
                        "code": "metric_unavailable",
                        "action": "Choose a recorded metric or provide a payload model that computes it.",
                        "facts": {
                            "ranking_metric": normalized["ranking_metric"],
                            "metric_group": metric_group,
                            "candidate_count": len(numeric_group_rows),
                        },
                    }
                else:
                    result["status"] = "no_qualifying_observation" if evaluated else "point_not_evaluated"
                result["winner"] = None
            else:
                usable = [row for row in qualifying_rows if row.get(metric) is not None and math.isfinite(float(row[metric]))]
                if not usable:
                    result["status"] = "unavailable"
                    result["disposition"] = "incomplete_point"
                    result["blocker"] = {
                        "code": "metric_unavailable",
                        "action": "Choose a recorded metric or provide a payload model that computes it.",
                        "facts": {"ranking_metric": normalized["ranking_metric"], "metric_group": metric_group, "candidate_count": len(qualifying_rows)},
                    }
                    result["winner"] = None
                else:
                    result["winner"] = _ranked_winner(usable, metric, normalized["rank_direction"])
            result["receipt_sha256"] = _sha(result)
            return result
    except ImagingStoreError as exc:
        result = {
            "schema": IMAGING_REVIEW_CONTRACT,
            "request": normalized,
            "status": "unavailable",
            "rows": [],
            "blocker": {"code": "imaging_product_unavailable", "action": "Open a complete verified imaging product.", "facts": {"error": str(exc)}},
        }
        result["receipt_sha256"] = _sha(result)
        return result


def read_imaging_evidence(
    path: str,
    request: Mapping[str, Any],
    *,
    protected: bool | None = None,
    max_value_bytes: int | None = None,
    max_result_bytes: int | None = None,
) -> dict[str, Any]:
    """Stable review-facing alias for :func:`best_point_resolution`."""
    return best_point_resolution(
        path,
        request,
        protected=protected,
        max_value_bytes=max_value_bytes,
        max_result_bytes=max_result_bytes,
    )
