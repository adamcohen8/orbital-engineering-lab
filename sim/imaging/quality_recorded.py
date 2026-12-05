"""Quality gates and interval evidence for recorded imaging acquisitions.

This module deliberately works on completed-trajectory observation rows.  It
does not infer a collection between two observations and it does not turn a
missing metric into a threshold failure.  A row is qualifying only when every
requested quality requirement is established by that same row.  Missing,
incomplete, or ambiguous evidence is retained as an unknown interval so a
later revisit calculation cannot silently report an optimistic maximum gap.
"""

from __future__ import annotations

import json
import math
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

QUALITY_METRIC_ALIASES: dict[str, str] = {
    "resolution": "coarser_axis_m",
    "resolution_m": "coarser_axis_m",
    "coarser_axis_m": "coarser_axis_m",
    "resolution_axis_1_m": "resolution_axis_1_m",
    "resolution_axis_2_m": "resolution_axis_2_m",
    "ground_range_m": "ground_range_m",
    "azimuth_m": "azimuth_m",
    "ground_azimuth_m": "ground_azimuth_m",
    "slant_azimuth_m": "slant_azimuth_m",
    "range_projection_m": "range_projection_m",
    "snr": "snr_db",
    "snr_db": "snr_db",
    "cnr": "cnr_db",
    "cnr_db": "cnr_db",
    "scr": "scr_db",
    "scr_db": "scr_db",
    "nesz": "nesz_db",
    "nesz_db": "nesz_db",
}

SUPPORTED_QUALITY_METRICS = frozenset(QUALITY_METRIC_ALIASES)
_DEFAULT_DIRECTIONS = {
    "coarser_axis_m": "max",
    "resolution_axis_1_m": "max",
    "resolution_axis_2_m": "max",
    "ground_range_m": "max",
    "azimuth_m": "max",
    "ground_azimuth_m": "max",
    "slant_azimuth_m": "max",
    "range_projection_m": "max",
    "snr_db": "min",
    "cnr_db": "min",
    "scr_db": "min",
    "nesz_db": "max",
}

_GEOMETRY_FAILURES = frozenset(
    {
        "no_observation", "outside_fov", "fov_not_supported", "line_not_supported",
        "outside_detector_line", "target_not_visible", "look_side_unavailable",
        "geometry_unsupported", "geometry_failed", "point_not_supported",
        "below_resolution_requirement", "resolution_threshold_failed", "quality_threshold_failed",
        "threshold_failed", "below_threshold",
        "no_continuous_support",
    }
)
_UNKNOWN_DISPOSITIONS = frozenset(
    {
        "incomplete", "incomplete_source", "incomplete_history", "history_gap",
        "source_gap", "source_unavailable", "geometry_unavailable", "metric_unavailable",
        "quality_threshold_unavailable", "resolution_threshold_unavailable",
        "threshold_unavailable", "sensitivity_missing", "scene_missing", "not_evaluated",
    }
)
_QUALIFYING_DISPOSITIONS = frozenset({"qualifying", "available", "admissible", "observed", "pass", "success"})
_UNKNOWN_REASON_MARKERS = ("unknown", "unresolved", "indeterminate", "unavailable", "missing", "incomplete", "source_gap", "history_gap", "invalid")


def _finite(value: Any, name: str) -> float:
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{name} must be finite.")
    try:
        result = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{name} must be finite.") from exc
    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite.")
    return result


def _decode(value: Any, fallback: Any) -> Any:
    if value in (None, ""):
        return fallback
    if isinstance(value, (Mapping, list, tuple)):
        return value
    try:
        return json.loads(str(value))
    except (TypeError, ValueError):
        return fallback


def _mapping(row: Mapping[str, Any], name: str) -> Mapping[str, Any]:
    value = row.get(name)
    value = _decode(value, {})
    return value if isinstance(value, Mapping) else {}


def _value(row: Mapping[str, Any], name: str) -> Any:
    """Read a typed column, evaluator quality mapping, or row metadata."""
    if name in row and row[name] is not None:
        return row[name]
    quality = _mapping(row, "quality")
    if not quality:
        quality = _mapping(row, "quality_json")
    if name in quality and quality[name] is not None:
        return quality[name]
    metadata = _mapping(row, "metadata")
    if name in metadata and metadata[name] is not None:
        return metadata[name]
    provenance = _mapping(row, "provenance")
    if not provenance:
        provenance = _mapping(row, "provenance_json")
    return provenance.get(name)


def _scientific_metrics(row: Mapping[str, Any]) -> dict[str, float]:
    """Return finite numeric metrics carried by one physical observation.

    The quality checks remain the authoritative gate.  This projection keeps
    the actual evaluator values beside a completion witness so a downstream
    fleet reducer never has to infer a metric from a merged support span.
    """

    result: dict[str, float] = {}
    for name in sorted(set(QUALITY_METRIC_ALIASES.values())):
        value = _value(row, name)
        if value is None:
            continue
        try:
            number = _finite(value, f"row.{name}")
        except ValueError:
            continue
        result[name] = number
    return result


def _completion_witness(row: Mapping[str, Any], evidence: Mapping[str, Any], span: tuple[float, float]) -> dict[str, Any]:
    """Build a stable, physical end-of-acquisition witness."""

    start, end = span
    result = dict(evidence)
    result.update({
        "completion_source": "recorded_observation",
        "completion_s": end,
        "acquisition_end_s": end,
        "aperture_start_s": start,
        "aperture_end_s": end,
        "metrics": _scientific_metrics(row),
    })
    for key in ("observation_id", "acquisition_id", "candidate_id", "mode"):
        if key in row and row[key] is not None:
            result[key] = row[key]
    return result


def _text(value: Any) -> str:
    return str(value or "").strip().lower()


@dataclass(frozen=True)
class QualityGate:
    """A same-observation quality requirement.

    Resolution metrics are upper bounds and radiometric metrics are lower
    bounds.  The explicit ``threshold_directions`` mapping can override those
    defaults.  A missing metric, incompatible resolution convention, or
    incomplete aperture returns ``unknown`` and records its reason.
    """

    thresholds: Mapping[str, float]
    resolution_criterion: str | None = None
    ground_resolution_convention: str | None = None
    threshold_directions: Mapping[str, str] | None = None
    require_complete: bool = True

    def __post_init__(self) -> None:
        if not isinstance(self.thresholds, Mapping):
            raise ValueError("thresholds must be a mapping.")
        normalized: dict[str, float] = {}
        for raw_name, raw_value in self.thresholds.items():
            name = str(raw_name).strip().lower()
            if name not in QUALITY_METRIC_ALIASES:
                raise ValueError(
                    f"Unsupported quality metric {raw_name!r}. Supported metrics are {sorted(SUPPORTED_QUALITY_METRICS)}."
                )
            canonical = QUALITY_METRIC_ALIASES[name]
            if canonical in normalized:
                raise ValueError(
                    f"Duplicate quality threshold aliases resolve to {canonical!r}."
                )
            normalized[canonical] = _finite(raw_value, f"thresholds[{raw_name!r}]")
        directions: dict[str, str] = {}
        for raw_name, raw_direction in (self.threshold_directions or {}).items():
            name = str(raw_name).strip().lower()
            if name not in QUALITY_METRIC_ALIASES:
                raise ValueError(f"Unsupported quality metric in threshold_directions: {raw_name!r}.")
            direction = str(raw_direction).strip().lower()
            if direction not in {"min", "max"}:
                raise ValueError("threshold directions must be 'min' or 'max'.")
            canonical = QUALITY_METRIC_ALIASES[name]
            if canonical in directions:
                raise ValueError(
                    f"Duplicate quality direction aliases resolve to {canonical!r}."
                )
            directions[canonical] = direction
        criterion = None if self.resolution_criterion is None else str(self.resolution_criterion).strip()
        convention = None if self.ground_resolution_convention is None else str(self.ground_resolution_convention).strip()
        if criterion == "":
            criterion = None
        if convention == "":
            convention = None
        if not isinstance(self.require_complete, bool):
            raise ValueError("require_complete must be boolean.")
        object.__setattr__(self, "thresholds", dict(sorted(normalized.items())))
        object.__setattr__(self, "threshold_directions", dict(sorted(directions.items())))
        object.__setattr__(self, "resolution_criterion", criterion)
        object.__setattr__(self, "ground_resolution_convention", convention)

    def gate(self, row: Mapping[str, Any]) -> tuple[str, dict[str, Any]]:
        if not isinstance(row, Mapping):
            return "unknown", {"reason": "invalid_observation_row"}
        disposition = _text(_value(row, "disposition"))
        reason_code = _text(_value(row, "reason_code"))
        reason_text = _text(_value(row, "reason"))
        reason = " ".join(item for item in (reason_code, reason_text) if item)
        if self.require_complete:
            aperture = _value(row, "aperture_pass")
            if aperture is None:
                aperture = _value(row, "complete_aperture")
            if isinstance(aperture, np.bool_):
                aperture = bool(aperture)
            if aperture is False or (aperture is not None and not isinstance(aperture, bool)):
                return "unknown", {"reason": "incomplete_aperture", "observation_id": row.get("observation_id")}
            metadata = _mapping(row, "metadata")
            if bool(metadata.get("support_censored")) or bool(metadata.get("start_censored")) or bool(metadata.get("end_censored")):
                return "unknown", {"reason": "censored_aperture_support", "observation_id": row.get("observation_id")}
        geometry_pass = _value(row, "geometry_pass")
        if isinstance(geometry_pass, np.bool_):
            geometry_pass = bool(geometry_pass)
        if geometry_pass is False:
            return "nonqualifying", {"reason": "geometry_failed", "observation_id": row.get("observation_id")}
        beam_pass = _value(row, "beam_pass")
        if isinstance(beam_pass, np.bool_):
            beam_pass = bool(beam_pass)
        if beam_pass is False:
            return "nonqualifying", {"reason": "beam_failed", "observation_id": row.get("observation_id")}
        # ``no_observation`` is emitted by the evaluator for a known geometry
        # miss, but older products also used it for an invalid or unavailable
        # source. Inspect its reason before treating it as an established miss.
        if disposition == "no_observation":
            if any(marker in reason for marker in _UNKNOWN_REASON_MARKERS):
                return "unknown", {"reason": reason or "no_observation_reason_unknown", "observation_id": row.get("observation_id")}
            return "nonqualifying", {"reason": reason or "no_observation", "observation_id": row.get("observation_id")}
        if disposition in _UNKNOWN_DISPOSITIONS or any(token in disposition for token in _UNKNOWN_REASON_MARKERS):
            return "unknown", {"reason": disposition or "quality_unavailable", "observation_id": row.get("observation_id")}
        # Handle explicit known geometry dispositions first.  Only then use a
        # substring fallback, and never let an obsolete ``*_unknown`` or
        # ``*_unavailable`` spelling become a known non-look.
        if disposition in _GEOMETRY_FAILURES:
            return "nonqualifying", {"reason": disposition or reason or "geometry_failed", "observation_id": row.get("observation_id")}
        if any(marker in disposition for marker in _UNKNOWN_REASON_MARKERS):
            return "unknown", {"reason": disposition, "observation_id": row.get("observation_id")}
        if any(token in disposition for token in ("outside_fov", "not_visible", "geometry", "not_supported")):
            return "nonqualifying", {"reason": disposition or reason or "geometry_failed", "observation_id": row.get("observation_id")}
        if disposition not in _QUALIFYING_DISPOSITIONS:
            return "unknown", {"reason": "unknown_disposition", "actual": disposition, "observation_id": row.get("observation_id")}
        if reason and any(token in reason for token in _UNKNOWN_REASON_MARKERS):
            return "unknown", {"reason": reason, "observation_id": row.get("observation_id")}
        actual_criterion = _value(row, "resolution_criterion")
        actual_convention = _value(row, "ground_resolution_convention")
        if actual_convention is None and any(
            name in {"coarser_axis_m", "resolution_axis_1_m", "resolution_axis_2_m", "ground_range_m", "azimuth_m", "ground_azimuth_m", "range_projection_m"}
            for name in self.thresholds
        ):
            try:
                from .query import ground_resolution_convention_for_row

                actual_convention = ground_resolution_convention_for_row(row)
            except (ImportError, TypeError, ValueError):
                actual_convention = "range_projection"
        if self.resolution_criterion is not None and _text(actual_criterion) != _text(self.resolution_criterion):
            return "unknown", {
                "reason": "resolution_criterion_mismatch", "expected": self.resolution_criterion,
                "actual": actual_criterion, "observation_id": row.get("observation_id"),
            }
        if self.ground_resolution_convention is not None and _text(actual_convention) != _text(self.ground_resolution_convention):
            return "unknown", {
                "reason": "ground_resolution_convention_mismatch", "expected": self.ground_resolution_convention,
                "actual": actual_convention, "observation_id": row.get("observation_id"),
            }
        checks: list[dict[str, Any]] = []
        missing: list[dict[str, Any]] = []
        failures: list[dict[str, Any]] = []
        for name, threshold in self.thresholds.items():
            value = _value(row, name)
            if value is None:
                missing.append({"metric": name, "threshold": threshold})
                continue
            try:
                number = _finite(value, f"row.{name}")
            except ValueError:
                missing.append({"metric": name, "threshold": threshold, "reason": "metric_invalid"})
                continue
            direction = (self.threshold_directions or {}).get(name, _DEFAULT_DIRECTIONS[name])
            passed = number <= threshold if direction == "max" else number >= threshold
            check = {"metric": name, "value": number, "threshold": threshold, "direction": direction, "passed": passed}
            checks.append(check)
            if not passed:
                failures.append(check)
        # A known failed requirement is decisive even when another requested
        # metric is absent.  This keeps conjunction semantics independent of
        # mapping insertion order while retaining the missing metric evidence.
        if failures:
            return "nonqualifying", {
                "reason": "quality_threshold_failed", "checks": checks, "failed": failures,
                "missing": missing, "observation_id": row.get("observation_id"),
            }
        if missing:
            return "unknown", {
                "reason": missing[0].get("reason", "metric_unavailable"), "missing": missing,
                "checks": checks, "observation_id": row.get("observation_id"),
            }
        return "qualifying", {
            "observation_id": row.get("observation_id"),
            "acquisition_id": row.get("acquisition_id"),
            "checks": checks,
            "resolution_criterion": actual_criterion,
            "ground_resolution_convention": actual_convention,
        }

    __call__ = gate


def _interval(row: Mapping[str, Any]) -> tuple[float, float] | None:
    try:
        start = _finite(row.get("start_s"), "observation.start_s")
        end = _finite(row.get("end_s"), "observation.end_s")
    except ValueError:
        return None
    if end <= start:
        return None
    return start, end


def _segments_for_acquisition(
    request: Mapping[str, Any], acquisition: Mapping[str, Any], start: float, end: float, history: Any,
) -> tuple[list[tuple[float, float, int | None, float | None]], dict[str, Any]]:
    """Resolve request/acquisition segment and sampling overrides canonically."""
    try:
        from .evaluator import _declared_segments, _sampling_config
    except ImportError:
        # Rows can be inspected without loading the numerical evaluator.  The
        # fallback still honors the explicit acquisition segment shape used by
        # old review products.
        segments = [(start, end)]
        sampling = {"maximum_sample_gap_s": request.get("maximum_sample_gap_s")}
        raw_segments = acquisition.get("segments", request.get("segments"))
        if isinstance(raw_segments, Sequence) and not isinstance(raw_segments, (str, bytes)):
            segments = []
            for raw in raw_segments:
                if isinstance(raw, Mapping):
                    raw_start, raw_end = raw.get("start_s"), raw.get("end_s")
                elif isinstance(raw, Sequence) and not isinstance(raw, (str, bytes)) and len(raw) == 2:
                    raw_start, raw_end = raw
                else:
                    continue
                try:
                    lo = max(start, _finite(raw_start, "segment.start_s"))
                    hi = min(end, _finite(raw_end, "segment.end_s"))
                except ValueError:
                    continue
                if hi > lo:
                    segments.append((lo, hi))
    else:
        effective_request = dict(request)
        raw_segments = acquisition.get("segments", request.get("segments"))
        if raw_segments is not None:
            # The native evaluator uses mappings.  Accept the compact pair
            # form for review callers, then validate through that same owner.
            normalized_segments = []
            for raw in raw_segments:
                if isinstance(raw, Mapping):
                    normalized_segments.append(raw)
                elif isinstance(raw, Sequence) and not isinstance(raw, (str, bytes)) and len(raw) == 2:
                    normalized_segments.append({"start_s": raw[0], "end_s": raw[1]})
                else:
                    normalized_segments.append(raw)
            effective_request["segments"] = normalized_segments
        segments = _declared_segments(effective_request, start, end)
        sampling = _sampling_config(request, acquisition, history)
    return [
        (left, right, index, sampling.get("maximum_sample_gap_s"))
        for index, (left, right) in enumerate(segments)
        if right > left
    ], dict(sampling)


def _history_gaps(source: Any, start: float, end: float, maximum_sample_gap_s: float | None) -> list[tuple[float, float]]:
    history = getattr(source, "history", source)
    times = getattr(history, "times_s", None)
    if times is None:
        return []
    values = np.asarray(times, dtype=float).reshape(-1)
    if values.size < 2:
        return [(start, end)]
    diffs = np.diff(values)
    if maximum_sample_gap_s is None:
        # The native evaluator derives this from the retained minimum cadence
        # when no explicit override is supplied.  Use the same conservative
        # rule here instead of allowing an interpolation gap to be bridged.
        finite = diffs[np.isfinite(diffs) & (diffs > 0.0)]
        maximum = float(np.min(finite) * (1.0 + 1.0e-10)) if finite.size else math.inf
    else:
        maximum = _finite(maximum_sample_gap_s, "maximum_sample_gap_s")
        if maximum <= 0.0:
            raise ValueError("maximum_sample_gap_s must be positive.")
    result: list[tuple[float, float]] = []
    for index in np.flatnonzero(diffs > maximum):
        left, right = float(values[index]), float(values[index + 1])
        if right > start and left < end:
            result.append((max(start, left), min(end, right)))
    if start < float(values[0]) or end > float(values[-1]):
        result.append((start, min(end, float(values[0])))) if start < float(values[0]) else None
        result.append((max(start, float(values[-1])), end)) if end > float(values[-1]) else None
    return [(left, right) for left, right in result if right > left]


def _overlap(left: float, right: float, other_left: float, other_right: float) -> tuple[float, float] | None:
    start, end = max(left, other_left), min(right, other_right)
    return (start, end) if end > start else None


def recorded_quality_intervals(
    source: Any,
    request: Mapping[str, Any],
    point: Any,
    rows: Iterable[Mapping[str, Any]],
    classify: Callable[[Mapping[str, Any]], tuple[str, Mapping[str, Any]]] | QualityGate,
    start_s: float,
    end_s: float,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    """Produce quality intervals from explicitly recorded acquisitions.

    Each declared acquisition or segment is an evidence domain.  Rows outside
    that domain are ignored.  A missing row inside a domain is unknown, while
    an explicit geometry or threshold failure is known nonqualifying.  This
    distinction lets downstream reducers report a verified gap without
    claiming that unobserved portions of an acquisition were clear.
    """
    if not isinstance(request, Mapping):
        raise ValueError("request must be a mapping.")
    start, end = _finite(start_s, "start_s"), _finite(end_s, "end_s")
    if end <= start:
        raise ValueError("end_s must exceed start_s.")
    if not callable(classify):
        raise ValueError("classify must be callable.")
    raw_rows = [row for row in rows if isinstance(row, Mapping)]
    acquisitions = request.get("acquisitions")
    domains: list[dict[str, Any]] = []
    if isinstance(acquisitions, Sequence) and not isinstance(acquisitions, (str, bytes)) and acquisitions:
        for acq in acquisitions:
            if not isinstance(acq, Mapping):
                continue
            try:
                left = _finite(acq.get("start_s"), "acquisition.start_s")
                right = _finite(acq.get("end_s"), "acquisition.end_s")
            except ValueError:
                continue
            if right <= left or right <= start or left >= end:
                continue
            for lo, hi, segment, gap in _segments_for_acquisition(request, acq, left, right, getattr(source, "history", source))[0]:
                report_left, report_right = max(start, lo), min(end, hi)
                if report_right > report_left:
                    domains.append({
                        "acquisition_id": str(acq.get("acquisition_id")) if acq.get("acquisition_id") is not None else None,
                        "full_start_s": lo, "full_end_s": hi,
                        "report_start_s": report_left, "report_end_s": report_right,
                        "segment_index": segment, "maximum_sample_gap_s": gap,
                    })
    else:
        # A recorded product may contain only point observation rows.  Infer
        # the smallest declared evidence domain from those rows and disclose
        # the weaker basis in metadata.
        spans = [_interval(row) for row in raw_rows]
        spans = [span for span in spans if span is not None]
        domains = [
            {"acquisition_id": None, "full_start_s": max(start, lo), "full_end_s": min(end, hi),
             "report_start_s": max(start, lo), "report_end_s": min(end, hi),
             "segment_index": None, "maximum_sample_gap_s": request.get("maximum_sample_gap_s")}
            for lo, hi in spans if min(end, hi) > max(start, lo)
        ]
    declared_ids = {domain["acquisition_id"] for domain in domains if domain["acquisition_id"] is not None}
    qualifying: list[dict[str, Any]] = []
    unknown: list[dict[str, Any]] = []
    history_gaps: list[tuple[float, float]] = []
    for domain in domains:
        history_gaps.extend(_history_gaps(
            source, domain["full_start_s"], domain["full_end_s"], domain.get("maximum_sample_gap_s"),
        ))
    history_gaps = sorted(set(history_gaps))
    considered_rows = 0
    qualifying_rows = 0
    nonqualifying_rows = 0
    unknown_rows = 0

    for domain in domains:
        acquisition_id = domain["acquisition_id"]
        domain_start = domain["full_start_s"]
        domain_end = domain["full_end_s"]
        report_start = domain["report_start_s"]
        report_end = domain["report_end_s"]
        segment_index = domain["segment_index"]
        domain_gaps = _history_gaps(source, domain_start, domain_end, domain.get("maximum_sample_gap_s"))
        matching = []
        for row in raw_rows:
            row_acq = row.get("acquisition_id")
            if acquisition_id is not None:
                if row_acq is not None and str(row_acq) != acquisition_id:
                    continue
                if row_acq is None and len(declared_ids) != 1:
                    continue
            span = _interval(row)
            # A recorded collection is complete only when its full aperture
            # lies in this declared acquisition/segment.  Clipping a larger
            # row to a segment would manufacture a complete look at a boundary.
            if span is None or span[0] < domain_start - 1.0e-12 or span[1] > domain_end + 1.0e-12:
                continue
            matching.append((row, span))
        covered: list[tuple[float, float]] = []
        if not matching:
            unknown.append({"start_s": report_start, "end_s": report_end, "reason": "no_recorded_observation", "acquisition_id": acquisition_id, "segment_index": segment_index})
            continue
        for row, span in matching:
            considered_rows += 1
            overlap = _overlap(*span, report_start, report_end)
            if overlap is None:
                continue
            lo, hi = overlap
            full_row_gaps = [gap for gap in domain_gaps if _overlap(*span, *gap) is not None]
            row_gaps = [gap for gap in full_row_gaps if _overlap(lo, hi, *gap) is not None]
            # A complete recorded aperture cannot be trusted when its full
            # support crossed an interpolation gap, even if the reporting
            # window clips that gap away.
            if full_row_gaps and not row_gaps:
                row_gaps = full_row_gaps
            if row_gaps:
                unknown_rows += 1
                unknown.append({"start_s": lo, "end_s": hi, "reason": "history_gap", "acquisition_id": acquisition_id, "segment_index": segment_index, "gaps": [{"start_s": a, "end_s": b} for a, b in row_gaps]})
                covered.append((lo, hi))
                continue
            status, evidence = classify(row)
            evidence = dict(evidence or {}) if isinstance(evidence, Mapping) else {"detail": str(evidence)}
            evidence.update({"start_s": span[0], "end_s": span[1],
                             "acquisition_id": acquisition_id, "segment_index": segment_index})
            disposition = _text(_value(row, "disposition"))
            if status == "qualifying":
                qualifying_rows += 1
                completion = _completion_witness(row, evidence, span)
                qualifying.append({"start_s": lo, "end_s": hi, "acquisition_id": acquisition_id,
                                   "start_censored": lo > span[0], "end_censored": hi < span[1],
                                   "segment_index": segment_index, "evidence": completion,
                                   "completion_event": completion})
            elif status == "nonqualifying":
                nonqualifying_rows += 1
            else:
                unknown_rows += 1
                unknown.append({"start_s": lo, "end_s": hi, "reason": evidence.get("reason", disposition or "quality_unknown"), "acquisition_id": acquisition_id, "segment_index": segment_index, "evidence": evidence})
            covered.append((lo, hi))
        # Every unrepresented part of an explicitly declared acquisition is
        # unknown.  A known nonqualifying row covers only its own duration.
        cursor = report_start
        for lo, hi in sorted(covered):
            if lo > cursor + 1.0e-12:
                unknown.append({"start_s": cursor, "end_s": lo, "reason": "missing_recorded_evidence", "acquisition_id": acquisition_id, "segment_index": segment_index})
            cursor = max(cursor, hi)
        if cursor < report_end - 1.0e-12:
            unknown.append({"start_s": cursor, "end_s": report_end, "reason": "missing_recorded_evidence", "acquisition_id": acquisition_id, "segment_index": segment_index})

    unknown.sort(key=lambda item: (item["start_s"], item["end_s"], str(item.get("reason", ""))))
    if isinstance(point, Mapping):
        point_value = dict(point)
    elif all(hasattr(point, name) for name in ("latitude_deg", "longitude_deg")):
        point_value = {"latitude_deg": float(point.latitude_deg), "longitude_deg": float(point.longitude_deg), "altitude_km": float(getattr(point, "altitude_km", 0.0))}
    else:
        point_value = None if point is None else str(point)
    metadata_status = "complete" if not unknown and qualifying else (
        "complete_no_qualifying_interval" if not unknown else "partial"
    )
    metadata = {
        "contract": "oel.recorded-imaging-quality-intervals.v1",
        "evidence_basis": "declared_recorded_acquisitions" if acquisitions else "recorded_observation_intervals",
        "point": point_value,
        "start_s": start,
        "end_s": end,
        "declared_acquisition_count": len(domains),
        "considered_row_count": considered_rows,
        "qualifying_row_count": qualifying_rows,
        "nonqualifying_row_count": nonqualifying_rows,
        "unknown_row_count": unknown_rows,
        "history_gaps": [{"start_s": lo, "end_s": hi} for lo, hi in history_gaps],
        "status": metadata_status,
        "unknown_reason_codes": sorted({str(item.get("reason")) for item in unknown}),
    }
    return qualifying, unknown, metadata


__all__ = [
    "QUALITY_METRIC_ALIASES", "SUPPORTED_QUALITY_METRICS", "QualityGate", "recorded_quality_intervals",
]
