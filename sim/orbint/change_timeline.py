"""Causal, auditable change and phase timeline diagnostics.

This module deliberately stays on the measurement side of ORBINT.  It does
not propagate an orbit, estimate a maneuver, or assign intent.  The detector
only applies a caller-supplied frozen threshold to normalized residuals and
reports the evidence that made a persistent departure observable.  Attribution
is left unresolved until an independent dynamics/model comparison is supplied.

The two public functions are intentionally plain-data APIs:

``detect_changes(request)``
    Detects persistent departures, reports coverage and segmented residual
    fits, and records source-drop and cadence controls.

``score_changes(request)``
    Scores a detector packet against observable truth windows with one-to-one
    matching.  Truth is accepted here only for verification; it is never
    consumed by ``detect_changes``.
"""

from __future__ import annotations

import json
import math
from bisect import bisect_left
from collections import Counter, defaultdict
from hashlib import sha256
from numbers import Real
from typing import Any, Mapping, Sequence

SCHEMA = "oel.orbint.change_timeline.v1"
SCORE_SCHEMA = "oel.orbint.change_timeline_score.v1"

_ROW_FIELDS = {
    "time_s",
    "available_s",
    "source",
    "group",
    "measurement_id",
    "residual",
    "sigma",
}
_OPTIONAL_ROW_FIELDS = {
    "spacecraft_id",
    "component",
    "channel",
    "station_id",
    # This is deliberately separate from delivery time.  A caller must
    # provide it explicitly if a decision record exists; available_s alone is
    # never promoted to a decision epoch.
    "decision_epoch_s",
}
_DEFAULT_POLICY: dict[str, Any] = {
    "threshold_sigma": 4.0,
    "min_change": 0.0,
    "min_persistence": 3,
    "max_gap_s": 3600.0,
    "event_merge_gap_s": None,
    "min_coverage_fraction": 0.5,
    "recurrence_min_intervals": 2,
    "recurrence_tolerance_fraction": 0.25,
    "cadence_tolerance_s": 0.0,
    "spacecraft_day_s": 86400.0,
}
_POLICY_ALIASES = {
    "sigma_threshold": "threshold_sigma",
    "threshold": "threshold_sigma",
    "change_threshold": "min_change",
    "persistence": "min_persistence",
    "persistence_samples": "min_persistence",
    "minimum_persistence": "min_persistence",
    "gap_s": "max_gap_s",
    "coverage_fraction": "min_coverage_fraction",
    "merge_gap_s": "event_merge_gap_s",
}
_FORBIDDEN_REQUEST_KEYS = {
    "truth",
    "truth_windows",
    "ground_truth",
    "expected_events",
    "labels",
    "outcomes",
}
_REQUEST_FIELDS = {
    "rows",
    "measurements",
    "policy",
    "cutoff_s",
    "metadata",
    "metadata_breakdown",
    "source_drop",
    "cadence_control",
}
_SCORE_REQUEST_FIELDS = {
    "detected",
    "truth_windows",
    "observed_intervals",
    "match_tolerance_s",
    "observed_spacecraft_days",
    "spacecraft_day_s",
    "include_abstained",
}


def _number(value: Any, *, name: str, finite: bool = True) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError(f"{name} must be a real number")
    value = float(value)
    if finite and not math.isfinite(value):
        raise ValueError(f"{name} must be finite")
    return value


def _integer(value: Any, *, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an integer")
    if value < 1:
        raise ValueError(f"{name} must be at least one")
    return value


def _text(value: Any, *, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty string")
    return value


def _copy_json(value: Any, *, name: str) -> Any:
    """Copy a JSON value and fail rather than silently changing provenance."""

    try:
        return json.loads(json.dumps(value, allow_nan=False))
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must contain JSON values only") from exc


def _digest(value: Any) -> str:
    payload = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return sha256(payload.encode("utf-8")).hexdigest()


def _policy(request_policy: Mapping[str, Any] | None) -> dict[str, Any]:
    if request_policy is None:
        request_policy = {}
    if not isinstance(request_policy, Mapping):
        raise ValueError("policy must be an object")
    normalized = dict(_DEFAULT_POLICY)
    declared: set[str] = set()
    for key, value in request_policy.items():
        canonical = _POLICY_ALIASES.get(key, key)
        if canonical in declared:
            raise ValueError("Duplicate policy setting")
        declared.add(canonical)
        if canonical in normalized:
            if canonical in ("threshold_sigma", "min_change", "max_gap_s", "min_coverage_fraction"):
                normalized[canonical] = _number(value, name=f"policy.{key}")
            elif canonical in ("min_persistence", "recurrence_min_intervals"):
                normalized[canonical] = _integer(value, name=f"policy.{key}")
            elif canonical == "event_merge_gap_s":
                normalized[canonical] = None if value is None else _number(value, name=f"policy.{key}")
            elif canonical in ("recurrence_tolerance_fraction", "cadence_tolerance_s", "spacecraft_day_s"):
                normalized[canonical] = _number(value, name=f"policy.{key}")
        else:
            raise ValueError(f"Unknown timeline policy setting {key}")
    if normalized["threshold_sigma"] <= 0.0:
        raise ValueError("policy.threshold_sigma must be positive")
    if normalized["min_change"] < 0.0:
        raise ValueError("policy.min_change must be non-negative")
    if normalized["max_gap_s"] <= 0.0:
        raise ValueError("policy.max_gap_s must be positive")
    if normalized["event_merge_gap_s"] is None:
        normalized["event_merge_gap_s"] = normalized["max_gap_s"]
    if normalized["event_merge_gap_s"] <= 0.0:
        raise ValueError("policy.event_merge_gap_s must be positive")
    if not 0.0 <= normalized["min_coverage_fraction"] <= 1.0:
        raise ValueError("policy.min_coverage_fraction must be between zero and one")
    if normalized["recurrence_tolerance_fraction"] < 0.0:
        raise ValueError("policy.recurrence_tolerance_fraction must be non-negative")
    if normalized["cadence_tolerance_s"] < 0.0:
        raise ValueError("policy.cadence_tolerance_s must be non-negative")
    if normalized["spacecraft_day_s"] <= 0.0:
        raise ValueError("policy.spacecraft_day_s must be positive")
    return normalized


def _rows(value: Any, *, name: str) -> list[dict[str, Any]]:
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes, bytearray)):
        raise ValueError(f"{name} must be a list of rows")
    result: list[dict[str, Any]] = []
    identifiers: set[str] = set()
    for index, raw in enumerate(value):
        if not isinstance(raw, Mapping):
            raise ValueError(f"{name}[{index}] must be an object")
        unknown = set(raw).difference(_ROW_FIELDS | _OPTIONAL_ROW_FIELDS)
        if unknown:
            raise ValueError(f"unknown {name}[{index}] fields: {', '.join(sorted(unknown))}")
        missing = _ROW_FIELDS.difference(raw)
        if missing:
            raise ValueError(f"{name}[{index}] missing fields: {', '.join(sorted(missing))}")
        measurement_id = _text(raw["measurement_id"], name=f"{name}[{index}].measurement_id")
        if measurement_id in identifiers:
            raise ValueError(f"duplicate measurement_id: {measurement_id}")
        identifiers.add(measurement_id)
        time_s = _number(raw["time_s"], name=f"{name}[{index}].time_s")
        available = raw["available_s"]
        if available is not None:
            available = _number(available, name=f"{name}[{index}].available_s")
            if available < time_s:
                raise ValueError("Availability precedes observation")
        residual = _number(raw["residual"], name=f"{name}[{index}].residual")
        sigma = _number(raw["sigma"], name=f"{name}[{index}].sigma")
        if sigma <= 0.0:
            raise ValueError(f"{name}[{index}].sigma must be positive")
        row = {
            "time_s": time_s,
            "available_s": available,
            "source": _text(raw["source"], name=f"{name}[{index}].source"),
            "group": _text(raw["group"], name=f"{name}[{index}].group"),
            "measurement_id": measurement_id,
            "residual": residual,
            "sigma": sigma,
        }
        for field in _OPTIONAL_ROW_FIELDS:
            if field in raw:
                if field == "decision_epoch_s":
                    if raw[field] is not None:
                        row[field] = _number(raw[field], name=f"{name}[{index}].{field}")
                else:
                    row[field] = _copy_json(raw[field], name=f"{name}[{index}].{field}")
        result.append(row)
    return result


def _cutoff(request: Mapping[str, Any]) -> float:
    if "cutoff_s" not in request:
        raise ValueError("cutoff_s is required")
    return _number(request["cutoff_s"], name="cutoff_s")


def _eligible(rows: Sequence[Mapping[str, Any]], cutoff_s: float) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    eligible: list[dict[str, Any]] = []
    withheld: list[dict[str, Any]] = []
    for row in rows:
        reason = None
        if row["time_s"] > cutoff_s:
            reason = "observation_after_cutoff"
        elif row["available_s"] is None:
            reason = "availability_unknown"
        elif row["available_s"] > cutoff_s:
            reason = "not_available_at_cutoff"
        if reason is None:
            entry = dict(row)
            if entry.get("decision_epoch_s", cutoff_s) > cutoff_s:
                entry.pop("decision_epoch_s")
            eligible.append(entry)
        else:
            withheld.append({"measurement_id": row["measurement_id"], "reason": reason})
    eligible.sort(key=lambda row: (row["time_s"], row["measurement_id"]))
    return eligible, withheld


def _coverage(rows: Sequence[Mapping[str, Any]], policy: Mapping[str, Any]) -> dict[str, Any]:
    if not rows:
        return {
            "status": "insufficient",
            "eligible_count": 0,
            "time_span_s": 0.0,
            "covered_duration_s": 0.0,
            "coverage_fraction": 0.0,
            "intervals": [],
            "gaps": [],
            "unobserved_intervals": [],
        }
    max_gap = float(policy["max_gap_s"])
    intervals: list[dict[str, Any]] = []
    gaps: list[dict[str, float]] = []
    start = previous = float(rows[0]["time_s"])
    count = 1
    for row in rows[1:]:
        current = float(row["time_s"])
        delta = current - previous
        if delta > max_gap:
            intervals.append({"start_s": start, "end_s": previous, "sample_count": count})
            gaps.append({"start_s": previous, "end_s": current, "duration_s": delta})
            start = current
            count = 1
        else:
            count += 1
        previous = current
    intervals.append({"start_s": start, "end_s": previous, "sample_count": count})
    span = max(0.0, previous - float(rows[0]["time_s"]))
    covered = sum(max(0.0, item["end_s"] - item["start_s"]) for item in intervals)
    fraction = 1.0 if span == 0.0 else min(1.0, covered / span)
    return {
        "status": "adequate" if fraction >= float(policy["min_coverage_fraction"]) else "insufficient",
        "eligible_count": len(rows),
        "time_span_s": span,
        "covered_duration_s": covered,
        "coverage_fraction": fraction,
        "intervals": intervals,
        "gaps": gaps,
        "unobserved_intervals": [
            {"start_s": gap["start_s"], "end_s": gap["end_s"], "reason": "sampling_gap"} for gap in gaps
        ],
    }


def _segments(rows: Sequence[Mapping[str, Any]], policy: Mapping[str, Any]) -> list[dict[str, Any]]:
    if not rows:
        return []
    max_gap = float(policy["max_gap_s"])
    groups: list[list[Mapping[str, Any]]] = []
    current: list[Mapping[str, Any]] = []
    previous = None
    for row in rows:
        if previous is not None and row["time_s"] - previous > max_gap:
            groups.append(current)
            current = []
        current.append(row)
        previous = row["time_s"]
    if current:
        groups.append(current)
    result = []
    for index, segment in enumerate(groups):
        times = [float(row["time_s"]) for row in segment]
        values = [float(row["residual"]) for row in segment]
        mean_t = sum(times) / len(times)
        mean_v = sum(values) / len(values)
        denominator = sum((time - mean_t) ** 2 for time in times)
        slope = (
            None
            if denominator == 0.0
            else sum((time - mean_t) * (value - mean_v) for time, value in zip(times, values)) / denominator
        )
        intercept = None if slope is None else mean_v - slope * mean_t
        fitted = [mean_v] * len(values) if slope is None else [intercept + slope * time for time in times]
        errors = [value - estimate for value, estimate in zip(values, fitted)]
        rms = math.sqrt(sum(error * error for error in errors) / len(errors))
        result.append(
            {
                "segment_id": f"segment-{index + 1:04d}",
                "start_s": times[0],
                "end_s": times[-1],
                "sample_count": len(segment),
                "fit": {"slope_per_s": slope, "intercept": intercept},
                "residual_mean": mean_v,
                "residual_rms": rms,
                "sources": sorted({str(row["source"]) for row in segment}),
                "groups": sorted({str(row["group"]) for row in segment}),
            }
        )
    return result


def _phases(segments: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Expose observed contiguous arcs as phases without assigning dynamics."""

    return [
        {
            "phase_id": str(segment["segment_id"]).replace("segment-", "phase-"),
            "start_s": segment["start_s"],
            "end_s": segment["end_s"],
            "status": "observed_arc",
            "boundary_reason": "record_start" if index == 0 else "coverage_gap",
            "evidence": {
                "sample_count": segment["sample_count"],
                "fit": segment["fit"],
                "residual_rms": segment["residual_rms"],
            },
        }
        for index, segment in enumerate(segments)
    ]


def _threshold_rows(rows: Sequence[Mapping[str, Any]], policy: Mapping[str, Any]) -> list[dict[str, Any]]:
    result = []
    for row in rows:
        normalized = float(row["residual"]) / float(row["sigma"])
        limit = max(float(policy["min_change"]), float(policy["threshold_sigma"]) * float(row["sigma"]))
        result.append(
            {
                **dict(row),
                "normalized_residual": normalized,
                "absolute_normalized_residual": abs(normalized),
                "threshold_units": limit,
                "threshold_hit": abs(float(row["residual"])) >= limit,
            }
        )
    return result


def _clusters(rows: Sequence[Mapping[str, Any]], policy: Mapping[str, Any]) -> list[list[dict[str, Any]]]:
    """Group threshold hits by consecutive observation epochs.

    A source can have an ordinary residual at the same epoch as another source
    has a threshold hit.  Bucketing by epoch avoids treating that ordinary
    source as a break in persistence, while still requiring persistence across
    distinct observation times.
    """

    buckets: list[tuple[float, list[dict[str, Any]], list[dict[str, Any]]]] = []
    for row in rows:
        if buckets and row["time_s"] == buckets[-1][0]:
            buckets[-1][1].append(row)
            if row["threshold_hit"]:
                buckets[-1][2].append(row)
        else:
            buckets.append((row["time_s"], [row], [row] if row["threshold_hit"] else []))
    merge_gap = min(float(policy["max_gap_s"]), float(policy["event_merge_gap_s"]))
    result: list[list[dict[str, Any]]] = []
    current: list[dict[str, Any]] = []
    previous_hit_time = None
    for time_s, _all_rows, hits in buckets:
        if not hits:
            if current:
                result.append(current)
                current = []
            previous_hit_time = None
            continue
        if current and (previous_hit_time is None or time_s - previous_hit_time > merge_gap):
            result.append(current)
            current = []
        current.extend(hits)
        previous_hit_time = time_s
    if current:
        result.append(current)
    return result


def _event_bracket(rows: Sequence[Mapping[str, Any]], start_s: float) -> list[float | None]:
    previous = [row["time_s"] for row in rows if row["time_s"] < start_s]
    return [float(previous[-1]) if previous else None, float(start_s)]


def _event_from_cluster(
    cluster: Sequence[Mapping[str, Any]],
    rows: Sequence[Mapping[str, Any]],
    policy: Mapping[str, Any],
    coverage: Mapping[str, Any],
    index: int,
) -> dict[str, Any]:
    times = [float(row["time_s"]) for row in cluster]
    epochs = sorted({time for time in times})
    persistence = len(epochs)
    first_alert_index = min(persistence, int(policy["min_persistence"])) - 1
    # A delayed early row can be overtaken by a complete later window.
    # Count distinct observation epochs and the earliest delivery at each.
    from collections import deque

    arrivals = {}
    for row in cluster:
        t = row["time_s"]
        arrivals[t] = min(arrivals.get(t, math.inf), row["available_s"])
    window = first_alert_index + 1
    maxima = deque()
    first_alert_available = math.inf
    alert_end = first_alert_index
    for i, t in enumerate(epochs):
        while maxima and maxima[0] <= i - window:
            maxima.popleft()
        while maxima and arrivals[epochs[maxima[-1]]] <= arrivals[t]:
            maxima.pop()
        maxima.append(i)
        if i >= window - 1 and arrivals[epochs[maxima[0]]] < first_alert_available:
            first_alert_available = arrivals[epochs[maxima[0]]]
            alert_end = i
    selected = set(epochs[alert_end - window + 1 : alert_end + 1])
    alert_rows = [row for row in cluster if row["time_s"] in selected and row["available_s"] <= first_alert_available]
    explicit_decisions = [row["decision_epoch_s"] for row in alert_rows if "decision_epoch_s" in row]
    peak = max(cluster, key=lambda row: row["absolute_normalized_residual"])
    persistent = persistence >= int(policy["min_persistence"])
    coverage_ok = coverage["status"] == "adequate"
    status = "supported" if persistent and coverage_ok else "abstained"
    reason = None
    if not persistent:
        reason = "insufficient_persistence"
    elif not coverage_ok:
        reason = "insufficient_coverage"
    source_values = sorted({str(row["source"]) for row in cluster})
    group_values = sorted({str(row["group"]) for row in cluster})
    return {
        "event_id": f"event-{index + 1:04d}",
        "status": status,
        "supported": status == "supported",
        "candidate_type": "persistent_departure" if persistent else "point_anomaly",
        "abstention_reason": reason,
        "start_s": times[0],
        "end_s": times[-1],
        "observation_time_s": {"first_s": times[0], "last_s": times[-1]},
        "event_bracket_s": _event_bracket(rows, times[0]),
        "first_alert_s": epochs[alert_end] if persistent else None,
        "first_alert_available_s": first_alert_available if persistent else None,
        "decision_epoch_s": max(explicit_decisions) if persistent and explicit_decisions else None,
        "sample_count": len(cluster),
        "persistence_count": persistence,
        "sources": source_values,
        "groups": group_values,
        "measurement_ids": [str(row["measurement_id"]) for row in cluster],
        "peak": {
            "time_s": float(peak["time_s"]),
            "measurement_id": str(peak["measurement_id"]),
            "residual": float(peak["residual"]),
            "sigma": float(peak["sigma"]),
            "normalized_residual": float(peak["normalized_residual"]),
        },
        "support": {
            "coverage_status": coverage["status"],
            "independent_source_count": len(source_values),
            "independent_group_count": len(group_values),
            # A source is not an independent arc when it shares the same
            # group.  Group count, not source count, is the independence unit.
            "independent_sources_present": len(group_values) > 1,
            "independent_groups_present": len(group_values) > 1,
        },
        "attribution": "unresolved",
        "competing_explanations": [
            "spacecraft_change",
            "station_timing_or_calibration",
            "environmental_variation",
            "navigation_or_estimation",
        ],
    }


def _recurrence(
    events: Sequence[Mapping[str, Any]],
    coverage: Mapping[str, Any],
    policy: Mapping[str, Any],
    *,
    cadence_status: str = "not_provided",
) -> dict[str, Any]:
    supported = [event for event in events if event.get("supported")]
    starts = [float(event["start_s"]) for event in supported]
    intervals = [b - a for a, b in zip(starts, starts[1:])]
    result: dict[str, Any] = {
        "event_count": len(starts),
        "event_times_s": starts,
        "intervals_s": intervals,
        "mean_interval_s": None,
        "dispersion_s": None,
        "coefficient_of_variation": None,
        "status": "no_recurrence",
        "supported": False,
        "cadence_control_match": False,
        "full_period_coverage": False,
        "within_dispersion_tolerance": None,
    }
    if not intervals:
        return result
    mean = sum(intervals) / len(intervals)
    dispersion = math.sqrt(sum((value - mean) ** 2 for value in intervals) / len(intervals))
    result.update(
        {
            "mean_interval_s": mean,
            "dispersion_s": dispersion,
            "coefficient_of_variation": None if mean == 0.0 else dispersion / abs(mean),
        }
    )
    period_start, period_end = starts[0], float(supported[-1]["end_s"])
    result["full_period_coverage"] = any(
        interval["start_s"] <= period_start and interval["end_s"] >= period_end
        for interval in coverage.get("intervals", [])
    )
    coefficient = result["coefficient_of_variation"]
    result["within_dispersion_tolerance"] = coefficient is not None and coefficient <= float(
        policy["recurrence_tolerance_fraction"]
    )
    if len(intervals) < int(policy["recurrence_min_intervals"]):
        result["status"] = "insufficient_cycles"
    elif coverage["status"] != "adequate":
        result["status"] = "insufficient_coverage"
    elif not result["full_period_coverage"]:
        result["status"] = "incomplete_period_coverage"
    elif cadence_status == "not_provided":
        result["status"] = "needs_unchanged_cadence_control"
    elif cadence_status != "no_matching_events":
        result["status"] = "cadence_control_match"
        result["cadence_control_match"] = True
    elif not result["within_dispersion_tolerance"]:
        result["status"] = "high_dispersion"
    else:
        result["status"] = "supported"
        result["supported"] = True
    return result


def _spacecraft(rows, metadata=None):
    """A detector packet has a single timeline and a single coverage record."""
    target = metadata.get("spacecraft_id") if isinstance(metadata, Mapping) else None
    for row in rows:
        label = row.get("spacecraft_id")
        if label is not None:
            if target is not None and label != target:
                raise ValueError("Conflicting spacecraft_id values require separate change timelines")
            target = label
    return target


def _core(rows: Sequence[Mapping[str, Any]], cutoff_s: float, policy: Mapping[str, Any]) -> dict[str, Any]:
    eligible, withheld = _eligible(rows, cutoff_s)
    # Withheld measurements cannot change the target at an earlier cutoff.
    target = _spacecraft(eligible)
    coverage = _coverage(eligible, policy)
    scored = _threshold_rows(eligible, policy)
    clusters = _clusters(scored, policy)
    events = [_event_from_cluster(cluster, scored, policy, coverage, i) for i, cluster in enumerate(clusters)]
    segments = _segments(eligible, policy)
    return {
        "spacecraft_id": target,
        "eligible": eligible,
        "withheld": withheld,
        "coverage": coverage,
        "segments": segments,
        "phases": _phases(segments),
        "events": events,
        "recurrence": _recurrence(events, coverage, policy),
    }


def _overlap(left: Mapping[str, Any], right: Mapping[str, Any], tolerance_s: float = 0.0) -> float:
    start = max(float(left["start_s"]) - tolerance_s, float(right["start_s"]) - tolerance_s)
    end = min(float(left["end_s"]) + tolerance_s, float(right["end_s"]) + tolerance_s)
    return max(0.0, end - start)


def _source_drop(
    rows: Sequence[Mapping[str, Any]],
    primary: Mapping[str, Any],
    cutoff_s: float,
    policy: Mapping[str, Any],
    request_value: Any,
) -> dict[str, Any]:
    if request_value is None:
        return {"status": "not_provided", "dropped_sources": [], "comparisons": []}
    if isinstance(request_value, Mapping):
        request_value = request_value.get("sources", request_value.get("drop_sources"))
    if isinstance(request_value, str):
        dropped = [request_value]
    elif isinstance(request_value, Sequence) and not isinstance(request_value, (bytes, bytearray)):
        dropped = [_text(item, name="source_drop source") for item in request_value]
    else:
        raise ValueError("source_drop must be a source name or list of source names")
    dropped = sorted(set(dropped))
    filtered = [row for row in rows if row["source"] not in dropped]
    comparison = _core(filtered, cutoff_s, policy)
    affected = []
    # A rerun only removes rows. A nearby but unrelated cluster cannot
    # corroborate an event whose threshold hits were all dropped.
    surviving_hits = {
        measurement_id: other["event_id"]
        for other in comparison["events"] if other["supported"]
        for measurement_id in other["measurement_ids"]
    }
    for event in primary["events"]:
        survivors = list(dict.fromkeys(
            surviving_hits[mid] for mid in event["measurement_ids"] if mid in surviving_hits
        ))
        survives = bool(survivors)
        if not survives:
            affected.append(event["event_id"])
        event["source_drop"] = {
            "survives": survives,
            "attribution": "source_independent" if survives else "source_dependent",
            "matching_event_ids": survivors,
        }
        if not survives and event["supported"]:
            event["supported"] = False
            event["status"] = "abstained"
            event["abstention_reason"] = "source_drop"
    status = "source_dependent" if affected else "unchanged"
    return {
        "status": status,
        "dropped_sources": dropped,
        "comparisons": [
            {
                "event_id": event["event_id"],
                "survives": event["event_id"] not in affected,
                "matching_event_ids": event["source_drop"]["matching_event_ids"],
            }
            for event in primary["events"]
        ],
        "remaining_event_count": len(comparison["events"]),
    }


def _cadence_control(
    primary: Mapping[str, Any],
    cutoff_s: float,
    policy: Mapping[str, Any],
    control_value: Any,
) -> dict[str, Any]:
    if control_value is None:
        return {"status": "not_provided", "matching_event_ids": [], "events": []}
    if isinstance(control_value, Mapping):
        if "rows" not in control_value:
            raise ValueError("cadence_control must contain rows")
        control_rows = _rows(control_value["rows"], name="cadence_control.rows")
    else:
        control_rows = _rows(control_value, name="cadence_control")
    control = _core(control_rows, cutoff_s, policy)
    if [r["time_s"] for r in control["eligible"]] != [r["time_s"] for r in primary["eligible"]]:
        raise ValueError("Cadence control must use the same observed epochs and multiplicities")
    tolerance = float(policy["cadence_tolerance_s"])
    matching = []
    for event in primary["events"]:
        matches = [
            other
            for other in control["events"]
            if abs(float(event["start_s"]) - float(other["start_s"])) <= tolerance
            and abs(float(event["end_s"]) - float(other["end_s"])) <= tolerance
        ]
        event["cadence_control_match"] = bool(matches)
        event["cycle_eligible"] = not matches
        if matches:
            matching.append(event["event_id"])
            if event["supported"]:
                event["supported"] = False
                event["status"] = "abstained"
                event["abstention_reason"] = "cadence_control_match"
    status = "matched" if matching else "no_matching_events"
    return {
        "status": status,
        "matching_event_ids": matching,
        "events": control["events"],
        "coverage": control["coverage"],
        "segments": control["segments"],
        "phases": control["phases"],
        "recurrence": control["recurrence"],
    }


def _breakdown(rows: Sequence[Mapping[str, Any]], scored: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    by_source: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    by_group: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for row in rows:
        by_source[str(row["source"])].append(row)
        by_group[str(row["group"])].append(row)
    hits = [row for row in scored if row["threshold_hit"]]
    hit_sources = Counter(str(row["source"]) for row in hits)
    hit_groups = Counter(str(row["group"]) for row in hits)
    return {
        "sources": {
            key: {"eligible_count": len(value), "threshold_hit_count": hit_sources.get(key, 0)}
            for key, value in sorted(by_source.items())
        },
        "groups": {
            key: {"eligible_count": len(value), "threshold_hit_count": hit_groups.get(key, 0)}
            for key, value in sorted(by_group.items())
        },
    }


def detect_changes(request: Mapping[str, Any]) -> dict[str, Any]:
    """Detect persistent residual departures from a causal observation packet.

    ``request`` requires ``rows``, ``policy`` and ``cutoff_s``.  Rows are
    normalized using the supplied ``sigma``; no orbit model is evaluated here.
    All threshold values are copied and hashed before any rows are processed,
    making the result replayable and resistant to a later policy mutation.
    """

    if not isinstance(request, Mapping):
        raise ValueError("request must be an object")
    unknown = set(request).difference(_REQUEST_FIELDS)
    if unknown:
        raise ValueError(f"unknown detector request fields: {', '.join(sorted(unknown))}")
    forbidden = _FORBIDDEN_REQUEST_KEYS.intersection(request)
    if forbidden:
        raise ValueError(f"detector request cannot contain truth fields: {', '.join(sorted(forbidden))}")
    if "rows" in request and "measurements" in request:
        raise ValueError("Provide only one collection of residuals")
    raw_rows = request.get("rows", request.get("measurements"))
    if raw_rows is None:
        raise ValueError("rows is required")
    if "policy" not in request:
        raise ValueError("policy is required")
    rows = _rows(raw_rows, name="rows")
    cutoff_s = _cutoff(request)
    policy = _policy(request.get("policy"))
    policy_sha256 = _digest(policy)
    primary = _core(rows, cutoff_s, policy)
    # Controls intentionally run after the primary packet has been frozen;
    # neither control is permitted to alter its threshold or cutoff.
    source_drop = _source_drop(rows, primary, cutoff_s, policy, request.get("source_drop"))
    pre_cadence_recurrence = _recurrence(primary["events"], primary["coverage"], policy)
    cadence = _cadence_control(primary, cutoff_s, policy, request.get("cadence_control"))
    if cadence["status"] == "matched":
        primary["recurrence"] = pre_cadence_recurrence
    else:
        primary["recurrence"] = _recurrence(
            primary["events"],
            primary["coverage"],
            policy,
            cadence_status=cadence["status"],
        )
    if cadence["status"] == "matched":
        primary["recurrence"]["cadence_control_match"] = True
        primary["recurrence"]["supported"] = False
        primary["recurrence"]["status"] = "cadence_control_match"
    elif primary["recurrence"]["status"] == "supported":
        primary["recurrence"]["status"] = "supported"
    input_summary = {
        "row_count": len(rows),
        "eligible_count": len(primary["eligible"]),
        "withheld_count": len(primary["withheld"]),
        "withheld_reasons": dict(Counter(item["reason"] for item in primary["withheld"])),
    }
    metadata = request.get("metadata", request.get("metadata_breakdown", {}))
    metadata = _copy_json(metadata, name="metadata")
    target = _spacecraft([primary], metadata)
    result = {
        "schema": SCHEMA,
        "status": "abstain"
        if not primary["eligible"]
        else "ok"
        if primary["coverage"]["status"] == "adequate"
        else "partial",
        "cutoff_s": cutoff_s,
        "policy_frozen": True,
        "policy": policy,
        "policy_sha256": policy_sha256,
        "input": input_summary,
        "coverage": primary["coverage"],
        "segments": primary["segments"],
        "phases": primary["phases"],
        "phase_count": len(primary["phases"]),
        "metadata": metadata,
        "metadata_breakdown": _breakdown(primary["eligible"], _threshold_rows(primary["eligible"], policy)),
        "events": primary["events"],
        "event_count": len(primary["events"]),
        "supported_event_count": sum(bool(event["supported"]) for event in primary["events"]),
        "abstained_event_count": sum(not bool(event["supported"]) for event in primary["events"]),
        "recurrence": primary["recurrence"],
        "source_drop": source_drop,
        "cadence_control": cadence,
        "withheld": primary["withheld"],
        "limitations": [
            "Residual thresholding is not an orbital propagation or intent inference.",
            "Attribution remains unresolved until independent dynamics, station and environmental comparisons are supplied.",
            "Gaps are not interpolated; an event inside an unobserved interval is not inferred.",
            "Cadence controls can disqualify a recurrence claim but cannot establish a cycle by themselves.",
        ],
    }
    if target is not None:
        result["spacecraft_id"] = target
        for event in result["events"]:
            event["spacecraft_id"] = target
    result["result_sha256"] = _digest(result)
    return result


def _intervals(value: Any, *, name: str) -> list[dict[str, Any]]:
    if value is None:
        return []
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes, bytearray)):
        raise ValueError(f"{name} must be a list")
    result = []
    for index, raw in enumerate(value):
        if not isinstance(raw, Mapping):
            raise ValueError(f"{name}[{index}] must be an object")
        if "start_s" not in raw or "end_s" not in raw:
            raise ValueError(f"{name}[{index}] requires start_s and end_s")
        start = _number(raw["start_s"], name=f"{name}[{index}].start_s")
        end = _number(raw["end_s"], name=f"{name}[{index}].end_s")
        if end < start:
            raise ValueError(f"{name}[{index}] end_s must not precede start_s")
        result.append({"start_s": start, "end_s": end, **({"id": str(raw["id"])} if "id" in raw else {})})
    return result


def _union_intervals(intervals: Sequence[Mapping[str, Any]]) -> list[dict[str, float]]:
    """Return a disjoint interval union for coverage-rate denominators."""

    ordered = sorted((float(item["start_s"]), float(item["end_s"])) for item in intervals)
    merged: list[list[float]] = []
    for start, end in ordered:
        if not merged or start > merged[-1][1]:
            merged.append([start, end])
        else:
            merged[-1][1] = max(merged[-1][1], end)
    return [{"start_s": start, "end_s": end} for start, end in merged]


def _truth_windows(value: Any) -> list[dict[str, Any]]:
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes, bytearray)):
        raise ValueError("truth_windows must be a list")
    result = []
    identifiers: set[str] = set()
    for index, raw in enumerate(value):
        if not isinstance(raw, Mapping):
            raise ValueError(f"truth_windows[{index}] must be an object")
        if "start_s" not in raw or "end_s" not in raw:
            raise ValueError(f"truth_windows[{index}] requires start_s and end_s")
        identifier = str(raw.get("window_id", raw.get("id", f"truth-{index + 1:04d}")))
        if identifier in identifiers:
            raise ValueError(f"duplicate truth window id: {identifier}")
        identifiers.add(identifier)
        start = _number(raw["start_s"], name=f"truth_windows[{index}].start_s")
        end = _number(raw["end_s"], name=f"truth_windows[{index}].end_s")
        if end < start:
            raise ValueError(f"truth_windows[{index}] end_s must not precede start_s")
        observable = raw.get("observable", True)
        if not isinstance(observable, bool):
            raise ValueError(f"truth_windows[{index}].observable must be boolean")
        result.append(
            {
                "window_id": identifier,
                "spacecraft_id": raw.get("spacecraft_id"),
                "start_s": start,
                "end_s": end,
                "observable": observable,
            }
        )
    return result


def _detected_events(value: Any) -> list[dict[str, Any]]:
    if isinstance(value, Mapping):
        if "events" not in value:
            raise ValueError("detected packet must contain events")
        value = value["events"]
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes, bytearray)):
        raise ValueError("detected must be an event list or detector packet")
    result = []
    identifiers: set[str] = set()
    for index, raw in enumerate(value):
        if not isinstance(raw, Mapping):
            raise ValueError(f"detected[{index}] must be an object")
        if "start_s" not in raw or "end_s" not in raw:
            raise ValueError(f"detected[{index}] requires start_s and end_s")
        start = _number(raw["start_s"], name=f"detected[{index}].start_s")
        end = _number(raw["end_s"], name=f"detected[{index}].end_s")
        if end < start:
            raise ValueError(f"detected[{index}] end_s must not precede start_s")
        alert = raw.get("first_alert_available_s", raw.get("first_alert_s"))
        if "supported" in raw and type(raw["supported"]) is not bool:
            raise ValueError("Expected boolean support flag")
        event_id = str(raw.get("event_id", f"event-{index + 1:04d}"))
        if event_id in identifiers:
            raise ValueError(f"duplicate detected event id: {event_id}")
        identifiers.add(event_id)
        result.append(
            {
                "event_id": event_id,
                "spacecraft_id": raw.get("spacecraft_id"),
                "start_s": start,
                "end_s": end,
                "first_alert_s": None if alert is None else _number(alert, name="first_alert_s"),
                "supported": bool(raw.get("supported", raw.get("status") == "supported")),
            }
        )
    return result


def _observed_intervals(request: Mapping[str, Any], detected: Any) -> list[dict[str, Any]] | None:
    if "observed_intervals" in request:
        return _union_intervals(_intervals(request["observed_intervals"], name="observed_intervals"))
    if isinstance(detected, Mapping):
        coverage = detected.get("coverage", {})
        if isinstance(coverage, Mapping):
            return _union_intervals(_intervals(coverage.get("intervals", []), name="detected.coverage.intervals"))
    return None


def _intersects(left, right):
    return max(left["start_s"], right["start_s"]) <= min(left["end_s"], right["end_s"])


def _observable(window: Mapping[str, Any], observed: Sequence[Mapping[str, Any]] | None) -> bool:
    if not window["observable"]:
        return False
    # A bare event list may carry evaluator visibility labels alone.
    # An explicit empty coverage record means nothing was observed.
    if observed is None:
        return True
    # _observed_intervals returns a sorted disjoint union. The first interval
    # ending at or after the window starts is the only one we need to check:
    # if it starts too late, so does every subsequent interval.
    index = bisect_left(observed, window["start_s"], key=lambda item: item["end_s"])
    return index < len(observed) and _intersects(window, observed[index])


def _maximum_cardinality_matches(
    events: Sequence[Mapping[str, Any]],
    windows: Sequence[Mapping[str, Any]],
    tolerance: float,
) -> list[tuple[Mapping[str, Any], Mapping[str, Any], float]]:
    """Return a maximum-cardinality matching, then prefer larger overlap.

    SciPy's assignment implementation is used when available, with dummy rows
    and columns so unmatched observations are legal.  The small deterministic
    augmenting-path fallback has the same cardinality guarantee for minimal
    installations; its adjacency is ordered by overlap for a stable tie break.
    """

    candidates: dict[tuple[int, int], tuple[float, float]] = {}
    for event_index, event in enumerate(events):
        for window_index, window in enumerate(windows):
            if event.get("spacecraft_id") is not None and window.get("spacecraft_id") is not None:
                if event["spacecraft_id"] != window["spacecraft_id"]:
                    continue
            overlap = _overlap(event, window)
            centers = abs((event["start_s"] + event["end_s"]) / 2.0 - (window["start_s"] + window["end_s"]) / 2.0)
            if _intersects(event, window) or centers <= tolerance:
                candidates[(event_index, window_index)] = (overlap, centers)
    if not candidates:
        return []
    matches: list[tuple[int, int]] = []
    try:
        from scipy.optimize import linear_sum_assignment  # type: ignore
    except ImportError:
        linear_sum_assignment = None
    # If every edge shares an endpoint, only one match is possible.
    # Use the exact ordered keys below. A compressed overlap reward can
    # let distance outweigh extra overlap, even on day-long intervals.
    first_event, first_window = next(iter(candidates))
    single_match = all(i == first_event for i, _ in candidates) or all(j == first_window for _, j in candidates)
    if linear_sum_assignment is not None and not single_match:
        import numpy as np

        event_count = len(events)
        window_count = len(windows)
        size = event_count + window_count
        reward = np.zeros((size, size), dtype=float)
        reward[:event_count, :window_count] = -1.0e9
        # Each secondary reward lies in [-1, 1]. The smallest sufficient
        # cardinality bonus preserves ordinary second-scale timing differences
        # that round away when added to a fixed billion-point bonus.
        bonus = 2.0 * min(event_count, window_count) + 1.0
        for (event_index, window_index), (overlap, centers) in candidates.items():
            bounded_overlap = overlap / (1.0 + abs(overlap))
            reward[event_index, window_index] = bonus + bounded_overlap - min(1.0, centers * 1.0e-12)
        row_indices, column_indices = linear_sum_assignment(-reward)
        for row_index, column_index in zip(row_indices, column_indices):
            if row_index < event_count and column_index < window_count and (row_index, column_index) in candidates:
                matches.append((row_index, column_index))
    else:
        adjacency: dict[int, list[int]] = defaultdict(list)
        for (event_index, window_index), (_candidate_overlap, _candidate_centers) in candidates.items():
            adjacency[event_index].append(window_index)
        for event_index in adjacency:
            adjacency[event_index].sort(
                key=lambda window_index: (
                    -candidates[(event_index, window_index)][0],
                    candidates[(event_index, window_index)][1],
                    str(windows[window_index].get("window_id", window_index)),
                )
            )
        window_to_event: dict[int, int] = {}

        def augment(event_index: int, visited: set[int]) -> bool:
            for window_index in adjacency[event_index]:
                if window_index in visited:
                    continue
                visited.add(window_index)
                previous = window_to_event.get(window_index)
                if previous is None or augment(previous, visited):
                    window_to_event[window_index] = event_index
                    return True
            return False

        def best_edge(event_index):
            overlap, distance = candidates[event_index, adjacency[event_index][0]]
            return -overlap, distance, events[event_index]["event_id"]

        for event_index in sorted(adjacency, key=best_edge):
            augment(event_index, set())
        matches = [(event_index, window_index) for window_index, event_index in window_to_event.items()]
    return [
        (events[event_index], windows[window_index], candidates[(event_index, window_index)][0])
        for event_index, window_index in sorted(matches)
    ]


def score_changes(request: Mapping[str, Any]) -> dict[str, Any]:
    """Score supported detector events against one-to-one truth windows.

    A truth window that falls outside supplied observed intervals is reported
    separately as ``unobservable`` rather than as a detector miss.  False
    events are normalized by observed spacecraft-days, never by requested
    duration.
    """

    if not isinstance(request, Mapping):
        raise ValueError("request must be an object")
    unknown = set(request).difference(_SCORE_REQUEST_FIELDS)
    if unknown:
        raise ValueError(f"unknown scoring request fields: {', '.join(sorted(unknown))}")
    if "detected" not in request:
        raise ValueError("detected is required")
    if "truth_windows" not in request:
        raise ValueError("truth_windows is required")
    if type(request.get("include_abstained", False)) is not bool:
        raise ValueError("include_abstained must be boolean")
    detected_input = request["detected"]
    all_events = _detected_events(detected_input)
    detected = [event for event in all_events if event["supported"] or bool(request.get("include_abstained", False))]
    truth = _truth_windows(request["truth_windows"])
    if isinstance(detected_input, Mapping):
        # Detector coverage is specific to the spacecraft that was observed.
        _spacecraft([detected_input, *all_events, *truth], detected_input.get("metadata"))
    elif any(item["spacecraft_id"] is None for item in (*detected, *truth)):
        # An unlabeled item is ambiguous when a list spans several targets.
        _spacecraft([*detected, *truth])
    observed = _observed_intervals(request, detected_input)
    tolerance = _number(request.get("match_tolerance_s", 0.0), name="match_tolerance_s")
    if tolerance < 0.0:
        raise ValueError("match_tolerance_s must be non-negative")
    observable_truth = []
    unobservable = []
    for window in truth:
        if _observable(window, observed):
            observable_truth.append(window)
        else:
            unobservable.append(window)
    matched_pairs = _maximum_cardinality_matches(detected, observable_truth, tolerance)
    used_events = {event["event_id"] for event, _window, _overlap_s in matched_pairs}
    used_truth = {window["window_id"] for _event, window, _overlap_s in matched_pairs}
    matches = []
    for event, window, overlap in matched_pairs:
        alert = event["first_alert_s"]
        matches.append(
            {
                "event_id": event["event_id"],
                "truth_window_id": window["window_id"],
                "overlap_s": overlap,
                "first_alert_error_s": None if alert is None else alert - window["start_s"],
            }
        )
    missed = [window for window in observable_truth if window["window_id"] not in used_truth]
    false_events = [event for event in detected if event["event_id"] not in used_events]
    if "observed_spacecraft_days" in request:
        spacecraft_days = _number(request["observed_spacecraft_days"], name="observed_spacecraft_days")
        if spacecraft_days < 0.0:
            raise ValueError("observed_spacecraft_days must be non-negative")
        day_s = _number(request.get("spacecraft_day_s", 86400.0), name="spacecraft_day_s")
        if day_s <= 0.0:
            raise ValueError("spacecraft_day_s must be positive")
        observed_duration = spacecraft_days * day_s
    else:
        observed_duration = sum(max(0.0, interval["end_s"] - interval["start_s"]) for interval in (observed or []))
        day_s = _number(request.get("spacecraft_day_s", 86400.0), name="spacecraft_day_s")
        if day_s <= 0.0:
            raise ValueError("spacecraft_day_s must be positive")
        spacecraft_days = observed_duration / day_s if observed_duration else 0.0
    fp_rate = None if spacecraft_days == 0.0 else len(false_events) / spacecraft_days
    errors = [item["first_alert_error_s"] for item in matches if item["first_alert_error_s"] is not None]
    result = {
        "schema": SCORE_SCHEMA,
        "matches": matches,
        "false_events": [
            {"event_id": event["event_id"], "start_s": event["start_s"], "end_s": event["end_s"]}
            for event in false_events
        ],
        "missed_windows": [
            {"window_id": window["window_id"], "start_s": window["start_s"], "end_s": window["end_s"]}
            for window in missed
        ],
        "unobservable_windows": [
            {"window_id": window["window_id"], "start_s": window["start_s"], "end_s": window["end_s"]}
            for window in unobservable
        ],
        "metrics": {
            "true_positives": len(matches),
            "false_positives": len(false_events),
            "observable_misses": len(missed),
            "unobservable_truth": len(unobservable),
            "first_alert_error_s": errors,
            "false_events_per_observed_spacecraft_day": fp_rate,
            "observed_duration_s": observed_duration,
            "observed_spacecraft_days": spacecraft_days,
        },
        "matching": {"one_to_one": True, "match_tolerance_s": tolerance},
    }
    result["result_sha256"] = _digest(result)
    return result


__all__ = ["SCHEMA", "SCORE_SCHEMA", "detect_changes", "score_changes"]
