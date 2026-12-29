"""Exact rolling-window scoring for a fleet of imaging opportunities.

The optimizer consumes evidence that has already been derived from complete
trajectories.  This module is intentionally independent of an orbit
propagator and of the review-store schema.  A member is a small, immutable
mapping containing its run bounds and per-cell qualified or unknown
completion events.  The scorer turns those events into the interval of
rolling-window starts that they can satisfy, then evaluates the continuous
window domain exactly.  No stepped-window approximation is used.

Two aggregation selectors are supported.  ``same_cells`` asks for a fixed
set of cells that meets every window.  ``every_window`` permits the cells to
change from window to window and asks for the required weighted fraction in
each window.  Unknown evidence is retained as a trivalent bound.  A known
qualifying event proves a window, while an unknown opportunity can only move a
cell from the lower to the upper bound.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from functools import reduce
from typing import Any

from sim.analysis.healpix import wgs84_points_to_healpix_nested
from sim.numeric_backend import DEFAULT_RUST, normalize_numeric_backend

FLEET_SCORE_CONTRACT = "oel.imaging.optimization-score.v1"
_TIME_EPS = 0.0
_GEOMETRY_EPS = 1.0e-12
_EPOCH_TOLERANCE_DAYS = 1.0e-12


class FleetScoreError(ValueError):
    """Raised when fleet evidence is malformed or internally inconsistent."""


def _finite(value: Any, name: str) -> float:
    if isinstance(value, bool):
        raise FleetScoreError(f"{name} must be finite.")
    try:
        result = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise FleetScoreError(f"{name} must be finite.") from exc
    if not math.isfinite(result):
        raise FleetScoreError(f"{name} must be finite.")
    return result


def _text(value: Any, name: str) -> str:
    result = str(value or "").strip()
    if not result:
        raise FleetScoreError(f"{name} must be a non-empty string.")
    return result


def _mapping(value: Any, name: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise FleetScoreError(f"{name} must be a mapping.")
    return value


def _sequence(value: Any, name: str) -> Sequence[Any]:
    if isinstance(value, (str, bytes, bytearray)) or not isinstance(value, Sequence):
        raise FleetScoreError(f"{name} must be a sequence.")
    return value


def _jsonish(value: Any, name: str) -> Any:
    """Make a stable, shallow JSON-compatible evidence copy."""

    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise FleetScoreError(f"{name} contains a non-finite value.")
        return value
    if isinstance(value, Mapping):
        return {str(key): _jsonish(item, f"{name}.{key}") for key, item in value.items()}
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
        return [_jsonish(item, name) for item in value]
    raise FleetScoreError(f"{name} must contain JSON-compatible values.")


def _span(raw: Any, name: str) -> dict[str, Any]:
    item = _mapping(raw, name)
    start = _finite(item.get("start_s"), f"{name}.start_s")
    end = _finite(item.get("end_s"), f"{name}.end_s")
    if end < start - _TIME_EPS:
        raise FleetScoreError(f"{name}.end_s must be greater than or equal to start_s.")
    # Preserve witness and provenance fields while keeping output deterministic.
    result = {str(key): _jsonish(value, f"{name}.{key}") for key, value in item.items()}
    result["start_s"] = start
    result["end_s"] = end
    if "completion_s" in item and item.get("completion_s") is not None:
        completion = _finite(item.get("completion_s"), f"{name}.completion_s")
        if completion < start - _TIME_EPS or completion > end + _TIME_EPS:
            raise FleetScoreError(f"{name}.completion_s must lie within its start_s/end_s range.")
        result["completion_s"] = completion
    return result


def _normalise_member(raw: Any, index: int) -> dict[str, Any]:
    item = _mapping(raw, f"members[{index}]")
    member_id = _text(item.get("member_id", item.get("id")), f"members[{index}].member_id")
    epoch = _finite(item.get("epoch"), f"members[{index}].epoch")
    start = _finite(item.get("start_s"), f"members[{index}].start_s")
    end = _finite(item.get("end_s"), f"members[{index}].end_s")
    if end < start - _TIME_EPS:
        raise FleetScoreError(f"members[{index}].end_s must be greater than or equal to start_s.")
    semantics = str(item.get("semantics", "independent_opportunity") or "").strip().lower()
    if semantics not in {"independent_opportunity", "recorded", "simulated", "schedule"}:
        raise FleetScoreError(
            "member semantics must be 'independent_opportunity' or 'recorded' (simulated/schedule are aliases)."
        )
    gate = _mapping(item.get("gate", {}), f"members[{index}].gate")
    grid = _mapping(item.get("grid", {}), f"members[{index}].grid")
    raw_cells = _sequence(item.get("cells", ()), f"members[{index}].cells")
    cells: dict[str, dict[str, Any]] = {}
    for cell_index, raw_cell in enumerate(raw_cells):
        cell = _mapping(raw_cell, f"members[{index}].cells[{cell_index}]")
        cell_id = _text(cell.get("id", cell.get("cell_id")), f"members[{index}].cells[{cell_index}].id")
        if cell_id in cells:
            raise FleetScoreError(f"member {member_id!r} repeats cell {cell_id!r}.")
        latitude = None if cell.get("latitude_deg") is None else _finite(cell.get("latitude_deg"), f"cell {cell_id}.latitude_deg")
        longitude = None if cell.get("longitude_deg") is None else _finite(cell.get("longitude_deg"), f"cell {cell_id}.longitude_deg")
        if latitude is not None and not -90.0 - _GEOMETRY_EPS <= latitude <= 90.0 + _GEOMETRY_EPS:
            raise FleetScoreError(f"cell {cell_id!r} latitude is outside [-90, 90].")
        if longitude is not None and not -180.0 - _GEOMETRY_EPS <= longitude <= 180.0 + _GEOMETRY_EPS:
            raise FleetScoreError(f"cell {cell_id!r} longitude is outside [-180, 180].")
        weight = _finite(cell.get("weight", 1.0), f"cell {cell_id}.weight")
        if weight < 0.0:
            raise FleetScoreError(f"cell {cell_id!r} weight must be nonnegative.")
        raw_qualified = list(_sequence(cell.get("qualified", ()), f"cell {cell_id}.qualified"))
        # Native products carry an explicit completion-event ledger.  A
        # merged support interval marked ``completion_event=False`` is useful
        # provenance, but it cannot prove a collection completion.  Preserve
        # it as unknown evidence so it can move the optimistic bound without
        # moving the verified lower bound.  Compact hand-built fixtures that
        # omit the flag retain their historical explicit-event interpretation.
        if not raw_qualified and cell.get("completion_events"):
            raw_qualified = list(_sequence(cell.get("completion_events"), f"cell {cell_id}.completion_events"))
        qualified_values: list[dict[str, Any]] = []
        support_unknown: list[dict[str, Any]] = []
        for span_index, value in enumerate(raw_qualified):
            parsed = _span(value, f"member {member_id!r} cell {cell_id!r}.qualified[{span_index}]")
            incomplete_status = str(value.get("status", "")).strip().lower() in {
                "unknown", "incomplete", "incomplete_history", "source_gap", "history_gap", "unavailable",
            }
            if value.get("completion_event") is False or incomplete_status or bool(value.get("start_censored", False) or value.get("end_censored", False)):
                parsed.setdefault("reason", "support_without_verified_completion")
                support_unknown.append(parsed)
            else:
                qualified_values.append(parsed)
        support_values = _sequence(cell.get("continuous_support", ()), f"cell {cell_id}.continuous_support")
        for span_index, value in enumerate(support_values):
            parsed = _span(value, f"member {member_id!r} cell {cell_id!r}.continuous_support[{span_index}]")
            parsed.setdefault("reason", "support_without_verified_completion")
            support_unknown.append(parsed)
        unknown_values = [
            _span(value, f"member {member_id!r} cell {cell_id!r}.unknown[{span_index}]")
            for span_index, value in enumerate(_sequence(cell.get("unknown", ()), f"cell {cell_id}.unknown"))
        ]
        cells[cell_id] = {
            "id": cell_id,
            "cell_index": cell.get("cell_index"),
            "latitude_deg": latitude,
            "longitude_deg": longitude,
            "weight": weight,
            "qualified": tuple(qualified_values),
            "unknown": tuple([*unknown_values, *support_unknown]),
        }
    return {
        "member_id": member_id,
        "epoch": epoch,
        "start_s": start,
        "end_s": end,
        "semantics": semantics,
        "gate": _jsonish(gate, f"members[{index}].gate"),
        "grid": _jsonish(grid, f"members[{index}].grid"),
        "cells": cells,
    }


def _close(left: float, right: float) -> bool:
    return abs(left - right) <= _GEOMETRY_EPS * max(1.0, abs(left), abs(right))


def _merge_intervals(intervals: Sequence[tuple[float, float]]) -> list[tuple[float, float]]:
    ordered = sorted((left, right) for left, right in intervals if right >= left - _TIME_EPS)
    if not ordered:
        return []
    merged: list[list[float]] = [[ordered[0][0], ordered[0][1]]]
    for left, right in ordered[1:]:
        if left <= merged[-1][1] + _TIME_EPS:
            merged[-1][1] = max(merged[-1][1], right)
        else:
            merged.append([left, right])
    return [(left, right) for left, right in merged]


def _cell_coverage(
    members: Sequence[dict[str, Any]],
    cell_id: str,
    *,
    window_s: float,
    domain_start: float,
    domain_end: float,
    union_start: float,
    union_end: float,
) -> dict[str, Any]:
    known: list[tuple[float, float]] = []
    possible: list[tuple[float, float]] = []
    known_witnesses: list[dict[str, Any]] = []
    unknown_witnesses: list[dict[str, Any]] = []
    for member in members:
        cell = member["cells"].get(cell_id)
        if cell is None:
            # A missing cell row is a missing observation, not a negative
            # observation.  Preserve it as an unknown run edge.
            possible.append((domain_start, domain_end))
            unknown_witnesses.append(
                {"member_id": member["member_id"], "reason": "cell_missing_from_member", "start_s": union_start, "end_s": union_end}
            )
            continue
        for event in cell["qualified"]:
            start = float(event["start_s"])
            end = float(event.get("completion_s", event["end_s"]))
            support_end = float(event["end_s"])
            censored = bool(event.get("start_censored", False) or event.get("end_censored", False))
            if censored or start < member["start_s"] - _TIME_EPS or support_end > member["end_s"] + _TIME_EPS:
                continue
            left = max(domain_start, end - window_s)
            right = min(domain_end, end)
            if right >= left - _TIME_EPS:
                known.append((left, right))
                witness = dict(event)
                witness.update({"member_id": member["member_id"], "completion_s": end})
                known_witnesses.append(witness)
        for event in cell["unknown"]:
            start = float(event["start_s"])
            end = float(event["end_s"])
            left = max(domain_start, start - window_s)
            right = min(domain_end, end)
            if right >= left - _TIME_EPS:
                possible.append((left, right))
                witness = dict(event)
                witness.update({"member_id": member["member_id"]})
                unknown_witnesses.append(witness)
        # Run portions outside this member's recorded history are explicitly
        # unknown.  Another member's known event can still resolve them.
        if member["start_s"] > union_start + _TIME_EPS:
            left = max(domain_start, union_start)
            right = min(domain_end, member["start_s"])
            if right >= left - _TIME_EPS:
                possible.append((left, right))
                unknown_witnesses.append(
                    {"member_id": member["member_id"], "reason": "leading_run_edge", "start_s": union_start, "end_s": member["start_s"]}
                )
        if member["end_s"] < union_end - _TIME_EPS:
            left = max(domain_start, member["end_s"] - window_s)
            right = min(domain_end, union_end - window_s)
            if right >= left - _TIME_EPS:
                possible.append((left, right))
                unknown_witnesses.append(
                    {"member_id": member["member_id"], "reason": "trailing_run_edge", "start_s": member["end_s"], "end_s": union_end}
                )
    known_union = _merge_intervals(known)
    possible_union = _merge_intervals(known + possible)
    return {
        "known": known_union,
        "possible": possible_union,
        "known_witnesses": sorted(known_witnesses, key=lambda item: (float(item.get("completion_s", item.get("end_s", 0.0))), str(item.get("member_id", "")))),
        "unknown_witnesses": sorted(unknown_witnesses, key=lambda item: (float(item.get("start_s", 0.0)), str(item.get("member_id", "")))),
    }


def _covers(intervals: Sequence[tuple[float, float]], start: float, end: float) -> bool:
    if end < start - _TIME_EPS:
        return False
    merged = _merge_intervals(intervals)
    return bool(merged) and merged[0][0] <= start + _TIME_EPS and merged[-1][1] >= end - _TIME_EPS and all(
        right + _TIME_EPS >= left for (_, right), (left, _) in zip(merged, merged[1:])
    )


def _contains(intervals: Sequence[tuple[float, float]], point: float) -> bool:
    return any(left - _TIME_EPS <= point <= right + _TIME_EPS for left, right in intervals)


def _integer_weights(values: Sequence[float]) -> tuple[tuple[int, ...], int]:
    """Represent finite binary floating weights as one exact integer scale."""

    if not values:
        raise FleetScoreError("at least one cell weight is required")
    if all(value > 0.0 and value == values[0] for value in values):
        count = len(values)
        return (tuple(1 for _ in values), count)
    ratios = [float(value).as_integer_ratio() for value in values]
    common_denominator = max(denominator for _, denominator in ratios)
    integers = [numerator * (common_denominator // denominator) for numerator, denominator in ratios]
    divisor = reduce(math.gcd, (abs(value) for value in integers if value), 0)
    if divisor > 1:
        integers = [value // divisor for value in integers]
    total = sum(integers)
    if total <= 0:
        raise FleetScoreError("scoring cell weights must have a positive total.")
    return tuple(integers), total


def _ratio_float(numerator: int, denominator: int) -> float:
    return float(numerator) / float(denominator)


def _status_exact(lower_num: int, upper_num: int, denominator: int, required: float) -> str:
    required_num, required_den = required.as_integer_ratio()
    if lower_num * required_den >= required_num * denominator:
        return "pass"
    if upper_num * required_den < required_num * denominator:
        return "fail"
    return "unresolved"


def status_for_area_ratio(area_ratio: Sequence[int], required_fraction: float) -> str:
    """Classify an exact ``[lower, upper, total]`` area ratio.

    The integer triple is the authoritative score representation.  Callers
    can therefore reclassify a cached score after a user changes the service
    threshold without relying on rounded display fractions.
    """

    values = _sequence(area_ratio, "area_ratio")
    if len(values) != 3 or any(isinstance(value, bool) or not isinstance(value, int) for value in values):
        raise FleetScoreError("area_ratio must be three integer values.")
    lower, upper, total = (int(value) for value in values)
    if total <= 0 or lower < 0 or upper < lower or upper > total:
        raise FleetScoreError("area_ratio must satisfy 0 <= lower <= upper <= total with positive total.")
    required = _validate_fraction(required_fraction)
    return _status_exact(lower, upper, total, required)


def _weighted_sweep(
    coverage: Mapping[str, Mapping[str, Any]],
    cells: Mapping[str, Mapping[str, Any]],
    selected_ids: Sequence[str],
    *,
    domain_start: float,
    domain_end: float,
    numeric_backend: str = DEFAULT_RUST,
) -> tuple[int, int, int, list[dict[str, Any]], list[dict[str, Any]]]:
    """Sweep weighted coverage at exact interval endpoints.

    Each interval contributes two endpoint events.  The sweep evaluates both
    closed endpoints and the open segment immediately following each
    endpoint, so inclusive completion semantics are preserved without making
    a cell-by-window matrix.
    """

    weights, total = _integer_weights(tuple(float(cells[cell_id]["weight"]) for cell_id in selected_ids))
    backend = normalize_numeric_backend(numeric_backend)
    weight_by_cell = dict(zip(selected_ids, weights))
    known_events: dict[float, list[int]] = {}
    possible_events: dict[float, list[int]] = {}
    boundaries = {domain_start, domain_end}
    for cell_id in selected_ids:
        weight = weight_by_cell[cell_id]
        for key, target in (("known", known_events), ("possible", possible_events)):
            # Coverage ledgers are normally already normalized by
            # ``_cell_coverage``.  Normalize again at this numeric boundary so
            # callers supplying a hand-built ledger cannot count overlapping
            # possible spans twice for the same cell.
            for left, right in _merge_intervals(coverage[cell_id][key]):
                left = max(domain_start, left)
                right = min(domain_end, right)
                if right < left - _TIME_EPS:
                    continue
                boundaries.update((left, right))
                target.setdefault(left, []).append(weight)
                target.setdefault(right, []).append(-weight)
    ordered = sorted(boundaries)
    current_known = 0
    current_possible = 0
    rows: list[dict[str, Any]] = []
    lower = total
    upper = total
    for index, point in enumerate(ordered):
        # Start events are active at their inclusive left endpoint.  End
        # events are removed only for the open segment after this endpoint.
        start_known = sum(value for value in known_events.get(point, ()) if value > 0)
        end_known = -sum(value for value in known_events.get(point, ()) if value < 0.0)
        start_possible = sum(value for value in possible_events.get(point, ()) if value > 0)
        end_possible = -sum(value for value in possible_events.get(point, ()) if value < 0)
        current_known += start_known
        current_possible += start_possible
        endpoint_lower_num = max(0, min(total, current_known))
        endpoint_upper_num = max(0, min(total, current_possible))
        next_point = ordered[index + 1] if index + 1 < len(ordered) else None
        rows.append(
            {
                "start_s": point,
                "end_s": point,
                "_lower_num": endpoint_lower_num,
                "_upper_num": endpoint_upper_num,
            }
        )
        lower = min(lower, endpoint_lower_num)
        upper = min(upper, endpoint_upper_num)
        current_known -= end_known
        current_possible -= end_possible
        if next_point is not None and next_point > point + _TIME_EPS:
            segment_lower_num = max(0, min(total, current_known))
            segment_upper_num = max(0, min(total, current_possible))
            rows.append(
                {
                    "start_s": point,
                    "end_s": next_point,
                    "_lower_num": segment_lower_num,
                    "_upper_num": segment_upper_num,
                }
            )
            lower = min(lower, segment_lower_num)
            upper = min(upper, segment_upper_num)
    for row in rows:
        row["lower_fraction"] = _ratio_float(row["_lower_num"], total)
        row["upper_fraction"] = _ratio_float(row["_upper_num"], total)
    limiting = [
        {
            "start_s": row["start_s"],
            "end_s": row["end_s"],
            "lower_fraction": row["lower_fraction"],
            "upper_fraction": row["upper_fraction"],
            "area_ratio": [row["_lower_num"], row["_upper_num"], total],
        }
        for row in rows
        if row["_lower_num"] == lower or row["_upper_num"] == upper
    ]
    if backend == "rust":
        from importlib import import_module

        native = getattr(import_module("oel_rust_orbit"), "imaging_weighted_sweep", None)
        if native is None:
            raise RuntimeError(
                "Rust imaging kernel imaging_weighted_sweep is unavailable; "
                "install a wheel that includes imaging kernels"
            )
        known_rows = [
            [
                float(value)
                for interval in _merge_intervals(coverage[cell_id]["known"])
                for value in interval
            ]
            for cell_id in selected_ids
        ]
        possible_rows = [
            [
                float(value)
                for interval in _merge_intervals(coverage[cell_id]["possible"])
                for value in interval
            ]
            for cell_id in selected_ids
        ]
        native_values = native(
            [str(value) for value in weights],
            known_rows,
            possible_rows,
            float(domain_start),
            float(domain_end),
        )
        if len(native_values) != 3:
            raise FleetScoreError("Rust weighted sweep returned an unexpected numerator count")
        native_result = tuple(int(value) for value in native_values)
        if native_result != (lower, upper, total):
            raise FleetScoreError(
                "Rust weighted sweep disagreed with the independent interval witness sweep"
            )
        lower, upper, total = native_result
    return lower, upper, total, rows, limiting


def _status(lower: float, upper: float, required: float) -> str:
    if lower + _TIME_EPS >= required:
        return "pass"
    if upper + _TIME_EPS < required:
        return "fail"
    return "unresolved"


def _witness_identifier(event: Mapping[str, Any]) -> str | None:
    """Extract a stable observation identifier from a normalized witness."""

    for key in ("observation_id", "acquisition_id", "witness_id", "id"):
        value = event.get(key)
        if value not in (None, ""):
            return str(value)
    evidence = event.get("evidence")
    if isinstance(evidence, Mapping):
        for key in ("observation_id", "acquisition_id", "witness_id", "id"):
            value = evidence.get(key)
            if value not in (None, ""):
                return str(value)
        nested = evidence.get("evidence")
        if isinstance(nested, Mapping):
            for key in ("observation_id", "acquisition_id", "witness_id", "id"):
                value = nested.get(key)
                if value not in (None, ""):
                    return str(value)
    return None


def _boundary_witness(time_s: float, kind: str) -> dict[str, Any]:
    return {
        "time_s": time_s,
        "completion_s": time_s,
        "member_id": None,
        "observation_id": None,
        "kind": kind,
        "verified": True,
    }


def _event_witness(member_id: str, event: Mapping[str, Any], completion_s: float) -> dict[str, Any]:
    result = {
        "time_s": completion_s,
        "completion_s": completion_s,
        "member_id": member_id,
        "observation_id": _witness_identifier(event),
        "kind": "completion",
        "verified": True,
    }
    if event.get("evidence") is not None:
        result["evidence"] = event["evidence"]
    return result


def _witness_sort_key(witness: Mapping[str, Any]) -> tuple[str, str, str, float]:
    return (
        str(witness.get("member_id") or ""),
        str(witness.get("observation_id") or ""),
        str(witness.get("kind") or ""),
        float(witness.get("time_s", 0.0)),
    )


def _worst_gap(
    members: Sequence[dict[str, Any]],
    cell_id: str,
    *,
    union_start: float,
    union_end: float,
) -> tuple[float, bool, dict[str, Any]]:
    """Return the conservative observed-side revisit gap for one cell.

    Only verified completion times are used.  The run edges are included, so
    a leading or trailing gap is visible.  The boolean identifies cells for
    which unknown evidence prevents this scalar from being an exact physical
    revisit interval.
    """

    times: dict[float, list[dict[str, Any]]] = {}
    unknown_ranges: list[tuple[float, float]] = []
    for member in members:
        if member["start_s"] > union_start + _TIME_EPS or member["end_s"] < union_end - _TIME_EPS:
            if member["start_s"] > union_start:
                unknown_ranges.append((union_start, member["start_s"]))
            if member["end_s"] < union_end:
                unknown_ranges.append((member["end_s"], union_end))
        cell = member["cells"].get(cell_id)
        if cell is None:
            unknown_ranges.append((union_start, union_end))
            continue
        for event in cell["qualified"]:
            start = float(event["start_s"])
            end = float(event.get("completion_s", event["end_s"]))
            support_end = float(event["end_s"])
            if bool(event.get("start_censored", False) or event.get("end_censored", False)):
                unknown_ranges.append((max(union_start, start), min(union_end, support_end)))
                continue
            if start >= member["start_s"] - _TIME_EPS and support_end <= member["end_s"] + _TIME_EPS:
                completion = min(union_end, max(union_start, end))
                times.setdefault(completion, []).append(_event_witness(member["member_id"], event, completion))
            elif start < member["start_s"] or support_end > member["end_s"]:
                unknown_ranges.append((max(union_start, start), min(union_end, support_end)))
        for event in cell["unknown"]:
            unknown_ranges.append((max(union_start, float(event["start_s"])), min(union_end, float(event["end_s"]))))
    points = sorted({union_start, union_end, *times})
    candidates: list[dict[str, Any]] = []
    for left, right in zip(points, points[1:]):
        before = min(times.get(left, ()), key=_witness_sort_key) if times.get(left) else _boundary_witness(left, "run_start" if left == union_start else "gap_start")
        after = min(times.get(right, ()), key=_witness_sort_key) if times.get(right) else _boundary_witness(right, "run_end" if right == union_end else "gap_end")
        unknown_intersects = any(start <= right and end >= left for start, end in unknown_ranges if end >= start)
        candidates.append(
            {
                "start_s": left,
                "end_s": right,
                "duration_s": right - left,
                "before": before,
                "after": after,
                "kind": "observed_side_bound" if unknown_intersects else "verified",
                "unknown_intersects": unknown_intersects,
            }
        )
    if not candidates:
        maximum = {
            "start_s": union_start,
            "end_s": union_end,
            "duration_s": union_end - union_start,
            "before": _boundary_witness(union_start, "run_start"),
            "after": _boundary_witness(union_end, "run_end"),
            "kind": "observed_side_bound" if unknown_ranges else "verified",
            "unknown_intersects": bool(unknown_ranges),
        }
    else:
        maximum = max(
            candidates,
            key=lambda item: (
                item["duration_s"],
                -item["start_s"],
                tuple(reversed(_witness_sort_key(item["before"]))),
                tuple(reversed(_witness_sort_key(item["after"]))),
            ),
        )
    return float(maximum["duration_s"]), bool(maximum["unknown_intersects"]), maximum


def _validate_fraction(value: Any) -> float:
    result = _finite(value, "required_fraction")
    if not 0.0 <= result <= 1.0:
        raise FleetScoreError("required_fraction must be between zero and one.")
    return result


def score_fleet(
    members: Sequence[Mapping[str, Any]],
    *,
    window_s: float,
    required_fraction: float,
    selector: str = "same_cells",
    cell_ids: Sequence[str] | None = None,
    numeric_backend: str = DEFAULT_RUST,
) -> dict[str, Any]:
    """Score a fleet against an exact continuous rolling-window objective.

    The returned ``lower_fraction`` is proven coverage.  ``upper_fraction``
    includes cells that could pass if every unknown interval resolves to a
    qualifying completion.  ``status`` is therefore ``unresolved`` whenever
    those bounds straddle the requested fraction.
    """

    backend = normalize_numeric_backend(numeric_backend)
    raw_members = _sequence(members, "members")
    if not raw_members:
        raise FleetScoreError("members must contain at least one member.")
    normalised = [_normalise_member(item, index) for index, item in enumerate(raw_members)]
    member_ids = [item["member_id"] for item in normalised]
    if len(set(member_ids)) != len(member_ids):
        raise FleetScoreError("member_id values must be unique.")
    epoch = normalised[0]["epoch"]
    if any(abs(item["epoch"] - epoch) > _EPOCH_TOLERANCE_DAYS for item in normalised[1:]):
        raise FleetScoreError("all fleet members must use the same absolute epoch.")
    duration = _finite(window_s, "window_s")
    if duration <= 0.0:
        raise FleetScoreError("window_s must be positive.")
    required = _validate_fraction(required_fraction)
    selected = str(selector or "").strip().lower()
    if selected not in {"same_cells", "every_window"}:
        raise FleetScoreError("selector must be 'same_cells' or 'every_window'.")

    first_cells = normalised[0]["cells"]
    for member in normalised[1:]:
        if member["semantics"] != normalised[0]["semantics"]:
            raise FleetScoreError("fleet members must use the same opportunity semantics.")
        if member["gate"] != normalised[0]["gate"]:
            raise FleetScoreError("fleet members must use the same quality gate.")
        if member["grid"] != normalised[0]["grid"]:
            raise FleetScoreError("grid descriptors must match between fleet members.")
        for cell_id, first in first_cells.items():
            current = member["cells"].get(cell_id)
            if current is None:
                continue
            if not (
                ((current["latitude_deg"] is None and first["latitude_deg"] is None) or (current["latitude_deg"] is not None and first["latitude_deg"] is not None and _close(current["latitude_deg"], first["latitude_deg"])))
                and ((current["longitude_deg"] is None and first["longitude_deg"] is None) or (current["longitude_deg"] is not None and first["longitude_deg"] is not None and _close(current["longitude_deg"], first["longitude_deg"])))
                and current["weight"] == first["weight"]
            ):
                raise FleetScoreError(f"cell {cell_id!r} differs between fleet members.")
        extra = set(member["cells"]) - set(first_cells)
        if extra:
            raise FleetScoreError(f"member {member['member_id']!r} contains cells absent from the first member: {sorted(extra)}")
    if cell_ids is None:
        selected_ids = list(first_cells)
    else:
        selected_ids = [_text(value, "cell_ids entry") for value in _sequence(cell_ids, "cell_ids")]
        if len(set(selected_ids)) != len(selected_ids):
            raise FleetScoreError("cell_ids must be unique.")
        unknown = set(selected_ids) - set(first_cells)
        if unknown:
            raise FleetScoreError(f"cell_ids references unknown cells: {sorted(unknown)}")
    if not selected_ids:
        raise FleetScoreError("at least one scoring cell is required.")
    union_start = min(item["start_s"] for item in normalised)
    union_end = max(item["end_s"] for item in normalised)
    horizon = union_end - union_start
    domain_start = union_start
    domain_end = union_end - duration
    base = {
        "contract": FLEET_SCORE_CONTRACT,
        "selector": selected,
        "window_s": duration,
        "required_fraction": required,
        "epoch": epoch,
        "run_start_s": union_start,
        "run_end_s": union_end,
        "horizon_s": horizon,
        "window_start_domain_s": [domain_start, max(domain_start, domain_end)],
        "run_edges": [
            {"member_id": item["member_id"], "start_s": item["start_s"], "end_s": item["end_s"]}
            for item in normalised
        ],
        "member_ids": member_ids,
        "semantics": normalised[0]["semantics"],
        "gate": normalised[0]["gate"],
        "cell_ids": selected_ids,
        "grid": normalised[0]["grid"],
    }
    if horizon < duration - _TIME_EPS:
        return {
            **base,
            "status": "unresolved",
            "reason": "horizon_shorter_than_window",
            "lower_fraction": 0.0,
            "upper_fraction": 1.0,
            "area_ratio": None,
            "cells": [],
            "windows": [],
            "limiting_witnesses": [],
        }

    cell_results: list[dict[str, Any]] = []
    coverage: dict[str, dict[str, Any]] = {}
    worst_gap_s = 0.0
    worst_gap_cell_id: str | None = None
    worst_gap_unknown = False
    worst_gap_detail: dict[str, Any] | None = None
    for cell_id in selected_ids:
        cell = first_cells[cell_id]
        data = _cell_coverage(
            normalised,
            cell_id,
            window_s=duration,
            domain_start=domain_start,
            domain_end=domain_end,
            union_start=union_start,
            union_end=union_end,
        )
        coverage[cell_id] = data
        lower_pass = _covers(data["known"], domain_start, domain_end)
        upper_pass = _covers(data["possible"], domain_start, domain_end)
        cell_status = "pass" if lower_pass else ("unresolved" if upper_pass else "fail")
        cell_gap_s, cell_gap_unknown, cell_gap_detail = _worst_gap(
            normalised,
            cell_id,
            union_start=union_start,
            union_end=union_end,
        )
        if cell_gap_s > worst_gap_s + _TIME_EPS or (
            _close(cell_gap_s, worst_gap_s)
            and (worst_gap_cell_id is None or cell_id < worst_gap_cell_id)
        ):
            worst_gap_s = cell_gap_s
            worst_gap_cell_id = cell_id
            worst_gap_unknown = cell_gap_unknown
            worst_gap_detail = cell_gap_detail
        elif cell_gap_s >= worst_gap_s - _TIME_EPS:
            worst_gap_unknown = worst_gap_unknown or cell_gap_unknown
        cell_results.append(
            {
                "cell_id": cell_id,
                "id": cell_id,
                "cell_index": cell.get("cell_index"),
                "latitude_deg": cell["latitude_deg"],
                "longitude_deg": cell["longitude_deg"],
                "weight": cell["weight"],
                "status": cell_status,
                "lower_pass": lower_pass,
                "upper_pass": upper_pass,
                "qualified_witnesses": data["known_witnesses"],
                "unknown_witnesses": data["unknown_witnesses"],
                "limiting_witnesses": [cell_gap_detail["before"], cell_gap_detail["after"]],
                "maximum_gap": cell_gap_detail,
                "worst_gap_s": cell_gap_s,
                "worst_gap_is_observed_side_bound": cell_gap_unknown,
            }
        )
    total_weight = sum(float(item["weight"]) for item in cell_results)
    if total_weight <= 0.0:
        raise FleetScoreError("scoring cell weights must have a positive total.")
    same_weights, same_total = _integer_weights(tuple(float(item["weight"]) for item in cell_results))
    same_lower_num = sum(weight for weight, item in zip(same_weights, cell_results) if item["lower_pass"])
    same_upper_num = sum(weight for weight, item in zip(same_weights, cell_results) if item["upper_pass"])
    same_lower = _ratio_float(same_lower_num, same_total)
    same_upper = _ratio_float(same_upper_num, same_total)

    every_lower_num, every_upper_num, every_total, sweep_rows, limiting = _weighted_sweep(
        coverage,
        first_cells,
        selected_ids,
        domain_start=domain_start,
        domain_end=domain_end,
        numeric_backend=backend,
    )
    every_lower = _ratio_float(every_lower_num, every_total)
    every_upper = _ratio_float(every_upper_num, every_total)
    # Keep the public window representation compact.  Each row is either an
    # exact endpoint or an open segment of window starts.  Consumers that need
    # witnesses use the cell rows and limiting_witnesses below.
    windows = [
        {
            "start_s": row["start_s"],
            "end_s": row["start_s"] + duration if row["start_s"] == row["end_s"] else row["end_s"] + duration,
            "window_start_end_s": [row["start_s"], row["end_s"]],
            "lower_fraction": row["lower_fraction"],
            "upper_fraction": row["upper_fraction"],
            "area_ratio": [row["_lower_num"], row["_upper_num"], every_total],
            "status": status_for_area_ratio([row["_lower_num"], row["_upper_num"], every_total], required),
        }
        for row in sweep_rows
    ]
    if selected == "same_cells":
        lower_fraction, upper_fraction = same_lower, same_upper
        area_ratio = [same_lower_num, same_upper_num, same_total]
        result_status = status_for_area_ratio(area_ratio, required)
    else:
        lower_fraction, upper_fraction = every_lower, every_upper
        area_ratio = [every_lower_num, every_upper_num, every_total]
        result_status = status_for_area_ratio(area_ratio, required)
    result = {
        **base,
        "status": result_status,
        "lower_fraction": lower_fraction,
        "upper_fraction": upper_fraction,
        "area_ratio": area_ratio,
        "cells": cell_results,
        "windows": windows,
        "limiting_witnesses": (
            []
            if worst_gap_detail is None
            else [{"cell_id": worst_gap_cell_id, **worst_gap_detail}]
        ),
        "limiting_windows": limiting[:16],
        "same_cells_lower_fraction": same_lower,
        "same_cells_upper_fraction": same_upper,
        "same_cells_area_ratio": [same_lower_num, same_upper_num, same_total],
        "every_window_lower_fraction": every_lower,
        "every_window_upper_fraction": every_upper,
        "every_window_area_ratio": [every_lower_num, every_upper_num, every_total],
        "worst_gap_s": worst_gap_s,
        "worst_gap_cell_id": worst_gap_cell_id,
        "worst_gap_is_observed_side_bound": worst_gap_unknown,
        "maximum_gap": worst_gap_detail,
    }
    return result


def score_fleet_point(
    members: Sequence[Mapping[str, Any]],
    *,
    latitude_deg: float,
    longitude_deg: float,
    window_s: float,
    required_fraction: float = 1.0,
    selector: str = "same_cells",
    numeric_backend: str = DEFAULT_RUST,
) -> dict[str, Any]:
    """Score the exact common grid cell containing a latitude/longitude.

    HEALPix products use OEL's WGS84-authalic NESTED indexer.  Literal grids
    require an exact coordinate row.  A nearby row is never substituted for a
    requested point, because doing so would certify a different target.
    """

    lat = _finite(latitude_deg, "latitude_deg")
    lon = _finite(longitude_deg, "longitude_deg")
    if not -90.0 <= lat <= 90.0 or not -180.0 <= lon <= 180.0:
        raise FleetScoreError("latitude_deg or longitude_deg is outside its valid range.")
    raw = _sequence(members, "members")
    if not raw:
        raise FleetScoreError("members must contain at least one member.")
    cells = _sequence(_mapping(raw[0], "members[0]").get("cells", ()), "members[0].cells")
    selected_id: str | None = None
    requested_cell_index: int | None = None
    grid = _mapping(_mapping(raw[0], "members[0]").get("grid", {}), "members[0].grid")
    kind = str(grid.get("kind", "")).strip().lower()
    if kind in {"healpix", "healpix_nested", "healpix_nest", "healpix_nest_wgs84_authalic_v1"}:
        order_raw = grid.get("order")
        if order_raw is None:
            raise FleetScoreError("HEALPix point queries require grid.order.")
        try:
            requested_cell_index = int(wgs84_points_to_healpix_nested(int(order_raw), lat, lon))
        except (TypeError, ValueError, OverflowError) as exc:
            raise FleetScoreError(f"could not map point to HEALPix grid: {exc}") from exc
    for raw_cell in cells:
        cell = _mapping(raw_cell, "cell")
        cell_id = _text(cell.get("id", cell.get("cell_id")), "cell.id")
        if requested_cell_index is not None:
            raw_index = cell.get("cell_index")
            if raw_index is not None:
                try:
                    if int(raw_index) == requested_cell_index:
                        selected_id = cell_id
                        break
                except (TypeError, ValueError, OverflowError):
                    pass
            if cell_id == str(requested_cell_index):
                selected_id = cell_id
                break
            continue
        # Literal products are point products, not a spatial nearest-neighbour
        # index.  Preserve exact row identity at the API boundary.
        if cell.get("latitude_deg") == lat and cell.get("longitude_deg") == lon:
            selected_id = cell_id
            break
    if selected_id is None:
        return {
            "contract": FLEET_SCORE_CONTRACT,
            "status": "point_not_found",
            "reason": "point_not_found",
            "query": {
                "latitude_deg": lat,
                "longitude_deg": lon,
                "requested_cell_index": requested_cell_index,
                "selected_cell_id": None,
            },
            "cells": [],
            "cell": None,
            "lower_fraction": None,
            "upper_fraction": None,
        }
    result = score_fleet(
        members,
        window_s=window_s,
        required_fraction=required_fraction,
        selector=selector,
        cell_ids=[selected_id],
        numeric_backend=numeric_backend,
    )
    result["query"] = {
        "latitude_deg": lat,
        "longitude_deg": lon,
        "requested_cell_index": requested_cell_index,
        "selected_cell_id": selected_id,
    }
    result["cell"] = result["cells"][0] if result.get("cells") else None
    return result


def score_fleet_map(
    members: Sequence[Mapping[str, Any]],
    *,
    window_s: float,
    required_fraction: float,
    selector: str = "same_cells",
    numeric_backend: str = DEFAULT_RUST,
) -> dict[str, Any]:
    """Return the full-cell score used by a map renderer."""

    return score_fleet(
        members,
        window_s=window_s,
        required_fraction=required_fraction,
        selector=selector,
        numeric_backend=numeric_backend,
    )


__all__ = [
    "FLEET_SCORE_CONTRACT",
    "FleetScoreError",
    "status_for_area_ratio",
    "score_fleet",
    "score_fleet_point",
    "score_fleet_map",
]
