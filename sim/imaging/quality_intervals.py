"""Quality-qualified imaging interval reduction.

The imaging evaluators produce evidence at intervals, while review queries
need a single timeline for a target.  This module reduces that timeline
without filling an evidentiary hole.  A qualifying interval is known to meet
all requested quality thresholds.  An unknown interval is a span for which
the search cannot establish whether the thresholds were met.  Every remaining
span is known non-qualifying only when it is covered by neither kind of input.

The reducer is deliberately independent of a sensor mode and of the review
store.  It can therefore be used for EO, stripmap, and spotlight products,
and can be tested against a small interval reference implementation.
"""

from __future__ import annotations

import json
import math
from bisect import bisect_right
from collections.abc import Iterable, Mapping, Sequence
from typing import Any

QUALITY_INTERVALS_CONTRACT = "oel.imaging.quality-intervals.v1"


def _number(value: Any, name: str) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{name} must be finite.")
    try:
        result = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{name} must be finite.") from exc
    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite.")
    return result


def _json_safe(value: Any) -> Any:
    """Copy common JSON-like values while rejecting ambiguous objects."""

    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError("evidence values must be finite JSON values.")
        return value
    if isinstance(value, Mapping):
        result: dict[str, Any] = {}
        for key, item in value.items():
            result[str(key)] = _json_safe(item)
        return {key: result[key] for key in sorted(result)}
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
        return [_json_safe(item) for item in value]
    raise ValueError("evidence and reasons must contain JSON-compatible values.")


def _canonical(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _coerce_span(raw: Mapping[str, Any], *, name: str) -> tuple[float, float, Any]:
    if not isinstance(raw, Mapping):
        raise ValueError(f"{name} entries must be mappings.")
    start = _number(raw.get("start_s"), f"{name}.start_s")
    end = _number(raw.get("end_s"), f"{name}.end_s")
    if end <= start:
        raise ValueError(f"{name}.end_s must be greater than start_s.")
    return start, end, raw


def _clip_spans(
    values: Iterable[Mapping[str, Any]] | None,
    *,
    start: float,
    end: float,
    kind: str,
) -> list[dict[str, Any]]:
    result: list[dict[str, Any]] = []
    for raw in values or ():
        raw_start, raw_end, mapping = _coerce_span(raw, name=kind)
        clipped_start = max(start, raw_start)
        clipped_end = min(end, raw_end)
        if clipped_end <= clipped_start:
            continue
        item = {
            "start_s": clipped_start,
            "end_s": clipped_end,
            "_raw_start_s": raw_start,
            "_raw_end_s": raw_end,
            "_start_censored": bool(mapping.get("start_censored", False)) or raw_start < start,
            "_end_censored": bool(mapping.get("end_censored", False)) or raw_end > end,
        }
        if kind == "qualifying":
            item["evidence"] = _json_safe(mapping.get("evidence", {}))
        else:
            reason = mapping.get("reason", "unknown")
            item["reason"] = _json_safe(reason)
        result.append(item)
    return result


def _source_key(item: Mapping[str, Any]) -> tuple[Any, ...]:
    return (
        item["start_s"], item["end_s"], _canonical(item.get("evidence", item.get("reason"))),
        item["_start_censored"], item["_end_censored"],
    )


def _partition(
    qualifying: list[dict[str, Any]],
    unknown: list[dict[str, Any]],
    *,
    start: float,
    end: float,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Partition the window with a sweep-line, preserving existential looks.

    Events are processed in half-open order.  A qualifying source wins over an
    overlapping unknown source, while unknown evidence fills uncovered spans.
    The sweep avoids rescanning every input span for every elementary segment.
    """

    boundaries = {start, end}
    events: dict[float, dict[str, list[tuple[str, int, dict[str, Any]]]]] = {}
    active: dict[str, dict[int, dict[str, Any]]] = {"q": {}, "u": {}}
    for kind, spans in (("q", qualifying), ("u", unknown)):
        for index, item in enumerate(spans):
            left = float(item["start_s"])
            right = float(item["end_s"])
            boundaries.update((left, right))
            events.setdefault(left, {"start": [], "end": []})["start"].append((kind, index, item))
            events.setdefault(right, {"start": [], "end": []})["end"].append((kind, index, item))

    ordered = sorted(boundaries)
    q_parts: list[dict[str, Any]] = []
    u_parts: list[dict[str, Any]] = []
    n_parts: list[dict[str, Any]] = []
    current: dict[str, Any] | None = None

    def apply_typed_events(when: float) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
        ended_q: list[dict[str, Any]] = []
        started_q: list[dict[str, Any]] = []
        ended_u: list[dict[str, Any]] = []
        started_u: list[dict[str, Any]] = []
        bucket = events.get(when)
        if bucket is None:
            return ended_q, started_q, ended_u, started_u
        for kind, index, _ in sorted(bucket["end"], key=lambda value: (value[0], value[1])):
            removed = active[kind].pop(index, None)
            if removed is not None:
                (ended_q if kind == "q" else ended_u).append(removed)
        for kind, index, item in sorted(bucket["start"], key=lambda value: (value[0], value[1])):
            active[kind][index] = item
            (started_q if kind == "q" else started_u).append(item)
        return ended_q, started_q, ended_u, started_u

    def witness(items: Iterable[dict[str, Any]], when: float, *, side: str) -> Any:
        choices = [item for item in items if (item["start_s"] if side == "start" else item["end_s"]) == when]
        if not choices:
            choices = list(items)
        if not choices:
            return {}
        chosen = min(choices, key=_source_key)
        return chosen.get("evidence", chosen.get("reason", {}))

    def make_run(kind: str, left: float, right: float, sources: Iterable[dict[str, Any]]) -> dict[str, Any]:
        values = sorted(tuple(sources), key=_source_key)
        run: dict[str, Any] = {
            "start_s": left,
            "end_s": right,
            "_raw_start_s": left,
            "_raw_end_s": right,
            "_start_censored": False,
            "_end_censored": False,
            "_kind": kind,
        }
        if kind == "q":
            run["_evidence_by_key"] = {_canonical(item["evidence"]): item["evidence"] for item in values}
            run["_start_witness"] = witness(values, left, side="start")
        elif kind == "u":
            run["_reason_by_key"] = {_canonical(item["reason"]): item["reason"] for item in values}
            run["_start_witness"] = witness(values, left, side="start")
        if left == start:
            run["_start_censored"] = any(item["_start_censored"] for item in values)
        return run

    def finish_run(run: dict[str, Any], ended: Iterable[dict[str, Any]]) -> None:
        kind = run["_kind"]
        values = tuple(ended)
        if kind == "q":
            run["_end_witness"] = witness(values, run["end_s"], side="end") or run.get("_start_witness", {})
            run["_end_censored"] = any(item["_end_censored"] for item in values)
            run["evidence"] = [run["_evidence_by_key"][key] for key in sorted(run["_evidence_by_key"])]
            q_parts.append(run)
        elif kind == "u":
            run["_end_witness"] = witness(values, run["end_s"], side="end") or run.get("_start_witness", {})
            run["_end_censored"] = any(item["_end_censored"] for item in values)
            run["reason"] = [run["_reason_by_key"][key] for key in sorted(run["_reason_by_key"])]
            u_parts.append(run)
        else:
            n_parts.append(run)

    for left, right in zip(ordered, ordered[1:]):
        ended_q, started_q, ended_u, started_u = apply_typed_events(left)
        if right <= left:
            continue
        kind = "q" if active["q"] else "u" if active["u"] else "n"
        if current is None:
            current = make_run(kind, left, right, active["q"].values() if kind == "q" else active["u"].values())
        elif current["_kind"] == kind:
            current["end_s"] = right
            current["_raw_end_s"] = right
            if kind == "q":
                current["_evidence_by_key"].update(
                    {_canonical(item["evidence"]): item["evidence"] for item in started_q}
                )
            elif kind == "u":
                current["_reason_by_key"].update(
                    {_canonical(item["reason"]): item["reason"] for item in started_u}
                )
        else:
            finish_run(current, ended_q if current["_kind"] == "q" else ended_u)
            current = make_run(kind, left, right, active["q"].values() if kind == "q" else active["u"].values())
    ended_q, _, ended_u, _ = apply_typed_events(end)
    if current is not None:
        finish_run(current, ended_q if current["_kind"] == "q" else ended_u)
    return q_parts, u_parts, n_parts


def _witness(interval: Mapping[str, Any], *, side: str) -> Any:
    evidence = interval.get("evidence", [])
    if not isinstance(evidence, list):
        evidence = [evidence]
    return evidence[0] if evidence else {}


def _public_span(item: Mapping[str, Any], *, kind: str) -> dict[str, Any]:
    output = {
        "start_s": float(item["start_s"]),
        "end_s": float(item["end_s"]),
        "duration_s": float(item["end_s"] - item["start_s"]),
    }
    if kind == "qualifying":
        evidence = item.get("evidence", [])
        output["evidence"] = evidence
        output["start_witness"] = item.get("_start_witness", _witness(item, side="start"))
        output["end_witness"] = item.get("_end_witness", _witness(item, side="end"))
    elif kind == "unknown":
        reasons = item.get("reason", [])
        output["reasons"] = reasons if isinstance(reasons, list) else [reasons]
    output["start_censored"] = bool(item.get("_start_censored", False))
    output["end_censored"] = bool(item.get("_end_censored", False))
    return output


def _gap(
    left: float,
    right: float,
    *,
    qualifying_before: Mapping[str, Any] | None,
    qualifying_after: Mapping[str, Any] | None,
    unknown: list[Mapping[str, Any]],
    known: list[Mapping[str, Any]],
    start_censored: bool = False,
    end_censored: bool = False,
) -> dict[str, Any]:
    unknown_public = [_public_span(item, kind="unknown") for item in unknown]
    known_public = [_public_span(item, kind="known_nonqualifying") for item in known]
    unresolved = bool(unknown_public)
    result: dict[str, Any] = {
        "start_s": float(left),
        "end_s": float(right),
        "duration_s": float(right - left),
        "disposition": "unresolved" if unresolved else "verified",
        "start_censored": bool(start_censored),
        "end_censored": bool(end_censored),
        "unknown_intervals": unknown_public,
        "known_nonqualifying_intervals": known_public,
    }
    if qualifying_before is not None:
        result["before"] = _public_span(qualifying_before, kind="qualifying")
    if qualifying_after is not None:
        result["after"] = _public_span(qualifying_after, kind="qualifying")
    return result


def _within(
    items: Sequence[Mapping[str, Any]],
    left: float,
    right: float,
    starts: Sequence[float] | None = None,
) -> list[Mapping[str, Any]]:
    """Return overlaps using binary search over already sorted spans."""

    if right <= left or not items:
        return []
    # Reuse the sorted index across gaps. Copying it for every binary
    # search would make alternating look and gap sequences quadratic.
    ordered_starts = starts if starts is not None else [float(item["start_s"]) for item in items]
    index = max(0, bisect_right(ordered_starts, left) - 1)
    result: list[Mapping[str, Any]] = []
    while index < len(items) and items[index]["start_s"] < right:
        item = items[index]
        if item["end_s"] > left:
            result.append(item)
        index += 1
    return result


def reduce_quality_intervals(
    qualifying: Iterable[Mapping[str, Any]] | None,
    unknown: Iterable[Mapping[str, Any]] | None,
    start_s: float,
    end_s: float,
    *,
    include_end_gaps: bool = False,
) -> dict[str, Any]:
    """Reduce quality evidence to verified and unresolved temporal gaps.

    ``qualifying`` entries contain ``start_s``, ``end_s``, and optional
    ``evidence``.  ``unknown`` entries contain ``start_s``, ``end_s``, and a
    ``reason``.  Inputs are clipped to the analysis window.  Qualifying
    evidence is existential and wins over an overlapping unknown alternative.
    Unknown spans fill only uncovered pieces and cannot bridge two qualifying
    intervals.
    Intervals that touch are merged when no unknown span separates them.

    The returned dictionary is JSON serializable.  ``longest_verified_gap``
    is the largest fully known gap.  ``largest_unresolved_gap`` identifies a
    larger or otherwise uncertain gap whose total duration cannot be asserted
    as known.  ``maximum_gap`` is ``None`` when an unresolved candidate makes
    the overall maximum unknowable.
    """

    start = _number(start_s, "start_s")
    end = _number(end_s, "end_s")
    if end <= start:
        raise ValueError("end_s must be greater than start_s.")
    q_raw = _clip_spans(qualifying, start=start, end=end, kind="qualifying")
    u_raw = _clip_spans(unknown, start=start, end=end, kind="unknown")
    q_parts, u_parts, n_parts = _partition(q_raw, u_raw, start=start, end=end)
    q_public = [_public_span(item, kind="qualifying") for item in q_parts]
    u_public = [_public_span(item, kind="unknown") for item in u_parts]
    n_public = [_public_span(item, kind="known_nonqualifying") for item in n_parts]

    u_starts = [float(item["start_s"]) for item in u_parts]
    n_starts = [float(item["start_s"]) for item in n_parts]
    gaps: list[dict[str, Any]] = []
    boundary_gaps: dict[str, dict[str, Any] | None] = {"leading": None, "trailing": None}
    for before, after in zip(q_parts, q_parts[1:]):
        left, right = float(before["end_s"]), float(after["start_s"])
        if right <= left:
            continue
        gaps.append(_gap(
            left,
            right,
            qualifying_before=before,
            qualifying_after=after,
            unknown=_within(u_parts, left, right, u_starts),
            known=_within(n_parts, left, right, n_starts),
        ))
    if q_parts:
        leading_left, leading_right = start, float(q_parts[0]["start_s"])
        trailing_left, trailing_right = float(q_parts[-1]["end_s"]), end
        if leading_right > leading_left:
            boundary_gaps["leading"] = _gap(
                leading_left,
                leading_right,
                qualifying_before=None,
                qualifying_after=q_parts[0],
                unknown=_within(u_parts, leading_left, leading_right, u_starts),
                known=_within(n_parts, leading_left, leading_right, n_starts),
                start_censored=True,
            )
        if trailing_right > trailing_left:
            boundary_gaps["trailing"] = _gap(
                trailing_left,
                trailing_right,
                qualifying_before=q_parts[-1],
                qualifying_after=None,
                unknown=_within(u_parts, trailing_left, trailing_right, u_starts),
                known=_within(n_parts, trailing_left, trailing_right, n_starts),
                end_censored=True,
            )
    else:
        whole = _gap(
            start,
            end,
            qualifying_before=None,
            qualifying_after=None,
            unknown=_within(u_parts, start, end, u_starts),
            known=_within(n_parts, start, end, n_starts),
            start_censored=True,
            end_censored=True,
        )
        boundary_gaps["leading"] = whole

    candidates = list(gaps)
    if include_end_gaps:
        candidates.extend(value for value in boundary_gaps.values() if value is not None)
    else:
        candidates.extend(
            value for value in boundary_gaps.values()
            if value is not None and value["disposition"] == "unresolved"
        )
    verified = [item for item in candidates if item["disposition"] == "verified"]
    unresolved = [item for item in candidates if item["disposition"] == "unresolved"]
    longest_verified = max(verified, key=lambda item: (item["duration_s"], -item["start_s"])) if verified else None
    largest_unresolved = max(unresolved, key=lambda item: (item["duration_s"], -item["start_s"])) if unresolved else None
    if not q_parts:
        # With no qualifying look there is no revisit gap to measure, even if
        # the entire window is known non-qualifying.
        longest_verified = None
    maximum_gap = None
    unresolved_upper_bound = (
        None if largest_unresolved is None else float(largest_unresolved["duration_s"])
    )
    verified_duration = None if longest_verified is None else float(longest_verified["duration_s"])
    unresolved_can_exceed = unresolved_upper_bound is not None and (
        verified_duration is None or unresolved_upper_bound > verified_duration
    )
    if not q_parts:
        maximum_gap = None
        status = "undetermined" if u_parts else "no_qualifying_look"
    elif unresolved_can_exceed:
        status = "undetermined"
    elif verified:
        maximum_gap = longest_verified
        status = "complete"
    else:
        only = q_parts[0]
        if len(q_parts) == 1 and only["start_s"] == start and only["end_s"] == end:
            status = "continuous_coverage"
        else:
            status = "one_qualifying_look"
    return {
        "contract": QUALITY_INTERVALS_CONTRACT,
        "start_s": start,
        "end_s": end,
        "duration_s": end - start,
        "include_end_gaps": bool(include_end_gaps),
        "status": status,
        "qualifying_intervals": q_public,
        "unknown_intervals": u_public,
        "known_nonqualifying_intervals": n_public,
        "gaps": gaps,
        "boundary_gaps": boundary_gaps,
        "longest_verified_gap": longest_verified,
        "largest_unresolved_gap": largest_unresolved,
        "maximum_gap": maximum_gap,
    }


__all__ = ["QUALITY_INTERVALS_CONTRACT", "reduce_quality_intervals"]
