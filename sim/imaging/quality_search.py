"""Quality-qualified interval evidence for retrospective imaging.

This module is deliberately independent of the imaging review store.  The
store and evaluator can supply ordinary point-observation rows, while this
module turns those rows into a bounded quality timeline.  A sparse opportunity
product does not prove that the payload met a threshold between candidate
windows, so those spans remain ``unknown`` unless the producer supplied an
explicit complete support ledger.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from typing import Any

_EPS = 1.0e-12
_STATUSES = frozenset({"qualifying", "nonqualifying", "unknown"})
_QUALITY_METRICS = (
    "coarser_axis_m", "resolution_axis_1_m", "resolution_axis_2_m", "ground_range_m",
    "azimuth_m", "ground_azimuth_m", "slant_azimuth_m", "range_projection_m",
    "gsd_axis_1_m", "gsd_axis_2_m", "snr_db", "cnr_db", "scr_db", "nesz_db",
)


def _number(value: Any, name: str, *, positive: bool = False) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{name} must be numeric.")
    try:
        result = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{name} must be numeric.") from exc
    if not math.isfinite(result) or (positive and result <= 0.0):
        qualifier = "positive and finite" if positive else "finite"
        raise ValueError(f"{name} must be {qualifier}.")
    return result


def _span(value: Mapping[str, Any], *, name: str) -> tuple[float, float]:
    if not isinstance(value, Mapping):
        raise TypeError(f"{name} must be a mapping.")
    start = _number(value.get("start_s"), f"{name}.start_s")
    end = _number(value.get("end_s"), f"{name}.end_s")
    if end < start - _EPS:
        raise ValueError(f"{name}.end_s must not precede start_s.")
    if end <= start + _EPS:
        raise ValueError(f"{name} must have positive duration.")
    return start, end


def _clip_span(start: float, end: float, window_start: float, window_end: float) -> tuple[float, float] | None:
    left, right = max(start, window_start), min(end, window_end)
    return None if right <= left + _EPS else (left, right)


def _copy_evidence(value: Any) -> dict[str, Any]:
    if value is None:
        return {}
    if not isinstance(value, Mapping):
        return {"value": value}
    return {str(key): item for key, item in value.items()}


def _scientific_metrics(row: Mapping[str, Any]) -> dict[str, float]:
    """Project finite physical metrics from one native candidate row."""

    result: dict[str, float] = {}
    quality = row.get("quality")
    metadata = row.get("metadata")
    quality = quality if isinstance(quality, Mapping) else {}
    metadata = metadata if isinstance(metadata, Mapping) else {}
    for name in _QUALITY_METRICS:
        value = row.get(name, quality.get(name, metadata.get(name)))
        if value is None or isinstance(value, bool):
            continue
        try:
            number = float(value)
        except (TypeError, ValueError, OverflowError):
            continue
        if math.isfinite(number):
            result[name] = number
    return result


def _row_status(
    row: Mapping[str, Any],
    classify: Callable[[Mapping[str, Any]], Any],
) -> tuple[str, dict[str, Any]]:
    """Normalize a caller classifier to a status and evidence mapping."""

    value = classify(row)
    if isinstance(value, str):
        status, evidence = value, {}
    elif isinstance(value, Mapping):
        status, evidence = value.get("status"), value.get("evidence", value)
    elif isinstance(value, Sequence) and not isinstance(value, (str, bytes)) and len(value) == 2:
        status, evidence = value
    else:
        raise ValueError("classify(row) must return a status or (status, evidence).")
    status = str(status or "").strip().lower().replace("-", "_")
    aliases = {"qualifies": "qualifying", "pass": "qualifying", "fails": "nonqualifying", "fail": "nonqualifying", "unresolved": "unknown"}
    status = aliases.get(status, status)
    if status not in _STATUSES:
        raise ValueError(f"classify(row) returned unsupported status {status!r}.")
    return status, _copy_evidence(evidence)


def _merge_unknown(values: list[dict[str, Any]], *, tolerance_s: float) -> list[dict[str, Any]]:
    if not values:
        return []
    ordered = sorted(values, key=lambda row: (float(row["start_s"]), float(row["end_s"]), str(row.get("reason", ""))))
    merged: list[dict[str, Any]] = []
    for row in ordered:
        current = {"start_s": float(row["start_s"]), "end_s": float(row["end_s"]), "reason": str(row.get("reason", "unknown_quality"))}
        if not merged or current["start_s"] > merged[-1]["end_s"] + tolerance_s:
            merged.append(current)
            continue
        merged[-1]["end_s"] = max(merged[-1]["end_s"], current["end_s"])
        if current["reason"] not in merged[-1]["reason"].split(";"):
            merged[-1]["reason"] += ";" + current["reason"]
    return merged


def _complement(spans: Sequence[Mapping[str, Any]], start: float, end: float, *, reason: str) -> list[dict[str, Any]]:
    """Return gaps not covered by any evaluated span."""

    result: list[dict[str, Any]] = []
    cursor = start
    for value in sorted(spans, key=lambda row: (float(row["start_s"]), float(row["end_s"]))):
        left, right = float(value["start_s"]), float(value["end_s"])
        if left > cursor + _EPS:
            result.append({"start_s": cursor, "end_s": left, "reason": reason})
        cursor = max(cursor, right)
    if cursor < end - _EPS:
        result.append({"start_s": cursor, "end_s": end, "reason": reason})
    return result


def _subtract_spans(
    values: Sequence[Mapping[str, Any]], masks: Sequence[Mapping[str, Any]], *, reason: str | None = None,
) -> list[dict[str, Any]]:
    """Subtract known spans from unresolved spans without bridging boundaries."""

    result: list[dict[str, Any]] = []
    ordered_masks = sorted(masks, key=lambda row: (float(row["start_s"]), float(row["end_s"])))
    for value in values:
        pieces = [(float(value["start_s"]), float(value["end_s"]))]
        for mask in ordered_masks:
            mask_start, mask_end = float(mask["start_s"]), float(mask["end_s"])
            next_pieces: list[tuple[float, float]] = []
            for left, right in pieces:
                if mask_end <= left + _EPS or mask_start >= right - _EPS:
                    next_pieces.append((left, right))
                    continue
                if left < mask_start - _EPS:
                    next_pieces.append((left, mask_start))
                if mask_end < right - _EPS:
                    next_pieces.append((mask_end, right))
            pieces = next_pieces
        for left, right in pieces:
            if right > left + _EPS:
                result.append({"start_s": left, "end_s": right, "reason": reason or value.get("reason", "unknown")})
    return result


def _estimated_max_gap(
    qualifying: Sequence[Mapping[str, Any]],
    start: float,
    end: float,
    brackets: Sequence[Mapping[str, Any]],
    *,
    include_end_gaps: bool,
) -> tuple[float | None, dict[str, Any], dict[str, Any]]:
    """Estimate the largest gap between sampled qualifying apertures.

    This is intentionally separate from the strict reducer result: it treats
    every unobserved span as a sampled gap and annotates any refined quality
    brackets that bound it.  It is useful for ranking cadence runs, but it is
    not a proof that the metric failed throughout the gap.
    """

    from .quality_intervals import reduce_quality_intervals

    # Reuse the product reducer so end-gap policy and boundary witnesses are
    # identical to the strict point/map result.  Unknown trajectory and
    # budget masks stay in the strict result; this pass intentionally treats
    # cadence-sampled gaps as estimates.
    reduction = reduce_quality_intervals(
        qualifying,
        [],
        start,
        end,
        include_end_gaps=include_end_gaps,
    )
    maximum = reduction.get("maximum_gap")
    maximum = dict(maximum) if isinstance(maximum, Mapping) else None
    if maximum is None:
        estimate = {
            "status": reduction.get("status", "no_qualifying_look"),
            "duration_s": None,
            "boundary_brackets": [],
        }
        return None, estimate, reduction
    bounded = [
        dict(bracket)
        for bracket in brackets
        if float(bracket.get("refined_end_s", -math.inf)) > float(maximum["start_s"]) + _EPS
        and float(bracket.get("refined_start_s", math.inf)) < float(maximum["end_s"]) - _EPS
    ]
    estimate = {
        **maximum,
        "status": "sampled_gap_estimate",
        "definition": "largest gap between sampled qualifying apertures; unresolved spans are not verified failures",
        "boundary_brackets": bounded,
    }
    before = maximum.get("before")
    after = maximum.get("after")
    if isinstance(before, Mapping):
        estimate["start_witness"] = before.get("end_witness", before.get("evidence"))
    if isinstance(after, Mapping):
        estimate["end_witness"] = after.get("start_witness", after.get("evidence"))
    return float(maximum["duration_s"]), estimate, reduction


def _receipt_bounds(receipt: Mapping[str, Any] | None, start: float, end: float) -> tuple[float, float]:
    if not isinstance(receipt, Mapping):
        return start, end
    left = receipt.get("searched_start_s", start)
    right = receipt.get("searched_end_s", end)
    try:
        return max(start, float(left)), min(end, float(right))
    except (TypeError, ValueError, OverflowError):
        return start, end


def _receipt_unknown_spans(receipt: Mapping[str, Any] | None, start: float, end: float) -> list[dict[str, Any]]:
    if not isinstance(receipt, Mapping):
        return []
    result: list[dict[str, Any]] = []
    provenance = receipt.get("provenance", {})
    if not isinstance(provenance, Mapping):
        provenance = {}
    if receipt.get("partial") or receipt.get("status") == "partial":
        result.append({"start_s": start, "end_s": end, "reason": "search_budget_truncated"})
    if provenance.get("partial_due_to_history_gap") or provenance.get("history_gap"):
        result.append({"start_s": start, "end_s": end, "reason": "trajectory_gap"})
    return result


def _support_domains(request: Mapping[str, Any], start: float, end: float) -> list[tuple[float, float]]:
    """Return declared search domains whose complements may be certified.

    A support ledger is not evidence for time omitted by an acquisition or a
    declared segment.  Keeping those domains separate prevents a broadside
    negative inside one segment from being promoted to a whole-envelope
    negative.
    """

    request_segments = request.get("segments")
    acquisitions = request.get("acquisitions") or ()
    if not isinstance(acquisitions, Sequence) or isinstance(acquisitions, (str, bytes)):
        acquisitions = ()
    domains: list[tuple[float, float]] = []
    if acquisitions:
        for raw in acquisitions:
            if not isinstance(raw, Mapping):
                continue
            try:
                acq_start = max(start, float(raw.get("start_s", start)))
                acq_end = min(end, float(raw.get("end_s", end)))
            except (TypeError, ValueError, OverflowError):
                continue
            if acq_end <= acq_start + _EPS:
                continue
            segments = raw.get("segments", request_segments)
            if isinstance(segments, Sequence) and not isinstance(segments, (str, bytes)) and segments:
                for segment in segments:
                    if not isinstance(segment, Mapping):
                        continue
                    try:
                        left = max(acq_start, start, float(segment.get("start_s")))
                        right = min(acq_end, end, float(segment.get("end_s")))
                    except (TypeError, ValueError, OverflowError):
                        continue
                    if right > left + _EPS:
                        domains.append((left, right))
            else:
                domains.append((acq_start, acq_end))
    elif isinstance(request_segments, Sequence) and not isinstance(request_segments, (str, bytes)) and request_segments:
        for segment in request_segments:
            if not isinstance(segment, Mapping):
                continue
            try:
                left = max(start, float(segment.get("start_s")))
                right = min(end, float(segment.get("end_s")))
            except (TypeError, ValueError, OverflowError):
                continue
            if right > left + _EPS:
                domains.append((left, right))
    else:
        domains.append((start, end))
    return domains


def _source_history(source: Any) -> tuple[Any, Any] | None:
    """Return the canonical history/frame pair from an ImagingSource-like value."""

    history = getattr(source, "history", None)
    frames = getattr(source, "frames", None)
    if history is None or frames is None:
        return None
    return history, frames


def _prepare_candidate_scene(generated: dict[str, Any], request: Mapping[str, Any], point: Any) -> None:
    """Apply the same literal scene sampling path used by product derivation."""

    source_scene = generated.get("scene", request.get("scene"))
    if source_scene is None:
        return
    try:
        from .api import _compile_surface_scene, _sample_compiled_scene

        compiled = _compile_surface_scene(source_scene)
        latitude = float(point.latitude_deg) if hasattr(point, "latitude_deg") else float(point["latitude_deg"])
        longitude = float(point.longitude_deg) if hasattr(point, "longitude_deg") else float(point["longitude_deg"])
        sampled, evidence = _sample_compiled_scene(
            compiled,
            source_scene,
            latitude,
            longitude,
        )
        if compiled is not None or source_scene is None:
            generated["scene"] = sampled
        generated["quality_scene_sampling"] = evidence
    except (TypeError, ValueError, KeyError, AttributeError):
        # A literal scene already accepted by the native evaluator does not
        # need a second compilation path. Preserve it and its provenance.
        return


def _resolve_candidate_acquisition(
    candidate: Any,
    request: Mapping[str, Any],
    parent: Mapping[str, Any],
    candidate_id: str,
) -> dict[str, Any]:
    """Resolve either a native specialized or ordinary candidate.

    ``search_opportunities`` returns specialized candidates for independent
    target and broadside policies, but it deliberately returns the base
    ``OpportunityCandidate`` for ordinary fixed-pointing EO/SAR requests.
    The latter has no method because it does not need a new pointing command;
    it still needs a concrete acquisition before the evaluator can enforce its
    complete aperture and quality model.
    """

    resolver = getattr(candidate, "resolved_acquisition", None)
    if callable(resolver):
        return dict(resolver(request, parent, candidate_id))
    payload = request.get("payload", request)
    if not isinstance(payload, Mapping):
        payload = {}
    parent_payload = parent.get("payload", {}) if isinstance(parent, Mapping) else {}
    if not isinstance(parent_payload, Mapping):
        parent_payload = {}
    generated = {
        **dict(parent),
        "acquisition_id": candidate_id,
        "start_s": float(candidate.start_s),
        "end_s": float(candidate.end_s),
        "payload": {**dict(payload), **dict(parent_payload)},
        "pointing": dict(parent.get("pointing", request.get("pointing", {"mode": "nadir"})))
        if isinstance(parent.get("pointing", request.get("pointing", {"mode": "nadir"})), Mapping)
        else parent.get("pointing", request.get("pointing", {"mode": "nadir"})),
    }
    to_dict = getattr(candidate, "to_dict", None)
    if callable(to_dict):
        generated["opportunity"] = to_dict()
    return generated


def _native_candidate_rows(
    source: Any,
    request: Mapping[str, Any],
    point: Any,
    *,
    start_s: float,
    end_s: float,
    cadence_s: float,
    tolerance_s: float,
    max_evaluations: int,
    classify: Callable[[Mapping[str, Any]], Any] | None = None,
    broadside_context: Any = None,
) -> tuple[list[Mapping[str, Any]], dict[str, Any]]:
    """Run the existing opportunity/evaluator path at the requested cadence.

    Opportunity search performs the mode-specific work, including target-track
    support, fixed stripmap broadside crossings, aperture limits, and trusted
    trajectory subsegments.  Each returned candidate is then evaluated by the
    ordinary point evaluator so quality metrics have exactly the same native
    ledger as a stored imaging product.
    """

    if max_evaluations <= 0:
        return [], {"native_evaluations": 0, "native_candidates": 0, "native_status": "budget_exhausted"}
    pair = _source_history(source)
    if pair is None:
        return [], {"native_evaluations": 0, "native_candidates": 0, "native_status": "source_not_replayable"}
    history, frames = pair
    from .evaluator import _evaluate_resolved_point
    from .opportunities import search_opportunities
    from .resources import ImagingResourceError

    search_request = dict(request)
    search_request.pop("opportunity_epoch_s", None)
    search_request.pop("opportunity_epoch_utc", None)
    search_request["view_kind"] = "collection_opportunities"
    try:
        search = search_opportunities(
            history,
            frames,
            point,
            search_request,
            time_bounds_s=(start_s, end_s),
            candidate_cadence_s=cadence_s,
            transition_tolerance_s=tolerance_s,
            maximum_sample_gap_s=request.get("maximum_sample_gap_s"),
            max_candidates=max_evaluations,
            max_windows_per_interval=max_evaluations,
            _broadside_context=broadside_context,
        )
    except ImagingResourceError as exc:
        return [], {
            "native_evaluations": 0,
            "native_candidates": 0,
            "native_status": "resource_capped",
            "native_partial": True,
            "native_error": str(exc),
            "native_provenance": {"resource_cap": str(exc)},
            "crossing_refinement_tolerance_s": tolerance_s,
            "crossings_refined_by_native_solver": False,
            "quality_crossings": "resource_cap_unknown",
        }
    parents = {
        str(item["acquisition_id"]): dict(item)
        for item in (request.get("acquisitions") or ())
        if isinstance(item, Mapping) and item.get("acquisition_id") is not None
    }
    concrete = {
        key: value
        for key, value in search_request.items()
        if key not in {"opportunity_epoch_s", "opportunity_epoch_utc", "points", "grid"}
    }
    concrete["pointing"] = {"mode": "nadir"}
    rows: list[Mapping[str, Any]] = []
    contexts: list[dict[str, Any]] = []
    evaluations = 0
    for candidate in search.candidates:
        if evaluations >= max_evaluations:
            break
        candidate_id = str(candidate.candidate_id)
        generated = _resolve_candidate_acquisition(
            candidate,
            search_request,
            parents.get(str(candidate.acquisition_id), {}),
            candidate_id,
        )
        _prepare_candidate_scene(generated, request, point)
        child_request = dict(concrete)
        child_request["acquisitions"] = [generated]
        # Candidate support is the geometry-complete, interpolation-safe span
        # used by the existing evaluator. It is keyed by generated ID.
        native_rows = _evaluate_resolved_point(
            history,
            frames,
            point,
            child_request,
            {candidate_id: candidate.support},
        )
        evaluations += 1
        for row in native_rows:
            enriched = {
                **dict(row),
                "candidate_id": candidate_id,
                "candidate_center_s": float(getattr(candidate, "center_s", 0.5 * (candidate.start_s + candidate.end_s))),
                "candidate_cadence_s": cadence_s,
                "support_start_s": float(candidate.support_start_s),
                "support_end_s": float(candidate.support_end_s),
            }
            rows.append(enriched)
            contexts.append({
                "candidate": candidate,
                "generated": generated,
                "row": enriched,
                "status": None if classify is None else _row_status(enriched, classify)[0],
            })
    native_metadata = {
        "native_evaluations": evaluations,
        "native_candidates": len(search.candidates),
        "native_status": search.status,
        "native_partial": bool(search.partial),
        "native_rejected_intervals": int(search.rejected_intervals),
        "native_provenance": dict(search.provenance),
        "crossing_refinement_tolerance_s": tolerance_s,
        "crossings_refined_by_native_solver": True,
        "quality_crossings": "sampled_candidate_boundaries",
        "_candidate_contexts": contexts,
        "_support_intervals": [
            {"start_s": float(item.get("start_s")), "end_s": float(item.get("end_s")),
             "acquisition_id": item.get("acquisition_id"), "segment_index": item.get("segment_index")}
            for item in getattr(search, "intervals", ())
            if isinstance(item, Mapping) and item.get("start_s") is not None and item.get("end_s") is not None
        ],
    }
    return rows, native_metadata


def _candidate_parent_key(candidate: Any) -> tuple[Any, Any, Any, Any]:
    return (
        getattr(candidate, "acquisition_id", None),
        getattr(candidate, "source_interval_index", None),
        round(float(getattr(candidate, "support_start_s", 0.0)), 9),
        round(float(getattr(candidate, "support_end_s", 0.0)), 9),
    )


def _probe_candidate_epoch(
    source: Any,
    request: Mapping[str, Any],
    point: Any,
    *,
    left_s: float,
    right_s: float,
    search_start_s: float,
    search_end_s: float,
    cadence_s: float,
    tolerance_s: float,
    broadside_context: Any = None,
    parent_acquisition_id: Any = None,
    source_interval_index: Any = None,
) -> tuple[str | None, dict[str, Any], Mapping[str, Any] | None]:
    """Evaluate one exact candidate centered at an epoch inside a bracket."""

    pair = _source_history(source)
    if pair is None:
        return None, {"reason": "source_not_replayable"}, None
    history, frames = pair
    from .evaluator import _evaluate_resolved_point
    from .opportunities import search_opportunities

    midpoint = 0.5 * (left_s + right_s)
    probe_request = dict(request)
    probe_request.pop("opportunity_epoch_utc", None)
    probe_request["opportunity_epoch_s"] = midpoint
    probe_request["view_kind"] = "collection_opportunities"
    try:
        search = search_opportunities(
            history,
            frames,
            point,
            probe_request,
            # The bisection bracket locates the quality transition. The
            # parent support band remains the physical search window so a
            # complete aperture can still fit when the bracket is narrow.
            time_bounds_s=(search_start_s, search_end_s),
            candidate_cadence_s=max(cadence_s, right_s - left_s),
            transition_tolerance_s=tolerance_s,
            maximum_sample_gap_s=request.get("maximum_sample_gap_s"),
            max_candidates=1,
            max_windows_per_interval=1,
            _broadside_context=broadside_context,
        )
    except (TypeError, ValueError, RuntimeError) as exc:
        return None, {"reason": "probe_search_error", "error": f"{type(exc).__name__}:{exc}"}, None
    candidates = tuple(search.candidates)
    if parent_acquisition_id is not None or source_interval_index is not None:
        candidates = tuple(
            item for item in candidates
            if (parent_acquisition_id is None or getattr(item, "acquisition_id", None) == parent_acquisition_id)
            and (source_interval_index is None or getattr(item, "source_interval_index", None) == source_interval_index)
        )
    if not candidates:
        return None, {
            "reason": "probe_parent_mismatch" if search.candidates else "midpoint_no_admissible_candidate",
            "opportunity_epoch_s": midpoint,
            "parent_acquisition_id": parent_acquisition_id,
        }, None
    candidate = candidates[0]
    parents = {
        str(item["acquisition_id"]): dict(item)
        for item in (request.get("acquisitions") or ())
        if isinstance(item, Mapping) and item.get("acquisition_id") is not None
    }
    candidate_id = str(candidate.candidate_id)
    generated = _resolve_candidate_acquisition(
        candidate,
        probe_request,
        parents.get(str(candidate.acquisition_id), {}),
        candidate_id,
    )
    _prepare_candidate_scene(generated, request, point)
    child_request = {
        key: value for key, value in probe_request.items()
        if key not in {"opportunity_epoch_s", "opportunity_epoch_utc", "points", "grid"}
    }
    child_request["pointing"] = {"mode": "nadir"}
    child_request["acquisitions"] = [generated]
    try:
        evaluated = _evaluate_resolved_point(
            history, frames, point, child_request,
            {candidate_id: candidate.support},
        )
    except (TypeError, ValueError, RuntimeError) as exc:
        return None, {"reason": "probe_evaluation_error", "error": f"{type(exc).__name__}:{exc}"}, None
    if not evaluated:
        return None, {"reason": "midpoint_quality_unavailable", "opportunity_epoch_s": midpoint}, None
    row = dict(min(evaluated, key=lambda item: abs(float(item.get("start_s", midpoint)) - midpoint)))
    row["candidate_center_s"] = midpoint
    row["candidate_id"] = candidate_id
    row["support_start_s"] = float(candidate.support_start_s)
    row["support_end_s"] = float(candidate.support_end_s)
    return "available", {
        "opportunity_epoch_s": midpoint,
        "parent_acquisition_id": candidate.acquisition_id,
    }, row


def _refine_quality_crossings(
    source: Any,
    request: Mapping[str, Any],
    point: Any,
    contexts: Sequence[Mapping[str, Any]],
    classify: Callable[[Mapping[str, Any]], Any],
    *,
    tolerance_s: float,
    cadence_s: float,
    budget: int,
    broadside_context: Any = None,
) -> tuple[list[dict[str, Any]], int, list[dict[str, Any]], list[dict[str, Any]]]:
    """Bisect status changes between native candidates in one support band."""

    if budget <= 0 or not contexts:
        return [], 0, [], []
    grouped: dict[tuple[Any, Any, Any, Any], list[Mapping[str, Any]]] = {}
    for context in contexts:
        status = context.get("status")
        candidate = context.get("candidate")
        if status not in _STATUSES or candidate is None:
            continue
        grouped.setdefault(_candidate_parent_key(candidate), []).append(context)
    brackets: list[dict[str, Any]] = []
    evaluations = 0
    probe_records: list[dict[str, Any]] = []
    probe_unknown: list[dict[str, Any]] = []
    for key, values in grouped.items():
        ordered = sorted(values, key=lambda item: float(getattr(item["candidate"], "center_s", 0.0)))
        for left_context, right_context in zip(ordered, ordered[1:]):
            left_candidate = left_context["candidate"]
            right_candidate = right_context["candidate"]
            left_status = left_context["status"]
            right_status = right_context["status"]
            # An unknown native candidate is a hard boundary.  Pairing the
            # known samples on either side would manufacture a threshold
            # crossing through an unobserved quality state.
            if left_status not in {"qualifying", "nonqualifying"} or right_status not in {"qualifying", "nonqualifying"}:
                continue
            if left_status == right_status:
                continue
            left = float(left_candidate.center_s)
            right = float(right_candidate.center_s)
            if right <= left + tolerance_s:
                continue
            support_left = max(float(left_candidate.support_start_s), float(right_candidate.support_start_s))
            support_right = min(float(left_candidate.support_end_s), float(right_candidate.support_end_s))
            if support_right <= support_left + tolerance_s or left < support_left - _EPS or right > support_right + _EPS:
                continue
            original_left, original_right = left, right
            probe_rows: list[dict[str, Any]] = []
            reason = None
            while right - left > tolerance_s and evaluations < budget:
                status_marker, probe_evidence, probe_row = _probe_candidate_epoch(
                    source,
                    request,
                    point,
                    left_s=left,
                    right_s=right,
                    search_start_s=support_left,
                    search_end_s=support_right,
                    cadence_s=cadence_s,
                    tolerance_s=tolerance_s,
                    broadside_context=broadside_context,
                    parent_acquisition_id=key[0],
                    source_interval_index=key[1],
                )
                evaluations += 1
                if probe_row is None:
                    reason = str(probe_evidence.get("reason", "probe_unknown"))
                    break
                probe_status, probe_quality = _row_status(probe_row, classify)
                probe_epoch = 0.5 * (left + right)
                probe_evidence = {
                    **probe_quality,
                    "evidence_kind": "quality_threshold_probe",
                    "probe_epoch_s": probe_epoch,
                    "observation_id": probe_row.get("observation_id"),
                    "acquisition_id": probe_row.get("acquisition_id"),
                    "candidate_id": probe_row.get("candidate_id"),
                    "parent_acquisition_id": probe_evidence.get("parent_acquisition_id"),
                    "mode": probe_row.get("mode"),
                    "metrics": _scientific_metrics(probe_row),
                }
                for field in ("quality", "provenance", "metadata"):
                    if field in probe_row and field not in probe_evidence:
                        probe_evidence[field] = probe_row[field]
                try:
                    probe_start, probe_end = _span(probe_row, name="quality_probe")
                except (TypeError, ValueError):
                    probe_start, probe_end = probe_epoch, probe_epoch + _EPS
                probe_rows.append({
                    "epoch_s": probe_epoch,
                    "status": probe_status,
                    "observation_id": probe_row.get("observation_id"),
                    "candidate_id": probe_row.get("candidate_id"),
                    "parent_acquisition_id": probe_evidence.get("parent_acquisition_id"),
                    "quality": probe_row.get("quality"),
                    "evidence": probe_quality,
                    "metrics": _scientific_metrics(probe_row),
                })
                if probe_status in {"qualifying", "nonqualifying"}:
                    probe_completion = bool(
                        probe_row.get("observation_id") and _scientific_metrics(probe_row)
                    )
                    probe_records.append({
                        "start_s": probe_start,
                        "end_s": probe_end,
                        "status": probe_status,
                        "evidence": probe_evidence,
                        "start_witness": probe_evidence,
                        "end_witness": probe_evidence,
                        "start_censored": bool(probe_row.get("start_censored", False)),
                        "end_censored": bool(probe_row.get("end_censored", False)),
                        **({"completion_source": "native_probe", "completion_s": probe_end}
                           if probe_completion else {}),
                    })
                if probe_status == left_status:
                    left = 0.5 * (left + right)
                elif probe_status == right_status:
                    right = 0.5 * (left + right)
                else:
                    reason = "probe_quality_unknown"
                    break
            if reason is None and right - left > tolerance_s:
                reason = "quality_crossing_budget_exhausted"
            brackets.append({
                "left_center_s": original_left,
                "right_center_s": original_right,
                "refined_start_s": left,
                "refined_end_s": right,
                "refined_epoch_s": 0.5 * (left + right),
                "status_before": left_status,
                "status_after": right_status,
                "tolerance_s": tolerance_s,
                "support_start_s": support_left,
                "support_end_s": support_right,
                "parent_acquisition_id": key[0],
                "probe_count": len(probe_rows),
                "probes": probe_rows,
                "disposition": "refined" if reason is None and right - left <= tolerance_s else "unknown",
                **({"reason": reason} if reason is not None else {}),
            })
            # Even a refined bracket is an uncertainty interval: the native
            # probes establish its sides to the requested tolerance, not the
            # quality state at every instant between them.
            probe_unknown.append({
                "start_s": left,
                "end_s": right,
                "reason": reason or "quality_threshold_bracket",
                "evidence": {
                    "evidence_kind": "quality_threshold_bracket",
                    "left_status": left_status,
                    "right_status": right_status,
                    "left_center_s": original_left,
                    "right_center_s": original_right,
                    "tolerance_s": tolerance_s,
                    "parent_acquisition_id": key[0],
                },
            })
            if evaluations >= budget:
                break
        if evaluations >= budget:
            break
    return brackets, evaluations, probe_records, probe_unknown


def search_quality_intervals(
    source: Any,
    request: Mapping[str, Any],
    point: Any,
    receipt: Mapping[str, Any] | None,
    rows: Sequence[Mapping[str, Any]] | None,
    classify: Callable[[Mapping[str, Any]], Any],
    start_s: float,
    end_s: float,
    *,
    cadence_s: float,
    tolerance_s: float,
    max_evaluations: int,
    broadside_context: Any = None,
    include_end_gaps: bool = False,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    """Derive quality-qualified intervals from completed-trajectory evidence.

    ``rows`` are complete collection or candidate observation records.  The
    classifier owns metric thresholds and returns ``qualifying``,
    ``nonqualifying`` or ``unknown`` with optional evidence.  The function
    never fills an unobserved span with a quality result.  A receipt marked
    partial or containing a trajectory gap makes the corresponding searched
    span unresolved even when candidate rows exist.

    The ``source``, ``request``, and ``point`` arguments are retained in the
    contract so callers can bind this result to a source identity and target.
    This reducer itself does not propagate or recompute sensor physics.
    """

    if not isinstance(request, Mapping):
        raise TypeError("request must be a mapping.")
    window_start, window_end = _number(start_s, "start_s"), _number(end_s, "end_s")
    if window_end <= window_start:
        raise ValueError("end_s must exceed start_s.")
    cadence = _number(cadence_s, "cadence_s", positive=True)
    tolerance = _number(tolerance_s, "tolerance_s", positive=True)
    if isinstance(max_evaluations, bool) or int(max_evaluations) != max_evaluations or max_evaluations < 0:
        raise ValueError("max_evaluations must be a nonnegative integer.")
    searched_start, searched_end = _receipt_bounds(receipt, window_start, window_end)
    receipt_disjoint = searched_end <= searched_start + _EPS
    if receipt_disjoint:
        # A stored receipt can legitimately describe a disjoint sub-window
        # (for example, a point query outside a declared segment).  The
        # requested window is then entirely outside the evidence domain; do
        # not turn that into an input error or a false no-opportunity claim.
        searched_start, searched_end = window_start, window_end

    records = list(rows or ())
    stored_records = list(records)
    boundary_records: list[Mapping[str, Any]] = []
    native_metadata: dict[str, Any] = {}
    native_no_opportunity = False
    native_contexts: list[Mapping[str, Any]] = []
    native_support_intervals: list[Mapping[str, Any]] = []
    support_exclusion_certified = False
    support_exclusion_basis = "none"
    quality_brackets: list[dict[str, Any]] = []
    quality_probe_records: list[dict[str, Any]] = []
    quality_probe_unknown: list[dict[str, Any]] = []
    quality_probe_evaluations = 0
    # A source-backed call uses the native evaluator. This is required for
    # threshold crossing probes even when a stored product has the same
    # candidate cadence. Refinement is an API-level concern; do not put an
    # internal control field into the normalized imaging request.
    if _source_history(source) is not None and not receipt_disjoint:
        native_rows, native_metadata = _native_candidate_rows(
            source,
            request,
            point,
            start_s=searched_start,
            end_s=searched_end,
            cadence_s=cadence,
            tolerance_s=tolerance,
            max_evaluations=int(max_evaluations),
            classify=classify,
            broadside_context=broadside_context,
        )
        native_contexts = list(native_metadata.pop("_candidate_contexts", ()))
        native_support_intervals = list(native_metadata.pop("_support_intervals", ()))
        # Native rows are authoritative for the requested cadence, but a
        # report window may cut through a previously evaluated complete
        # aperture. Retain those stored boundary rows alongside the fresh
        # cadence run; otherwise a native candidate found inside the window
        # would silently discard the physical look that straddles its edge.
        if native_rows:
            native_keys = {
                (row.get("observation_id"), float(row.get("start_s")), float(row.get("end_s")))
                for row in native_rows
                if isinstance(row, Mapping) and row.get("start_s") is not None and row.get("end_s") is not None
            }
            for row in stored_records:
                if not isinstance(row, Mapping):
                    continue
                try:
                    row_start, row_end = _span(row, name="stored boundary row")
                except (TypeError, ValueError):
                    continue
                if row_start >= searched_start - _EPS and row_end <= searched_end + _EPS:
                    continue
                key = (row.get("observation_id"), row_start, row_end)
                if key not in native_keys:
                    boundary_records.append(row)
            records = native_rows
        elif stored_records:
            # Stored rows remain useful when native evaluation returns no
            # candidate because a previous product recorded an explicit
            # no-opportunity receipt.
            records = stored_records
        native_no_opportunity = (
            not native_rows
            and native_metadata.get("native_status") == "no_opportunity"
            and not native_metadata.get("native_partial", False)
        )
        remaining_budget = max(0, int(max_evaluations) - int(native_metadata.get("native_evaluations", 0)))
        if native_contexts and remaining_budget:
            (
                quality_brackets,
                quality_probe_evaluations,
                quality_probe_records,
                quality_probe_unknown,
            ) = _refine_quality_crossings(
                source,
                request,
                point,
                native_contexts,
                classify,
                tolerance_s=tolerance,
                cadence_s=cadence,
                budget=remaining_budget,
                broadside_context=broadside_context,
            )
    if int(max_evaluations) == 0:
        records = []
        boundary_records = []
        budget_truncated = bool(rows)
    elif len(records) > int(max_evaluations):
        records = records[: int(max_evaluations)]
        budget_truncated = True
    else:
        budget_truncated = False
    qualifying: list[dict[str, Any]] = []
    nonqualifying: list[dict[str, Any]] = []
    unknown: list[dict[str, Any]] = _receipt_unknown_spans(receipt, searched_start, searched_end)
    if receipt_disjoint:
        unknown.append({"start_s": window_start, "end_s": window_end, "reason": "outside_search_window"})
    evaluated_spans: list[dict[str, Any]] = []
    report_records = [*records, *boundary_records]
    for index, row in enumerate(report_records):
        if not isinstance(row, Mapping):
            raise TypeError("rows must contain mappings.")
        row_start, row_end = _span(row, name=f"rows[{index}]")
        clipped = _clip_span(row_start, row_end, searched_start, searched_end)
        if clipped is None:
            continue
        left, right = clipped
        evaluated_spans.append({"start_s": left, "end_s": right})
        status, evidence = _row_status(row, classify)
        record_evidence = {
            **evidence,
            "observation_id": row.get("observation_id"),
            "acquisition_id": row.get("acquisition_id"),
            "mode": row.get("mode"),
            "metrics": _scientific_metrics(row),
        }
        # Only a native candidate row has a physical, evaluated acquisition
        # end. Stored legacy boundary rows may carry a span but no witness
        # tying that end to a complete collection and therefore remain
        # support evidence only.
        provenance = row.get("provenance")
        native_candidate = bool(row.get("candidate_id")) or (
            isinstance(provenance, Mapping)
            and provenance.get("evaluator_contract") == "oel.earth-imaging-evaluator.v1"
        )
        if native_candidate and row.get("observation_id") and record_evidence["metrics"]:
            record_evidence.update({
                "completion_source": "native_candidate",
                "aperture_start_s": row_start,
                "aperture_end_s": row_end,
                "completion_s": row_end,
                "acquisition_end_s": row_end,
            })
        for field in ("candidate_id", "candidate_center_s", "quality", "provenance", "metadata"):
            if field in row and field not in record_evidence:
                record_evidence[field] = row[field]
        record = {
            "start_s": left,
            "end_s": right,
            "evidence": record_evidence,
            "start_witness": record_evidence,
            "end_witness": record_evidence,
            "start_censored": bool(row.get("start_censored", False)) or row_start < searched_start - _EPS,
            "end_censored": bool(row.get("end_censored", False)) or row_end > searched_end + _EPS,
            "completion_event": record_evidence,
        }
        if status == "qualifying":
            qualifying.append(record)
        elif status == "nonqualifying":
            nonqualifying.append(record)
        else:
            unknown.append({"start_s": left, "end_s": right, "reason": evidence.get("reason", "quality_unavailable")})

    # Exact native probes are ordinary evaluator rows, not just crossing
    # metadata.  Keep their complete aperture and threshold witness in the
    # reducer input so a point query can identify the actual look that
    # established a side of the crossing.
    for probe in quality_probe_records:
        status = probe.get("status")
        probe_start_raw = float(probe["start_s"])
        probe_end_raw = float(probe["end_s"])
        clipped_probe = _clip_span(probe_start_raw, probe_end_raw, searched_start, searched_end)
        if clipped_probe is None:
            continue
        probe_start, probe_end = clipped_probe
        probe_evidence = _copy_evidence(probe.get("evidence"))
        if probe.get("completion_source"):
            probe_evidence.update({
                "completion_source": probe.get("completion_source"),
                "completion_s": probe.get("completion_s", probe_end_raw),
                "acquisition_end_s": probe.get("completion_s", probe_end_raw),
                "metrics": _copy_evidence(probe.get("metrics")),
            })
        record = {
            "start_s": probe_start,
            "end_s": probe_end,
            "evidence": probe_evidence,
            "start_witness": _copy_evidence(probe.get("start_witness", probe_evidence)),
            "end_witness": _copy_evidence(probe.get("end_witness", probe_evidence)),
            "start_censored": bool(probe.get("start_censored", False)) or probe_start_raw < searched_start - _EPS,
            "end_censored": bool(probe.get("end_censored", False)) or probe_end_raw > searched_end + _EPS,
            "completion_event": probe_evidence if probe.get("completion_source") else {},
        }
        if status == "qualifying":
            qualifying.append(record)
        elif status == "nonqualifying":
            nonqualifying.append(record)
    unknown.extend(quality_probe_unknown)

    # A complete no-opportunity receipt is a proven negative over its searched
    # span. A candidate search with no rows is otherwise unknown because the
    # quality metric may never have been evaluated.
    receipt_provenance = receipt.get("provenance", {}) if isinstance(receipt, Mapping) else {}
    if not isinstance(receipt_provenance, Mapping):
        receipt_provenance = {}
    native_provenance = native_metadata.get("native_provenance", {})
    if not isinstance(native_provenance, Mapping):
        native_provenance = {}
    search_provenance = native_provenance
    if not search_provenance and isinstance(receipt, Mapping):
        search_provenance = receipt_provenance
    search_name = str(search_provenance.get("search", "")) if isinstance(search_provenance, Mapping) else ""
    support_exclusion_certified = bool(
        isinstance(search_provenance, Mapping)
        and (
            search_provenance.get("support_exclusion_certified")
            or search_provenance.get("no_opportunity_certified")
            or "independent_broadside" in search_name
            or "broadside_fixed_roll" in search_name
        )
    )
    support_exclusion_basis = (
        "certified_native_broadside_support"
        if support_exclusion_certified else "sampled_geometry_support_not_certified"
    )
    receipt_partial = bool(receipt.get("partial")) if isinstance(receipt, Mapping) else False
    no_opportunity_proven = (
        not native_metadata.get("native_partial", False)
        and not receipt_partial
        and int(native_provenance.get("searched_window_count", 1) or 1) == 1
        and not bool(native_provenance.get("declared_segments"))
        and int(receipt_provenance.get("searched_window_count", 1) or 1) == 1
        and not bool(receipt_provenance.get("declared_segments"))
        and support_exclusion_certified
    )
    no_opportunity = (
        native_no_opportunity
        or (
            isinstance(receipt, Mapping)
            and receipt.get("status") == "no_opportunity"
            and not receipt.get("partial")
        )
    ) and no_opportunity_proven
    if no_opportunity and not records and not unknown:
        nonqualifying.append({"start_s": searched_start, "end_s": searched_end, "reason": "no_opportunity"})
    elif not no_opportunity and not receipt_disjoint:
        # Candidate windows are discrete. Their complement cannot be treated as
        # a failed quality test, even when the search receipt is complete.
        candidate_complement = _complement(evaluated_spans, searched_start, searched_end, reason="quality_not_evaluated_between_candidates")
        native_complete = (
            native_metadata.get("native_status") == "complete"
            and not native_metadata.get("native_partial", False)
        )
        receipt_complete = isinstance(receipt, Mapping) and receipt.get("status") == "complete" and not receipt.get("partial")
        # Only a separately certified ledger can turn the complement of a
        # native geometry support interval into a known exclusion.  Ordinary
        # EO/spotlight support is sampled on the trajectory/discovery cadence;
        # retain its complement as resolution-limited unknown evidence.
        if (native_complete or receipt_complete) and support_exclusion_certified:
            support_values = native_support_intervals
            if not support_values and isinstance(receipt, Mapping):
                support_values = [item for item in receipt.get("intervals", ()) if isinstance(item, Mapping)]
            known_no_support: list[dict[str, Any]] = []
            if support_values:
                for domain_start, domain_end in _support_domains(request, searched_start, searched_end):
                    domain_support = []
                    for item in support_values:
                        try:
                            left = max(domain_start, float(item.get("start_s")))
                            right = min(domain_end, float(item.get("end_s")))
                        except (TypeError, ValueError, OverflowError):
                            continue
                        if right > left + _EPS:
                            domain_support.append({"start_s": left, "end_s": right})
                    known_no_support.extend(_complement(
                        domain_support,
                        domain_start,
                        domain_end,
                        reason="no_admissible_geometry_support",
                    ))
            nonqualifying.extend(known_no_support)
            unknown.extend(_subtract_spans(candidate_complement, known_no_support))
        else:
            unknown.extend(
                {
                    **item,
                    "reason": (
                        "sampled_geometry_support_not_certified"
                        if native_support_intervals or (isinstance(receipt, Mapping) and receipt.get("intervals"))
                        else item.get("reason", "quality_not_evaluated_between_candidates")
                    ),
                }
                for item in candidate_complement
            )

    if budget_truncated:
        unknown.append({"start_s": searched_start, "end_s": searched_end, "reason": "quality_evaluation_budget_truncated"})
    if native_metadata.get("native_partial"):
        unknown.append({"start_s": searched_start, "end_s": searched_end, "reason": "native_search_partial"})
    unknown = _merge_unknown(unknown, tolerance_s=tolerance)
    # Do not collapse adjacent/overlapping qualifying observations here.
    # ``reduce_quality_intervals`` owns the union and boundary-witness logic;
    # returning the raw rows preserves both sides of a threshold and keeps
    # their aperture/provenance records available to the interval store.
    qualifying = sorted(
        qualifying,
        key=lambda row: (float(row["start_s"]), float(row["end_s"]), str(row.get("evidence", {}).get("observation_id", ""))),
    )
    nonqualifying = _merge_unknown(nonqualifying, tolerance_s=tolerance)

    # The requested span outside the search receipt is unresolved. Preserve
    # this distinction for point and map consumers that ask for a larger range.
    if searched_start > window_start + _EPS:
        unknown.append({"start_s": window_start, "end_s": searched_start, "reason": "outside_search_window"})
    if searched_end < window_end - _EPS:
        unknown.append({"start_s": searched_end, "end_s": window_end, "reason": "outside_search_window"})
    unknown = _merge_unknown(unknown, tolerance_s=tolerance)
    partial = bool(unknown) or bool(budget_truncated) or bool(receipt and receipt.get("partial"))
    status = "partial" if partial else ("qualifying" if qualifying else "no_qualifying_interval")
    evaluation_count = (
        int(native_metadata.get("native_evaluations", len(records)))
        + quality_probe_evaluations
    )
    inside_support_resolution = cadence
    if isinstance(native_provenance, Mapping):
        try:
            declared_resolution = float(native_provenance.get("candidate_spacing_upper_bound_s", cadence))
            if math.isfinite(declared_resolution) and declared_resolution > 0.0:
                inside_support_resolution = min(cadence, declared_resolution)
        except (TypeError, ValueError, OverflowError):
            pass
    metadata = {
        "status": status,
        "searched_start_s": searched_start,
        "searched_end_s": searched_end,
        "requested_start_s": window_start,
        "requested_end_s": window_end,
        "include_end_gaps": bool(include_end_gaps),
        "candidate_cadence_s": cadence,
        "transition_tolerance_s": tolerance,
        "evaluated_row_count": len(report_records),
        # ``evaluations`` is the shared native-work count, including exact
        # threshold probes, rather than only the number of returned rows.
        "evaluations": evaluation_count,
        "max_evaluations": int(max_evaluations),
        "budget_truncated": budget_truncated,
        "partial": partial,
        "evidence_basis": "complete_collection_windows" if not unknown else "sampled_collection_windows_with_unresolved_spans",
        "quality_continuity_established": not unknown,
        "source_bound": source is not None,
        "request_bound": True,
        "point_bound": point is not None,
        "unknown_span_count": len(unknown),
        "nonqualifying_span_count": len(nonqualifying),
        "nonqualifying_intervals": nonqualifying,
        "strict_verified_intervals": qualifying,
        "support_exclusion_certified": support_exclusion_certified,
        "support_exclusion_basis": support_exclusion_basis,
        "quality_threshold_brackets": quality_brackets,
        "quality_bracket_count": len(quality_brackets),
        "quality_probe_evaluations": quality_probe_evaluations,
        "quality_probe_observations": quality_probe_records,
        "quality_probe_unknown_spans": quality_probe_unknown,
        "search_window_disjoint_from_receipt": receipt_disjoint,
        "inside_support_resolution_s": inside_support_resolution,
        **native_metadata,
    }
    estimated_max_gap_s, estimated_max_gap, estimated_gap_reduction = _estimated_max_gap(
        qualifying, window_start, window_end, quality_brackets,
        include_end_gaps=include_end_gaps,
    )
    metadata["cadence_approximation"] = {
        "intervals": list(qualifying),
        "estimated_qualifying_intervals": list(qualifying),
        "unknown_intervals": list(unknown),
        "estimated_unknown_intervals": list(unknown),
        "basis": "native_candidate_windows_at_requested_cadence",
        "cadence_s": cadence,
        "inside_support_resolution_s": metadata["inside_support_resolution_s"],
        "boundary_brackets": list(quality_brackets),
        "maximum_gap_s": estimated_max_gap_s,
        "maximum_gap": estimated_max_gap,
        "gap_reduction": estimated_gap_reduction,
        "maximum_gap_definition": "largest gap between sampled qualifying apertures; unresolved spans are not verified failures",
        "verified": False,
    }
    metadata["estimated_max_gap_s"] = estimated_max_gap_s
    metadata["estimated_max_gap"] = estimated_max_gap
    metadata["estimated_gap_reduction"] = estimated_gap_reduction
    return qualifying, unknown, metadata


__all__ = ["search_quality_intervals"]
