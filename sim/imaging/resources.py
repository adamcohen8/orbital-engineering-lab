"""Bounded work estimates for retrospective Earth-imaging products.

The imaging API evaluates a completed trajectory at one or more literal Earth
points.  A request may describe a sparse set of points or a HEALPix selection,
and each acquisition may use a different portion of the retained history.
This module computes a small, deterministic receipt for that work before the
API materializes the selected points.

The estimate is deliberately an upper bound.  Literal points and selected
grid cells are counted independently because a grid center may duplicate a
literal point; the later product de-duplicates those keys.  Discovery epochs
mirror the evaluator's boundary-inclusive sampling rule (history epochs in a
window plus its two declared boundaries and adjacent retained samples).  A
finer declared discovery cadence raises the estimate but never hides retained
history epochs.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np


class ImagingResourceError(ValueError):
    """Raised when an imaging request exceeds its declared work envelope."""


# These are intentionally finite operating bounds for the current API.  The
# product writer stores one point-observation row per point/acquisition, so the
# API cannot safely accept an unbounded global grid merely because spatial.py
# can stream its centers.  A request may lower or explicitly raise these
# values through ``limits`` when the caller owns the resulting resource
# budget; the receipt records the effective values used for that decision.
DEFAULT_IMAGING_LIMITS: dict[str, int] = {
    "max_points": 250_000,
    "max_acquisitions": 4_096,
    "max_segments": 10_000,
    "max_history_epochs": 5_000_000,
    "max_discovery_epochs": 10_000_000,
    "max_candidate_evaluations": 50_000_000,
    # Independent broadside evaluates the along-track sign function for every
    # selected point against every retained trajectory epoch.  This separate
    # bound prevents that vectorized dot-product work from being hidden by the
    # ordinary candidate-evaluation budget.
    "max_broadside_dot_samples": 100_000_000,
    "max_estimated_bytes": 4_000_000_000,
    "max_grid_peak_bytes": 512_000_000,
}

_LIMIT_ALIASES = {
    "max_point_count": "max_points",
    "max_grid_cells": "max_points",
    "max_acquisition_count": "max_acquisitions",
    "max_history_epoch_count": "max_history_epochs",
    "max_discovery_epoch_count": "max_discovery_epochs",
    "max_evaluations": "max_candidate_evaluations",
    "max_broadside_samples": "max_broadside_dot_samples",
    "max_shared_broadside_samples": "max_broadside_dot_samples",
    "max_memory_bytes": "max_estimated_bytes",
}
_KNOWN_LIMITS = frozenset(DEFAULT_IMAGING_LIMITS) | frozenset(_LIMIT_ALIASES) | {
    # This is an evaluator quality limit, not a work bound, but it already
    # lives in the request-level ``limits`` mapping.
    "maximum_resolution_m",
}


def _uses_independent_broadside(request: Mapping[str, Any]) -> bool:
    """Whether a request uses the shared free-start stripmap search."""

    pointing = request.get("pointing")
    if not isinstance(pointing, Mapping):
        return False
    # Keep aliases in lockstep with the evaluator's request contract.  The
    # local import avoids a module cycle while retaining one normalization
    # rule for ``mode`` and ``kind``.
    from .evaluator import _pointing_mode

    return _pointing_mode(pointing) == "independent_broadside"


def _uses_independent_target(request: Mapping[str, Any]) -> bool:
    """Whether a request resolves a concrete pointing independently per cell."""

    pointing = request.get("pointing")
    if not isinstance(pointing, Mapping):
        return False
    from .evaluator import _is_independent_target_pointing

    return _is_independent_target_pointing(pointing)


def _uses_shared_broadside(request: Mapping[str, Any]) -> bool:
    """Whether the selected policy uses the shared along-track solver."""

    if _uses_independent_broadside(request):
        return True
    if not _uses_independent_target(request):
        return False
    payload = request.get("payload")
    if not isinstance(payload, Mapping):
        return False
    mode = str(payload.get("mode", request.get("mode", ""))).strip().lower()
    return mode == "stripmap"


def _finite(value: Any, field: str) -> float:
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{field} must be a finite number.")
    try:
        result = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{field} must be a finite number.") from exc
    if not math.isfinite(result):
        raise ValueError(f"{field} must be a finite number.")
    return result


def _positive_integer(value: Any, field: str) -> int:
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{field} must be a positive integer.")
    try:
        integer = int(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{field} must be a positive integer.") from exc
    if integer != value or integer <= 0:
        raise ValueError(f"{field} must be a positive integer.")
    return integer


def normalize_resource_limits(value: Mapping[str, Any] | None) -> dict[str, int]:
    """Return effective integer bounds for an imaging work request.

    ``maximum_resolution_m`` is retained in the request's normal limits map,
    but is intentionally omitted from this receipt's numeric work bounds.
    Unknown keys fail closed so a misspelled safety bound cannot silently be
    ignored.
    """

    if value is None:
        return dict(DEFAULT_IMAGING_LIMITS)
    if not isinstance(value, Mapping):
        raise ValueError("limits must be a mapping.")
    unknown = sorted(set(value) - _KNOWN_LIMITS)
    if unknown:
        raise ValueError(f"Unknown imaging limits: {unknown}")
    if "maximum_resolution_m" in value:
        resolution = _finite(value["maximum_resolution_m"], "limits.maximum_resolution_m")
        if resolution < 0.0:
            raise ValueError("limits.maximum_resolution_m must be nonnegative.")
    result = dict(DEFAULT_IMAGING_LIMITS)
    parsed_limits: dict[str, int] = {}
    for key, raw in value.items():
        canonical = _LIMIT_ALIASES.get(key, key)
        if canonical == "maximum_resolution_m":
            continue
        parsed = _positive_integer(raw, f"limits.{key}")
        # If both an alias and its canonical name are supplied, the values
        # must agree rather than depending on mapping iteration order.
        if canonical in parsed_limits and parsed_limits[canonical] != parsed:
            raise ValueError(f"limits.{key} conflicts with another alias for limits.{canonical}.")
        parsed_limits[canonical] = parsed
    result.update(parsed_limits)
    return result


def _cadence_s(request: Mapping[str, Any], *, nested: bool = True) -> float | None:
    sampling = request.get("sampling") if nested else None
    if sampling is not None and not isinstance(sampling, Mapping):
        raise ValueError("sampling must be a mapping.")
    values = sampling if isinstance(sampling, Mapping) else request
    candidates = [
        key for key in ("discovery_cadence_s", "cadence_s", "sample_step_s", "step_s")
        if values.get(key) is not None
    ]
    # Opportunity requests use a top-level cadence.  A nested sampling
    # cadence remains authoritative when both forms are present.
    if sampling is not None and not candidates:
        return _cadence_s(request, nested=False)
    if len(candidates) > 1:
        raise ValueError(f"sampling declares multiple discovery cadence fields: {candidates}")
    if not candidates:
        return None
    field_prefix = "sampling" if values is sampling else "request"
    cadence = _finite(values[candidates[0]], f"{field_prefix}.{candidates[0]}")
    if cadence <= 0.0:
        raise ValueError("sampling discovery cadence must be positive.")
    return cadence


def _segment_mapping(segment: Mapping[str, Any], index: int) -> tuple[float, float]:
    start = _finite(segment.get("start_s"), f"segments[{index}].start_s")
    end = _finite(segment.get("end_s"), f"segments[{index}].end_s")
    if end <= start:
        raise ValueError(f"segments[{index}] must have end_s greater than start_s.")
    return start, end


def _segment_bounds(segments: Any, limit: int) -> list[tuple[float, float]]:
    if segments is None:
        return []
    if not isinstance(segments, Sequence) or isinstance(segments, (str, bytes)):
        raise ValueError("segments must be a sequence of mappings.")
    if len(segments) > limit:
        raise ImagingResourceError(f"imaging request has {len(segments)} segments, over max_segments={limit}")
    result = []
    for index, segment in enumerate(segments):
        if not isinstance(segment, Mapping):
            raise ValueError(f"segments[{index}] must be a mapping.")
        start, end = _segment_mapping(segment, index)
        if result and start < result[-1][1]:
            raise ValueError("segments must be sorted and non-overlapping.")
        result.append((start, end))
    return result


def _opportunity_window(request: Mapping[str, Any], history_times_s: np.ndarray) -> tuple[float, float]:
    raw = request.get("opportunity_window_s", request.get("time_window_s"))
    if raw is None:
        return float(history_times_s[0]), float(history_times_s[-1])
    if isinstance(raw, Mapping):
        start_raw, end_raw = raw.get("start_s"), raw.get("end_s")
    elif isinstance(raw, Sequence) and not isinstance(raw, (str, bytes)) and len(raw) == 2:
        start_raw, end_raw = raw
    else:
        raise ValueError("opportunity_window_s must contain start_s and end_s.")
    start, end = _finite(start_raw, "opportunity_window_s[0]"), _finite(end_raw, "opportunity_window_s[1]")
    if end <= start:
        raise ValueError("opportunity_window_s end must exceed its start.")
    if start < float(history_times_s[0]) or end > float(history_times_s[-1]):
        raise ValueError("opportunity_window_s must lie inside the retained history.")
    return start, end


def target_epoch_search_window(epoch: float, duration: float, gap: float, cadence: float | None) -> tuple[float, float]:
    """Include the integration and the samples needed to validate its boundaries."""
    half_width = 0.5 * duration + max(duration, gap, cadence or gap)
    return epoch - half_width, epoch + half_width


def _target_epoch_window(request, acquisition, times):
    if "opportunity_epoch_s" not in request or _uses_shared_broadside(request):
        # A stripmap aperture can contain the epoch even if its crossing
        # occurs outside a minimum-duration interval about that instant.
        return None
    from .evaluator import _sampling_config
    from .opportunities import _required_duration
    epoch = _finite(request["opportunity_epoch_s"], "opportunity_epoch_s")
    if not float(times[0]) <= epoch <= float(times[-1]):
        raise ValueError("opportunity_epoch_s must lie inside the retained history.")
    payload = {**request["payload"], **acquisition.get("payload", {})}
    mode = str(payload["mode"]).strip().lower()
    mode = "framing" if mode in {"eo", "optical", "electro_optical"} else mode
    duration = _required_duration(payload, {**request, **acquisition}, mode)
    sampling = _sampling_config(request, acquisition)
    gap = request.get("maximum_sample_gap_s") or sampling["maximum_sample_gap_s"]
    if gap is None:
        gap = float(np.min(np.diff(times))) * (1.0 + 1e-10)
    return target_epoch_search_window(epoch, duration, gap, sampling["discovery_cadence_s"])


def _sample_epochs(
    history_times_s: np.ndarray,
    start_s: float,
    end_s: float,
) -> np.ndarray:
    """Mirror evaluator discovery samples for one clipped segment."""

    if end_s <= start_s:
        return np.empty(0, dtype=float)
    left = max(0, int(np.searchsorted(history_times_s, start_s - 1.0e-12)) - 1)
    right = int(np.searchsorted(history_times_s, end_s + 1.0e-12, side="right")) + 1
    return np.unique(np.concatenate((history_times_s[left:right], [start_s, end_s])))


@dataclass(frozen=True)
class ImagingResourceEstimate:
    """Serializable preflight receipt for one imaging derivation."""

    literal_point_count: int
    grid_point_count: int
    point_count_upper_bound: int
    acquisition_count: int
    retained_history_epoch_count: int
    discovery_epoch_count: int
    candidate_evaluation_count: int
    estimated_bytes: int
    limits: Mapping[str, int]
    windows: tuple[Mapping[str, Any], ...]
    grid: Mapping[str, Any] | None = None
    action: str = "proceed"
    status: str = "accepted"
    shared_broadside_dot_sample_count: int = 0

    @property
    def point_count(self) -> int:
        return self.point_count_upper_bound

    @property
    def history_epochs(self) -> int:
        return self.retained_history_epoch_count

    @property
    def discovery_epochs(self) -> int:
        return self.discovery_epoch_count

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": 1,
            "action": self.action,
            "status": self.status,
            "literal_point_count": self.literal_point_count,
            "grid_point_count": self.grid_point_count,
            "point_count": self.point_count_upper_bound,
            "point_count_upper_bound": self.point_count_upper_bound,
            "acquisition_count": self.acquisition_count,
            "retained_history_epoch_count": self.retained_history_epoch_count,
            "history_epochs": self.retained_history_epoch_count,
            "discovery_epoch_count": self.discovery_epoch_count,
            "discovery_epochs": self.discovery_epoch_count,
            "candidate_evaluation_count": self.candidate_evaluation_count,
            "shared_broadside_dot_sample_count": self.shared_broadside_dot_sample_count,
            "estimated_bytes": self.estimated_bytes,
            "limits": dict(self.limits),
            "windows": [dict(item) for item in self.windows],
            "grid": None if self.grid is None else dict(self.grid),
            "assumptions": {
                "point_count_is_upper_bound": True,
                "history_epochs_include_retained_samples_only": True,
                "discovery_epochs_include_window_boundaries": True,
                "no_inter_segment_bridging": True,
                "candidate_evaluation_count_is_upper_bound": not bool(self.shared_broadside_dot_sample_count),
                "broadside_work_counts_are_preflight_estimates": bool(self.shared_broadside_dot_sample_count),
                "bytes_formula": (
                    "trajectory_vectors*56 + points*2048 + grid_peak_bytes"
                    if self.shared_broadside_dot_sample_count
                    else "candidate_evaluations*1024 + points*512 + history_epochs*128 + line_timing_values*8"
                ),
                "shared_broadside_dot_formula": (
                    "selected_points * retained_history_epochs_per_window"
                    if self.shared_broadside_dot_sample_count
                    else None
                ),
            },
        }


def estimate_imaging_work(
    request: Mapping[str, Any],
    history_times_s: Sequence[float] | np.ndarray,
    *,
    grid: Any = None,
) -> ImagingResourceEstimate:
    """Estimate request work before point/grid materialization.

    ``grid`` is a precomputed :class:`SpatialResourceEstimate` (or ``None``);
    passing it explicitly keeps this module independent of spatial indexing
    and lets the API perform the grid-specific safety check first.
    """

    if not isinstance(request, Mapping):
        raise ValueError("request must be a mapping.")
    times = np.asarray(history_times_s, dtype=float).reshape(-1)
    if times.size == 0 or np.any(~np.isfinite(times)) or np.any(np.diff(times) <= 0.0):
        raise ValueError("history_times_s must be a finite, strictly increasing sequence.")
    limits = normalize_resource_limits(request.get("limits"))
    independent_target = _uses_independent_target(request)
    collection_view = request.get("view_kind") == "collection_opportunities" or independent_target
    acquisitions = request.get("acquisitions")
    if acquisitions is None and collection_view:
        acquisitions = []
    if not isinstance(acquisitions, Sequence) or isinstance(acquisitions, (str, bytes)):
        raise ValueError("acquisitions must be a sequence for imaging preflight.")
    if not acquisitions and collection_view:
        start, end = _opportunity_window(request, times)
        # Free-start requests have no declared collection IDs.  Count their
        # bounded search window as one acquisition-equivalent so the receipt
        # still reflects the retained history traversed per point.
        acquisitions = [{"acquisition_id": "opportunity_search", "start_s": start, "end_s": end}]
    acquisition_count = len(acquisitions)
    if acquisition_count > limits["max_acquisitions"]:
        raise ImagingResourceError(
            f"imaging request has {acquisition_count} acquisitions, over max_acquisitions="
            f"{limits['max_acquisitions']}"
        )
    declared_segments = _segment_bounds(request.get("segments"), limits["max_segments"])
    request_cadence = _cadence_s(request)
    independent_broadside = _uses_shared_broadside(request)
    literal_points = request.get("points") or ()
    if not isinstance(literal_points, Sequence) or isinstance(literal_points, (str, bytes)):
        raise ValueError("points must be a sequence of literal point mappings.")
    literal_count = len(literal_points)
    grid_count = 0
    grid_receipt = None
    if grid is not None:
        grid_count = int(getattr(grid, "selected_cells", 0))
        grid_receipt = grid.to_dict() if hasattr(grid, "to_dict") else dict(grid)
    point_count = literal_count + grid_count
    if point_count <= 0:
        raise ValueError("The requested point/grid selection is empty.")
    if point_count > limits["max_points"]:
        raise ImagingResourceError(
            f"imaging request selects at most {point_count} points, over max_points="
            f"{limits['max_points']}"
        )

    first, last = float(times[0]), float(times[-1])
    total_history = 0
    total_discovery = 0
    line_rows = 0
    line_timing_values = 0
    windows: list[Mapping[str, Any]] = []
    for acq_index, acquisition in enumerate(acquisitions):
        if not isinstance(acquisition, Mapping):
            raise ValueError(f"acquisitions[{acq_index}] must be a mapping.")
        start = _finite(acquisition.get("start_s"), f"acquisitions[{acq_index}].start_s")
        end = _finite(acquisition.get("end_s"), f"acquisitions[{acq_index}].end_s")
        if end <= start:
            raise ValueError(f"acquisitions[{acq_index}] must have positive duration.")
        if start < first or end > last:
            raise ValueError(f"acquisitions[{acq_index}] lies outside the retained history.")
        target_window = _target_epoch_window(request, acquisition, times) if independent_target else None
        if target_window is not None:
            start = max(start, target_window[0])
            end = min(end, target_window[1])
            if end <= start:
                continue
        left = int(np.searchsorted(times, start - 1.0e-12))
        right = int(np.searchsorted(times, end + 1.0e-12, side="right"))
        history_count = right - left
        cadence = _cadence_s(acquisition, nested=False) or request_cadence
        segment_specs = declared_segments
        if acquisition.get("segments") is not None:
            segment_specs = _segment_bounds(acquisition["segments"], limits["max_segments"])
        segment_epochs: list[np.ndarray] = []
        active_segments = 0
        interior_epochs = 0
        for segment_start, segment_end in segment_specs or [(start, end)]:
            clipped_start = max(start, segment_start)
            clipped_end = min(end, segment_end)
            if clipped_end <= clipped_start:
                continue
            active_segments += 1
            epochs = _sample_epochs(times, clipped_start, clipped_end)
            segment_epochs.append(epochs)
            if cadence is not None and not independent_broadside:
                # Discovery subdivides *each* retained span independently.
                # Ceiling the entire window once misses interior samples.
                if (clipped_end - clipped_start) / cadence > limits["max_discovery_epochs"]:
                    raise ImagingResourceError("sampling cadence exceeds max_discovery_epochs")
                inside = epochs[(epochs >= clipped_start) & (epochs <= clipped_end)]
                interior_epochs += int(np.sum(np.ceil(np.diff(inside) / cadence) - 1))
        if segment_epochs:
            discovery_count = int(np.unique(np.concatenate(segment_epochs)).size) + interior_epochs
        else:
            discovery_count = 0
        # Declared pushbroom lines retain the entire timing vector on each
        # emitted row. Independent-target candidates instead resolve one line.
        payload = {**request.get("payload", {}), **acquisition.get("payload", {})}
        if not independent_target and str(payload.get("mode", "")).strip().lower() == "pushbroom":
            count = acquisition.get("line_count", payload.get("line_count"))
            if count is not None:
                count = _positive_integer(count, "line_count")
                rows = 1 if acquisition.get("line_index") is not None else count
                line_rows += rows
                line_timing_values += 2 * count * rows
        total_history += history_count
        total_discovery += discovery_count
        windows.append({
            "acquisition_id": str(acquisition.get("acquisition_id", acq_index)),
            "start_s": start,
            "end_s": end,
            "duration_s": end - start,
            "history_epoch_count": history_count,
            "discovery_epoch_count": discovery_count,
            "segment_count": active_segments,
            "cadence_s": cadence,
        })

    if total_history > limits["max_history_epochs"]:
        raise ImagingResourceError(
            f"windowed history estimate {total_history} exceeds max_history_epochs="
            f"{limits['max_history_epochs']}"
        )
    if total_discovery > limits["max_discovery_epochs"]:
        raise ImagingResourceError(
            f"windowed discovery estimate {total_discovery} exceeds max_discovery_epochs="
            f"{limits['max_discovery_epochs']}"
        )
    shared_broadside_dot_samples = 0
    if independent_broadside:
        # BroadsideSearch reuses the trajectory vectors, but its signed
        # along-track function still visits every selected point against every
        # retained epoch in each searched window.  Count those dot samples as
        # a distinct bounded resource.  They are not one SQL/evaluator
        # candidate per sample, so they remain separate from the ordinary
        # candidate budget below.
        # BroadsideSearch currently prepares the retained trajectory vectors
        # for the complete source history. For per-cell scans, count only
        # epochs near an acquisition and padding for the crossing brackets.
        # Runtime counters enforce actual work, including fragmented segments.
        shared_broadside_dot_samples = int(point_count * sum(min(times.size, w["history_epoch_count"] + 4) for w in windows))
        if shared_broadside_dot_samples > limits["max_broadside_dot_samples"]:
            raise ImagingResourceError(
                f"independent broadside requires {shared_broadside_dot_samples} dot samples, over "
                f"max_broadside_dot_samples={limits['max_broadside_dot_samples']}"
            )
        retained_differences = np.diff(times)
        minimum_retained_gap = float(np.min(retained_differences)) if retained_differences.size else 0.0
        # A requested cadence controls transition refinement around each
        # broadside support interval.  Bound its worst-case interior samples
        # from the smallest trusted retained span, so pathological values do
        # not disappear from preflight merely because the trajectory pass is
        # shared.  The runtime retains its own candidate/window caps.
        refinement_work = 0
        for window in windows:
            cadence = window["cadence_s"]
            ratio = 1.0 if cadence is None else minimum_retained_gap / cadence
            if not math.isfinite(ratio):
                raise ImagingResourceError("imaging candidate evaluation estimate exceeds max_candidate_evaluations")
            refinement_work += point_count * max(1, math.ceil(ratio))
        candidates = int(total_discovery + refinement_work)
        # The prepared broadside context holds time, observer and along-track
        # arrays.  A point's signed-dot output is released before the next
        # point, so this estimate tracks peak reusable vectors rather than
        # multiplying storage by all dot samples.
        estimated_bytes = int(
            int(times.size) * 56
            + point_count * 2048
            + (0 if grid_receipt is None else int(grid_receipt.get("peak_bytes", 0)))
        )
    else:
        candidates = int(point_count * (total_discovery + line_rows))
        estimated_bytes = int(candidates * 1024 + point_count * 512 + total_history * 128
                              + point_count * line_timing_values * 8)
    if candidates > limits["max_candidate_evaluations"]:
        raise ImagingResourceError(
            f"imaging candidate evaluation estimate {candidates} exceeds "
            f"max_candidate_evaluations={limits['max_candidate_evaluations']}"
        )
    if estimated_bytes > limits["max_estimated_bytes"]:
        raise ImagingResourceError(
            f"imaging memory estimate {estimated_bytes} bytes exceeds "
            f"max_estimated_bytes={limits['max_estimated_bytes']}"
        )
    if grid_receipt is not None and int(grid_receipt.get("peak_bytes", 0)) > limits["max_grid_peak_bytes"]:
        raise ImagingResourceError(
            f"grid peak estimate {grid_receipt['peak_bytes']} bytes exceeds "
            f"max_grid_peak_bytes={limits['max_grid_peak_bytes']}"
        )
    return ImagingResourceEstimate(
        literal_point_count=literal_count,
        grid_point_count=grid_count,
        point_count_upper_bound=point_count,
        acquisition_count=acquisition_count,
        retained_history_epoch_count=total_history,
        discovery_epoch_count=total_discovery,
        candidate_evaluation_count=candidates,
        estimated_bytes=estimated_bytes,
        limits=limits,
        windows=tuple(windows),
        grid=grid_receipt,
        shared_broadside_dot_sample_count=shared_broadside_dot_samples,
    )


__all__ = [
    "DEFAULT_IMAGING_LIMITS",
    "ImagingResourceError",
    "ImagingResourceEstimate",
    "estimate_imaging_work",
    "normalize_resource_limits",
    "target_epoch_search_window",
]
