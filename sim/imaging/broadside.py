"""Reusable broadside pointing search for retrospective imaging.

The imaging evaluator already knows how to evaluate a literal Earth point at a
specified pointing command.  This module supplies the inverse operation used
by a field-of-regard map: for a target point, find the times at which the
target crosses the zero-Doppler broadside plane and return fixed sensor
commands that put the target in the cross-track beam at those times.

The search is deliberately retrospective.  It consumes a retained canonical
trajectory and never propagates or schedules a spacecraft.  ``segments`` can
be used to preserve history gaps or separately trusted trajectory segments.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence

import numpy as np

from sim.analysis.history_adapters import AnalysisHistory
from sim.dynamics.orbit.frames import FrameContext

from .geometry import (
    EarthPoint,
    ImagingPointing,
    _earth_relative_state,
    _local_nadir_frame_sensor_from_ecef,
    _proper_rotation,
    evaluate_point_geometry,
)

_ROOT_TOLERANCE = 1.0e-10
_REFINEMENT_TOLERANCE = 1.0e-6
_DUPLICATE_TOLERANCE_S = 1.0e-7


def _finite(value: float, name: str) -> float:
    number = float(value)
    if not np.isfinite(number):
        raise ValueError(f"{name} must be finite.")
    return number


def _observer_and_along_track(
    history: AnalysisHistory, frames: FrameContext, time_s: float,
) -> tuple[np.ndarray, np.ndarray]:
    position, velocity = _earth_relative_state(history.state_at(float(time_s)), frames)
    nadir_frame = _local_nadir_frame_sensor_from_ecef(position, velocity)
    return position, _proper_rotation(nadir_frame, "sensor_from_ecef")[1]


def _validated_segments(
    segments: Sequence[Sequence[float]] | None,
    start: float,
    end: float,
) -> tuple[tuple[float, float], ...]:
    if segments is None:
        return ((start, end),)
    result: list[tuple[float, float]] = []
    for raw in segments:
        if len(raw) != 2:
            raise ValueError("segments must contain [start_s, end_s] pairs.")
        left, right = (_finite(raw[0], "segment start_s"), _finite(raw[1], "segment end_s"))
        if right <= left:
            raise ValueError("segment end_s must exceed segment start_s.")
        if left < start - _DUPLICATE_TOLERANCE_S or right > end + _DUPLICATE_TOLERANCE_S:
            raise ValueError("segments must lie within the prepared search time range.")
        result.append((max(start, left), min(end, right)))
    result.sort()
    for previous, current in zip(result, result[1:]):
        if current[0] < previous[1] - _DUPLICATE_TOLERANCE_S:
            raise ValueError("segments must be sorted and non-overlapping.")
    if not result:
        raise ValueError("segments must contain at least one interval.")
    return tuple(result)


def _bisect_root(function, left: float, right: float) -> float:
    """Refine a sign-changing root without adding a numerical dependency."""

    f_left = float(function(left))
    f_right = float(function(right))
    if abs(f_left) <= _ROOT_TOLERANCE:
        return float(left)
    if abs(f_right) <= _ROOT_TOLERANCE:
        return float(right)
    if f_left * f_right > 0.0:
        raise ValueError("root bracket does not straddle zero")
    for _ in range(10):
        # A safeguarded secant step usually converges in a handful of calls for
        # the smooth along-track component.  The midpoint fallback preserves a
        # bracket when the secant estimate is poorly conditioned.
        denominator = f_right - f_left
        trial = (
            right - f_right * (right - left) / denominator
            if abs(denominator) > 1.0e-15
            else 0.5 * (left + right)
        )
        if not left < trial < right:
            trial = 0.5 * (left + right)
        midpoint = float(trial)
        f_midpoint = float(function(midpoint))
        if abs(f_midpoint) <= _REFINEMENT_TOLERANCE or right - left <= 1.0e-5:
            return float(midpoint)
        if f_left * f_midpoint <= 0.0:
            right, f_right = midpoint, f_midpoint
        else:
            left, f_left = midpoint, f_midpoint
    return float(0.5 * (left + right))


def _golden_minimum(function, left: float, right: float) -> tuple[float, float]:
    """Minimize ``abs(function(t))`` on a small interval.

    This is used only for a local tangency where sampled signs do not change.
    Ordinary broadside crossings use the cheaper bisection path.
    """

    golden = (math.sqrt(5.0) - 1.0) / 2.0
    x_left, x_right = float(left), float(right)
    x_one = x_right - golden * (x_right - x_left)
    x_two = x_left + golden * (x_right - x_left)
    f_one, f_two = abs(float(function(x_one))), abs(float(function(x_two)))
    for _ in range(64):
        if x_right - x_left <= 1.0e-8:
            break
        if f_one <= f_two:
            x_right, x_two, f_two = x_two, x_one, f_one
            x_one = x_right - golden * (x_right - x_left)
            f_one = abs(float(function(x_one)))
        else:
            x_left, x_one, f_one = x_one, x_two, f_two
            x_two = x_left + golden * (x_right - x_left)
            f_two = abs(float(function(x_two)))
    time = 0.5 * (x_left + x_right)
    return time, abs(float(function(time)))


@dataclass(frozen=True)
class BroadsideSearch:
    """Prepared trajectory geometry for repeated broadside target searches."""

    history: AnalysisHistory
    frame_context: FrameContext
    times_s: np.ndarray
    observer_ecef_km: np.ndarray
    along_track_ecef: np.ndarray

    def __post_init__(self) -> None:
        times = np.asarray(self.times_s, dtype=float).reshape(-1)
        observer = np.asarray(self.observer_ecef_km, dtype=float)
        along = np.asarray(self.along_track_ecef, dtype=float)
        if times.size < 2 or np.any(~np.isfinite(times)) or np.any(np.diff(times) <= 0.0):
            raise ValueError("Broadside search times_s must contain at least two increasing finite times.")
        if observer.shape != (times.size, 3) or along.shape != observer.shape:
            raise ValueError("Prepared broadside vectors must have shape (times, 3).")
        if np.any(~np.isfinite(observer)) or np.any(~np.isfinite(along)):
            raise ValueError("Prepared broadside vectors must be finite.")
        lengths = np.linalg.norm(along, axis=1)
        if np.any(np.abs(lengths - 1.0) > 1.0e-8):
            raise ValueError("Prepared along-track vectors must be unit vectors.")
        object.__setattr__(self, "times_s", times)
        object.__setattr__(self, "observer_ecef_km", observer)
        object.__setattr__(self, "along_track_ecef", along)

    @property
    def start_s(self) -> float:
        return float(self.times_s[0])

    @property
    def end_s(self) -> float:
        return float(self.times_s[-1])

    def _signed_broadside(
        self,
        point_ecef_km: np.ndarray,
        sample_indices: np.ndarray | slice | None = None,
    ) -> np.ndarray:
        # The sign is the target line-of-sight component along the Earth-
        # relative velocity axis.  The observer term matters because the
        # target vector is ECEF and the frame itself moves with the spacecraft.
        observer = self.observer_ecef_km if sample_indices is None else self.observer_ecef_km[sample_indices]
        along_track = self.along_track_ecef if sample_indices is None else self.along_track_ecef[sample_indices]
        return np.einsum(
            "ij,ij->i",
            point_ecef_km[None, :] - observer,
            along_track,
        )

    def _scalar_broadside(self, point_ecef_km: np.ndarray, time_s: float) -> float:
        observer, along_track = _observer_and_along_track(self.history, self.frame_context, time_s)
        return float((point_ecef_km - observer) @ along_track)

    def bracket_indices(self, left, right):
        """Indices of retained adjacent pairs whose interiors intersect a window."""
        first = max(0, int(np.searchsorted(self.times_s, left, side="right")) - 1)
        stop = min(len(self.times_s)-1, int(np.searchsorted(self.times_s, right, side="left")))
        return first, stop

    def dot_sample_slice(self, left, right):
        first, stop = self.bracket_indices(left, right)
        if stop <= first:
            return slice(0, 0)
        return slice(max(0, first-1), min(len(self.times_s), stop+2))

    def commands(
        self,
        point: EarthPoint,
        start_s: float,
        end_s: float,
        minimum_incidence_rad: float,
        maximum_incidence_rad: float,
        look_side: str = "either",
        *,
        segments: Sequence[Sequence[float]] | None = None,
    ) -> tuple[tuple[float, dict[str, float | str]], ...]:
        """Return fixed off-nadir commands at broadside crossings.

        ``look_side`` accepts ``left``, ``right`` or ``either``.  At each
        crossing, the returned command uses a cross-track azimuth of zero for
        a left look and pi for a right look.  Incidence is checked using OEL's
        native WGS84 point geometry at the refined crossing time.
        """

        if not isinstance(point, EarthPoint):
            raise TypeError("point must be an EarthPoint.")
        start = _finite(start_s, "start_s")
        end = _finite(end_s, "end_s")
        if end <= start:
            raise ValueError("end_s must exceed start_s.")
        minimum = _finite(minimum_incidence_rad, "minimum_incidence_rad")
        maximum = _finite(maximum_incidence_rad, "maximum_incidence_rad")
        if not 0.0 <= minimum <= maximum <= 0.5 * math.pi:
            raise ValueError("incidence bounds must satisfy 0 <= minimum <= maximum <= pi/2.")
        side = str(look_side).strip().lower()
        if side not in {"left", "right", "either"}:
            raise ValueError("look_side must be left, right, or either.")
        clipped_start, clipped_end = max(start, self.start_s), min(end, self.end_s)
        if clipped_end < clipped_start:
            return tuple()
        allowed_segments = _validated_segments(segments, self.start_s, self.end_s)
        # Intersect caller bounds with the trusted segment list. This retains
        # the no-gap guarantee even when the caller supplies an outer window.
        windows = [
            (max(clipped_start, left), min(clipped_end, right))
            for left, right in allowed_segments
            if min(clipped_end, right) - max(clipped_start, left) >= 0.0
        ]
        if not windows:
            return tuple()
        target = np.asarray(point.ecef_km, dtype=float)
        candidates: list[float] = []
        for left, right in windows:
            indices = np.arange(*self.bracket_indices(left, right))
            if indices.size == 0:
                continue

            # Keep one neighbor on each side for tangency checks while
            # avoiding a full-trajectory dot product for a short query window.
            sample_slice = self.dot_sample_slice(left, right)
            sample_start = sample_slice.start
            sample_indices = sample_slice
            samples = self._signed_broadside(target, sample_indices)
            sample_offsets = indices - sample_start

            # Most windows align with the prepared history.  Search all of
            # those brackets with NumPy masks, then refine only the handful of
            # actual crossings.  This is the critical path for a global map.
            left_values = samples[sample_offsets].copy()
            right_values = samples[sample_offsets + 1].copy()
            first = int(indices[0])
            last = int(indices[-1])
            if self.times_s[first] < left:
                left_values[0] = self._scalar_broadside(target, left)
            if self.times_s[last + 1] > right:
                right_values[-1] = self._scalar_broadside(target, right)
            crossing_mask = np.signbit(left_values) != np.signbit(right_values)
            crossing_indices = indices[crossing_mask]
            for index in crossing_indices:
                bracket_left = max(left, float(self.times_s[index]))
                bracket_right = min(right, float(self.times_s[index + 1]))
                candidates.append(
                    _bisect_root(
                        lambda t: self._scalar_broadside(target, t),
                        bracket_left,
                        bracket_right,
                    )
                )

            # Exact roots at retained samples, including a root at the final
            # retained sample, are preserved even when there is no sign
            # change.  The explicit time mask prevents the first bracket's
            # sample from leaking across a clipped window or trusted segment.
            sample_times = self.times_s[sample_indices]
            exact_mask = (
                (sample_times >= left - _DUPLICATE_TOLERANCE_S)
                & (sample_times <= right + _DUPLICATE_TOLERANCE_S)
                & (np.abs(samples) <= _ROOT_TOLERANCE)
            )
            candidates.extend(float(time) for time in sample_times[exact_mask])
            if self.times_s[first] < left and abs(left_values[0]) <= _ROOT_TOLERANCE:
                candidates.append(float(left))
            if self.times_s[last + 1] > right and abs(right_values[-1]) <= _ROOT_TOLERANCE:
                candidates.append(float(right))

            # Detect a zero tangency only at sampled local minima.  The mask
            # avoids evaluating a scalar geometry function at every history
            # epoch.  A full local bracket is required so a segment boundary
            # cannot borrow a sample across a retained-history gap.
            local_indices = indices[(indices > 0) & (indices + 1 < self.times_s.size)]
            if local_indices.size:
                local_offsets = local_indices - sample_start
                local_values = np.abs(samples[local_offsets])
                minima = (
                    (local_values <= np.abs(samples[local_offsets - 1]))
                    & (local_values <= np.abs(samples[local_offsets + 1]))
                    # A sign-changing bracket is an ordinary broadside
                    # crossing, already handled above.  Tangency refinement is
                    # reserved for equal-sign neighbors only.
                    & (samples[local_offsets - 1] * samples[local_offsets + 1] > 0.0)
                    & (self.times_s[local_indices + 1] <= right)
                    & (self.times_s[local_indices - 1] >= left)
                )
                for index in local_indices[minima]:
                    tangent, residual = _golden_minimum(
                        lambda t: self._scalar_broadside(target, t),
                        float(self.times_s[index - 1]),
                        float(self.times_s[index + 1]),
                    )
                    if residual <= _ROOT_TOLERANCE:
                        candidates.append(tangent)
        result: list[tuple[float, dict[str, float | str]]] = []
        for candidate in sorted(candidates):
            if result and abs(candidate - result[-1][0]) <= _DUPLICATE_TOLERANCE_S:
                continue
            geometry = evaluate_point_geometry(
                self.history, self.frame_context, point, candidate, ImagingPointing.nadir()
            )
            if not geometry.visible or geometry.incidence_rad < minimum - 1.0e-10 or geometry.incidence_rad > maximum + 1.0e-10:
                continue
            candidate_side = geometry.look_side
            if candidate_side == "nadir" or (side != "either" and candidate_side != side):
                continue
            local = geometry.pointing.local_nadir_sensor_from_ecef @ geometry.line_of_sight_ecef
            command = {
                "mode": "fixed_off_nadir",
                "off_nadir_rad": float(math.atan2(abs(float(local[0])), float(local[2]))),
                "azimuth_rad": 0.0 if candidate_side == "left" else math.pi,
            }
            result.append((float(candidate), command))
        return tuple(result)


def prepare_broadside(
    history: AnalysisHistory,
    frame_context: FrameContext,
    times_s: Sequence[float] | None = None,
) -> BroadsideSearch:
    """Prepare vectorized ECEF observer and broadside axes for a trajectory."""

    if not isinstance(history, AnalysisHistory) or not isinstance(frame_context, FrameContext):
        raise TypeError("history and frame_context must be canonical OEL objects.")
    times = history.times_s if times_s is None else np.asarray(times_s, dtype=float).reshape(-1)
    if times_s is not None:
        # A caller may request a coarse search cadence. Retaining both history
        # endpoints keeps full-run bounds and segment validation exact without
        # requiring every caller to append them manually.
        times = np.unique(np.r_[history.times_s[0], times, history.times_s[-1]])
    if times.size < 2 or np.any(~np.isfinite(times)) or np.any(np.diff(times) <= 0.0):
        raise ValueError("times_s must contain at least two strictly increasing finite times.")
    if times[0] < history.times_s[0] or times[-1] > history.times_s[-1]:
        raise ValueError("times_s must lie within the retained history bounds.")
    observer = np.empty((times.size, 3), dtype=float)
    axes = np.empty_like(observer)
    for index, time in enumerate(times):
        observer[index], axes[index] = _observer_and_along_track(history, frame_context, time)
    return BroadsideSearch(history, frame_context, times, observer, axes)


__all__ = ["BroadsideSearch", "prepare_broadside"]
