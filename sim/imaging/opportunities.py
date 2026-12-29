"""Retrospective, free-start imaging opportunity search.

The opportunity search consumes a completed trajectory and the same geometry
predicate used by the point evaluator.  It searches only over the retained
history.  A result is an evidence record describing admissible point intervals
and candidate exposure or aperture windows.  It never propagates, commands, or
selects an operational task.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any, Mapping, Sequence

import numpy as np

from sim.analysis.history_adapters import AnalysisHistory
from sim.dynamics.orbit.frames import FrameContext
from sim.numeric_backend import DEFAULT_RUST, normalize_numeric_backend

from .evaluator import (
    _declared_segments,
    _eo_fov,
    _geometry_predicate,
    _number,
    _pointing,
    _pointing_constraint,
    _pointing_mode,
    _sampling_config,
    _sar_fov,
    _sar_mode,
    _sun_bounds,
    _trusted_subsegments,
)
from .evaluator import (
    _history_gap_in_window as _has_untrusted_gap,
)
from .geometry import (
    CollectionInterval,
    EarthPoint,
    ImagingPointing,
    evaluate_point_geometry,
    find_continuous_intervals,
)

OPPORTUNITY_CONTRACT = "oel.retrospective-imaging-opportunities.v1"
_EPS = 1.0e-12


@dataclass(frozen=True)
class OpportunityCandidate:
    """One candidate free-start collection window inside a support interval."""

    candidate_id: str
    point_id: str | None
    latitude_deg: float
    longitude_deg: float
    altitude_km: float
    mode: str
    start_s: float
    end_s: float
    duration_s: float
    support_start_s: float
    support_end_s: float
    support_start_censored: bool
    support_end_censored: bool
    disposition: str
    reason_code: str | None
    source_interval_index: int
    acquisition_id: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True, kw_only=True)
class BroadsideCandidate(OpportunityCandidate):
    center_s: float
    pointing: dict[str, Any]
    support: CollectionInterval

    def resolved_acquisition(self, request, parent, collection_id):
        """Use the fixed command for this point for the entire coherent aperture."""
        payload = {**request["payload"], **parent.get("payload", {})}
        required = _required_duration(payload, {**request, **parent}, "stripmap")
        payload["minimum_aperture_duration_s"] = max(required, payload.get("minimum_aperture_duration_s", 0.))
        return {
            **parent, "acquisition_id": collection_id, "start_s": self.start_s,
            "end_s": self.end_s, "payload": payload, "pointing": self.pointing,
            "opportunity": self.to_dict(),
        }


@dataclass(frozen=True, kw_only=True)
class IndependentTargetCandidate(OpportunityCandidate):
    """Point-specific opportunity from the shared target-track solver.

    The same candidate is used by EO framing, EO pushbroom, and SAR
    spotlight requests.  Its resolved pointing is carried into the ordinary
    evaluator, which keeps map products and literal point queries on one
    evidence path.
    """

    center_s: float
    pointing: dict[str, Any]
    support: CollectionInterval

    def resolved_acquisition(self, request, parent, collection_id):
        payload = {**request.get("payload", request), **parent.get("payload", {})}
        mode = str(payload.get("mode", request.get("mode", self.mode))).strip().lower()
        acquisition = {
            **parent,
            "acquisition_id": collection_id,
            "start_s": self.start_s,
            "end_s": self.end_s,
            "payload": payload,
            "pointing": dict(self.pointing),
            "opportunity": self.to_dict(),
        }
        if mode == "pushbroom":
            # A generated candidate represents one detector-line integration.
            # Use explicit one-line timing so an epoch query remains exact and
            # does not inherit an unrelated campaign line schedule.
            line_period = _number(payload.get("line_period_s", self.duration_s), "line_period_s", minimum=0.0)
            if line_period <= 0.0:
                line_period = self.duration_s
            line_exposure = _number(payload.get("line_exposure_s", line_period), "line_exposure_s", minimum=0.0)
            if line_exposure <= 0.0:
                line_exposure = line_period
            line_start = self.center_s - 0.5 * line_exposure
            acquisition.update(
                {
                    "line_count": 1,
                    "line_start_s": line_start,
                    "line_period_s": line_period,
                    "line_exposure_s": line_exposure,
                    "line_index": 0,
                }
            )
            acquisition["end_s"] = max(self.end_s, line_start + line_exposure)
        return acquisition


@dataclass(frozen=True)
class OpportunitySearchResult:
    """Bounded opportunity search evidence and candidates."""

    status: str
    point: dict[str, Any]
    mode: str
    searched_start_s: float
    searched_end_s: float
    required_duration_s: float
    candidate_cadence_s: float
    transition_tolerance_s: float
    maximum_sample_gap_s: float
    intervals: tuple[dict[str, Any], ...]
    candidates: tuple[OpportunityCandidate, ...]
    rejected_intervals: int
    partial: bool
    budget: dict[str, int]
    provenance: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        value = asdict(self)
        value["candidates"] = [item.to_dict() for item in self.candidates]
        value["intervals"] = [dict(item) for item in self.intervals]
        return value


def _point(value: EarthPoint | Mapping[str, Any]) -> EarthPoint:
    if isinstance(value, EarthPoint):
        return value
    if not isinstance(value, Mapping):
        raise TypeError("point must be an EarthPoint or mapping.")
    return EarthPoint(
        float(value["latitude_deg"]),
        float(value["longitude_deg"]),
        float(value.get("altitude_km", 0.0)),
        None if value.get("point_id") is None else str(value["point_id"]),
    )


def _positive(value: Any, name: str) -> float:
    number = _number(value, name, minimum=0.0)
    if number <= 0.0:
        raise ValueError(f"{name} must be positive.")
    return number


def _history_gap(history: AnalysisHistory, requested: Any) -> float:
    if requested is not None:
        return _positive(requested, "maximum_sample_gap_s")
    differences = np.diff(np.asarray(history.times_s, dtype=float))
    if differences.size == 0 or np.any(differences <= 0.0):
        raise ValueError("Opportunity search requires at least two increasing history epochs.")
    # With no declared cadence, the smallest adjacent interval is the only
    # conservative interpolation span that cannot bridge an unobserved gap.
    return float(np.min(differences)) * (1.0 + 1.0e-10)


def _time_bounds(history: AnalysisHistory, request: Mapping[str, Any], bounds: Sequence[float] | None) -> tuple[float, float]:
    if bounds is None:
        from .resources import _opportunity_window
        return _opportunity_window(request, history.times_s)
    if len(bounds) != 2:
        raise ValueError("time_bounds_s must contain exactly two values.")
    start, end = _number(bounds[0], "time_bounds_s[0]"), _number(bounds[1], "time_bounds_s[1]")
    if end <= start:
        raise ValueError("time_bounds_s end must exceed its start.")
    if start < float(history.times_s[0]) or end > float(history.times_s[-1]):
        raise ValueError("time_bounds_s must lie inside the retained trajectory.")
    return start, end


def _required_duration(payload: Mapping[str, Any], request: Mapping[str, Any], mode: str) -> float:
    values = (request.get("opportunity", {}), request, payload)
    names = ("required_duration_s", "minimum_duration_s", "dwell_s", "exposure_s")
    if mode in {"stripmap", "spotlight"}:
        names = ("required_duration_s", "minimum_aperture_duration_s", "dwell_s")
    for value in values:
        if isinstance(value, Mapping):
            for name in names:
                if value.get(name) is not None:
                    return _number(value[name], f"{name}", minimum=0.0)
    # A framing exposure can be evaluated at one point in the aperture. A
    # pushbroom opportunity defaults to one line period when declared.
    if mode == "pushbroom":
        return _number(payload.get("line_period_s", payload.get("nominal_exposure_s", 0.0)), "line_period_s", minimum=0.0)
    if mode == "framing":
        return _number(payload.get("nominal_exposure_s", 0.0), "nominal_exposure_s", minimum=0.0)
    return 0.0


def _predicate(
    history: AnalysisHistory,
    frame_context: FrameContext,
    point: EarthPoint,
    request: Mapping[str, Any],
    payload: Mapping[str, Any],
    mode: str,
    pointing: Any,
    acquisition: Mapping[str, Any],
    maximum_sample_gap_s: float | None,
):
    """Build the evaluator's own geometry predicate for one acquisition."""
    maximum_slew = _pointing_constraint(acquisition, request, "maximum_slew_rate_rad_s")
    if mode in {"stripmap", "spotlight"}:
        sar_payload = acquisition.get("payload", payload)
        sar = _sar_mode(sar_payload)
        minimum_off_nadir = _number(
            acquisition.get("minimum_off_nadir_rad", sar.minimum_off_nadir_rad),
            "minimum_off_nadir_rad", minimum=0.0,
        )
        maximum_off_nadir = _number(
            acquisition.get("maximum_off_nadir_rad", sar.maximum_off_nadir_rad),
            "maximum_off_nadir_rad", minimum=0.0,
        )
        if maximum_off_nadir < minimum_off_nadir:
            raise ValueError("maximum_off_nadir_rad must not be below minimum_off_nadir_rad.")
        maximum_squint = float(acquisition.get("maximum_squint_rad", sar.maximum_squint_rad))
        maximum_beam_angle = acquisition.get("maximum_azimuth_off_boresight_rad")
        if maximum_beam_angle is not None:
            maximum_beam_angle = _number(maximum_beam_angle, "maximum_azimuth_off_boresight_rad", minimum=0.0)
        if sar.azimuth_beamwidth_rad is not None:
            beam_angle = 0.5 * sar.azimuth_beamwidth_rad
            maximum_beam_angle = beam_angle if maximum_beam_angle is None else min(maximum_beam_angle, beam_angle)
        if sar.antenna_azimuth_length_m is not None and sar.nominal_stripmap_beamwidth_rad is not None:
            beam_angle = 0.5 * sar.nominal_stripmap_beamwidth_rad
            maximum_beam_angle = beam_angle if maximum_beam_angle is None else min(maximum_beam_angle, beam_angle)
        sar_fov = _sar_fov(
            sar_payload, request, acquisition,
            require=mode == "spotlight" and request.get("view_kind", "simulated_acquisitions") == "simulated_acquisitions",
        )
        minimum_sun, maximum_sun = _sun_bounds(acquisition, request)
        return _geometry_predicate(
            minimum_off_nadir, maximum_off_nadir, maximum_squint,
            str(acquisition.get("look_side", sar.look_side)),
            maximum_azimuth_off_boresight_rad=maximum_beam_angle,
            maximum_slew_rate_rad_s=maximum_slew,
            pointing=pointing, history=history, frame_context=frame_context,
            point=point, minimum_sun_elevation_rad=minimum_sun,
            maximum_sun_elevation_rad=maximum_sun,
            maximum_sample_gap_s=maximum_sample_gap_s,
            fov=sar_fov,
        )
    fov = _eo_fov(acquisition.get("payload", payload), request, acquisition)
    minimum_sun, maximum_sun = _sun_bounds(acquisition, request)
    return _geometry_predicate(
        0.0, 0.5 * math.pi, 0.5 * math.pi, "either", fov=fov,
        maximum_slew_rate_rad_s=maximum_slew,
        maximum_sample_gap_s=maximum_sample_gap_s,
        pointing=pointing, history=history, frame_context=frame_context, point=point,
        minimum_sun_elevation_rad=minimum_sun, maximum_sun_elevation_rad=maximum_sun,
        enforce_sar_angles=False,
    )


def _candidate_windows(
    interval: CollectionInterval,
    required: float,
    cadence: float,
    limit: int,
) -> tuple[tuple[tuple[float, float], ...], bool]:
    if required <= _EPS:
        return ((interval.start_s, interval.end_s),), False
    available = interval.duration_s - required
    if available < -_EPS:
        return tuple(), False
    # One extra start proves truncation. Never enumerate an entire dense
    # cadence merely to discard everything beyond the requested limit.
    steps = min(limit, max(0.0, available / cadence))
    starts = [interval.start_s + index * cadence for index in range(math.floor(steps) + 1)]
    last_start = interval.end_s - required
    if not starts or last_start - starts[-1] > _EPS:
        starts.append(last_start)
    truncated = len(starts) > limit
    if truncated:
        starts = starts[:limit]
    return tuple((float(start), float(start + required)) for start in starts), truncated


def _epoch_window(interval: CollectionInterval, required: float, epoch_s: float) -> tuple[tuple[float, float], ...]:
    """Return one full-duration window centered on an exact requested epoch."""
    if required <= _EPS:
        if interval.start_s - _EPS <= epoch_s <= interval.end_s + _EPS:
            return ((float(epoch_s), float(epoch_s)),)
        return tuple()
    if epoch_s < interval.start_s - _EPS or epoch_s > interval.end_s + _EPS:
        return tuple()
    start = float(epoch_s) - 0.5 * required
    end = start + required
    if start < interval.start_s - _EPS or end > interval.end_s + _EPS:
        return tuple()
    return ((float(start), float(end)),)


def _window_support(
    interval: CollectionInterval,
    start_s: float,
    end_s: float,
) -> CollectionInterval:
    """Bind the retained support ledger to the selected aperture/exposure."""
    from dataclasses import replace

    return replace(
        interval,
        start_s=float(start_s),
        end_s=float(end_s),
        duration_s=float(end_s - start_s),
        start_censored=bool(
            interval.start_censored and abs(start_s - interval.start_s) <= _EPS
        ),
        end_censored=bool(
            interval.end_censored and abs(end_s - interval.end_s) <= _EPS
        ),
    )


def _requested_epoch(request: Mapping[str, Any], history: AnalysisHistory) -> float | None:
    """Resolve an optional elapsed or UTC opportunity selector.

    The time owner is shared with the API and review selectors so direct
    low-level searches use exactly the same elapsed/UTC contract.
    """
    if not isinstance(request, Mapping):
        return None
    if request.get("opportunity_epoch_s") is not None or request.get("opportunity_epoch_utc") is not None:
        from .time import resolve_opportunity_epoch
        return float(resolve_opportunity_epoch(request, history))
    return None


@dataclass
class BroadsideRefinementBudget:
    """Per-derivation limit on actual native beam-predicate evaluations."""
    limit: int
    dot_limit: int
    used: int = 0
    dot_samples: int = 0

    @classmethod
    def from_limits(cls, limits):
        return cls(limits["max_candidate_evaluations"], limits["max_broadside_dot_samples"])

    def charge_dot_samples(self, count):
        if count > self.dot_limit - self.dot_samples:
            from .resources import ImagingResourceError
            raise ImagingResourceError("independent broadside crossing search exceeds max_broadside_dot_samples")
        self.dot_samples += count

    def check(self, count):
        if count > self.limit - self.used:
            from .resources import ImagingResourceError
            raise ImagingResourceError("independent broadside beam refinement exceeds max_candidate_evaluations")

    def consume(self):
        self.check(1)
        self.used += 1


def _broadside_intervals(context, history, frames, point, request, payload, acquisition,
                        supported_start, supported_end, gap, sampling, tolerance, budget,
                        *, numeric_backend=DEFAULT_RUST):
    """Evaluate the ordinary fixed-beam predicate around each broadside crossing."""
    steering = request["pointing"]
    side = acquisition.get("look_side", payload.get("look_side", "either"))
    extent = context.dot_sample_slice(supported_start, supported_end)
    budget.charge_dot_samples(extent.stop - extent.start)
    commands = context.commands(point, supported_start, supported_end,
                                float(steering.get("minimum_incidence_rad", 0.0)),
                                float(steering.get("maximum_incidence_rad", 0.5 * math.pi)), side)
    effective_acquisition = dict(acquisition)
    if "minimum_off_nadir_rad" in steering or "maximum_off_nadir_rad" in steering:
        native = _sar_mode(payload)
        minimum = max(acquisition.get("minimum_off_nadir_rad", native.minimum_off_nadir_rad),
                      steering.get("minimum_off_nadir_rad", 0.0))
        maximum = min(acquisition.get("maximum_off_nadir_rad", native.maximum_off_nadir_rad),
                      steering.get("maximum_off_nadir_rad", math.pi / 2))
        if minimum > maximum:
            return
        effective_acquisition.update(minimum_off_nadir_rad=minimum, maximum_off_nadir_rad=maximum)
    for center, command in commands:
        support = _centered_stripmap_support(history, frames, point, request, payload, effective_acquisition,
                                            supported_start, supported_end, gap, sampling, tolerance,
                                            budget, center, command,
                                            numeric_backend=numeric_backend)
        if support is not None:
            yield center, command, support


def _independent_target_intervals(
    history,
    frames,
    point,
    request,
    payload,
    acquisition,
    mode,
    supported_start,
    supported_end,
    gap,
    sampling,
    tolerance,
    required_duration=0.0,
    requested_epoch=None,
    numeric_backend=DEFAULT_RUST,
):
    """Find support while independently pointing at one Earth point."""
    pointing_policy = request.get("pointing")
    if isinstance(pointing_policy, Mapping):
        minimum_incidence = pointing_policy.get("minimum_incidence_rad")
        maximum_incidence = pointing_policy.get("maximum_incidence_rad")
        minimum_off_nadir = pointing_policy.get("minimum_off_nadir_rad")
        maximum_off_nadir = pointing_policy.get("maximum_off_nadir_rad")
    else:
        minimum_incidence = maximum_incidence = None
        minimum_off_nadir = maximum_off_nadir = None
    minimum_incidence = None if minimum_incidence is None else _number(minimum_incidence, "pointing.minimum_incidence_rad", minimum=0.0)
    maximum_incidence = None if maximum_incidence is None else _number(maximum_incidence, "pointing.maximum_incidence_rad", minimum=0.0)
    minimum_off_nadir = None if minimum_off_nadir is None else _number(minimum_off_nadir, "pointing.minimum_off_nadir_rad", minimum=0.0)
    maximum_off_nadir = None if maximum_off_nadir is None else _number(maximum_off_nadir, "pointing.maximum_off_nadir_rad", minimum=0.0)
    if maximum_incidence is not None and minimum_incidence is not None and maximum_incidence < minimum_incidence:
        raise ValueError("pointing.maximum_incidence_rad must not be below minimum_incidence_rad.")
    if maximum_off_nadir is not None and minimum_off_nadir is not None and maximum_off_nadir < minimum_off_nadir:
        raise ValueError("pointing.maximum_off_nadir_rad must not be below minimum_off_nadir_rad.")

    sample_times = None
    search_start, search_end = supported_start, supported_end
    if requested_epoch is not None and supported_start - _EPS <= requested_epoch <= supported_end + _EPS:
        # Exact-time selectors must seed the requested epoch and the complete
        # integration/aperture boundaries. Restrict the local discovery span
        # to one aperture plus trusted interpolation margins instead of
        # rescanning a whole orbit at the requested point.
        from .resources import target_epoch_search_window
        unclipped_start, unclipped_end = target_epoch_search_window(
            float(requested_epoch), float(required_duration), float(gap), sampling["discovery_cadence_s"]
        )
        search_start = max(supported_start, unclipped_start)
        search_end = min(supported_end, unclipped_end)
        samples = [search_start, search_end, float(requested_epoch)]
        if required_duration > _EPS:
            samples.extend(
                (
                    max(search_start, float(requested_epoch) - 0.5 * float(required_duration)),
                    min(search_end, float(requested_epoch) + 0.5 * float(required_duration)),
                )
            )
        retained = np.asarray(history.times_s, dtype=float)
        retained = retained[(retained >= search_start - _EPS) & (retained <= search_end + _EPS)]
        sample_times = np.unique(np.r_[retained, np.asarray(samples, dtype=float)])
    def make_predicate(pointing):
        base = _predicate(
            history, frames, point, request, payload, mode, pointing,
            {**acquisition, "payload": payload}, gap,
        )
        def predicate(geometry):
            return bool(
                base(geometry)
                and (minimum_incidence is None or geometry.incidence_rad >= minimum_incidence - _EPS)
                and (maximum_incidence is None or geometry.incidence_rad <= maximum_incidence + _EPS)
                and (minimum_off_nadir is None or geometry.target_off_nadir_rad >= minimum_off_nadir - _EPS)
                and (maximum_off_nadir is None or geometry.target_off_nadir_rad <= maximum_off_nadir + _EPS)
            )
        return predicate

    envelope_pointing = ImagingPointing.target_track(point) if mode in {"framing", "pushbroom"} else ImagingPointing.spotlight_center(point)
    envelope_intervals = find_continuous_intervals(
        history, frames, point, envelope_pointing,
        predicate=make_predicate(envelope_pointing),
        transition_tolerance_s=tolerance,
        maximum_sample_gap_s=gap,
        discovery_cadence_s=sampling["discovery_cadence_s"],
        sample_times_s=sample_times,
        time_bounds_s=(search_start, search_end),
        numeric_backend=numeric_backend,
    )
    return envelope_pointing, envelope_intervals, make_predicate


def _pushbroom_window_command(
    history, frames, point, center, start, end, make_predicate, gap, sampling, tolerance,
    *, numeric_backend=DEFAULT_RUST,
):
    """Hold a local look through this candidate line and check its physical FOV."""
    geometry = evaluate_point_geometry(
        history, frames, point, center, ImagingPointing.nadir(),
        numeric_backend=numeric_backend,
    )
    ray = geometry.pointing.local_nadir_sensor_from_ecef @ geometry.line_of_sight_ecef
    command = {
        "mode": "fixed_off_nadir",
        "off_nadir_rad": float(math.atan2(math.hypot(ray[0], ray[1]), ray[2])),
        "azimuth_rad": float(math.atan2(ray[1], ray[0])),
    }
    fixed = _pointing(command, point)
    times = history.times_s
    retained = times[np.searchsorted(times, start):np.searchsorted(times, end)]
    samples = np.unique(np.r_[start, retained, center, end])
    intervals = find_continuous_intervals(
        history, frames, point, fixed, predicate=make_predicate(fixed),
        transition_tolerance_s=tolerance, maximum_sample_gap_s=gap,
        discovery_cadence_s=sampling["discovery_cadence_s"],
        sample_times_s=samples, time_bounds_s=(start, end),
        numeric_backend=numeric_backend,
    )
    if any(i.start_s <= start + _EPS and i.end_s >= end - _EPS for i in intervals):
        return command
    return None


def _centered_stripmap_support(history, frames, point, request, payload, acquisition,
                              supported_start, supported_end, gap, sampling, tolerance,
                              budget, center, command, *, numeric_backend=DEFAULT_RUST):
    pointing = _pointing(command, point)
    beam_predicate = _predicate(history, frames, point, request, payload, "stripmap", pointing,
                           {**acquisition, "payload": payload}, gap)

    def predicate(geometry):
        budget.consume()
        return beam_predicate(geometry)

    def supported(t):
        return predicate(
            evaluate_point_geometry(
                history, frames, point, t, pointing,
                numeric_backend=numeric_backend,
            )
        )

    if not supported(center):
        return None

    def bracket(bound):
        # Only the continuous beam crossing containing this center is eligible.
        # Include retained epochs and the center itself in the final refinement.
        step = min(gap, sampling["discovery_cadence_s"] or gap)
        direction = 1 if bound > center else -1
        while step < abs(bound - center):
            t = center + direction * step
            if not supported(t):
                return t
            step *= 2
        return bound

    left, right = bracket(supported_start), bracket(supported_end)
    if right <= left:
        return None
    epochs = history.times_s
    interior = epochs[np.searchsorted(epochs, left):np.searchsorted(epochs, right)]
    samples = np.unique(np.r_[left, interior, center, right])
    # The interval finder allocates its sampling grid before calling the
    # predicate. Reject oversized grids here and charge bisection work as
    # each predicate is actually evaluated.
    cadence = sampling["discovery_cadence_s"]
    if cadence is None:
        budget.check(len(samples))
    else:
        budget.check(1 + sum(max(1, math.ceil(float(dt) / cadence)) for dt in np.diff(samples)))
    intervals = find_continuous_intervals(
        history, frames, point, pointing, predicate=predicate,
        sample_times_s=samples,
        time_bounds_s=(left, right), maximum_sample_gap_s=gap,
        discovery_cadence_s=sampling["discovery_cadence_s"],
        transition_tolerance_s=tolerance, minimum_duration_s=sampling["minimum_duration_s"] or 0.,
        numeric_backend=numeric_backend,
    )
    for interval in intervals:
        if interval.start_s <= center <= interval.end_s and interval.duration_s > 0.:
            return interval
    return None


def search_opportunities(
    history: AnalysisHistory,
    frame_context: FrameContext,
    point: EarthPoint | Mapping[str, Any],
    request: Mapping[str, Any],
    *,
    time_bounds_s: Sequence[float] | None = None,
    candidate_cadence_s: float | None = None,
    transition_tolerance_s: float | None = None,
    maximum_sample_gap_s: float | None = None,
    max_candidates: int = 10_000,
    max_windows_per_interval: int = 256,
    _broadside_context=None,
    _refinement_budget=None,
    _target_discovery_index=None,
    numeric_backend: str = DEFAULT_RUST,
) -> OpportunitySearchResult:
    """Search free-start collection windows over a completed history.

    The returned status is ``complete`` when every retained interval was
    searched within the declared window budget. ``partial`` means the candidate
    budget truncated the search. A candidate is admissible only when its full
    exposure/aperture lies inside one continuous point interval.
    """
    if not isinstance(history, AnalysisHistory) or not isinstance(frame_context, FrameContext):
        raise TypeError("history and frame_context must be canonical OEL objects.")
    if not isinstance(request, Mapping):
        raise TypeError("request must be a mapping.")
    numeric_backend = normalize_numeric_backend(request.get("numeric_backend", numeric_backend))
    if max_candidates <= 0 or max_windows_per_interval <= 0:
        raise ValueError("opportunity budgets must be positive.")
    earth_point = _point(point)
    payload = request.get("payload", request)
    if not isinstance(payload, Mapping):
        raise ValueError("request.payload must be a mapping.")
    mode = str(payload.get("mode", request.get("mode", ""))).strip().lower()
    if mode in {"eo", "optical", "electro_optical"}:
        mode = "framing"
    if mode not in {"framing", "pushbroom", "stripmap", "spotlight"}:
        raise ValueError("payload.mode must identify an EO or SAR imaging mode.")
    # A declared acquisition is an opportunity search window. Each window and
    # its declared segments remains a separate support ledger. With no
    # acquisitions, the request-level opportunity window is searched once.
    raw_acquisitions = request.get("acquisitions")
    if raw_acquisitions is None or (isinstance(raw_acquisitions, Sequence) and not raw_acquisitions):
        raw_acquisitions = [None]
    if not isinstance(raw_acquisitions, Sequence) or isinstance(raw_acquisitions, (str, bytes)):
        raise ValueError("acquisitions must be a sequence of mappings when supplied.")

    pointing_mode = _pointing_mode(request.get("pointing"))
    independent = pointing_mode == "independent_broadside"
    independent_target = pointing_mode == "independent_target"
    independent_target_stripmap = independent_target and mode == "stripmap"
    independent_broadside = independent or independent_target_stripmap
    requested_epoch = _requested_epoch(request, history)
    if independent_broadside or independent_target:
        from .evaluator import validate_model_request
        validate_model_request(request)
    if independent_broadside:
        if _refinement_budget is None:
            from .resources import normalize_resource_limits
            _refinement_budget = BroadsideRefinementBudget.from_limits(normalize_resource_limits(request.get("limits")))
    if independent_broadside:
        if _broadside_context is None:
            from .broadside import prepare_broadside
            _broadside_context = prepare_broadside(history, frame_context, history.times_s)

    all_candidates: list[OpportunityCandidate] = []
    rejected = 0
    search_truncated = False
    interval_limit_applied = False
    evidence_partial = False
    searched_bounds: list[tuple[float, float]] = []
    cadence_values: list[float] = []
    gap_values: list[float] = []
    gap_methods: list[str] = []
    tolerance_values: list[float] = []
    interval_rows: list[dict[str, Any]] = []
    interval_counter = 0
    required_values: list[float] = []
    declared_segments_used = "segments" in request
    global_bounds = None if time_bounds_s is None else _time_bounds(history, request, time_bounds_s)
    if (independent_broadside or independent_target) and ("opportunity_window_s" in request or "time_window_s" in request):
        declared_bounds = _time_bounds(history, request, None)
        global_bounds = declared_bounds if global_bounds is None else (
            max(global_bounds[0], declared_bounds[0]), min(global_bounds[1], declared_bounds[1])
        )
    for acquisition_index, raw_acquisition in enumerate(raw_acquisitions):
        acquisition = {} if raw_acquisition is None else dict(raw_acquisition)
        acquisition_id = None if raw_acquisition is None else str(
            acquisition.get("acquisition_id", acquisition.get("id", f"opportunity_window_{acquisition_index:04d}"))
        )
        declared_segments_used = declared_segments_used or "segments" in acquisition
        if raw_acquisition is not None and ("start_s" not in acquisition or "end_s" not in acquisition):
            raise ValueError("Opportunity acquisitions require start_s and end_s.")
        if raw_acquisition is not None:
            start, end = _time_bounds(history, request, (acquisition["start_s"], acquisition["end_s"]))
            if global_bounds is not None:
                start = max(start, global_bounds[0])
                end = min(end, global_bounds[1])
                if end <= start:
                    continue
        elif global_bounds is not None:
            start, end = global_bounds
        else:
            start, end = _time_bounds(history, request, None)
        searched_bounds.append((start, end))
        if requested_epoch is not None and not (start - _EPS <= requested_epoch <= end + _EPS):
            continue
        effective_payload = dict(payload)
        if isinstance(acquisition.get("payload"), Mapping):
            effective_payload.update(dict(acquisition["payload"]))
        effective_mode = str(effective_payload.get("mode", mode)).strip().lower()
        if effective_mode in {"eo", "optical", "electro_optical"}:
            effective_mode = "framing"
        if effective_mode not in {"framing", "pushbroom", "stripmap", "spotlight"}:
            raise ValueError("Opportunity acquisition payload.mode is unsupported.")
        sampling = _sampling_config(request, acquisition, history)
        gap = _history_gap(history, maximum_sample_gap_s if maximum_sample_gap_s is not None else sampling["maximum_sample_gap_s"])
        if _target_discovery_index is not None and not _has_untrusted_gap(history, start, end, gap):
            target_query = {
                "latitude_deg": earth_point.latitude_deg,
                "longitude_deg": earth_point.longitude_deg,
                "altitude_km": earth_point.altitude_km,
            }
            if not _target_discovery_index.may_contain(target_query, start_s=start, end_s=end):
                # The index is a proven line-of-sight exclusion only when the
                # entire searched span is interpolation-trusted.
                continue
        gap_methods.append(
            "declared_argument"
            if maximum_sample_gap_s is not None
            else str(sampling["maximum_sample_gap_method"])
        )
        tolerance = _number(
            transition_tolerance_s if transition_tolerance_s is not None else sampling["transition_tolerance_s"],
            "transition_tolerance_s", minimum=0.0,
        )
        if tolerance <= 0.0:
            raise ValueError("transition_tolerance_s must be positive.")
        cadence_setting = candidate_cadence_s
        if cadence_setting is None:
            cadence_setting = request.get("opportunity_cadence_s")
        if cadence_setting is None:
            cadence_setting = sampling["discovery_cadence_s"]
        cadence = _positive(cadence_setting if cadence_setting is not None else gap, "candidate_cadence_s")
        cadence_values.append(cadence)
        gap_values.append(gap)
        tolerance_values.append(tolerance)
        effective_request = dict(request)
        effective_request["payload"] = effective_payload
        effective_request["view_kind"] = request.get("view_kind", "collection_opportunities")
        if acquisition.get("segments") is not None:
            effective_request["segments"] = acquisition["segments"]
        segments = _declared_segments(effective_request, start, end)
        required = _required_duration(effective_payload, {**request, **acquisition}, effective_mode)
        required_values.append(required)
        if independent_broadside:
            for segment_index, (left, right) in enumerate(segments):
                if independent_target and _has_untrusted_gap(history, left, right, gap):
                    evidence_partial = True
                for lo, hi in _trusted_subsegments(history, left, right, gap):
                    for center, command, support in _broadside_intervals(
                        _broadside_context, history, frame_context, earth_point, request, effective_payload,
                        acquisition, lo, hi, gap, sampling, tolerance, _refinement_budget,
                        numeric_backend=numeric_backend,
                    ):
                        interval_index = len(interval_rows)
                        interval_rows.append({**asdict(support), "acquisition_id": acquisition_id,
                                              "segment_index": segment_index, "required_duration_s": required})
                        if support.duration_s < required:
                            rejected += 1
                            continue
                        if requested_epoch is not None and not (support.start_s <= requested_epoch < support.end_s):
                            rejected += 1
                            continue
                        if len(all_candidates) >= max_candidates:
                            search_truncated = True
                            break
                        all_candidates.append(BroadsideCandidate(
                            candidate_id=f"broadside:{acquisition_index}:{interval_index}",
                            point_id=earth_point.point_id, latitude_deg=earth_point.latitude_deg,
                            longitude_deg=earth_point.longitude_deg, altitude_km=earth_point.altitude_km,
                            mode="stripmap", start_s=support.start_s, end_s=support.end_s,
                            duration_s=support.duration_s, support_start_s=support.start_s,
                            support_end_s=support.end_s, support_start_censored=support.start_censored,
                            support_end_censored=support.end_censored, disposition="admissible",
                            reason_code=None, source_interval_index=interval_index,
                            acquisition_id=acquisition_id, center_s=center, pointing=command, support=support,
                        ))
                    if search_truncated:
                        break
                if search_truncated:
                    break
            if search_truncated:
                break
            continue
        if independent_target:
            for segment_index, (left, right) in enumerate(segments):
                if _has_untrusted_gap(history, left, right, gap):
                    # A target-track search cannot claim a complete negative
                    # result across an untrusted retained-history gap. Keep
                    # any candidates found in trusted spans, but surface the
                    # result as partial evidence.
                    evidence_partial = True
                for lo, hi in _trusted_subsegments(history, left, right, gap):
                    if requested_epoch is not None and not (lo - _EPS <= requested_epoch < hi - _EPS):
                        continue
                    pointing, target_intervals, make_predicate = _independent_target_intervals(
                        history,
                        frame_context,
                        earth_point,
                        effective_request,
                        effective_payload,
                        acquisition,
                        effective_mode,
                        lo,
                        hi,
                        gap,
                        sampling,
                        tolerance,
                        required_duration=required,
                        requested_epoch=requested_epoch,
                        numeric_backend=numeric_backend,
                    )
                    for interval in target_intervals:
                        interval_index = interval_counter
                        interval_counter += 1
                        interval_rows.append(
                            {
                                **asdict(interval),
                                "acquisition_id": acquisition_id,
                                "segment_index": segment_index,
                                "required_duration_s": required,
                            }
                        )
                        if requested_epoch is not None:
                            windows = _epoch_window(interval, required, requested_epoch)
                            interval_truncated = False
                        else:
                            windows, interval_truncated = _candidate_windows(
                                interval, required, cadence, max_windows_per_interval
                            )
                        interval_limit_applied = interval_limit_applied or interval_truncated
                        if not windows:
                            rejected += 1
                            continue
                        for window_index, (window_start, window_end) in enumerate(windows):
                            if len(all_candidates) >= max_candidates:
                                search_truncated = True
                                break
                            center = requested_epoch if requested_epoch is not None else 0.5 * (window_start + window_end)
                            command = {"mode": pointing.mode}
                            if effective_mode == "pushbroom":
                                exposure = float(effective_payload.get("line_exposure_s") or required)
                                command = _pushbroom_window_command(
                                    history, frame_context, earth_point, center, center - exposure / 2,
                                    center + exposure / 2, make_predicate, gap, sampling, tolerance,
                                    numeric_backend=numeric_backend,
                                )
                                if command is None:
                                    continue
                            candidate_support = _window_support(
                                interval,
                                window_start,
                                window_end,
                            )
                            all_candidates.append(
                                IndependentTargetCandidate(
                                    candidate_id=(
                                        f"independent_target:{acquisition_id or 'point'}:"
                                        f"{earth_point.point_id or 'point'}:{interval_index}:{window_index}"
                                    ),
                                    point_id=earth_point.point_id,
                                    latitude_deg=earth_point.latitude_deg,
                                    longitude_deg=earth_point.longitude_deg,
                                    altitude_km=earth_point.altitude_km,
                                    mode=effective_mode,
                                    start_s=window_start,
                                    end_s=window_end,
                                    duration_s=window_end - window_start,
                                    support_start_s=interval.start_s,
                                    support_end_s=interval.end_s,
                                    support_start_censored=interval.start_censored,
                                    support_end_censored=interval.end_censored,
                                    disposition="admissible",
                                    reason_code=None,
                                    source_interval_index=interval_index,
                                    acquisition_id=acquisition_id,
                                    center_s=center, pointing=command,
                                    support=candidate_support,
                                )
                            )
                        if search_truncated:
                            break
                    if search_truncated:
                        break
                if search_truncated:
                    break
            if search_truncated:
                break
            continue
        pointing = _pointing(acquisition.get("pointing", request.get("pointing")), earth_point)
        predicate = _predicate(
            history, frame_context, earth_point, request, effective_payload,
            effective_mode, pointing, acquisition, gap,
        )
        for segment_index, (segment_start, segment_end) in enumerate(segments):
            # Establish interpolation-safe retained spans before passing any
            # requested boundary to the interval finder.  Otherwise a bounded
            # [4, 5] opportunity could be fabricated inside a [1, 10] gap.
            supported_segments = _trusted_subsegments(history, segment_start, segment_end, gap)
            for supported_start, supported_end in supported_segments:
                intervals = find_continuous_intervals(
                    history, frame_context, earth_point, pointing, predicate=predicate,
                    transition_tolerance_s=tolerance, maximum_sample_gap_s=gap,
                    discovery_cadence_s=sampling["discovery_cadence_s"],
                    time_bounds_s=(supported_start, supported_end),
                    numeric_backend=numeric_backend,
                )
                for interval in intervals:
                    interval_index = interval_counter
                    interval_counter += 1
                    interval_record = asdict(interval)
                    interval_record["acquisition_id"] = acquisition_id
                    interval_record["segment_index"] = segment_index
                    interval_record["required_duration_s"] = required
                    interval_rows.append(interval_record)
                    windows, interval_truncated = _candidate_windows(interval, required, cadence, max_windows_per_interval)
                    interval_limit_applied = interval_limit_applied or interval_truncated
                    if not windows:
                        rejected += 1
                        continue
                    for window_index, (window_start, window_end) in enumerate(windows):
                        if len(all_candidates) >= max_candidates:
                            search_truncated = True
                            break
                        all_candidates.append(OpportunityCandidate(
                            candidate_id=f"opportunity:{acquisition_id or 'point'}:{earth_point.point_id or 'point'}:{interval_index}:{window_index}",
                            point_id=earth_point.point_id, latitude_deg=earth_point.latitude_deg,
                            longitude_deg=earth_point.longitude_deg, altitude_km=earth_point.altitude_km,
                            mode=effective_mode, start_s=window_start, end_s=window_end,
                            duration_s=window_end - window_start, support_start_s=interval.start_s,
                            support_end_s=interval.end_s, support_start_censored=interval.start_censored,
                            support_end_censored=interval.end_censored, disposition="admissible",
                            reason_code=None, source_interval_index=interval_index,
                            acquisition_id=acquisition_id,
                        ))
                    if search_truncated:
                        break
                if search_truncated:
                    break
            if search_truncated:
                break
        if search_truncated:
            break
    if not searched_bounds:
        if not independent_target or global_bounds is None:
            raise ValueError("Opportunity search requires at least one time window.")
        searched_bounds.append(global_bounds)
    start = min(item[0] for item in searched_bounds)
    end = max(item[1] for item in searched_bounds)
    fallback_gap = _history_gap(history, maximum_sample_gap_s)
    cadence = min(cadence_values) if cadence_values else _positive(
        candidate_cadence_s
        if candidate_cadence_s is not None
        else request.get("opportunity_cadence_s") or fallback_gap,
        "candidate_cadence_s",
    )
    gap = min(gap_values) if gap_values else fallback_gap
    tolerance = min(tolerance_values) if tolerance_values else _number(
        transition_tolerance_s
        if transition_tolerance_s is not None
        else request.get("transition_tolerance_s") or 1.0e-3,
        "transition_tolerance_s",
        minimum=0.0,
    )
    required = min(required_values) if required_values else _required_duration(payload, request, mode)
    partial = search_truncated or interval_limit_applied or evidence_partial
    status = "partial" if partial else "complete" if all_candidates else "no_opportunity"
    return OpportunitySearchResult(
        status=status, point={"latitude_deg": earth_point.latitude_deg, "longitude_deg": earth_point.longitude_deg, "altitude_km": earth_point.altitude_km, "point_id": earth_point.point_id},
        mode=mode, searched_start_s=start, searched_end_s=end, required_duration_s=required,
        candidate_cadence_s=cadence, transition_tolerance_s=tolerance,
        maximum_sample_gap_s=gap, intervals=tuple(interval_rows), candidates=tuple(all_candidates),
        rejected_intervals=rejected, partial=partial,
        budget={"max_candidates": int(max_candidates), "max_windows_per_interval": int(max_windows_per_interval)},
        provenance={
            "contract": OPPORTUNITY_CONTRACT, "source": "completed_trajectory",
            "search": (
                "independent_broadside_fixed_roll"
                if independent
                else "independent_target_broadside_fixed_roll"
                if independent_target_stripmap
                else "independent_target_track"
                if independent_target
                else "evaluator_predicate_continuous_support_then_sliding_windows"
            ),
            "opportunity_epoch_s": requested_epoch,
            "numeric_backend": numeric_backend,
            "searched_window_count": len(searched_bounds),
            "declared_segments": declared_segments_used,
            "candidate_spacing_upper_bound_s": cadence,
            "maximum_sample_gap_method": (
                gap_methods[0] if len(set(gap_methods)) == 1 else sorted(set(gap_methods))
            ),
            "per_interval_limit_applied": interval_limit_applied,
            "partial_due_to_history_gap": bool(evidence_partial),
            "target_discovery": (
                None if _target_discovery_index is None else _target_discovery_index.to_dict(compact=True)
            ),
        },
    )


__all__ = [
    "OPPORTUNITY_CONTRACT",
    "OpportunityCandidate",
    "BroadsideCandidate",
    "IndependentTargetCandidate",
    "OpportunitySearchResult",
    "search_opportunities",
]
