"""Post-process completed trajectories into point-specific imaging evidence."""

from __future__ import annotations

import math
from dataclasses import asdict, is_dataclass, replace
from typing import Any, Mapping, Sequence

import numpy as np

from sim.analysis.history_adapters import AnalysisHistory
from sim.dynamics.orbit.epoch import sun_position_eci_km_enhanced
from sim.dynamics.orbit.frames import FrameContext, eci_to_ecef_rotation_context
from sim.numeric_backend import DEFAULT_RUST, normalize_numeric_backend

from .geometry import (
    EarthPoint,
    ImagingPointing,
    InstrumentPointingReplay,
    PointGeometry,
    compute_pointing,
    evaluate_point_geometry,
    find_continuous_intervals,
)
from .sar import (
    CalibratedSurface,
    PhysicsNESZ,
    ReferenceScatterer,
    SARMode,
    SARPointGeometry,
    TabulatedNESZ,
    evaluate_sar_quality,
)
from .sar_ground_response import (
    DIRECTIONAL_HALF_POWER_CONVENTION,
    SAR_GROUND_RESPONSE_MODEL,
    SARGroundResponse,
    derive_sar_ground_response,
)

IMAGING_EVALUATOR_CONTRACT = "oel.earth-imaging-evaluator.v1"
_EPS = 1.0e-12
IMAGING_REQUEST_FIELDS = frozenset(
    {
        "acquisitions",
        "analysis_id",
        "attitude_replay",
        "constraints",
        "discovery_cadence_s",
        "dwell_s",
        "exposure_s",
        "fov",
        "grid",
        "jitter_along_rad",
        "jitter_cross_rad",
        "limits",
        "max_candidates",
        "max_windows_per_interval",
        "maximum_resolution_m",
        "maximum_sample_gap_s",
        "numeric_backend",
        "maximum_slew_rate_rad_s",
        "minimum_cnr_db",
        "minimum_duration_s",
        "minimum_scr_db",
        "minimum_snr_db",
        "object_id",
        "opportunity",
        "opportunity_epoch_s",
        "opportunity_epoch_utc",
        "opportunity_cadence_s",
        "opportunity_window_s",
        "pattern",
        "payload",
        "payload_id",
        "pointing",
        "points",
        "provenance",
        "required_duration_s",
        "sample_step_s",
        "sampling",
        "scene",
        "scene_center",
        "segments",
        "sensitivity",
        "settling_time_s",
        "step_s",
        "thresholds",
        "time_window_s",
        "transition_tolerance_s",
        "two_way_gain_history",
        "two_way_gain_history_linear",
        "view_kind",
        "ground_resolution_convention",
    }
)


def _number(value: Any, name: str, *, minimum: float | None = None) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{name} must be numeric.")
    try:
        result = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{name} must be numeric.") from exc
    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite.")
    if minimum is not None and result < minimum:
        raise ValueError(f"{name} must be at least {minimum}.")
    return result


def _mapping(value: Any, name: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise ValueError(f"{name} must be a mapping.")
    return value


def _jsonable(value: Any) -> Any:
    if is_dataclass(value):
        return _jsonable(asdict(value))
    if isinstance(value, Mapping):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, np.ndarray):
        return [_jsonable(item) for item in value.tolist()]
    if isinstance(value, np.generic):
        return value.item()
    return value


def _point(value: EarthPoint | Mapping[str, Any]) -> EarthPoint:
    if isinstance(value, EarthPoint):
        return value
    data = _mapping(value, "point")
    altitude = _number(data.get("altitude_km", data.get("height_km", 0.0)), "point.altitude_km")
    return EarthPoint(
        _number(data["latitude_deg"], "point.latitude_deg"),
        _number(data["longitude_deg"], "point.longitude_deg"),
        altitude,
        None if data.get("point_id") is None else str(data["point_id"]),
    )


def _pointing(value: ImagingPointing | Mapping[str, Any] | None, point: EarthPoint) -> ImagingPointing:
    if value is None:
        return ImagingPointing.nadir()
    if isinstance(value, ImagingPointing):
        return value
    data = dict(_mapping(value, "pointing"))
    allowed = {
        "mode",
        "kind",
        "off_nadir_rad",
        "azimuth_rad",
        "quat_body_from_sensor",
        "attitude_source_kind",
        "instrument_replay",
        "gimbal_replay",
        "beam_replay",
    }
    unknown = sorted(set(data) - allowed)
    if unknown:
        raise ValueError(f"Unknown pointing fields: {unknown}")
    mode = str(data.get("mode", data.get("kind", "nadir"))).strip().lower().replace("-", "_")
    if mode in {"attitude", "achieved", "replay"}:
        replay_keys = [
            key for key in ("instrument_replay", "gimbal_replay", "beam_replay") if data.get(key) is not None
        ]
        if len(replay_keys) > 1:
            raise ValueError("Specify only one of pointing.instrument_replay, gimbal_replay, or beam_replay.")
        replay = None if not replay_keys else InstrumentPointingReplay.from_mapping(data[replay_keys[0]])
        return ImagingPointing(
            mode="attitude",
            quat_body_from_sensor=tuple(data.get("quat_body_from_sensor", (1.0, 0.0, 0.0, 0.0))),
            attitude_source_kind=data.get("attitude_source_kind"),
            instrument_replay=replay,
        )
    if mode in {"nadir", "nadir_fixed"}:
        return ImagingPointing.nadir()
    if mode in {"fixed_off_nadir", "declared_fixed_off_nadir"}:
        return ImagingPointing.fixed_off_nadir(
            _number(data["off_nadir_rad"], "pointing.off_nadir_rad", minimum=0.0),
            _number(data.get("azimuth_rad", 0.0), "pointing.azimuth_rad"),
        )
    if mode in {"target_track", "target_track_gimbal"}:
        return ImagingPointing.target_track(point)
    if mode in {"spotlight_center", "spotlight_center_tracking"}:
        return ImagingPointing.spotlight_center(point)
    raise ValueError(f"Unsupported imaging pointing mode {mode!r}.")


def _pointing_mode(value: Any) -> str:
    """Return the normalized spelling of a request pointing mode."""

    if not isinstance(value, Mapping):
        return "nadir" if value is None else ""
    return str(value.get("mode", value.get("kind", "nadir"))).strip().lower().replace("-", "_")


def _is_independent_target_pointing(value: Any) -> bool:
    """Return whether a request asks the capability layer to point per target.

    ``independent_target`` is deliberately a request-level policy.  It is
    consumed by the opportunity search, which creates a concrete target-track
    or spotlight-center pointing for each Earth point.  Keeping this predicate
    here gives the API, resource preflight, and evaluator one normalization
    rule without making the concrete geometry model aware of coverage maps.
    """

    return _pointing_mode(value) == "independent_target"


def _is_independent_broadside_pointing(value: Any) -> bool:
    """Return whether a request uses the retained broadside compatibility mode."""

    return _pointing_mode(value) == "independent_broadside"


def _validate_independent_broadside_request(
    request: Mapping[str, Any],
    payload: Mapping[str, Any],
) -> dict[str, Any]:
    """Validate the native free-start stripmap pointing contract.

    ``independent_broadside`` is a coverage request.  The opportunity search
    supplies the point-specific roll and side for each selected location, so a
    fixed ``ImagingPointing`` cannot represent this request.  Keeping the
    contract at request scope also prevents a payload or acquisition override
    from silently mixing independent pointing with a conventional collection.
    """

    view_kind = str(request.get("view_kind", "simulated_acquisitions")).strip().lower()
    if view_kind != "collection_opportunities":
        raise ValueError(
            "independent_broadside pointing requires view_kind='collection_opportunities'."
        )
    mode = str(payload.get("mode", request.get("mode", ""))).strip().lower()
    if mode != "stripmap":
        raise ValueError("independent_broadside pointing currently supports SAR stripmap only.")
    pointing = request.get("pointing")
    if not isinstance(pointing, Mapping):
        raise ValueError("independent_broadside pointing requires a mapping.")
    declared_modes = [
        str(pointing[key]).strip().lower().replace("-", "_")
        for key in ("mode", "kind")
        if pointing.get(key) is not None
    ]
    if any(value != "independent_broadside" for value in declared_modes):
        raise ValueError("independent_broadside pointing mode and kind must agree.")
    allowed = {"mode", "kind", "minimum_incidence_rad", "maximum_incidence_rad"}
    unknown = sorted(set(pointing) - allowed)
    if unknown:
        raise ValueError(f"Unknown independent_broadside pointing fields: {unknown}")
    minimum = _number(
        pointing.get("minimum_incidence_rad"),
        "pointing.minimum_incidence_rad",
        minimum=0.0,
    )
    maximum = _number(
        pointing.get("maximum_incidence_rad"),
        "pointing.maximum_incidence_rad",
        minimum=0.0,
    )
    if maximum > 0.5 * math.pi:
        raise ValueError("pointing.maximum_incidence_rad must be at most pi/2.")
    if maximum <= minimum:
        raise ValueError("pointing.maximum_incidence_rad must exceed minimum_incidence_rad.")
    for index, acquisition in enumerate(request.get("acquisitions", ()) or ()):
        if not isinstance(acquisition, Mapping):
            raise ValueError(f"acquisitions[{index}] must be a mapping.")
        if acquisition.get("pointing") is not None:
            raise ValueError(
                "independent_broadside pointing is request-level; "
                f"acquisitions[{index}].pointing is not allowed."
            )
        if acquisition.get("look_side") is not None:
            raise ValueError(
                "independent_broadside look side comes from payload.look_side; "
                f"acquisitions[{index}].look_side is not allowed."
            )
        acquisition_mode = acquisition.get("mode")
        if acquisition_mode is not None and str(acquisition_mode).strip().lower() != "stripmap":
            raise ValueError(
                "independent_broadside pointing requires stripmap acquisitions; "
                f"acquisitions[{index}].mode is incompatible."
            )
        if _pointing_mode(acquisition.get("pointing")) == "independent_broadside":
            raise ValueError(
                "independent_broadside pointing is request-level; "
                f"acquisitions[{index}].pointing cannot declare it."
            )
        override = acquisition.get("payload")
        if override is not None:
            if not isinstance(override, Mapping):
                raise ValueError(f"acquisitions[{index}].payload must be a mapping.")
            override_mode = override.get("mode")
            if override_mode is not None and str(override_mode).strip().lower() != "stripmap":
                raise ValueError(
                    "independent_broadside pointing requires stripmap payloads; "
                    f"acquisitions[{index}].payload.mode is incompatible."
                )
    if payload.get("look_side") not in ("left", "right", "either"):
        # _sar_mode gives the same validation for ordinary requests.  Keep a
        # direct error here because this mode's side is part of its contract.
        raise ValueError("payload.look_side must be left, right, or either.")
    return {
        "mode": "independent_broadside",
        "minimum_incidence_rad": minimum,
        "maximum_incidence_rad": maximum,
    }


def _validate_independent_target_request(
    request: Mapping[str, Any],
    payload: Mapping[str, Any],
) -> dict[str, Any]:
    """Validate the general per-target pointing capability.

    The capability is shared by EO and SAR.  It describes how OEL should
    construct a concrete pointing for each requested Earth point.  Collection
    windows, apertures, exposures, and quality thresholds remain owned by the
    ordinary evaluator and the opportunity search.
    """

    inferred_view_kind = (
        "collection_opportunities"
        if _is_independent_target_pointing(request.get("pointing"))
        else "simulated_acquisitions"
    )
    view_kind = str(request.get("view_kind", inferred_view_kind)).strip().lower()
    if view_kind != "collection_opportunities":
        raise ValueError("independent_target pointing requires view_kind='collection_opportunities'.")
    mode = str(payload.get("mode", request.get("mode", ""))).strip().lower()
    mode = {"eo": "framing", "optical": "framing", "electro_optical": "framing"}.get(mode, mode)
    if mode not in {"framing", "pushbroom", "stripmap", "spotlight"}:
        raise ValueError("independent_target pointing requires an EO or SAR payload mode.")
    pointing = request.get("pointing")
    if not isinstance(pointing, Mapping):
        raise ValueError("independent_target pointing requires a mapping.")
    declared_modes = [
        str(pointing[key]).strip().lower().replace("-", "_")
        for key in ("mode", "kind")
        if pointing.get(key) is not None
    ]
    if any(value != "independent_target" for value in declared_modes):
        raise ValueError("independent_target pointing mode and kind must agree.")
    allowed = {
        "mode", "kind",
        "minimum_incidence_rad", "maximum_incidence_rad",
        "minimum_off_nadir_rad", "maximum_off_nadir_rad",
    }
    unknown = sorted(set(pointing) - allowed)
    if unknown:
        raise ValueError(f"Unknown independent_target pointing fields: {unknown}")

    epoch_s = request.get("opportunity_epoch_s")
    epoch_utc = request.get("opportunity_epoch_utc")
    if "opportunity_epoch_s" in request and epoch_s is None:
        raise ValueError("opportunity_epoch_s must be a finite elapsed time when supplied.")
    if "opportunity_epoch_utc" in request and epoch_utc is None:
        raise ValueError("opportunity_epoch_utc must be a nonempty ISO-8601 string when supplied.")
    if epoch_s is not None and epoch_utc is not None:
        raise ValueError("opportunity_epoch_s and opportunity_epoch_utc are mutually exclusive.")
    if epoch_s is not None:
        _number(epoch_s, "opportunity_epoch_s")
    if epoch_utc is not None:
        from .time import epoch_from_utc_text
        epoch_from_utc_text(epoch_utc)

    off_min = _number(pointing.get("minimum_off_nadir_rad", 0.0), "pointing.minimum_off_nadir_rad", minimum=0.0)
    off_max = _number(pointing.get("maximum_off_nadir_rad", math.pi / 2), "pointing.maximum_off_nadir_rad", minimum=0.0)
    if not off_min <= off_max <= math.pi / 2:
        raise ValueError("The independent pointing off-nadir envelope must be ordered and within [0, pi/2].")

    # These optional guards are useful for a global request but do not replace
    # the payload's native beam/FOV limits.  The search applies them to the
    # same target-track geometry used for the eventual quality row.
    minimum = pointing.get("minimum_incidence_rad")
    maximum = pointing.get("maximum_incidence_rad")
    if minimum is not None:
        minimum = _number(minimum, "pointing.minimum_incidence_rad", minimum=0.0)
    if maximum is not None:
        maximum = _number(maximum, "pointing.maximum_incidence_rad", minimum=0.0)
        if maximum > 0.5 * math.pi:
            raise ValueError("pointing.maximum_incidence_rad must be at most pi/2.")
    if minimum is not None and maximum is not None and maximum <= minimum:
        raise ValueError("pointing.maximum_incidence_rad must exceed minimum_incidence_rad.")
    if mode == "stripmap":
        # Independent stripmap uses the same broadside solver as the legacy
        # native mode.  Its incidence envelope is deliberately explicit in
        # the normalized contract even when the caller accepts the full
        # visible half-sphere.
        if minimum is None:
            minimum = 0.0
        if maximum is None:
            maximum = 0.5 * math.pi
    for index, acquisition in enumerate(request.get("acquisitions") or ({},)):
        if not isinstance(acquisition, Mapping):
            raise ValueError(f"acquisitions[{index}] must be a mapping.")
        if acquisition.get("pointing") is not None:
            raise ValueError(
                "independent_target pointing is request-level; "
                f"acquisitions[{index}].pointing is not allowed."
            )
        override = _mapping(acquisition.get("payload", {}), f"acquisitions[{index}].payload")
        for source in (acquisition, override):
            if source.get("mode") is not None:
                declared = str(source["mode"]).strip().lower()
                declared = "framing" if declared in {"eo", "optical", "electro_optical"} else declared
                if declared != mode:
                    raise ValueError("Each independent-target request must retain its declared sensor mode.")
        if mode != "stripmap" and (epoch_s is not None or epoch_utc is not None):
            from .opportunities import _required_duration
            if _required_duration({**payload, **override}, {**request, **acquisition}, mode) <= 0:
                raise ValueError("An independent target epoch requires a positive exposure, line period or aperture duration.")
        if mode == "stripmap" and acquisition.get("look_side") is not None:
            payload_side = override.get("look_side", payload.get("look_side"))
            if payload_side is not None and acquisition.get("look_side") != payload_side:
                raise ValueError(
                    "independent_target stripmap look_side cannot conflict between payload and acquisition."
                )
    return {
        "mode": "independent_target",
        "opportunity_epoch_s": None if epoch_s is None else float(epoch_s),
        "opportunity_epoch_utc": epoch_utc,
        "minimum_incidence_rad": minimum,
        "maximum_incidence_rad": maximum,
    }


# EO's diffraction/sampling model deliberately owns the optical parameters,
# while this post-processor owns the hard angular acceptance gate.  Keep the
# two contracts separate so a payload cannot silently turn an omitted FOV into
# an unbounded camera.  The aliases mirror the existing rectangular and
# pushbroom hard-FOV vocabulary used by the coverage workflow.
_EO_FOV_FIELDS = frozenset(
    {
        "fov",
        "pattern",
        "kind",
        "half_angle_rad",
        "fov_half_angle_rad",
        "horizontal_half_angle_rad",
        "vertical_half_angle_rad",
        "cross_track_half_angle_rad",
        "along_track_half_angle_rad",
        "x_half_angle_rad",
        "y_half_angle_rad",
        "half_angle_deg",
        "fov_half_angle_deg",
        "horizontal_half_angle_deg",
        "vertical_half_angle_deg",
        "cross_track_half_angle_deg",
        "along_track_half_angle_deg",
        "x_half_angle_deg",
        "y_half_angle_deg",
    }
)


def _angle_value(value: Any, field: str, *, degrees: bool = False) -> float:
    result = _number(value, field, minimum=0.0)
    return math.radians(result) if degrees else result


def _parse_eo_fov(value: Any, field: str = "payload.fov") -> dict[str, Any]:
    """Return a normalized rectangular/axisymmetric hard-FOV definition."""

    if isinstance(value, Mapping):
        raw = dict(value)
    elif isinstance(value, (int, float)) and not isinstance(value, bool):
        raw = {"half_angle_rad": value}
    else:
        raise ValueError(f"{field} must be a mapping or a numeric half-angle.")
    unknown = sorted(set(raw) - (_EO_FOV_FIELDS - {"fov", "pattern"}))
    if unknown:
        raise ValueError(f"Unknown EO FOV fields: {unknown}")
    kind = str(raw.get("kind", "rectangular_hard_fov")).strip().lower()
    if kind in {"rectangular", "rectangular_hard_fov", "pushbroom", "pushbroom_hard_fov"}:
        kind = "pushbroom_hard_fov" if "pushbroom" in kind else "rectangular_hard_fov"
    elif kind in {"axisymmetric", "axisymmetric_hard_cone", "cone"}:
        kind = "axisymmetric_hard_cone"
    else:
        raise ValueError(f"Unsupported EO FOV kind {kind!r}.")

    def first(keys: Sequence[str], *, degrees: bool = False) -> float | None:
        present = [key for key in keys if raw.get(key) is not None]
        if not present:
            return None
        if len(present) > 1:
            raise ValueError(f"{field} declares multiple aliases for one FOV angle: {present}")
        return _angle_value(raw[present[0]], f"{field}.{present[0]}", degrees=degrees)

    common_rad = first(("half_angle_rad", "fov_half_angle_rad"))
    common_deg = first(("half_angle_deg", "fov_half_angle_deg"), degrees=True)
    if common_rad is not None and common_deg is not None:
        raise ValueError(f"{field} declares both radian and degree half-angle fields.")
    common = common_rad if common_rad is not None else common_deg
    horizontal = first(("horizontal_half_angle_rad", "cross_track_half_angle_rad", "x_half_angle_rad"))
    vertical = first(("vertical_half_angle_rad", "along_track_half_angle_rad", "y_half_angle_rad"))
    horizontal_deg = first(
        ("horizontal_half_angle_deg", "cross_track_half_angle_deg", "x_half_angle_deg"),
        degrees=True,
    )
    vertical_deg = first(
        ("vertical_half_angle_deg", "along_track_half_angle_deg", "y_half_angle_deg"),
        degrees=True,
    )
    if horizontal is not None and horizontal_deg is not None:
        raise ValueError(f"{field} declares both radian and degree horizontal half-angle fields.")
    if vertical is not None and vertical_deg is not None:
        raise ValueError(f"{field} declares both radian and degree vertical half-angle fields.")
    horizontal = horizontal if horizontal is not None else horizontal_deg
    vertical = vertical if vertical is not None else vertical_deg
    if common is not None:
        if horizontal is not None or vertical is not None:
            raise ValueError(f"{field} cannot combine a cone half-angle with rectangular angles.")
        horizontal = vertical = common
    if horizontal is None or vertical is None:
        raise ValueError(f"{field} requires a half-angle or both horizontal and vertical half-angles.")
    if not (0.0 < horizontal < 0.5 * math.pi and 0.0 < vertical < 0.5 * math.pi):
        raise ValueError(f"{field} half-angles must be strictly within (0, pi/2).")
    if kind == "axisymmetric_hard_cone" and abs(horizontal - vertical) > 1.0e-12:
        raise ValueError(f"{field} axisymmetric cone requires equal half-angles.")
    return {
        "kind": kind,
        "horizontal_half_angle_rad": float(horizontal),
        "vertical_half_angle_rad": float(vertical),
    }


def _eo_fov(
    payload: Mapping[str, Any], request: Mapping[str, Any], acquisition: Mapping[str, Any] | None = None
) -> dict[str, Any]:
    """Resolve the required optics FOV, allowing a per-acquisition override."""

    acquisition = acquisition or {}
    candidate = acquisition.get("fov", acquisition.get("pattern"))
    if candidate is None:
        candidate = payload.get("fov", payload.get("pattern"))
    if candidate is None:
        direct = {
            key: payload[key] for key in _EO_FOV_FIELDS if key in payload and key not in {"fov", "pattern", "kind"}
        }
        if direct:
            declared_kind = str(payload.get("kind", "rectangular_hard_fov")).strip().lower()
            direct["kind"] = (
                declared_kind
                if declared_kind in {"rectangular_hard_fov", "pushbroom_hard_fov", "axisymmetric_hard_cone"}
                else "rectangular_hard_fov"
            )
            candidate = direct
    if candidate is None:
        candidate = request.get("fov", request.get("pattern"))
    if candidate is None:
        raise ValueError("EO payload requires an explicit optics FOV.")
    return _parse_eo_fov(candidate, "acquisition.fov" if acquisition.get("fov") is not None else "payload.fov")


def _eo_payload_mapping(value: Mapping[str, Any]) -> dict[str, Any]:
    """Remove evaluator-owned FOV fields before strict EOPayload parsing."""

    raw = dict(value)
    for key in _EO_FOV_FIELDS:
        if key not in {"fov", "pattern", "kind"}:
            raw.pop(key, None)
    raw.pop("fov", None)
    raw.pop("pattern", None)
    return raw


def _sample_times(history: AnalysisHistory, start_s: float, end_s: float) -> np.ndarray:
    from .resources import _sample_epochs

    if end_s <= start_s:
        raise ValueError("Acquisition end_s must be greater than start_s.")
    if start_s < float(history.times_s[0]) or end_s > float(history.times_s[-1]):
        return np.empty(0, dtype=float)
    # Retain one sample on either side of an acquisition when available. This
    # lets interval refinement distinguish a known acquisition boundary from a
    # trajectory boundary. The resulting interval is clipped back to the
    # requested acquisition below.
    return _sample_epochs(history.times_s, start_s, end_s)


def _trusted_subsegments(
    history: AnalysisHistory,
    start_s: float,
    end_s: float,
    maximum_sample_gap_s: float | None,
) -> tuple[tuple[float, float], ...]:
    """Intersect a requested window with retained, interpolation-safe spans.

    ``find_continuous_intervals`` can refine a transition at a requested
    boundary, so passing a boundary that falls in a retained-history gap would
    accidentally manufacture support by interpolating the gap's endpoints.
    Build the supported spans first.  Only after this intersection may the
    interval finder add requested boundaries or discovery samples.
    """

    start = _number(start_s, "segment.start_s")
    end = _number(end_s, "segment.end_s")
    if end <= start:
        return tuple()
    if maximum_sample_gap_s is None:
        return ((start, end),)
    maximum_gap = _number(maximum_sample_gap_s, "sampling.maximum_sample_gap_s", minimum=0.0)
    times = np.asarray(history.times_s, dtype=float)
    if times.size < 2:
        return tuple()
    # Split only on unusable cadence edges. Vectorized discovery avoids a
    # Python walk over the entire orbit for each cell of a global map.
    first = max(0, int(np.searchsorted(times, start, side="right")) - 1)
    stop = min(len(times), int(np.searchsorted(times, end, side="left")) + 1)
    local = times[first:stop]
    breaks = np.flatnonzero(np.diff(local) > maximum_gap + _EPS) + 1
    spans = []
    for run in np.split(local, breaks):
        if run.size > 1:
            lo, hi = max(start, float(run[0])), min(end, float(run[-1]))
            if hi - lo > _EPS:
                spans.append((lo, hi))
    return tuple(spans)


def _history_times_for_acquisition(history: AnalysisHistory, start_s: float, end_s: float) -> np.ndarray:
    """Use the complete retained cadence when refining a bounded acquisition.

    Restricting the discovery samples to the acquisition endpoints makes every
    qualifying interval appear run-boundary-censored.  The acquisition is a
    requested collection window inside the completed trajectory, so transition
    evidence must include the trajectory samples immediately outside that
    window.  The final interval is still required to lie wholly inside the
    requested window below.
    """
    if start_s < float(history.times_s[0]) or end_s > float(history.times_s[-1]):
        return np.empty(0, dtype=float)
    selected = history.times_s[
        (history.times_s >= float(history.times_s[0]) - _EPS) & (history.times_s <= float(history.times_s[-1]) + _EPS)
    ]
    values = np.concatenate((np.asarray(selected, dtype=float), np.asarray([start_s, end_s])))
    return np.unique(np.round(values[np.isfinite(values)], decimals=12))


def _geometry_predicate(
    minimum_off_nadir_rad: float,
    maximum_off_nadir_rad: float,
    maximum_squint_rad: float,
    look_side: str,
    *,
    maximum_azimuth_off_boresight_rad: float | None = None,
    maximum_slew_rate_rad_s: float | None = None,
    pointing: ImagingPointing | None = None,
    maximum_sample_gap_s: float | None = None,
    fov: Mapping[str, Any] | None = None,
    minimum_sun_elevation_rad: float | None = None,
    maximum_sun_elevation_rad: float | None = None,
    enforce_sar_angles: bool = True,
    history: AnalysisHistory | None = None,
    frame_context: FrameContext | None = None,
    point: EarthPoint | None = None,
):
    side = str(look_side or "either").strip().lower()
    if side not in {"left", "right", "either"}:
        raise ValueError("look_side must be left, right, or either.")
    if maximum_azimuth_off_boresight_rad is not None:
        maximum_azimuth_off_boresight_rad = _number(
            maximum_azimuth_off_boresight_rad,
            "maximum_azimuth_off_boresight_rad",
            minimum=0.0,
        )
    if maximum_slew_rate_rad_s is not None:
        maximum_slew_rate_rad_s = _number(maximum_slew_rate_rad_s, "maximum_slew_rate_rad_s", minimum=0.0)
        if history is None or frame_context is None or pointing is None:
            raise ValueError("Slew constraints require history, frame_context, and pointing.")
    if fov is not None:
        fov = dict(fov)
        fov_kind = str(fov.get("kind", "rectangular_hard_fov"))
        fov_horizontal = _number(fov["horizontal_half_angle_rad"], "fov.horizontal_half_angle_rad", minimum=0.0)
        fov_vertical = _number(fov["vertical_half_angle_rad"], "fov.vertical_half_angle_rad", minimum=0.0)
    else:
        fov_kind = None
        fov_horizontal = fov_vertical = None

    def predicate(geometry: PointGeometry) -> bool:
        # Geometry exposes signed SAR squint as the LOS departure from the
        # Earth-relative zero-Doppler broadside plane. A SAR broadside/squint
        # angle is not physically conditioned inside a
        # small nadir cone.  Keep the explicit mode inner cutoff, and apply a
        # conservative numerical nadir exclusion even when a legacy request
        # left that field at zero.
        nadir_conditioned = geometry.target_off_nadir_rad > 1.0e-3
        squint_ok = not enforce_sar_angles or (
            nadir_conditioned and abs(geometry.signed_squint_rad) <= maximum_squint_rad + _EPS
        )
        side_ok = not enforce_sar_angles or side == "either" or geometry.look_side == side
        beam_ok = (
            maximum_azimuth_off_boresight_rad is None
            or abs(geometry.sensor_vertical_rad) <= maximum_azimuth_off_boresight_rad + _EPS
        )
        slew_ok = True
        slew_rate = 0.0
        if maximum_slew_rate_rad_s is not None:
            slew_rate = _pointing_slew_rate(
                history,
                frame_context,
                pointing,
                geometry.time_s,
                maximum_sample_gap_s=maximum_sample_gap_s,
            )
            slew_ok = slew_rate <= maximum_slew_rate_rad_s + _EPS
        fov_ok = True
        if fov is not None:
            if fov_kind == "axisymmetric_hard_cone":
                fov_ok = geometry.sensor_off_axis_rad <= fov_horizontal + _EPS
            else:
                fov_ok = (
                    abs(geometry.sensor_horizontal_rad) <= fov_horizontal + _EPS
                    and abs(geometry.sensor_vertical_rad) <= fov_vertical + _EPS
                )
        if not (
            geometry.visible
            and geometry.target_off_nadir_rad >= minimum_off_nadir_rad - _EPS
            and geometry.target_off_nadir_rad <= maximum_off_nadir_rad + _EPS
            and squint_ok
            and side_ok
            and beam_ok
            and slew_ok
            and fov_ok
        ):
            return False
        if minimum_sun_elevation_rad is None and maximum_sun_elevation_rad is None:
            return True
        if history is None or frame_context is None or point is None:
            raise ValueError("Sun constraints require history, frame_context, and point.")
        sun_eci = sun_position_eci_km_enhanced(history.initial_jd_utc + geometry.time_s / 86400.0)
        rotation = eci_to_ecef_rotation_context(geometry.time_s, frame_context)
        sun_ecef = rotation @ np.asarray(sun_eci, dtype=float)
        sun_unit = (sun_ecef - geometry.target_ecef_km) / np.linalg.norm(sun_ecef - geometry.target_ecef_km)
        elevation = float(np.arcsin(np.clip(point.outward_normal_ecef @ sun_unit, -1.0, 1.0)))
        if minimum_sun_elevation_rad is not None and elevation < minimum_sun_elevation_rad - _EPS:
            return False
        return maximum_sun_elevation_rad is None or elevation <= maximum_sun_elevation_rad + _EPS

    return predicate


def _scene(value: Any) -> CalibratedSurface | ReferenceScatterer | None:
    if value is None or isinstance(value, (CalibratedSurface, ReferenceScatterer)):
        return value
    data = _mapping(value, "scene")
    allowed = {
        "kind",
        "type",
        "center",
        "source",
        "validity",
        "sigma0_db",
        "clutter_sigma0_db",
        "rcs_m2",
        "background_sigma0_db",
        "resolution_cell_area_m2",
        "area_provenance",
        "resolution_cell_area_provenance",
    }
    unknown = sorted(set(data) - allowed)
    if unknown:
        raise ValueError(f"Unknown scene fields: {unknown}")
    kind = str(data.get("kind", data.get("type", "calibrated_surface"))).strip().lower()
    if kind in {"calibrated_surface", "surface", "distributed"}:
        return CalibratedSurface(
            sigma0_db=_number(data["sigma0_db"], "scene.sigma0_db"),
            clutter_sigma0_db=None
            if data.get("clutter_sigma0_db") is None
            else _number(data["clutter_sigma0_db"], "scene.clutter_sigma0_db"),
        )
    if kind in {"reference_scatterer", "point_target", "scatterer"}:
        return ReferenceScatterer(
            rcs_m2=_number(data["rcs_m2"], "scene.rcs_m2", minimum=0.0),
            background_sigma0_db=(
                None
                if data.get("background_sigma0_db") is None
                else _number(data["background_sigma0_db"], "scene.background_sigma0_db")
            ),
            resolution_cell_area_m2=(
                None
                if data.get("resolution_cell_area_m2") is None
                else _number(data["resolution_cell_area_m2"], "scene.resolution_cell_area_m2", minimum=0.0)
            ),
            area_provenance=data.get("area_provenance", data.get("resolution_cell_area_provenance")),
        )
    raise ValueError(f"Unsupported SAR scene kind {kind!r}.")


def _sensitivity(value: Any) -> TabulatedNESZ | PhysicsNESZ | float | None:
    if value is None or isinstance(value, (TabulatedNESZ, PhysicsNESZ, float, int)):
        return value
    data = _mapping(value, "sensitivity")
    kind = str(data.get("kind", data.get("type", "tabulated"))).strip().lower()
    if kind in {"constant", "db", "nesz_db"}:
        return _number(data["nesz_db"], "sensitivity.nesz_db")
    if kind in {"tabulated", "table"}:
        return TabulatedNESZ(
            coordinate=str(data["coordinate"]),
            x_values=tuple(_number(item, "sensitivity.x_values") for item in data["x_values"]),
            nesz_db_values=tuple(_number(item, "sensitivity.nesz_db_values") for item in data["nesz_db_values"]),
            mode=data.get("mode"),
            polarization=data.get("polarization"),
            processing_version=data.get("processing_version"),
            table_id=data.get("table_id"),
        )
    if kind in {"physics", "radar_equation"}:
        names = (
            "tx_gain_linear",
            "rx_gain_linear",
            "wavelength_m",
            "slant_range_m",
            "system_noise_temperature_k",
            "noise_bandwidth_hz",
            "resolution_cell_area_m2",
        )
        values = {name: _number(data[name], f"sensitivity.{name}", minimum=0.0) for name in names}
        if data.get("transmit_power_w") is None:
            if data.get("pulse_energy_j") is None or data.get("pulse_repetition_frequency_hz") is None:
                raise ValueError(
                    "sensitivity requires transmit_power_w or pulse energy plus pulse repetition frequency."
                )
            values["transmit_power_w"] = _number(
                data["pulse_energy_j"], "sensitivity.pulse_energy_j", minimum=0.0
            ) * _number(
                data["pulse_repetition_frequency_hz"],
                "sensitivity.pulse_repetition_frequency_hz",
                minimum=0.0,
            )
        else:
            values["transmit_power_w"] = _number(data["transmit_power_w"], "sensitivity.transmit_power_w", minimum=0.0)
        optional = {}
        if data.get("reference_aperture_angle_rad") is not None:
            optional["reference_aperture_angle_rad"] = _number(
                data["reference_aperture_angle_rad"],
                "sensitivity.reference_aperture_angle_rad",
                minimum=0.0,
            )
        if data.get("aperture_gain_exponent") is not None:
            optional["aperture_gain_exponent"] = _number(
                data["aperture_gain_exponent"],
                "sensitivity.aperture_gain_exponent",
                minimum=0.0,
            )
        for name in ("pulse_energy_j", "pulse_repetition_frequency_hz", "coherent_pulses"):
            if data.get(name) is not None:
                optional[name] = _number(data[name], f"sensitivity.{name}", minimum=0.0)
        return PhysicsNESZ(
            **values,
            loss_linear=_number(data.get("loss_linear", 1.0), "sensitivity.loss_linear", minimum=0.0),
            processing_gain_linear=_number(
                data.get("processing_gain_linear", 1.0), "sensitivity.processing_gain_linear", minimum=0.0
            ),
            **optional,
        )
    raise ValueError(f"Unsupported sensitivity kind {kind!r}.")


def _sar_mode(
    value: SARMode | Mapping[str, Any], *, request: Mapping[str, Any] | None = None,
) -> SARMode:
    if isinstance(value, SARMode):
        return value
    data = dict(_mapping(value, "sar mode"))
    if request is not None and "ground_resolution_convention" in request:
        data.setdefault("ground_resolution_convention", request["ground_resolution_convention"])
    # Beam shape is an evaluator-owned geometry gate.  Keep it out of the
    # SARMode processing dataclass while still validating it at the request
    # boundary and applying it at every geometry epoch.
    data.pop("fov", None)
    data.pop("pattern", None)
    allowed = {
        "mode",
        "wavelength_m",
        "range_bandwidth_hz",
        "minimum_aperture_duration_s",
        "minimum_aperture_angle_rad",
        "maximum_squint_rad",
        "minimum_off_nadir_rad",
        "maximum_off_nadir_rad",
        "look_side",
        "azimuth_beamwidth_rad",
        "antenna_azimuth_length_m",
        "resolution_criterion",
        "processing_weight",
        "range_resolution_factor",
        "azimuth_resolution_factor",
        "polarization",
        "ground_resolution_convention",
    }
    unknown = sorted(set(data) - allowed)
    if unknown:
        raise ValueError(f"Unknown SAR mode fields: {unknown}")
    return SARMode(**data)


def _sar_fov(
    payload: Mapping[str, Any],
    request: Mapping[str, Any],
    acquisition: Mapping[str, Any],
    *,
    require: bool = False,
) -> dict[str, Any] | None:
    candidate = acquisition.get("fov", acquisition.get("pattern"))
    if candidate is None:
        candidate = payload.get("fov", payload.get("pattern"))
    if candidate is None:
        candidate = request.get("fov", request.get("pattern"))
    if candidate is None:
        if require:
            raise ValueError("simulated spotlight acquisitions require a finite SAR beam FOV.")
        return None
    return _parse_eo_fov(candidate, "SAR fov")


def _acquisitions(request: Mapping[str, Any]) -> list[Mapping[str, Any]]:
    values = request.get("acquisitions")
    if values is None:
        values = [request]
    if not isinstance(values, Sequence) or isinstance(values, (str, bytes)):
        raise ValueError("acquisitions must be a sequence of mappings.")
    result = []
    for index, value in enumerate(values):
        data = _mapping(value, f"acquisitions[{index}]")
        if "start_s" not in data or "end_s" not in data:
            raise ValueError(f"acquisitions[{index}] requires start_s and end_s.")
        result.append(data)
    return result


def _aperture_angle(
    history, frame_context, point, pointing, start_s, end_s,
    *, numeric_backend: str = DEFAULT_RUST,
):
    left = evaluate_point_geometry(
        history, frame_context, point, start_s, pointing,
        numeric_backend=numeric_backend,
    )
    right = evaluate_point_geometry(
        history, frame_context, point, end_s, pointing,
        numeric_backend=numeric_backend,
    )
    return max(float(np.arccos(np.clip(left.line_of_sight_ecef @ right.line_of_sight_ecef, -1.0, 1.0))), 1.0e-15)


def _sar_aperture_times(history: AnalysisHistory, start_s: float, end_s: float) -> np.ndarray:
    """Keep the ground response grid independent of radiometric gain sampling."""
    times = np.asarray(history.times_s, dtype=float)
    selected = times[(times >= start_s) & (times <= end_s)]
    sample_times = np.unique(np.concatenate((selected, np.asarray([start_s, end_s]))))
    if sample_times.size > 128:
        sample_times = sample_times[np.linspace(0, sample_times.size - 1, 128, dtype=int)]
    return sample_times


def _sar_range_gain_history(
    history: AnalysisHistory,
    frame_context: FrameContext,
    point: EarthPoint,
    pointing: ImagingPointing,
    start_s: float,
    end_s: float,
    request: Mapping[str, Any],
    acquisition: Mapping[str, Any],
    *, numeric_backend: str = DEFAULT_RUST,
) -> tuple[tuple[float, ...], tuple[float, ...], tuple[float, ...] | None]:
    """Sample completed-run range and an optional declared two-way gain trace."""

    source = next(
        (container[key] for container in (acquisition, request)
         for key in ("two_way_gain_history", "two_way_gain_history_linear")
         if container.get(key) is not None),
        None,
    )
    source_times = None
    source_gains = None
    if isinstance(source, Mapping):
        source_times = source.get("times_s")
        source_gains = source.get("gain_linear", source.get("values"))
    elif isinstance(source, Sequence) and not isinstance(source, (str, bytes)) and source:
        if isinstance(source[0], Mapping):
            source_times = [item.get("time_s") for item in source]
            source_gains = [item.get("gain_linear", item.get("value")) for item in source]
        else:
            source_gains = source
    if source is not None:
        if source_times is None or source_gains is None:
            raise ValueError("two-way gain history requires times_s and gain_linear values.")
        declared_times = np.asarray(source_times, dtype=float).reshape(-1)
        declared_gains = np.asarray(source_gains, dtype=float).reshape(-1)
        if declared_times.size < 2 or declared_times.size != declared_gains.size:
            raise ValueError("two-way gain history requires at least two paired samples.")
        if np.any(~np.isfinite(declared_times)) or np.any(np.diff(declared_times) <= 0.0):
            raise ValueError("two-way gain history times must be finite and strictly increasing.")
        if np.any(~np.isfinite(declared_gains)) or np.any(declared_gains <= 0.0):
            raise ValueError("two-way gain history values must be finite and positive.")
        if declared_times[0] > start_s or declared_times[-1] < end_s:
            raise ValueError("two-way gain history must cover the complete aperture interval.")
    sample_times = _sar_aperture_times(history, start_s, end_s)
    if source_times is not None:
        # Retain gain transitions even between trajectory samples. Apply
        # trajectory thinning before adding the radiometric integration knots.
        interior = declared_times[(declared_times > start_s) & (declared_times < end_s)]
        sample_times = np.union1d(sample_times, interior)
    ranges = tuple(
        float(
            evaluate_point_geometry(
                history, frame_context, point, float(time), pointing,
                numeric_backend=numeric_backend,
            ).range_km * 1000.0
        )
        for time in sample_times
    )
    if source_times is None:
        return tuple(float(value) for value in sample_times), ranges, None
    gains = tuple(float(value) for value in np.interp(sample_times, declared_times, declared_gains))
    return tuple(float(value) for value in sample_times), ranges, gains


def _sar_ecef_aperture_history(
    history: AnalysisHistory,
    frame_context: FrameContext,
    point: EarthPoint,
    pointing: ImagingPointing,
    sample_times_s: Sequence[float],
    *, numeric_backend: str = DEFAULT_RUST,
) -> tuple[tuple[float, float, float], tuple[tuple[float, float, float], ...], tuple[tuple[float, float, float], ...]]:
    """Return target, observer, and LOS ECEF samples from retained history.

    The ground-direction response deliberately receives these samples rather
    than a delivered image grid.  Every sample is evaluated through the same
    WGS84 point geometry used by the access predicate and SAR aperture.
    """

    target = tuple(float(value) for value in point.ecef_km)
    observers: list[tuple[float, float, float]] = []
    lines_of_sight: list[tuple[float, float, float]] = []
    for time_s in sample_times_s:
        geometry = evaluate_point_geometry(
            history, frame_context, point, float(time_s), pointing,
            numeric_backend=numeric_backend,
        )
        observers.append(tuple(float(value) for value in geometry.observer_ecef_km))
        lines_of_sight.append(tuple(float(value) for value in geometry.line_of_sight_ecef))
    return target, tuple(observers), tuple(lines_of_sight)


def _pointing_slew_rate(
    history: AnalysisHistory,
    frame_context: FrameContext,
    pointing: ImagingPointing,
    time_s: float,
    *,
    maximum_sample_gap_s: float | None = None,
) -> float:
    """Estimate commanded boresight rate from adjacent retained epochs.

    The rate is intentionally computed only within one trusted history span;
    a gap is not bridged by interpolation.  Nadir/fixed mounting is an
    analytic reference frame rather than a commanded gimbal and therefore has
    zero requested slew for this gate.
    """

    if pointing.mode in {"nadir", "fixed_off_nadir"}:
        return 0.0
    times = np.asarray(history.times_s, dtype=float)
    value = float(time_s)
    index = int(np.searchsorted(times, value, side="left"))
    candidates: list[tuple[float, float]] = []
    for left_index, right_index in ((index - 1, index), (index, index + 1)):
        if left_index < 0 or right_index >= times.size:
            continue
        left_time, right_time = float(times[left_index]), float(times[right_index])
        gap = right_time - left_time
        if gap <= 0.0 or (maximum_sample_gap_s is not None and gap > maximum_sample_gap_s):
            continue
        left = compute_pointing(history, frame_context, left_time, pointing)
        right = compute_pointing(history, frame_context, right_time, pointing)
        angle = float(np.arccos(np.clip(left.boresight_ecef @ right.boresight_ecef, -1.0, 1.0)))
        candidates.append((angle, gap))
    if not candidates:
        return 0.0
    return max(angle / gap for angle, gap in candidates)


def validate_model_request(request: Mapping[str, Any]) -> dict[str, Any]:
    """Validate model-specific fields without reading or executing a trajectory."""
    data = _mapping(request, "request")
    unknown_request = sorted(set(data) - IMAGING_REQUEST_FIELDS)
    if unknown_request:
        raise ValueError(f"Unknown imaging request fields: {unknown_request}")
    payload = _mapping(data.get("payload", data), "payload")
    mode = str(payload.get("mode", data.get("mode", ""))).strip().lower()
    pointing_mode = _pointing_mode(data.get("pointing"))
    if {"opportunity_epoch_s", "opportunity_epoch_utc"} & data.keys() and pointing_mode != "independent_target":
        raise ValueError("Opportunity epochs require independent_target pointing.")
    for index, acquisition in enumerate(data.get("acquisitions", ()) or ()):
        if isinstance(acquisition, Mapping) and _pointing_mode(acquisition.get("pointing")) in {
            "independent_broadside", "independent_target",
        }:
            if pointing_mode not in {
                "independent_broadside", "independent_target",
            }:
                raise ValueError(
                    "independent pointing is request-level; "
                    f"acquisitions[{index}].pointing cannot declare it."
                )
    independent = None
    if pointing_mode == "independent_broadside":
        independent = _validate_independent_broadside_request(data, payload)
    elif _is_independent_target_pointing(data.get("pointing")):
        independent = _validate_independent_target_request(data, payload)
    elif data.get("pointing") is not None:
        # Validate replay shape and pointing aliases before opening a source
        # review store. This keeps scenario safe-validation deterministic.
        _pointing(data["pointing"], EarthPoint.from_lat_lon(0.0, 0.0))
    if mode in {"stripmap", "spotlight"}:
        _sar_mode(payload, request=data)
        sar_fov = _sar_fov(payload, data, {}, require=False)
        if sar_fov is None and mode == "spotlight":
            acquisitions = data.get("acquisitions", ()) or ()
            if not any(
                isinstance(item, Mapping) and (item.get("fov") is not None or item.get("pattern") is not None)
                for item in acquisitions
            ):
                raise ValueError("simulated spotlight acquisitions require a finite SAR beam FOV.")
        accepted = {
            "mode",
            "wavelength_m",
            "range_bandwidth_hz",
            "minimum_aperture_duration_s",
            "minimum_aperture_angle_rad",
            "maximum_squint_rad",
            "minimum_off_nadir_rad",
            "maximum_off_nadir_rad",
            "look_side",
            "azimuth_beamwidth_rad",
            "antenna_azimuth_length_m",
            "resolution_criterion",
            "processing_weight",
            "range_resolution_factor",
            "azimuth_resolution_factor",
            "polarization",
            "ground_resolution_convention",
            "fov",
            "pattern",
        }
        effective_view_kind = data.get("view_kind")
        if effective_view_kind is None and _is_independent_target_pointing(data.get("pointing")):
            effective_view_kind = "collection_opportunities"
        if mode == "spotlight" and str(effective_view_kind or "simulated_acquisitions") == "simulated_acquisitions":
            scene = data.get("scene")
            has_center = data.get("scene_center") is not None
            if isinstance(scene, Mapping):
                has_center = has_center or scene.get("center") is not None
            for item in data.get("acquisitions", ()) or ():
                if isinstance(item, Mapping):
                    has_center = has_center or item.get("scene_center") is not None
                    acq_scene = item.get("scene")
                    if isinstance(acq_scene, Mapping):
                        has_center = has_center or acq_scene.get("center") is not None
            if not has_center:
                raise ValueError(
                    "simulated spotlight acquisitions require an explicit scene center; "
                    "collection_opportunities may use each candidate point."
                )
        result = {"valid": True, "kind": "sar", "mode": mode, "accepted_fields": sorted(accepted)}
        if independent is not None:
            result["pointing_mode"] = independent["mode"]
            if independent.get("minimum_incidence_rad") is not None:
                result["incidence_bounds_rad"] = [
                    independent["minimum_incidence_rad"],
                    independent["maximum_incidence_rad"],
                ]
        return result
    if mode in {"framing", "pushbroom", "eo", "optical", "electro_optical"}:
        from .electro_optical import EOPayload

        eo_payload = dict(payload)
        if mode in {"eo", "optical", "electro_optical"}:
            eo_payload["mode"] = "framing"
        try:
            fov = _eo_fov(payload, data)
        except ValueError:
            # A request may intentionally carry no common optics pattern when
            # every declared acquisition supplies its own calibrated FOV.
            # Validate each override rather than rejecting the otherwise
            # complete model contract at the request boundary.
            acquisitions = data.get("acquisitions", ()) or ()
            overrides = [
                item
                for item in acquisitions
                if isinstance(item, Mapping) and (item.get("fov") is not None or item.get("pattern") is not None)
            ]
            if not overrides:
                raise
            fov = _eo_fov(payload, data, overrides[0])
            for item in overrides[1:]:
                _eo_fov(payload, data, item)
        model = EOPayload.from_mapping(_eo_payload_mapping(eo_payload))
        pointing = data.get("pointing")
        pointing_mode = (
            str(pointing.get("mode", pointing.get("kind", "nadir"))).strip().lower().replace("-", "_")
            if isinstance(pointing, Mapping)
            else "nadir"
        )
        if str(data.get("view_kind", "simulated_acquisitions")) == "simulated_acquisitions" and pointing_mode in {
            "target_track",
            "target_track_gimbal",
            "spotlight_center",
            "spotlight_center_tracking",
        }:
            scene = data.get("scene")
            has_center = data.get("scene_center") is not None or (
                isinstance(scene, Mapping) and scene.get("center") is not None
            )
            for item in data.get("acquisitions", ()) or ():
                if isinstance(item, Mapping):
                    has_center = has_center or item.get("scene_center") is not None
                    item_scene = item.get("scene")
                    if isinstance(item_scene, Mapping):
                        has_center = has_center or item_scene.get("center") is not None
            if not has_center:
                raise ValueError("simulated target-track acquisitions require an explicit common scene center.")
        accepted = {
            "sensor_id",
            "kind",
            "mode",
            "wavelength_nm",
            "wavelength_m",
            "aperture_m",
            "aperture_cross_m",
            "aperture_along_m",
            "focal_length_m",
            "detector_pitch_um",
            "detector_pitch_cross_um",
            "detector_pitch_along_um",
            "detector_ifov_urad",
            "detector_ifov_cross_urad",
            "detector_ifov_along_urad",
            "detector_ifov_cross_rad",
            "detector_ifov_along_rad",
            "nominal_exposure_s",
            "line_period_s",
            "line_exposure_s",
            "line_count",
            "line_bin_count",
            "line_to_line_bin_count",
            "detector_line_bin_count",
            "measured_response",
            "resolution_criterion",
            *_EO_FOV_FIELDS,
        }
        return {
            "valid": True,
            "kind": "eo",
            "mode": model.mode,
            "fov": fov,
            "accepted_fields": sorted(accepted),
        }
    raise ValueError("payload.mode must be framing, pushbroom, stripmap, or spotlight.")


def _threshold(acquisition: Mapping[str, Any], request: Mapping[str, Any], name: str) -> Any:
    local = acquisition.get(name)
    if local is not None:
        return local
    thresholds = request.get("thresholds", {})
    if isinstance(thresholds, Mapping) and name in thresholds:
        return thresholds[name]
    limits = request.get("limits", {})
    if isinstance(limits, Mapping) and name in limits:
        return limits[name]
    return request.get(name)


def _pointing_constraint(acquisition, request, name, default=None):
    for source in (acquisition, acquisition.get("constraints"), request.get("constraints"), request):
        if isinstance(source, Mapping) and source.get(name) is not None:
            return _number(source[name], name, minimum=0.0)
    return default


def _sun_bounds(acquisition: Mapping[str, Any], request: Mapping[str, Any]) -> tuple[float | None, float | None]:
    constraints = request.get("constraints", {})
    local = acquisition.get("constraints", {})
    values = {}
    if isinstance(constraints, Mapping):
        values.update(constraints)
    if isinstance(local, Mapping):
        values.update(local)
    minimum = values.get("minimum_sun_elevation_deg", request.get("minimum_sun_elevation_deg"))
    maximum = values.get("maximum_sun_elevation_deg", request.get("maximum_sun_elevation_deg"))
    return (
        None if minimum is None else math.radians(_number(minimum, "minimum_sun_elevation_deg")),
        None if maximum is None else math.radians(_number(maximum, "maximum_sun_elevation_deg")),
    )


def _pushbroom_line_bin_count(payload: Any, acquisition: Mapping[str, Any]) -> int:
    """Resolve the number of adjacent detector rows represented by one line."""

    values = [
        (key, acquisition[key])
        for key in ("line_bin_count", "line_to_line_bin_count", "detector_line_bin_count")
        if acquisition.get(key) is not None
    ]
    if len(values) > 1:
        raise ValueError("acquisition declares multiple aliases for line_bin_count.")
    if values:
        value = values[0][1]
    else:
        value = getattr(payload, "line_bin_count", None)
    if value is None:
        return 1
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or int(value) < 1:
        raise ValueError("line_bin_count must be a positive integer.")
    return int(value)


def _pushbroom_line_candidates(
    *,
    payload_data: Mapping[str, Any] | Any,
    acquisition: Mapping[str, Any],
    interval,
    acquisition_start: float,
    acquisition_end: float,
) -> list[int] | None:
    """Return every line whose complete integration lies in point support.

    The broad optical interval is only a discovery envelope.  A pushbroom
    observation is emitted for each line integration contained by that envelope;
    choosing one representative line would lose valid ``at_time`` answers.
    """

    from .electro_optical import EOPayload, pushbroom_timing

    payload = (
        payload_data
        if isinstance(payload_data, EOPayload)
        else EOPayload.from_mapping(_eo_payload_mapping(payload_data))
    )
    if payload.mode != "pushbroom":
        return None
    line_count = acquisition.get("line_count", payload.line_count)
    line_period = acquisition.get("line_period_s", payload.line_period_s)
    if line_count is None or line_period is None:
        return None
    if isinstance(line_count, bool) or not isinstance(line_count, (int, np.integer)) or int(line_count) < 1:
        raise ValueError("line_count must be a positive integer.")
    line_start = _number(acquisition.get("line_start_s", acquisition_start), "line_start_s")
    line_exposure = acquisition.get("line_exposure_s", payload.line_exposure_s)
    timing = pushbroom_timing(
        start_s=line_start,
        line_count=int(line_count),
        line_period_s=_number(line_period, "line_period_s", minimum=0.0),
        line_exposure_s=None if line_exposure is None else _number(line_exposure, "line_exposure_s", minimum=0.0),
    )
    explicit = acquisition.get("line_index")
    if explicit is not None:
        if isinstance(explicit, bool) or not isinstance(explicit, (int, np.integer)):
            raise ValueError("line_index must identify a declared pushbroom line.")
        return [int(explicit)]
    candidates = []
    for index, (start, end) in enumerate(zip(timing.line_start_times_s, timing.line_end_times_s)):
        line_start_time, line_end_time = float(start), float(end)
        if (
            line_start_time >= float(interval.start_s) - _EPS
            and line_end_time <= float(interval.end_s) + _EPS
            and line_start_time >= acquisition_start - _EPS
            and line_end_time <= acquisition_end + _EPS
        ):
            candidates.append(index)
    return candidates


def _pushbroom_line_support(
    *,
    geometry: PointGeometry,
    payload: Any,
    fov: Mapping[str, Any],
    line_bin_count: int,
    numeric_backend: str = DEFAULT_RUST,
) -> tuple[bool, str, dict[str, Any]]:
    """Check one target against the instantaneous WGS84 detector line.

    The line fan is the detector +X direction.  Its finite +Y thickness is
    projected on the WGS84 surface at the target's cross-track ray, so roll and
    oblique incidence use the actual local line direction rather than a scalar
    angular or secant approximation.
    """

    evidence: dict[str, Any] = {"line_bin_count": int(line_bin_count)}
    if not geometry.visible:
        return False, "target_not_visible", evidence
    fov_kind = str(fov.get("kind", "rectangular_hard_fov"))
    horizontal_limit = float(fov["horizontal_half_angle_rad"])
    vertical_limit = float(fov["vertical_half_angle_rad"])
    if fov_kind == "axisymmetric_hard_cone":
        fov_ok = geometry.sensor_off_axis_rad <= horizontal_limit + _EPS
    else:
        fov_ok = (
            abs(geometry.sensor_horizontal_rad) <= horizontal_limit + _EPS
            and abs(geometry.sensor_vertical_rad) <= vertical_limit + _EPS
        )
    if not fov_ok:
        return False, "outside_fov", evidence

    from sim.utils.geodesy import ecef_to_enu_rotation, ecef_to_geodetic_deg_km

    from .electro_optical import DetectorFootprintUnavailableError, detector_surface_projection

    horizontal = float(geometry.sensor_horizontal_rad)
    central_direction_sensor = np.array([math.sin(horizontal), 0.0, math.cos(horizontal)], dtype=float)
    try:
        projection = detector_surface_projection(
            observer_ecef_km=geometry.observer_ecef_km,
            dcm_sensor_from_ecef=geometry.pointing.sensor_from_ecef,
            central_direction_sensor=central_direction_sensor,
            numeric_backend=numeric_backend,
            cross_track_angular_pitch_rad=payload.detector_pitch_cross_m / payload.focal_length_m,
            along_track_angular_pitch_rad=payload.detector_pitch_along_m / payload.focal_length_m,
        )
    except DetectorFootprintUnavailableError as exc:
        evidence.update({
            "resolution_unavailable": True,
            "resolution_unavailable_reason": str(exc),
        })
        return False, "resolution_unavailable", evidence
    line_center = np.asarray(projection.central_ecef_km, dtype=float)
    latitude, longitude, _ = ecef_to_geodetic_deg_km(line_center)
    enu_from_ecef = ecef_to_enu_rotation(latitude, longitude)
    relative_enu_m = (np.asarray(geometry.target_ecef_km) - line_center) @ enu_from_ecef.T * 1000.0
    line_axis = np.asarray(projection.along_track_vector_enu_m, dtype=float)
    line_axis /= max(float(np.linalg.norm(line_axis)), 1.0e-15)
    line_offset_m = float(relative_enu_m @ line_axis)
    line_width_m = float(projection.along_track_spacing_m) * int(line_bin_count)
    line_half_width_m = 0.5 * line_width_m
    evidence.update(
        {
            "line_center_latitude_deg": float(latitude),
            "line_center_longitude_deg": float(longitude),
            "line_offset_m": line_offset_m,
            "line_width_m": line_width_m,
            "line_half_width_m": line_half_width_m,
            "line_spacing_m": float(projection.along_track_spacing_m),
        }
    )
    if abs(line_offset_m) > line_half_width_m + max(1.0e-9, line_width_m * 1.0e-12):
        return False, "outside_detector_line", evidence
    return True, "qualifying", evidence


def _pushbroom_surface_velocity(
    *,
    history: AnalysisHistory,
    frame_context: FrameContext,
    point: EarthPoint,
    pointing: ImagingPointing,
    geometry: PointGeometry,
    quality_time: float,
    line_period_s: float,
    acquisition_start: float,
    acquisition_end: float,
    numeric_backend: str = DEFAULT_RUST,
) -> tuple[float, float]:
    """Return projected WGS84 scene speed in the instantaneous sensor axes."""

    from sim.analysis.sensor_footprint_geometry import intersect_rays_wgs84

    from .electro_optical import DetectorFootprintUnavailableError

    def surface_point(item: PointGeometry) -> np.ndarray:
        intersection = intersect_rays_wgs84(
            np.asarray(item.observer_ecef_km, dtype=float),
            np.asarray(item.pointing.boresight_ecef, dtype=float).reshape(1, 3),
            numeric_backend=numeric_backend,
        )
        if not bool(intersection.hit[0]):
            raise DetectorFootprintUnavailableError("pushbroom boresight does not intersect WGS84 at a line epoch.")
        return np.asarray(intersection.point_ecef_km[0], dtype=float)

    before_time = max(float(history.times_s[0]), float(acquisition_start), float(quality_time) - 0.5 * line_period_s)
    after_time = min(float(history.times_s[-1]), float(acquisition_end), float(quality_time) + 0.5 * line_period_s)
    if after_time <= before_time:
        raise ValueError("pushbroom line has no positive scene-motion support interval.")
    before = evaluate_point_geometry(
        history, frame_context, point, before_time, pointing,
        numeric_backend=numeric_backend,
    )
    after = evaluate_point_geometry(
        history, frame_context, point, after_time, pointing,
        numeric_backend=numeric_backend,
    )
    displacement_sensor_m = geometry.pointing.sensor_from_ecef @ (
        (surface_point(after) - surface_point(before)) * 1000.0
    )
    delta_time = after_time - before_time
    return abs(float(displacement_sensor_m[0])) / delta_time, abs(float(displacement_sensor_m[1])) / delta_time


def _geometry_metrics(geometry: PointGeometry) -> dict[str, Any]:
    return {
        "range_km": geometry.range_km,
        "off_nadir_rad": geometry.target_off_nadir_rad,
        "incidence_rad": geometry.incidence_rad,
        "sensor_horizontal_rad": geometry.sensor_horizontal_rad,
        "sensor_vertical_rad": geometry.sensor_vertical_rad,
        "sensor_off_axis_rad": geometry.sensor_off_axis_rad,
        "squint_rad": geometry.signed_squint_rad,
        "look_side": geometry.look_side,
    }


def _eo_quality_metrics(base_metrics: Mapping[str, Any], values: Mapping[str, Any]) -> dict[str, Any]:
    """Merge one EO line/exposure ledger with shared point geometry fields."""

    metrics = dict(base_metrics)
    metrics.update(values)
    if values.get("exposure_start_s") is not None and values.get("exposure_end_s") is not None:
        metrics["aperture_duration_s"] = float(values["exposure_end_s"]) - float(values["exposure_start_s"])
    metrics.setdefault(
        "resolution_criterion",
        "measured_response"
        if values.get("cross_track_measured_m") is not None or values.get("along_track_measured_m") is not None
        else "first_order_diffraction_sampling",
    )
    if values.get("cross_track_resolution_m") is not None:
        metrics.update(
            {
                "resolution_axis_1_m": values.get("cross_track_resolution_m"),
                "resolution_axis_2_m": values.get("along_track_resolution_m"),
                "coarser_axis_m": values.get("coarser_axis_m"),
                "gsd_axis_1_m": values.get("cross_track_gsd_m"),
                "gsd_axis_2_m": values.get("along_track_gsd_m"),
            }
        )
    return metrics


def _eo_quality(
    history, frame_context, point, pointing, interval, payload_data, acquisition, request,
    *, numeric_backend: str = DEFAULT_RUST,
):
    from .electro_optical import (
        DetectorFootprintUnavailableError,
        EOPayload,
        _framing_scene_velocity,
        evaluate_eo_resolution_at_target,
        framing_timing,
        pushbroom_timing,
    )

    payload = (
        payload_data
        if isinstance(payload_data, EOPayload)
        else EOPayload.from_mapping(_eo_payload_mapping(payload_data))
    )
    acquisition_start = _number(acquisition.get("_acquisition_start_s", interval.start_s), "acquisition.start_s")
    acquisition_end = _number(acquisition.get("_acquisition_end_s", interval.end_s), "acquisition.end_s")
    midpoint = 0.5 * (interval.start_s + interval.end_s)
    exposure = acquisition.get("exposure_s", request.get("exposure_s", payload.nominal_exposure_s))
    settling = _pointing_constraint(acquisition, request, "settling_time_s", 0.0)
    timing = None
    quality_time = midpoint
    line_index = None
    if payload.mode == "framing":
        if exposure is None:
            return {
                "disposition": "exposure_timing_missing",
                "reason": "framing exposure requires exposure_s or payload.nominal_exposure_s",
            }
        exposure = _number(exposure, "exposure_s", minimum=0.0)
        exposure_start_value = acquisition.get("exposure_start_s")
        exposure_end_value = acquisition.get("exposure_end_s")
        if exposure_start_value is None and exposure_end_value is not None:
            exposure_start = _number(exposure_end_value, "exposure_end_s") - exposure
        else:
            # A missing per-acquisition start means the declared shutter time,
            # not each cell's footprint-entry time.  This keeps one framing
            # image on one common exposure across all evaluated points.
            exposure_start = _number(
                acquisition_start if exposure_start_value is None else exposure_start_value, "exposure_start_s"
            )
        exposure_end = exposure_start + exposure
        if exposure_end_value is not None:
            declared_end = _number(exposure_end_value, "exposure_end_s")
            if abs(declared_end - exposure_end) > _EPS:
                raise ValueError("exposure_end_s must equal exposure_start_s + exposure_s.")
        if exposure_start < acquisition_start + settling - _EPS:
            return {
                "disposition": "settling_not_complete",
                "reason": "framing exposure starts before declared settling time",
            }
        if exposure_start < interval.start_s - _EPS or exposure_end > interval.end_s + _EPS:
            return {"disposition": "exposure_not_supported", "reason": "framing exposure lies outside point support"}
        if exposure_start < acquisition_start - _EPS or exposure_end > acquisition_end + _EPS:
            return {
                "disposition": "exposure_not_supported",
                "reason": "framing exposure lies outside acquisition bounds",
            }
        quality_time = exposure_start + 0.5 * exposure
        timing = framing_timing(start_s=exposure_start, exposure_s=exposure)
        support_times = (exposure_start, quality_time, exposure_end)
    else:
        line_count = acquisition.get("line_count", payload.line_count)
        line_period = acquisition.get("line_period_s", payload.line_period_s)
        if line_count is None or line_period is None:
            return {
                "disposition": "line_timing_missing",
                "reason": "pushbroom acquisition requires line_count and line_period_s",
            }
        if isinstance(line_count, bool) or not isinstance(line_count, (int, np.integer)):
            raise ValueError("line_count must be a positive integer.")
        line_count = int(line_count)
        if line_count < 1:
            raise ValueError("line_count must be a positive integer.")
        line_start = _number(acquisition.get("line_start_s", acquisition_start), "line_start_s")
        line_exposure = acquisition.get("line_exposure_s", payload.line_exposure_s)
        timing = pushbroom_timing(
            start_s=line_start,
            line_count=line_count,
            line_period_s=_number(line_period, "line_period_s", minimum=0.0),
            line_exposure_s=None if line_exposure is None else _number(line_exposure, "line_exposure_s", minimum=0.0),
        )
        explicit_line = acquisition.get("line_index")
        if explicit_line is not None:
            if isinstance(explicit_line, bool) or not isinstance(explicit_line, (int, np.integer)):
                raise ValueError("line_index must identify a declared pushbroom line.")
            candidate_lines = [int(explicit_line)]
        else:
            line_midpoints = 0.5 * (timing.line_start_times_s + timing.line_end_times_s)
            candidate_lines = [
                int(item)
                for item, value in enumerate(line_midpoints)
                if interval.start_s - _EPS <= float(value) <= interval.end_s + _EPS
            ]
            if not candidate_lines:
                return {
                    "timing": timing.to_dict(),
                    "disposition": "line_not_supported",
                    "reason": "no pushbroom line midpoint lies inside point support",
                }
            candidate_lines = [min(candidate_lines, key=lambda item: abs(float(line_midpoints[item]) - midpoint))]
        line_index = candidate_lines[0]
        if not 0 <= line_index < line_count:
            raise ValueError("line_index must identify a declared pushbroom line.")
        line_start_time = float(timing.line_start_times_s[line_index])
        line_end_time = float(timing.line_end_times_s[line_index])
        quality_time = 0.5 * (line_start_time + line_end_time)
        if line_start_time < interval.start_s - _EPS or line_end_time > interval.end_s + _EPS:
            return {
                "quality_time_s": quality_time,
                "timing": timing.to_dict(),
                "exposure_start_s": line_start_time,
                "exposure_end_s": line_end_time,
                "line_index": line_index,
                "disposition": "line_not_supported",
                "reason": "selected pushbroom line lies outside point support",
            }
        if line_start_time < acquisition_start - _EPS or line_end_time > acquisition_end + _EPS:
            return {
                "quality_time_s": quality_time,
                "timing": timing.to_dict(),
                "exposure_start_s": line_start_time,
                "exposure_end_s": line_end_time,
                "line_index": line_index,
                "disposition": "line_not_supported",
                "reason": "selected pushbroom line lies outside acquisition bounds",
            }
        support_times = (line_start_time, quality_time, line_end_time)
        if timing.line_period_s != payload.line_period_s:
            payload = replace(payload, line_period_s=timing.line_period_s, line_exposure_s=timing.exposure_s)

    geometry = evaluate_point_geometry(
        history, frame_context, point, quality_time, pointing,
        numeric_backend=numeric_backend,
    )
    # ``EOAcquisitionTiming.start_s/end_s`` describe the whole pushbroom
    # acquisition.  Review selectors, however, need the exact line exposure
    # that produced this point row.  Keep the complete timing ledger for
    # provenance, while using the selected line's own interval for the scalar
    # exposure bounds.
    if payload.mode == "pushbroom" and line_index is not None:
        exposure_start_s = float(timing.line_start_times_s[line_index])
        exposure_end_s = float(timing.line_end_times_s[line_index])
    else:
        exposure_start_s = float(timing.start_s)
        exposure_end_s = float(timing.end_s)
    timing_values: dict[str, Any] = {
        **_geometry_metrics(geometry),
        "quality_time_s": quality_time,
        "timing": timing.to_dict() if timing is not None else None,
        "exposure_start_s": exposure_start_s,
        "exposure_end_s": exposure_end_s,
    }
    if line_index is not None:
        timing_values["line_index"] = int(line_index)
        if exposure_start_s < acquisition_start + settling - _EPS:
            return {
                **timing_values,
                "disposition": "settling_not_complete",
                "reason": "pushbroom line starts before declared settling time",
            }
    fov = _eo_fov(payload_data, request, acquisition)
    fov_predicate = _geometry_predicate(
        0.0,
        0.5 * math.pi,
        0.5 * math.pi,
        "either",
        fov=fov,
        enforce_sar_angles=False,
    )
    for support_time in support_times:
        support_geometry = evaluate_point_geometry(
            history, frame_context, point, support_time, pointing,
            numeric_backend=numeric_backend,
        )
        if not fov_predicate(support_geometry):
            return {
                **timing_values,
                "disposition": "fov_not_supported",
                "reason": "EO FOV does not contain the complete exposure or line",
            }

    line_evidence: dict[str, Any] = {}
    if payload.mode == "pushbroom":
        line_ok, line_reason, line_evidence = _pushbroom_line_support(
            geometry=geometry,
            payload=payload,
            fov=fov,
            line_bin_count=_pushbroom_line_bin_count(payload, acquisition),
            numeric_backend=numeric_backend,
        )
        if not line_ok:
            return {**timing_values, **line_evidence, "disposition": line_reason, "reason": line_reason}

    if payload.mode == "pushbroom":
        try:
            default_cross, default_along = _pushbroom_surface_velocity(
                history=history,
                frame_context=frame_context,
                point=point,
                pointing=pointing,
                geometry=geometry,
                quality_time=quality_time,
                line_period_s=float(timing.line_period_s),
                acquisition_start=acquisition_start,
                acquisition_end=acquisition_end,
                numeric_backend=numeric_backend,
            )
        except DetectorFootprintUnavailableError as exc:
            return {
                **timing_values,
                **line_evidence,
                "disposition": "resolution_unavailable",
                "reason": f"detector_footprint_unavailable: {exc}",
            }
        velocity_cross = acquisition.get("ground_velocity_cross_m_s", default_cross)
        velocity_along = acquisition.get("ground_velocity_along_m_s", default_along)
    else:
        default_cross, default_along = _framing_scene_velocity(geometry)
        velocity_cross = acquisition.get("ground_velocity_cross_m_s", default_cross)
        velocity_along = acquisition.get("ground_velocity_along_m_s", default_along)
    jitter_cross = acquisition.get("jitter_cross_rad", request.get("jitter_cross_rad", 0.0))
    jitter_along = acquisition.get("jitter_along_rad", request.get("jitter_along_rad", 0.0))
    try:
        result = evaluate_eo_resolution_at_target(
            observer_ecef_km=geometry.observer_ecef_km,
            dcm_sensor_from_ecef=geometry.pointing.sensor_from_ecef,
            target_ecef_km=geometry.target_ecef_km,
            payload=payload,
            incidence_angle_rad=geometry.incidence_rad,
            exposure_s=timing.exposure_s if timing is not None else exposure,
            ground_velocity_cross_m_s=_number(velocity_cross, "ground_velocity_cross_m_s"),
            ground_velocity_along_m_s=_number(velocity_along, "ground_velocity_along_m_s"),
            jitter_cross_rad=_number(jitter_cross, "jitter_cross_rad", minimum=0.0),
            jitter_along_rad=_number(jitter_along, "jitter_along_rad", minimum=0.0),
            response=payload.response,
            numeric_backend=numeric_backend,
        )
    except DetectorFootprintUnavailableError as exc:
        return {
            **timing_values,
            **line_evidence,
            "disposition": "resolution_unavailable",
            "reason": f"detector_footprint_unavailable: {exc}",
        }
    values = result.to_dict()
    values.update(timing_values)
    values.update(line_evidence)
    values["ground_velocity_cross_m_s"] = float(_number(velocity_cross, "ground_velocity_cross_m_s"))
    values["ground_velocity_along_m_s"] = float(_number(velocity_along, "ground_velocity_along_m_s"))
    # Keep request-level and acquisition-level EO limits in the post-process
    # result. These are quality gates, not query-time ranking filters.
    limits = {}
    request_limits = request.get("limits", {})
    if isinstance(request_limits, Mapping):
        limits.update(request_limits)
    acquisition_limits = acquisition.get("limits", {})
    if isinstance(acquisition_limits, Mapping):
        limits.update(acquisition_limits)
    maximum = limits.get("maximum_resolution_m", _threshold(acquisition, request, "maximum_resolution_m"))
    values["disposition"] = "qualifying"
    values["reason"] = None
    if maximum is not None:
        maximum = _number(maximum, "maximum_resolution_m", minimum=0.0)
        if float(values.get("coarser_axis_m", values.get("resolution_m", float("inf")))) > maximum:
            values["disposition"] = "below_resolution_requirement"
            values["reason"] = "coarser_axis_exceeded"
    return values


def _sampling_config(
    request: Mapping[str, Any],
    acquisition: Mapping[str, Any],
    history: AnalysisHistory | None = None,
) -> dict[str, float | str | None]:
    sampling = request.get("sampling", {})
    if sampling is None:
        sampling = {}
    if not isinstance(sampling, Mapping):
        raise ValueError("sampling must be a mapping.")
    allowed = {
        "discovery_cadence_s",
        "cadence_s",
        "sample_step_s",
        "step_s",
        "transition_tolerance_s",
        "maximum_sample_gap_s",
        "minimum_duration_s",
    }
    unknown = sorted(set(sampling) - allowed)
    if unknown:
        raise ValueError(f"Unknown sampling fields: {unknown}")

    def value(name: str, *aliases: str, default: Any = None):
        for source in (acquisition, sampling, request):
            for key in (name, *aliases):
                if source.get(key) is not None:
                    return source[key]
        return default

    cadence = value("discovery_cadence_s", "cadence_s", "sample_step_s", "step_s")
    tolerance = value("transition_tolerance_s", default=1.0e-3)
    maximum_gap = value("maximum_sample_gap_s")
    gap_method = "declared" if maximum_gap is not None else "unavailable"
    if maximum_gap is None and history is not None and history.times_s.size > 1:
        differences = np.diff(np.asarray(history.times_s, dtype=float))
        if differences.size and np.all(np.isfinite(differences)) and np.all(differences > 0.0):
            # The smallest retained adjacent cadence is the conservative
            # interpolation span. A larger gap is not bridged merely because
            # Hermite interpolation can evaluate its endpoints.
            maximum_gap = float(np.min(differences)) * (1.0 + 1.0e-10)
            gap_method = "retained_minimum_cadence"
    minimum_duration = value("minimum_duration_s", default=0.0)
    return {
        "discovery_cadence_s": None
        if cadence is None
        else _number(cadence, "sampling.discovery_cadence_s", minimum=0.0),
        "transition_tolerance_s": _number(tolerance, "sampling.transition_tolerance_s", minimum=0.0),
        "maximum_sample_gap_s": None
        if maximum_gap is None
        else _number(maximum_gap, "sampling.maximum_sample_gap_s", minimum=0.0),
        "maximum_sample_gap_method": gap_method,
        "minimum_duration_s": _number(minimum_duration, "sampling.minimum_duration_s", minimum=0.0),
    }


def _declared_segments(request: Mapping[str, Any], start_s: float, end_s: float) -> list[tuple[float, float]]:
    declared = request.get("segments")
    if declared is None:
        return [(start_s, end_s)]
    if not isinstance(declared, Sequence) or isinstance(declared, (str, bytes)):
        raise ValueError("segments must be a sequence of start_s/end_s mappings.")
    result = []
    for segment in declared:
        data = _mapping(segment, "segment")
        segment_start = max(start_s, _number(data["start_s"], "segment.start_s"))
        segment_end = min(end_s, _number(data["end_s"], "segment.end_s"))
        if segment_end > segment_start:
            result.append((segment_start, segment_end))
    return result


def _history_gap_in_window(history: AnalysisHistory, start_s: float, end_s: float, maximum_gap_s: float | None) -> bool:
    if maximum_gap_s is None:
        return False
    times = history.times_s
    if times.size < 2:
        return True
    # Include the two bracketing epochs. A short window between samples
    # can be fully supported, or overlap a gap on either side.
    first = max(0, int(np.searchsorted(times, start_s + _EPS, side="right")) - 1)
    stop = int(np.searchsorted(times, end_s - _EPS)) + 1
    return bool(np.any(np.diff(times[first:stop]) > maximum_gap_s + _EPS))


def _uncensor_default_acquisition_boundary(
    candidate,
    *,
    history: AnalysisHistory,
    frame_context: FrameContext,
    point: EarthPoint,
    pointing: ImagingPointing,
    predicate,
    segment_start: float,
    segment_end: float,
    maximum_sample_gap_s: float | None,
    explicit_segments: bool,
    numeric_backend: str = DEFAULT_RUST,
):
    """Use neighboring completed-run evidence at ordinary acquisition bounds.

    ``find_continuous_intervals`` correctly censors its requested-window
    boundaries.  A normal simulated acquisition is itself a bounded data-take,
    though: when the retained trajectory proves the same geometry immediately
    before/after that bound, a declared exposure/aperture wholly inside the
    data-take is complete.  Explicit validity segments and run boundaries stay
    censored because they intentionally withhold outside evidence.
    """

    if explicit_segments:
        return candidate
    start_censored = bool(candidate.start_censored)
    end_censored = bool(candidate.end_censored)
    times = history.times_s
    if start_censored and abs(float(candidate.start_s) - segment_start) <= _EPS:
        before = times[times < segment_start - _EPS]
        if before.size:
            prior = float(before[-1])
            if (maximum_sample_gap_s is None or segment_start - prior <= maximum_sample_gap_s + _EPS) and predicate(
                evaluate_point_geometry(
                    history, frame_context, point, prior, pointing,
                    numeric_backend=numeric_backend,
                )
            ):
                start_censored = False
    if end_censored and abs(float(candidate.end_s) - segment_end) <= _EPS:
        after = times[times > segment_end + _EPS]
        if after.size:
            following = float(after[0])
            if (maximum_sample_gap_s is None or following - segment_end <= maximum_sample_gap_s + _EPS) and predicate(
                evaluate_point_geometry(
                    history, frame_context, point, following, pointing,
                    numeric_backend=numeric_backend,
                )
            ):
                end_censored = False
    return replace(candidate, start_censored=start_censored, end_censored=end_censored)


def evaluate_point(
    history: AnalysisHistory,
    frame_context: FrameContext,
    point: EarthPoint | Mapping[str, Any],
    request: Mapping[str, Any],
) -> list[dict[str, Any]]:
    """Evaluate one literal point using the request's declared pointing policy."""
    pointing = request.get("pointing") if isinstance(request, Mapping) else None
    if _is_independent_broadside_pointing(pointing) or _is_independent_target_pointing(pointing):
        from .opportunities import search_opportunities
        search = search_opportunities(history, frame_context, point, request,
                                      max_candidates=int(request.get("max_candidates", 10000)),
                                      max_windows_per_interval=int(request.get("max_windows_per_interval", 256)))
        parents = {a["acquisition_id"]: a for a in request.get("acquisitions", ())}
        acquisitions = [
            c.resolved_acquisition(request, parents.get(c.acquisition_id, {}), c.candidate_id)
            for c in search.candidates
        ]
        concrete = {
            key: value for key, value in request.items()
            if key not in {"opportunity_epoch_s", "opportunity_epoch_utc"}
        }
        concrete.update({
            "pointing": {"mode": "nadir"},
            "acquisitions": acquisitions,
            "view_kind": request.get("view_kind", "collection_opportunities"),
        })
        support = {candidate.candidate_id: candidate.support for candidate in search.candidates}
        return _evaluate_resolved_point(history, frame_context, point, concrete, support)
    return _evaluate_resolved_point(history, frame_context, point, request)


def _evaluate_resolved_point(history, frame_context, point, request, refined_support=None):
    """Evaluate every point-specific interval in every declared acquisition."""
    if not isinstance(history, AnalysisHistory) or not isinstance(frame_context, FrameContext):
        raise TypeError("history and frame_context must be canonical OEL analysis objects.")
    request = _mapping(request, "request")
    earth_point = _point(point)
    validate_model_request(request)
    backend = normalize_numeric_backend(request.get("numeric_backend", DEFAULT_RUST))
    payload = _mapping(request.get("payload", request), "payload")
    mode_name = str(payload.get("mode", request.get("mode", "sar"))).strip().lower()
    kind = "sar" if mode_name in {"stripmap", "spotlight"} else "eo"
    view_kind = str(request.get("view_kind", "simulated_acquisitions"))
    times = np.asarray(history.times_s, dtype=float)
    rows: list[dict[str, Any]] = []
    for index, raw_acquisition in enumerate(_acquisitions(request)):
        acquisition = dict(raw_acquisition)
        start_s = _number(acquisition["start_s"], "acquisition.start_s")
        end_s = _number(acquisition["end_s"], "acquisition.end_s")
        if end_s <= start_s:
            raise ValueError("acquisition.end_s must be greater than acquisition.start_s.")
        acquisition_id = str(acquisition.get("acquisition_id", acquisition.get("id", f"acquisition_{index:04d}")))
        scene = acquisition.get("scene_center", request.get("scene_center"))
        if scene is None and isinstance(acquisition.get("scene"), Mapping):
            scene = acquisition["scene"].get("center")
        if scene is None and isinstance(request.get("scene"), Mapping):
            scene = request["scene"].get("center")
        if mode_name == "spotlight" and view_kind == "simulated_acquisitions" and scene is None:
            raise ValueError("simulated spotlight acquisitions require an explicit scene center.")
        scene_center = _point(scene) if scene is not None else earth_point
        pointing_definition = acquisition.get("pointing", request.get("pointing"))
        if isinstance(pointing_definition, ImagingPointing):
            pointing_mode = pointing_definition.mode
        elif isinstance(pointing_definition, Mapping):
            pointing_mode = (
                str(pointing_definition.get("mode", pointing_definition.get("kind", "nadir")))
                .strip()
                .lower()
                .replace("-", "_")
            )
        else:
            pointing_mode = "nadir"
        target_track_mode = pointing_mode in {
            "target_track",
            "target_track_gimbal",
            "spotlight_center",
            "spotlight_center_tracking",
        }
        if view_kind == "simulated_acquisitions" and target_track_mode and scene is None:
            raise ValueError("simulated target-track acquisitions require an explicit common scene center.")
        pointing_target = scene_center if view_kind == "simulated_acquisitions" and target_track_mode else earth_point
        if mode_name == "spotlight" and view_kind == "simulated_acquisitions":
            pointing_target = scene_center
        pointing = _pointing(pointing_definition, pointing_target)
        base = {
            "observation_id": f"{acquisition_id}:point:{earth_point.latitude_deg:.8f}:{earth_point.longitude_deg:.8f}",
            "acquisition_id": acquisition_id,
            "point_lat_deg": earth_point.latitude_deg,
            "point_lon_deg": earth_point.longitude_deg,
            "point_height_km": earth_point.altitude_km,
            "requested_start_s": start_s,
            "requested_end_s": end_s,
            "mode": mode_name,
            "spacecraft_id": str(request.get("object_id", "")),
            "payload_id": str(request.get("payload_id", "")),
            "view_kind": view_kind,
        }
        if pointing.instrument_replay is not None:
            replay_start, replay_end = pointing.instrument_replay.bounds_s
            supported = pointing.instrument_replay.supports_interval(start_s, end_s)
            if not supported:
                reason_code = (
                    "instrument_replay_outside_support"
                    if start_s < replay_start - _EPS or end_s > replay_end + _EPS
                    else "instrument_replay_gap_or_segment"
                )
                rows.append(
                    {
                        **base,
                        "start_s": start_s,
                        "end_s": end_s,
                        "disposition": "incomplete_history",
                        "reason_code": reason_code,
                        "reason": "instrument pointing replay does not continuously cover the declared acquisition",
                        "quality": {},
                    }
                )
                continue
        if times.size < 2 or start_s < times[0] or end_s > times[-1]:
            rows.append(
                {
                    **base,
                    "start_s": start_s,
                    "end_s": end_s,
                    "disposition": "incomplete_history",
                    "reason_code": "insufficient_history",
                    "reason": "acquisition is outside or unsupported by retained history",
                    "quality": {},
                }
            )
            continue
        sampling = _sampling_config(request, acquisition, history)
        max_gap = sampling["maximum_sample_gap_s"]
        effective_start = start_s
        if kind == "sar":
            effective_start = start_s + _pointing_constraint(acquisition, request, "settling_time_s", 0.0)
        segment_request = (
            request if acquisition.get("segments") is None else {**request, "segments": acquisition.get("segments")}
        )
        declared_segments = _declared_segments(segment_request, effective_start, end_s)
        sun_min, sun_max = _sun_bounds(acquisition, request)
        maximum_slew = _pointing_constraint(acquisition, request, "maximum_slew_rate_rad_s")
        if kind == "sar":
            mode = _sar_mode(acquisition.get("payload", payload), request=request)
            sar_payload = acquisition.get("payload", payload)
            sar_fov = _sar_fov(
                sar_payload,
                request,
                acquisition,
                require=mode_name == "spotlight",
            )
            maximum_squint = float(acquisition.get("maximum_squint_rad", mode.maximum_squint_rad))
            maximum_beam_angle = acquisition.get("maximum_azimuth_off_boresight_rad")
            if maximum_beam_angle is not None:
                maximum_beam_angle = _number(maximum_beam_angle, "maximum_azimuth_off_boresight_rad", minimum=0.0)
            if mode.azimuth_beamwidth_rad is not None:
                beam_angle = 0.5 * mode.azimuth_beamwidth_rad
                maximum_beam_angle = beam_angle if maximum_beam_angle is None else min(maximum_beam_angle, beam_angle)
            if mode.antenna_azimuth_length_m is not None and mode.nominal_stripmap_beamwidth_rad is not None:
                beam_angle = 0.5 * mode.nominal_stripmap_beamwidth_rad
                maximum_beam_angle = beam_angle if maximum_beam_angle is None else min(maximum_beam_angle, beam_angle)
            predicate = _geometry_predicate(
                float(acquisition.get("minimum_off_nadir_rad", mode.minimum_off_nadir_rad)),
                float(acquisition.get("maximum_off_nadir_rad", mode.maximum_off_nadir_rad)),
                maximum_squint,
                str(acquisition.get("look_side", mode.look_side)),
                maximum_azimuth_off_boresight_rad=maximum_beam_angle,
                maximum_slew_rate_rad_s=maximum_slew,
                pointing=pointing,
                maximum_sample_gap_s=max_gap,
                fov=sar_fov,
                minimum_sun_elevation_rad=sun_min,
                maximum_sun_elevation_rad=sun_max,
                history=history,
                frame_context=frame_context,
                point=earth_point,
            )
        else:
            fov = _eo_fov(acquisition.get("payload", payload), request, acquisition)
            predicate = _geometry_predicate(
                0.0,
                0.5 * math.pi,
                0.5 * math.pi,
                "either",
                maximum_slew_rate_rad_s=maximum_slew,
                pointing=pointing,
                maximum_sample_gap_s=max_gap,
                fov=fov,
                minimum_sun_elevation_rad=sun_min,
                maximum_sun_elevation_rad=sun_max,
                enforce_sar_angles=False,
                history=history,
                frame_context=frame_context,
                point=earth_point,
            )
        # Opportunity search supplies support for each resolved pointing and aperture.
        intervals = [refined_support[acquisition_id]] if refined_support is not None else []
        explicit_segments = segment_request.get("segments") is not None
        for segment_start, segment_end in (() if refined_support is not None else declared_segments):
            # Intersect the declared/requested span with original retained
            # cadence spans before inserting acquisition boundaries.  This is
            # what prevents a [4, 5] request from being interpolated across a
            # [1, 10] history gap merely because its synthetic endpoints are
            # close to one another.
            for supported_start, supported_end in _trusted_subsegments(history, segment_start, segment_end, max_gap):
                segment_times = _sample_times(history, supported_start, supported_end)
                if segment_times.size < 2:
                    continue
                segment_intervals = find_continuous_intervals(
                    history,
                    frame_context,
                    earth_point,
                    pointing,
                    sample_times_s=segment_times,
                    predicate=predicate,
                    minimum_duration_s=float(sampling["minimum_duration_s"] or 0.0),
                    transition_tolerance_s=float(sampling["transition_tolerance_s"] or 1.0e-3),
                    maximum_sample_gap_s=max_gap,
                    discovery_cadence_s=sampling["discovery_cadence_s"],
                    time_bounds_s=(supported_start, supported_end),
                    numeric_backend=backend,
                )
                intervals.extend(
                    _uncensor_default_acquisition_boundary(
                        candidate,
                        history=history,
                        frame_context=frame_context,
                        point=earth_point,
                        pointing=pointing,
                        predicate=predicate,
                        segment_start=supported_start,
                        segment_end=supported_end,
                        maximum_sample_gap_s=max_gap,
                        explicit_segments=explicit_segments,
                        numeric_backend=backend,
                    )
                    for candidate in segment_intervals
                )
        clipped = []
        seen = set()
        for candidate in intervals:
            clipped_start = max(start_s, candidate.start_s)
            clipped_end = min(end_s, candidate.end_s)
            key = (
                round(clipped_start, 12),
                round(clipped_end, 12),
                bool(candidate.start_censored),
                bool(candidate.end_censored),
            )
            if key in seen:
                continue
            seen.add(key)
            if clipped_end - clipped_start >= _EPS:
                clipped.append(
                    replace(candidate, start_s=clipped_start, end_s=clipped_end, duration_s=clipped_end - clipped_start)
                )
        clipped.sort(key=lambda item: (item.start_s, item.end_s))
        if not clipped:
            reason_code = (
                "history_gap" if _history_gap_in_window(history, start_s, end_s, max_gap) else "no_continuous_support"
            )
            rows.append(
                {
                    **base,
                    "start_s": start_s,
                    "end_s": end_s,
                    "disposition": "incomplete_history" if reason_code == "history_gap" else "no_observation",
                    "reason_code": reason_code,
                    "reason": "retained history has an untrusted gap; no observation is claimed"
                    if reason_code == "history_gap"
                    else "point did not qualify for any complete interval",
                    "quality": {},
                }
            )
            continue
        for interval_index, interval in enumerate(clipped):
            midpoint = 0.5 * (interval.start_s + interval.end_s)
            geometry = evaluate_point_geometry(
                history, frame_context, earth_point, midpoint, pointing,
                numeric_backend=backend,
            )
            metrics: dict[str, Any] = {
                **_geometry_metrics(geometry),
                "aperture_duration_s": interval.duration_s,
                "geometry_pass": True,
                "aperture_pass": not (interval.start_censored or interval.end_censored),
                "beam_pass": True,
            }
            base_metrics = dict(metrics)
            line_candidates: list[int] | None = None
            if kind == "sar":
                mode = _sar_mode(acquisition.get("payload", payload), request=request)
                sar_interval = interval
                if interval.start_censored or interval.end_censored:
                    # A censored support interval may still contain a complete
                    # coherent aperture. Select an interior window when the
                    # declared minimum aperture fits; otherwise retain the
                    # censored flags and let SAR quality report incomplete.
                    minimum_duration = float(mode.minimum_aperture_duration_s)
                    desired_duration = max(minimum_duration, 0.5 * interval.duration_s)
                    if desired_duration < interval.duration_s - _EPS:
                        center = 0.5 * (interval.start_s + interval.end_s)
                        sar_interval = replace(
                            interval,
                            start_s=center - 0.5 * desired_duration,
                            end_s=center + 0.5 * desired_duration,
                            duration_s=desired_duration,
                            start_censored=False,
                            end_censored=False,
                        )
                try:
                    sample_times, range_history, gain_history = _sar_range_gain_history(
                        history,
                        frame_context,
                        earth_point,
                        pointing,
                        sar_interval.start_s,
                        sar_interval.end_s,
                        request,
                        acquisition,
                        numeric_backend=backend,
                    )
                    sar_geometry = SARPointGeometry(
                        slant_range_m=geometry.range_km * 1000.0,
                        incidence_angle_rad=geometry.incidence_rad,
                        off_nadir_rad=geometry.target_off_nadir_rad,
                        squint_rad=geometry.signed_squint_rad,
                        aperture_start_s=sar_interval.start_s,
                        aperture_end_s=sar_interval.end_s,
                        aperture_angle_span_rad=_aperture_angle(
                            history, frame_context, earth_point, pointing,
                            sar_interval.start_s, sar_interval.end_s,
                            numeric_backend=backend,
                        ),
                        beam_supported=True,
                        complete_aperture=not (sar_interval.start_censored or sar_interval.end_censored),
                        look_side=geometry.look_side,
                        slant_range_history_m=range_history,
                        two_way_gain_history_linear=gain_history,
                        aperture_sample_times_s=sample_times,
                        integration_sample_policy="uniform_trapezoid",
                    )
                    ground_response = None
                    if mode.ground_resolution_convention == DIRECTIONAL_HALF_POWER_CONVENTION:
                        beamwidth = mode.nominal_stripmap_beamwidth_rad if mode.mode == "stripmap" else None
                        effective_aperture_angle = sar_geometry.aperture_angle_span_rad
                        if beamwidth is not None:
                            effective_aperture_angle = min(effective_aperture_angle, beamwidth)
                        slant_azimuth_width = mode.azimuth_resolution_m(effective_aperture_angle)
                        try:
                            response_times = _sar_aperture_times(history, sar_interval.start_s, sar_interval.end_s)
                            target_ecef, observer_history, line_history = _sar_ecef_aperture_history(
                                history, frame_context, earth_point, pointing, response_times,
                                numeric_backend=backend,
                            )
                            ground_response = derive_sar_ground_response(
                                convention=mode.ground_resolution_convention,
                                target_ecef_km=target_ecef,
                                observer_ecef_history_km=observer_history,
                                line_of_sight_ecef_history=line_history,
                                aperture_sample_times_s=response_times,
                                slant_range_resolution_m=mode.slant_range_resolution_m,
                                slant_azimuth_resolution_m=slant_azimuth_width,
                                resolution_criterion=mode.resolution_criterion,
                                processing_weight=mode.processing_weight,
                                aperture_start_s=sar_interval.start_s,
                                aperture_end_s=sar_interval.end_s,
                                # SARMode's slant widths already include the
                                # declared directional factors.  Pass those
                                # same factors as provenance; the coupled
                                # solver normalizes against the intrinsic
                                # standard-window crossing and never divides
                                # the calibrated widths out a second time.
                                range_width_factor=mode.effective_range_resolution_factor,
                                azimuth_width_factor=mode.effective_azimuth_resolution_factor,
                            )
                        except ValueError as exc:
                            ground_response = SARGroundResponse(
                                convention=mode.ground_resolution_convention,
                                disposition="unavailable",
                                reason=f"retained_ecef_aperture_geometry_unavailable: {exc}",
                                slant_range_resolution_m=mode.slant_range_resolution_m,
                                slant_azimuth_resolution_m=slant_azimuth_width,
                                ground_range_resolution_m=None,
                                ground_azimuth_resolution_m=None,
                                coarser_resolution_m=None,
                                slant_range_axis_ecef=None,
                                slant_azimuth_axis_ecef=None,
                                ground_range_axis_ecef=None,
                                ground_azimuth_axis_ecef=None,
                                provenance={
                                    "model": SAR_GROUND_RESPONSE_MODEL,
                                    "source": "retained_trajectory_ecef",
                                    "error": str(exc),
                                },
                            )
                    quality = evaluate_sar_quality(
                        mode=mode,
                        geometry=sar_geometry,
                        sensitivity=_sensitivity(acquisition.get("sensitivity", request.get("sensitivity"))),
                        scene=_scene(acquisition.get("scene", request.get("scene"))),
                        minimum_snr_db=_threshold(acquisition, request, "minimum_snr_db"),
                        minimum_cnr_db=_threshold(acquisition, request, "minimum_cnr_db"),
                        minimum_scr_db=_threshold(acquisition, request, "minimum_scr_db"),
                        maximum_resolution_m=_threshold(acquisition, request, "maximum_resolution_m"),
                        ground_response=ground_response,
                        numeric_backend=backend,
                    )
                    quality_values = quality.to_dict()
                    # Keep the full SAR quality ledger (including response-cell
                    # and coherent-weighting provenance) in the review JSON;
                    # only the stable ranking metrics are flattened into SQL
                    # columns below.
                    metrics.update(quality_values)
                    reported_azimuth = (
                        quality.ground_azimuth_resolution_m
                        if quality.ground_resolution_convention == DIRECTIONAL_HALF_POWER_CONVENTION
                        else quality.azimuth_resolution_m
                    )
                    metrics.update(
                        {
                            "resolution_axis_1_m": quality.ground_range_resolution_m,
                            "resolution_axis_2_m": reported_azimuth,
                            "coarser_axis_m": quality.coarser_resolution_m,
                            "ground_range_m": quality.ground_range_resolution_m,
                            "azimuth_m": reported_azimuth,
                            "ground_azimuth_m": quality.ground_azimuth_resolution_m,
                            "slant_azimuth_m": quality.slant_azimuth_resolution_m,
                            "range_projection_m": quality.range_projection_resolution_m,
                            "ground_resolution_convention": quality.ground_resolution_convention,
                            "ground_resolution_disposition": quality.ground_resolution_disposition,
                            "ground_resolution_reason": quality.ground_resolution_reason,
                        }
                    )
                    disposition, reason = quality.disposition, quality.reason
                except ValueError as exc:
                    quality_values = {
                        "resolution_criterion": mode.resolution_criterion,
                        "processing_weight": mode.processing_weight,
                        "reason": str(exc),
                    }
                    metrics.update(quality_values)
                    disposition, reason = "geometry_unsupported", str(exc)
            else:
                working_acquisition = dict(acquisition)
                working_acquisition["_acquisition_start_s"] = start_s
                working_acquisition["_acquisition_end_s"] = end_s
                payload_data = acquisition.get("payload", payload)
                line_candidates = _pushbroom_line_candidates(
                    payload_data=payload_data,
                    acquisition=working_acquisition,
                    interval=interval,
                    acquisition_start=start_s,
                    acquisition_end=end_s,
                )
                # Evaluate the first line explicitly, then append one row for
                # every other line below.  This prevents _eo_quality's legacy
                # midpoint fallback from collapsing a pushbroom pass into one
                # representative exposure.
                if line_candidates:
                    working_acquisition["line_index"] = line_candidates[0]
                values = _eo_quality(
                    history,
                    frame_context,
                    earth_point,
                    pointing,
                    interval,
                    payload_data,
                    working_acquisition,
                    request,
                    numeric_backend=backend,
                )
                metrics = _eo_quality_metrics(base_metrics, values)
                disposition, reason = str(values.get("disposition", "qualifying")), values.get("reason")
            if kind == "sar":
                metrics["aperture_pass"] = not (sar_interval.start_censored or sar_interval.end_censored)
            observation_start = interval.start_s
            observation_end = interval.end_s
            if kind == "sar":
                observation_start = sar_interval.start_s
                observation_end = sar_interval.end_s
            if (
                kind == "eo"
                and metrics.get("exposure_start_s") is not None
                and metrics.get("exposure_end_s") is not None
            ):
                # Review time selectors operate on the complete point-specific
                # exposure/line, not on the larger interval in which the point
                # happened to remain inside the optical footprint.
                observation_start = float(metrics["exposure_start_s"])
                observation_end = float(metrics["exposure_end_s"])
            row_id = f"{base['observation_id']}:interval:{interval_index:04d}"
            metadata = {
                "pointing_mode": pointing.mode,
                "pointing_source_kind": pointing.attitude_source_kind or history.attitude_source_kind,
                "instrument_replay_provider_id": geometry.pointing.instrument_replay_provider_id,
                "instrument_replay_bounds_s": geometry.pointing.instrument_replay_bounds_s,
                "sample_count": interval.sample_count,
                "refinement_tolerance_s": interval.refinement_tolerance_s,
                "start_censored": bool(interval.start_censored),
                "end_censored": bool(interval.end_censored),
                "support_censored": bool(interval.start_censored or interval.end_censored),
                "maximum_sample_gap_s": sampling["maximum_sample_gap_s"],
                "maximum_sample_gap_method": sampling["maximum_sample_gap_method"],
                "geometry_pass": True,
                "aperture_pass": not (
                    (sar_interval.start_censored or sar_interval.end_censored)
                    if kind == "sar"
                    else (interval.start_censored or interval.end_censored)
                ),
                "beam_pass": True,
            }
            if refined_support is not None:
                center_s = acquisition.get("opportunity", {}).get("center_s")
                if center_s is not None:
                    metadata["opportunity_center_s"] = center_s
                    if mode_name == "stripmap" and pointing.mode == "fixed_off_nadir":
                        metadata["broadside_center_s"] = center_s
                metadata["resolved_pointing"] = dict(acquisition["pointing"])
            if kind == "eo" and metrics.get("line_index") is not None:
                metadata["line_index"] = int(metrics["line_index"])
            if kind == "eo" and disposition == "qualifying":
                # The visible/support interval may be censored at a study
                # boundary while the declared shutter/line is fully inside it.
                # Report the actual exposure as complete, retaining the
                # support-censored provenance separately.
                metadata["aperture_pass"] = True
                metrics["aperture_pass"] = True
            metrics["support_censored"] = bool(interval.start_censored or interval.end_censored)
            quality_json = _jsonable(metrics)
            row_provenance = {
                "evaluator_contract": IMAGING_EVALUATOR_CONTRACT,
                "geometry_model": "oel.earth-imaging-geometry.v1",
                "mode": mode_name,
                "view_kind": view_kind,
                "source_history": history.refinement_source,
            }
            if kind == "sar" and metrics.get("ground_resolution_convention") is not None:
                row_provenance["ground_resolution"] = {
                    "convention": metrics.get("ground_resolution_convention"),
                    "disposition": metrics.get("ground_resolution_disposition"),
                    "reason": metrics.get("ground_resolution_reason"),
                    "provenance": metrics.get("ground_resolution_provenance"),
                }
            row = {
                **base,
                "observation_id": row_id,
                "start_s": observation_start,
                "end_s": observation_end,
                "support_start_s": interval.start_s,
                "support_end_s": interval.end_s,
                "disposition": disposition,
                "reason_code": reason or disposition,
                "reason": reason,
                "quality": quality_json,
                "metadata": metadata,
                "provenance": row_provenance,
                "geometry_pass": True,
                "aperture_pass": metadata["aperture_pass"],
                "beam_pass": True,
            }
            row.update(
                {
                    key: value
                    for key, value in metrics.items()
                    if key
                    in {
                        "resolution_axis_1_m",
                        "resolution_axis_2_m",
                        "coarser_axis_m",
                        "ground_range_m",
                        "azimuth_m",
                        "ground_azimuth_m",
                        "slant_azimuth_m",
                        "range_projection_m",
                        "ground_resolution_convention",
                        "ground_resolution_disposition",
                        "ground_resolution_reason",
                        "gsd_axis_1_m",
                        "gsd_axis_2_m",
                        "snr_db",
                        "cnr_db",
                        "scr_db",
                        "nesz_db",
                    }
                }
            )
            row["resolution_criterion"] = metrics.get("resolution_criterion")
            rows.append(row)
            # A pushbroom target can be covered by several detector lines in
            # one broad optical support interval.  Retain every line's exact
            # integration window so review queries at a line time do not
            # silently select the first line only.
            if kind == "eo" and line_candidates and acquisition.get("line_index") is None:
                payload_data = acquisition.get("payload", payload)
                for line_variant_index, line_index in enumerate(line_candidates[1:], start=1):
                    candidate_acquisition = dict(acquisition)
                    candidate_acquisition["_acquisition_start_s"] = start_s
                    candidate_acquisition["_acquisition_end_s"] = end_s
                    candidate_acquisition["line_index"] = line_index
                    values = _eo_quality(
                        history,
                        frame_context,
                        earth_point,
                        pointing,
                        interval,
                        payload_data,
                        candidate_acquisition,
                        request,
                        numeric_backend=backend,
                    )
                    extra_metrics = _eo_quality_metrics(base_metrics, values)
                    extra_disposition = str(values.get("disposition", "qualifying"))
                    extra_reason = values.get("reason")
                    extra_metrics["support_censored"] = bool(interval.start_censored or interval.end_censored)
                    extra_metadata = dict(metadata)
                    extra_metadata["line_index"] = int(line_index)
                    extra_metadata["line_variant_index"] = line_variant_index
                    extra_metadata["aperture_pass"] = not (interval.start_censored or interval.end_censored)
                    if extra_disposition == "qualifying":
                        extra_metadata["aperture_pass"] = True
                        extra_metrics["aperture_pass"] = True
                    extra_start = float(values.get("exposure_start_s", interval.start_s))
                    extra_end = float(values.get("exposure_end_s", interval.end_s))
                    extra_row = dict(row)
                    extra_row["observation_id"] = (
                        f"{base['observation_id']}:interval:{interval_index:04d}:line:{int(line_index):04d}"
                    )
                    extra_row["start_s"] = extra_start
                    extra_row["end_s"] = extra_end
                    extra_row["disposition"] = extra_disposition
                    extra_row["reason_code"] = extra_reason or extra_disposition
                    extra_row["reason"] = extra_reason
                    extra_row["quality"] = _jsonable(extra_metrics)
                    extra_row["metadata"] = extra_metadata
                    extra_row["aperture_pass"] = extra_metadata["aperture_pass"]
                    for key in (
                        "resolution_axis_1_m",
                        "resolution_axis_2_m",
                        "coarser_axis_m",
                        "ground_range_m",
                        "azimuth_m",
                        "ground_azimuth_m",
                        "slant_azimuth_m",
                        "range_projection_m",
                        "ground_resolution_convention",
                        "ground_resolution_disposition",
                        "ground_resolution_reason",
                        "gsd_axis_1_m",
                        "gsd_axis_2_m",
                        "snr_db",
                        "cnr_db",
                        "scr_db",
                        "nesz_db",
                    ):
                        extra_row.pop(key, None)
                        if key in extra_metrics:
                            extra_row[key] = extra_metrics[key]
                    extra_row["resolution_criterion"] = extra_metrics.get("resolution_criterion")
                    rows.append(extra_row)
    return rows


__all__ = ["IMAGING_EVALUATOR_CONTRACT", "evaluate_point", "validate_model_request"]
