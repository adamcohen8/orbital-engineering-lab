"""Derive Earth-observation products from settled trajectory histories."""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections.abc import Mapping
from dataclasses import replace
from functools import lru_cache
from numbers import Real
from pathlib import Path

import numpy as np

from sim.dynamics.orbit.frames import eci_to_ecef_rotation_context
from sim.utils.geodesy import ecef_to_geodetic_deg_km

from .geometry import EarthPoint
from .query import read_imaging_evidence
from .resources import ImagingResourceError, estimate_imaging_work, normalize_resource_limits
from .store import (
    DATABASE_NAME,
    ImagingReviewStore,
    validate_imaging_product,
    write_imaging_product,
)
from .time import (
    IMAGING_UTC_CONTRACT,
    epoch_from_jd_utc,
    format_utc_interval,
    initial_epoch_text_from_jd,
    resolve_opportunity_epoch,
)

MODEL_VERSION = "oel.imaging-coverage.v1"
_MAP_METRICS = (
    "resolution_axis_1_m", "resolution_axis_2_m", "coarser_axis_m",
    "ground_range_m", "azimuth_m", "ground_azimuth_m", "slant_azimuth_m",
    "range_projection_m", "gsd_axis_1_m", "gsd_axis_2_m",
    "snr_db", "cnr_db", "scr_db", "nesz_db",
)
_MAX_TRACK_SAMPLES = 8192



def _digest(value):
    raw = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(raw.encode()).hexdigest()


@lru_cache(maxsize=1)
def _implementation_identity():
    """Bind cached products to the installed numerical and storage implementation."""
    package = Path(__file__).resolve().parent
    sim_root = package.parent
    owners = [p for p in package.glob("*.py") if not p.name.startswith(("quality_", "optimization_")) and p.name not in {
        "__init__.py", "mapping.py", "inspection.py", "fleet_windows.py", "query.py", "constellation_optimization.py",
    }]
    owners.extend(sim_root / name for name in (
        "analysis/history_adapters.py", "analysis/sensor_footprint_geometry.py",
        "dynamics/orbit/frames.py", "dynamics/orbit/epoch.py",
        "dynamics/orbit/frame_time.py", "utils/geodesy.py",
    ))
    files = {str(path.relative_to(sim_root)): hashlib.sha256(path.read_bytes()).hexdigest()
             for path in sorted(owners)}
    return {"model": MODEL_VERSION, "files_sha256": files, "numpy_version": np.__version__}


def _normalize(request):
    if not isinstance(request, Mapping):
        raise ValueError("An imaging request must be an object.")
    from .evaluator import IMAGING_REQUEST_FIELDS, _pointing_mode

    unknown = set(request) - IMAGING_REQUEST_FIELDS
    if unknown:
        raise ValueError(f"Unknown imaging fields: {sorted(unknown)}")
    result = json.loads(json.dumps(dict(request), allow_nan=False))
    for key in ("analysis_id", "object_id", "payload_id"):
        if not isinstance(result.get(key), str) or not result[key].strip():
            raise ValueError(f"Imaging requires a nonempty {key}.")
    if not re.fullmatch(r"[A-Za-z0-9_-][A-Za-z0-9_.-]{0,127}", result["analysis_id"]):
        raise ValueError("analysis_id requires a portable identifier of up to 128 characters.")
    independent_target = _pointing_mode(result.get("pointing")) == "independent_target"
    result.setdefault("view_kind", "collection_opportunities" if independent_target else "simulated_acquisitions")
    if result["view_kind"] not in {"simulated_acquisitions", "collection_opportunities"}:
        raise ValueError("Invalid imaging view_kind.")
    points = result.get("points")
    if points is not None and not isinstance(points, list):
        raise ValueError("points must be a list of literal point mappings.")
    if not points and result.get("grid") is None:
        raise ValueError("Specify literal points or a HEALPix grid.")
    if result.get("grid") is not None and not isinstance(result["grid"], Mapping):
        raise ValueError("grid must be a HEALPix grid mapping.")
    if not isinstance(result.get("payload"), dict) or not isinstance(result.get("pointing"), dict):
        raise ValueError("Imaging requires a payload and an explicit pointing definition.")
    acquisitions = result.get("acquisitions")
    if result["view_kind"] == "collection_opportunities" and acquisitions is None:
        acquisitions = []
        result["acquisitions"] = acquisitions
    if not isinstance(acquisitions, list) or (not acquisitions and result["view_kind"] != "collection_opportunities"):
        raise ValueError("Imaging needs at least one declared acquisition or opportunity interval.")
    ids = set()
    for acq in acquisitions:
        if not isinstance(acq, dict) or not isinstance(acq.get("acquisition_id"), str) or not acq["acquisition_id"].strip():
            raise ValueError("Each acquisition needs an acquisition_id.")
        if acq["acquisition_id"] in ids:
            raise ValueError("Duplicate acquisition_id.")
        ids.add(acq["acquisition_id"])
        for key in ("start_s", "end_s"):
            if type(acq.get(key)) not in (float, int) or not math.isfinite(acq[key]):
                raise ValueError(f"Acquisition {key} requires finite elapsed seconds.")
        if acq["end_s"] <= acq["start_s"]:
            raise ValueError("An acquisition must have positive duration.")
    _validate_offline_request_fields(result)
    return result


def validate_imaging_request(request):
    """Normalize and validate an imaging request without reading a trajectory.

    This is the scenario/config boundary for the same request contract used by
    :func:`derive_imaging`. It stops before ``load_source`` so safe validation
    can inspect request and model shape without opening a completed-run store.
    """

    normalized = _normalize(request)
    from .evaluator import validate_model_request

    validate_model_request(normalized)
    return normalized


def _ground_track(
    source,
    *,
    segments=None,
    maximum_sample_gap_s=None,
    return_breaks=False,
):
    """Build a bounded display track without silently bridging trajectory gaps.

    The trajectory remains the authoritative geometry source; this helper only
    chooses finite rows for the map layer.  ``return_breaks=True`` returns a
    second list containing the retained sample times at which a renderer must
    start a new polyline.  Breaks are represented as metadata rather than
    NaN-valued rows because the product store requires finite coordinates and
    the sample immediately before and after a break are both retained.

    When explicit request segments are provided, only samples in those
    intervals are emitted.  This keeps unsupported intervals out of the
    built-in map while retaining each segment's first and last available
    trajectory sample.  With no explicit segments, unusually large source
    time gaps are split using a robust threshold based on the median cadence.
    """

    history = source.history
    times = np.asarray(history.times_s, dtype=float).reshape(-1)
    positions = np.asarray(history.position_eci_km, dtype=float)
    if times.size == 0 or positions.shape != (times.size, 3):
        raise ValueError("Imaging source history must contain finite position samples.")
    if not np.all(np.isfinite(times)) or not np.all(np.isfinite(positions)):
        raise ValueError("Imaging source history must contain finite ground-track samples.")

    # Normalize explicit intervals locally even though the public request
    # validator has already checked them.  This keeps the private helper safe
    # for direct callers and lets us carry segment-specific gap limits.
    normalized_segments = []
    if segments is not None:
        for item in segments:
            if not isinstance(item, Mapping):
                raise ValueError("ground-track segments must be mappings.")
            start = float(item["start_s"])
            end = float(item["end_s"])
            if not math.isfinite(start) or not math.isfinite(end) or end <= start:
                raise ValueError("ground-track segment bounds must be finite and increasing.")
            segment_gap = item.get("maximum_sample_gap_s")
            if segment_gap is not None:
                segment_gap = float(segment_gap)
                if not math.isfinite(segment_gap) or segment_gap < 0.0:
                    raise ValueError("segment maximum_sample_gap_s must be finite and nonnegative.")
            normalized_segments.append((start, end, segment_gap))
        normalized_segments.sort(key=lambda value: value[0])

    differences = np.diff(times)
    median_cadence = float(np.median(differences)) if differences.size else 0.0
    if maximum_sample_gap_s is not None:
        default_gap = float(maximum_sample_gap_s)
        if not math.isfinite(default_gap) or default_gap < 0.0:
            raise ValueError("maximum_sample_gap_s must be finite and nonnegative.")
    else:
        # A modest multiple catches a true source discontinuity without
        # treating ordinary variable-step integration as a new trajectory arc.
        default_gap = max(1.5 * median_cadence, median_cadence + 1.0e-9) if median_cadence > 0.0 else math.inf

    if normalized_segments:
        candidate_indices = np.asarray(
            [
                index
                for index, time_s in enumerate(times)
                if any(start <= float(time_s) <= end for start, end, _ in normalized_segments)
            ],
            dtype=np.int64,
        )
    else:
        candidate_indices = np.arange(times.size, dtype=np.int64)
    if candidate_indices.size == 0:
        empty: list[dict[str, float]] = []
        return (empty, []) if return_breaks else empty

    candidate_set = {int(index) for index in candidate_indices}
    required: set[int] = {int(candidate_indices[0]), int(candidate_indices[-1])}
    break_indices: set[int] = set()

    def append_boundary(index: int, *, break_before: bool = False) -> None:
        if 0 <= index < times.size and index in candidate_set:
            required.add(index)
            if break_before and index != int(candidate_indices[0]):
                break_indices.add(index)

    # Preserve both sides of every source gap.  The following sample is the
    # break anchor, and the preceding sample is explicitly required so
    # decimation cannot erase the endpoint before the gap.
    for index, gap in enumerate(differences):
        if not math.isfinite(default_gap):
            gap_limit = default_gap
        else:
            gap_limit = default_gap
        for start, end, segment_gap in normalized_segments:
            if segment_gap is not None and start <= times[index] and times[index + 1] <= end:
                gap_limit = segment_gap
                break
        if float(gap) > gap_limit and (index in candidate_set or index + 1 in candidate_set):
            append_boundary(index)
            append_boundary(index + 1, break_before=True)

    # Explicit valid segments are represented by the retained samples in each
    # interval.  Mark each segment's first retained sample as a break and keep
    # the last sample inside it, even when the source is later decimated.
    if normalized_segments:
        for segment_index, (start, end, _segment_gap) in enumerate(normalized_segments):
            inside = candidate_indices[(times[candidate_indices] >= start) & (times[candidate_indices] <= end)]
            if inside.size == 0:
                continue
            append_boundary(int(inside[0]), break_before=segment_index > 0 or int(inside[0]) != int(candidate_indices[0]))
            append_boundary(int(inside[-1]))

    # Keep a bounded, deterministic sample set while never removing an
    # endpoint needed to represent a gap or explicit segment boundary.
    required_indices = np.asarray(sorted(required), dtype=np.int64)
    available = np.asarray([index for index in candidate_indices if int(index) not in required], dtype=np.int64)
    remaining = max(0, _MAX_TRACK_SAMPLES - required_indices.size)
    if available.size > remaining:
        if remaining:
            chosen_positions = np.linspace(0, available.size - 1, remaining, dtype=int)
            selected = np.unique(np.concatenate((required_indices, available[chosen_positions])))
        else:
            selected = required_indices
    else:
        selected = np.unique(np.concatenate((required_indices, available)))
    selected.sort()

    track = []
    for index in selected:
        t, pos = times[index], positions[index]
        ecef = eci_to_ecef_rotation_context(float(t), source.frames) @ pos
        lat, lon, _ = ecef_to_geodetic_deg_km(ecef)
        track.append({"time_s": float(t), "latitude_deg": float(lat), "longitude_deg": float(lon)})

    selected_set = {int(index) for index in selected}
    breaks = [float(times[index]) for index in sorted(break_indices) if index in selected_set and index != int(selected[0])]
    if return_breaks:
        return track, breaks
    return track


def _point(raw):
    if isinstance(raw, EarthPoint):
        return raw
    if not isinstance(raw, Mapping) or set(raw) - {"latitude_deg", "longitude_deg", "point_id", "altitude_km"}:
        raise ValueError("A point requires literal WGS84 coordinates.")
    if "latitude_deg" not in raw or "longitude_deg" not in raw:
        raise ValueError("A point requires latitude_deg and longitude_deg.")
    for key in ("latitude_deg", "longitude_deg", "altitude_km"):
        if key not in raw:
            continue
        value = raw[key]
        if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real) or not math.isfinite(float(value)):
            raise ValueError(f"A point requires numeric {key}.")
    if "point_id" in raw and raw["point_id"] is not None and not isinstance(raw["point_id"], str):
        raise ValueError("point_id must be a string or null.")
    try:
        return EarthPoint(**dict(raw))
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Invalid literal WGS84 point: {exc}") from exc


_GRID_FIELDS = frozenset({
    "order", "bounds", "cell_indices", "max_cells", "chunk_size", "allow_full",
})
_SEGMENT_FIELDS = frozenset({
    "start_s", "end_s", "segment_id", "name", "maximum_sample_gap_s",
    "transition_tolerance_s",
})


def _grid_config(raw, *, estimate=False, max_points=None, literal_point_count=0):
    """Validate a grid and optionally estimate selected-cell resources.

    Structural request validation must not walk a regional HEALPix tree.  The
    completed-history preflight calls this helper once with ``estimate=True``
    after the request caps are known; global grids are bounded analytically
    here so they fail before any center allocation.
    """

    if raw is None:
        return None, None
    if not isinstance(raw, Mapping):
        raise ValueError("grid must be a HEALPix grid mapping.")
    unknown = sorted(set(raw) - _GRID_FIELDS)
    if unknown:
        raise ValueError(f"Unknown grid fields: {unknown}")
    if "allow_full" in raw and not isinstance(raw["allow_full"], bool):
        raise ValueError("grid.allow_full must be boolean.")
    try:
        from .spatial import SpatialGridConfig, SpatialInputError, SpatialResourceError, estimate_grid_resources

        config = SpatialGridConfig(**dict(raw))
        if estimate:
            estimate_config = config
            if config.bounds is not None and max_points is not None:
                remaining = int(max_points) - int(literal_point_count)
                if remaining <= 0:
                    raise ImagingResourceError(
                        f"literal points consume max_points={max_points}; no regional grid cells remain"
                    )
                # A regional traversal's frontier is capped by max_cells.
                # Tighten that cap to the request work budget before walking
                # it, preventing a caller-supplied huge max_cells from
                # turning validation into an unbounded tree search.
                if config.max_cells > remaining:
                    estimate_config = replace(config, max_cells=remaining)
            estimate = estimate_grid_resources(estimate_config)
        else:
            estimate = None
    except ImagingResourceError:
        raise
    except (SpatialInputError, SpatialResourceError, TypeError, ValueError) as exc:
        raise ValueError(f"Invalid imaging grid: {exc}") from exc
    return config, estimate


def _validate_segments(raw_segments, acquisitions):
    """Validate declared trajectory segments at the request boundary."""

    if raw_segments is None:
        return
    if not isinstance(raw_segments, list) or not raw_segments:
        raise ValueError("segments must be a non-empty list of mappings.")
    previous_end = None
    intervals = []
    for index, segment in enumerate(raw_segments):
        if not isinstance(segment, Mapping):
            raise ValueError(f"segments[{index}] must be a mapping.")
        unknown = sorted(set(segment) - _SEGMENT_FIELDS)
        if unknown:
            raise ValueError(f"Unknown segments[{index}] fields: {unknown}")
        for key in ("start_s", "end_s"):
            value = segment.get(key)
            if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real) or not math.isfinite(float(value)):
                raise ValueError(f"segments[{index}].{key} requires finite elapsed seconds.")
        start, end = float(segment["start_s"]), float(segment["end_s"])
        if end <= start:
            raise ValueError(f"segments[{index}] must have positive duration.")
        for key in ("maximum_sample_gap_s", "transition_tolerance_s"):
            if key in segment:
                value = segment[key]
                if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real) or not math.isfinite(float(value)) or float(value) < 0.0:
                    raise ValueError(f"segments[{index}].{key} must be a finite nonnegative number.")
        for key in ("segment_id", "name"):
            if key in segment and segment[key] is not None and not isinstance(segment[key], str):
                raise ValueError(f"segments[{index}].{key} must be a string or null.")
        if previous_end is not None and start < previous_end:
            raise ValueError("segments must be sorted and non-overlapping.")
        previous_end = end
        intervals.append((start, end))
    # A segment definition that cannot intersect any declared acquisition can
    # never produce evidence and is almost always a unit/epoch mistake.
    if acquisitions and not any(
        max(start, float(acq["start_s"])) < min(end, float(acq["end_s"]))
        for start, end in intervals for acq in acquisitions
    ):
        raise ValueError("segments do not overlap any declared acquisition window.")


def _validate_sampling(value):
    if value is None:
        return
    if not isinstance(value, Mapping):
        raise ValueError("sampling must be a mapping.")
    present = [key for key in ("discovery_cadence_s", "cadence_s", "sample_step_s", "step_s") if key in value]
    if len(present) > 1:
        raise ValueError(f"sampling declares multiple discovery cadence fields: {present}")
    for key in present:
        if key not in value:
            continue
        raw = value[key]
        if isinstance(raw, (bool, np.bool_)) or not isinstance(raw, Real) or not math.isfinite(float(raw)) or float(raw) <= 0.0:
            raise ValueError(f"sampling.{key} must be a finite positive number.")


def _validate_offline_request_fields(request):
    """Validate request fields before source access or spatial allocation."""

    normalize_resource_limits(request.get("limits"))
    for name in (
        "maximum_sample_gap_s", "transition_tolerance_s", "minimum_snr_db",
        "minimum_cnr_db", "minimum_scr_db", "maximum_resolution_m",
    ):
        value = request.get(name)
        if value is None:
            continue
        if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real) or not math.isfinite(float(value)):
            raise ValueError(f"{name} must be finite and numeric.")
    thresholds = request.get("thresholds")
    if thresholds is not None and not isinstance(thresholds, Mapping):
        raise ValueError("thresholds must be a mapping.")

    points = request.get("points") or []
    for index, raw in enumerate(points):
        try:
            _point(raw)
        except ValueError as exc:
            raise ValueError(f"Invalid points[{index}]: {exc}") from exc
    _validate_sampling(request.get("sampling"))
    _validate_segments(request.get("segments"), request["acquisitions"])
    for acquisition in request["acquisitions"]:
        _validate_segments(acquisition.get("segments"), [acquisition])
    grid_config, grid_estimate = _grid_config(request.get("grid"), estimate=False)
    if grid_config is not None:
        limits = normalize_resource_limits(request.get("limits"))
        if grid_config.cell_indices is not None:
            point_count = len(points) + len(grid_config.cell_indices)
            if point_count > limits["max_points"]:
                raise ImagingResourceError(
                    f"imaging request selects at most {point_count} points, over max_points={limits['max_points']}"
                )
        elif grid_config.bounds is None:
            # A global grid has an exact count; reject it without calling
            # select_cell_indices or allocating an index vector.
            from sim.analysis.healpix import healpix_npix

            total = int(healpix_npix(grid_config.order))
            if not grid_config.allow_full and total > grid_config.max_cells:
                raise ImagingResourceError(
                    f"Full HEALPix order {grid_config.order} has {total} cells, over "
                    f"max_cells={grid_config.max_cells}; supply bounds or cell_indices."
                )
            point_count = len(points) + total
            if point_count > limits["max_points"]:
                raise ImagingResourceError(
                    f"imaging request selects at most {point_count} points, over max_points={limits['max_points']}"
                )
    return grid_config, grid_estimate


def _apply_replay(source, request):
    replay = request.get("attitude_replay")
    if replay is None:
        return source
    expected = {"provider_id", "times_s", "quaternions_body_from_eci"}
    if not isinstance(replay, dict) or set(replay) != expected:
        raise ValueError(f"attitude_replay requires {sorted(expected)}.")
    if not np.array_equal(replay["times_s"], source.history.times_s):
        raise ValueError("Replay epochs must match source trajectory epochs.")
    history = source.history.with_attitude_replay(
        np.asarray(replay["quaternions_body_from_eci"], dtype=float),
        attitude_source_kind="replay", attitude_provider_id=replay["provider_id"],
    )
    from .source import ImagingSource

    return ImagingSource(history, source.frames, {
        **source.identity, "attitude_source_kind": "replay", "replay_sha256": _digest(replay),
    })


def _effective_acquisition(request, acquisition):
    """Resolve request-level payload and limits for one collection.

    The evaluator accepts an acquisition payload override.  Candidate
    discovery must see the same effective outer look limits, and the evaluator
    must receive a complete payload when an acquisition only overrides one or
    two fields.  Keep the original request immutable for identity/provenance.
    """

    if not isinstance(acquisition, Mapping):
        raise ValueError("Each acquisition must be a mapping.")
    effective = dict(acquisition)
    payload = dict(request["payload"])
    override = effective.get("payload")
    if override is not None:
        if not isinstance(override, Mapping):
            raise ValueError("acquisition.payload must be a mapping when provided.")
        payload.update(dict(override))
    if effective.get("mode") is not None:
        payload["mode"] = effective["mode"]
    effective["payload"] = payload
    # Discovery reads these aliases from the acquisition and its nested
    # payload; copying the nested declarations preserves evaluator parity.
    for name in (
        "maximum_off_nadir_rad", "max_off_nadir_rad", "outer_off_nadir_rad",
        "maximum_off_nadir_deg", "max_off_nadir_deg", "outer_off_nadir_deg",
        "half_angle_rad", "fov_half_angle_rad", "horizontal_half_angle_rad",
        "vertical_half_angle_rad", "cross_track_half_angle_rad", "along_track_half_angle_rad",
        "half_angle_deg", "fov_half_angle_deg", "horizontal_half_angle_deg",
        "vertical_half_angle_deg", "cross_track_half_angle_deg", "along_track_half_angle_deg",
    ):
        if name not in effective and name in payload:
            effective[name] = payload[name]
    limits = {}
    request_limits = request.get("limits")
    if request_limits is not None:
        if not isinstance(request_limits, Mapping):
            raise ValueError("limits must be a mapping when provided.")
        limits.update(dict(request_limits))
    acquisition_limits = effective.get("limits")
    if acquisition_limits is not None:
        if not isinstance(acquisition_limits, Mapping):
            raise ValueError("acquisition.limits must be a mapping when provided.")
        limits.update(dict(acquisition_limits))
    effective["limits"] = limits
    for name in ("maximum_sample_gap_s", "transition_tolerance_s"):
        if name not in effective and request.get(name) is not None:
            effective[name] = request[name]
    return effective


def _compile_surface_scene(value):
    """Compile a uniform/raster scene once, leaving point-target scenes intact."""

    from .spatial import GeoreferencedSurfaceScene, SurfaceScene, UniformSurfaceScene

    if value is None or isinstance(value, SurfaceScene):
        return value
    if not isinstance(value, Mapping):
        return None
    kind = str(value.get("kind", value.get("type", "uniform"))).strip().lower()
    provenance = value.get("provenance", {})
    if kind in {"uniform", "calibrated_surface", "surface", "distributed"}:
        if "sigma0_db" not in value:
            return None
        return UniformSurfaceScene(value["sigma0_db"], value.get("clutter_sigma0_db"), provenance)
    if kind in {"georeferenced", "rectilinear"}:
        return GeoreferencedSurfaceScene(
            value["latitudes_deg"], value["longitudes_deg"], np.asarray(value["sigma0_db"], dtype=float),
            None if value.get("clutter_sigma0_db") is None else np.asarray(value["clutter_sigma0_db"], dtype=float),
            provenance,
        )
    return None


def _sample_compiled_scene(compiled, source, latitude_deg, longitude_deg):
    """Return an evaluator scene plus bounded literal sampling evidence."""

    from .spatial import sample_scene

    if compiled is None:
        if source is None:
            return None, {"available": False, "reason": "scene_not_supplied"}
        kind = source.get("kind", source.get("type")) if isinstance(source, Mapping) else type(source).__name__
        return source, {"available": True, "reason": "sampling_not_applicable", "kind": kind}
    sampled = sample_scene(compiled, latitude_deg, longitude_deg)
    evidence = {
        "available": bool(sampled["available"]),
        "reason": sampled.get("reason"),
        "sigma0_db": sampled.get("sigma0_db"),
        "clutter_sigma0_db": sampled.get("clutter_sigma0_db"),
        "provenance": dict(getattr(compiled, "provenance", {})),
    }
    replacement = None
    if sampled["available"]:
        replacement = {
            "kind": "calibrated_surface",
            "sigma0_db": sampled["sigma0_db"],
            "clutter_sigma0_db": sampled["clutter_sigma0_db"],
        }
    return replacement, evidence


def _derive(source, run_dir, request, output_dir):
    from . import discovery
    from .evaluator import _evaluate_resolved_point, _pointing_mode, _sampling_config, evaluate_point
    from .opportunities import BroadsideRefinementBudget, search_opportunities

    request = validate_imaging_request(request)
    source = _apply_replay(source, request)
    history = source.history
    first, last = float(history.times_s[0]), float(history.times_s[-1])
    opportunity_epoch = resolve_opportunity_epoch(request, history)
    search_request = request
    if "opportunity_epoch_utc" in request:
        search_request = {**request, "opportunity_epoch_s": opportunity_epoch}
        del search_request["opportunity_epoch_utc"]
    opportunity_view = request["view_kind"] == "collection_opportunities"
    policy = _pointing_mode(request["pointing"])
    independent = policy in {"independent_target", "independent_broadside"}
    effective_acquisitions = [_effective_acquisition(request, acq) for acq in request["acquisitions"]]
    compiled_scenes = {}
    scene_sources = {}
    for acq in effective_acquisitions:
        acquisition_id = str(acq["acquisition_id"])
        source_scene = acq["scene"] if "scene" in acq else request.get("scene")
        scene_sources[acquisition_id] = source_scene
        compiled_scenes[acquisition_id] = _compile_surface_scene(source_scene)
    collections = []
    for acq in effective_acquisitions:
        if acq["start_s"] < first or acq["end_s"] > last:
            raise ValueError(f"Acquisition {acq['acquisition_id']!r} lies outside the retained history.")
        collections.append({
            "collection_id": acq["acquisition_id"], "spacecraft_id": request["object_id"],
            "payload_id": request["payload_id"], "mode": acq["payload"]["mode"],
            "view_kind": request["view_kind"], "start_s": acq["start_s"], "end_s": acq["end_s"],
            "acquisition": acq,
        })
    # Request-level work preflight must complete before the grid iterator can
    # allocate or yield any selected centers.  The receipt is bound into the
    # derived metadata so later review can distinguish a bounded request from
    # an unbounded/global-grid attempt.
    # Structural validation already ran before source access.  Resolve the
    # regional cell count exactly once here, after the retained-history and
    # request bounds are known, immediately before the iterator is used.
    limits = normalize_resource_limits(request.get("limits"))
    grid_config, grid_estimate = _grid_config(
        request.get("grid"), estimate=True,
        max_points=limits["max_points"],
        literal_point_count=len(request.get("points") or ()),
    )
    resource_estimate = estimate_imaging_work(
        search_request, history.times_s, grid=grid_estimate,
    )
    implementation = _implementation_identity()
    identity = _digest([implementation, source.identity, request])
    # Physical point evidence has the same ID whether materialized on a grid,
    # alongside other points, or directly. The product still binds its full request.
    physics = {key: value for key, value in request.items() if key not in {"grid", "points", "analysis_id"}}
    physics_id = _digest([implementation, source.identity, physics])
    collection_modes = {row["collection_id"]: row["mode"] for row in collections}
    # Use the same canonical UTC/leap-second owner as review selectors.  The
    # source trajectory's scalar seconds remain the simulation timeline; UTC
    # formatting is only emitted when that epoch is covered by the declared
    # frame-time contract.
    utc_error = None
    try:
        epoch = epoch_from_jd_utc(history.initial_jd_utc)
    except ValueError as exc:
        # The numerical trajectory is still valid for elapsed-time review when
        # its absolute epoch predates the canonical UTC contract.  Keep UTC
        # columns null and let a UTC query return a precise provenance blocker.
        epoch = None
        utc_error = str(exc)
    if epoch is not None:
        # The retained trajectory's scalar seconds are advanced with the same
        # UTC-JD convention used by the frame context.  Refuse a source span
        # that crosses a leap boundary rather than emitting civil timestamps
        # displaced by one SI second after the boundary.
        try:
            format_utc_interval(0.0, last, initial_epoch=epoch)
        except ValueError as exc:
            raise ValueError(
                "Imaging derivation cannot emit UTC intervals across a leap second; "
                "use a source segment that stays within one UTC offset or review elapsed seconds only."
            ) from exc

    def utc_interval(start_s, end_s):
        if epoch is None:
            return None, None
        return format_utc_interval(start_s, end_s, initial_epoch=epoch)

    for collection in collections:
        collection["start_utc"], collection["end_utc"] = utc_interval(collection["start_s"], collection["end_s"])
    if output_dir is None:
        base = Path(run_dir)
        if base.is_file():
            base = base.parent
        if base.name == "review":
            base = base.parent
        output_dir = base / "orbital_analysis" / "imaging" / request["analysis_id"] / identity
    destination = Path(output_dir).resolve()
    if destination.exists():
        # Reuse is an immutable-product operation.  Validate the bound
        # analysis row and row counts as well as the manifest/database
        # digests, so a rehashed manifest cannot make a tampered source
        # identity appear reusable.
        existing = validate_imaging_product(destination)
        if (
            existing.get("source_database_sha256") != source.identity.get("source_sha256")
            or existing.get("source_config_sha256") != source.identity.get("config_sha256")
        ):
            raise ValueError("This destination is bound to different source evidence.")
        if existing["metadata"].get("analysis_identity") != identity:
            raise ValueError("This destination contains a different imaging analysis.")
        return {"product_dir": str(destination), "database_path": str(destination / DATABASE_NAME), "manifest": existing}
    selected = {}
    for raw in request.get("points", []):
        point = _point(raw)
        selected[(point.latitude_deg, point.longitude_deg, point.altitude_km)] = (point, None)
    grid = grid_config
    if grid is not None:
        from .spatial import iter_grid_points
        for index, latitude, longitude in iter_grid_points(grid):
            point = EarthPoint(float(latitude), float(longitude))
            selected[(point.latitude_deg, point.longitude_deg, point.altitude_km)] = (point, int(index))
    if not selected:
        raise ValueError("The requested point/grid selection is empty.")

    all_acquisition_ids = tuple(str(acq["acquisition_id"]) for acq in effective_acquisitions)
    discovery_index = None
    discovery_error = None
    try:
        if not independent:
            discovery_index = discovery.collection_index(
                history, source.frames, effective_acquisitions, pointing=request["pointing"],
            )
    except Exception as exc:
        # Discovery is an optimization.  If a source or request cannot be
        # certified, preserve evaluator parity by retaining every collection.
        discovery_error = f"{type(exc).__name__}:{exc}"
    discovery_points = 0
    discovery_filtered_points = 0
    discovery_filtered_acquisitions = 0
    discovery_elevation_fallback_points = 0
    discovery_evaluated_acquisitions = 0
    observations, cells, evaluated = [], [], []
    search_counts = {"point_count": 0, "complete_count": 0, "partial_count": 0,
                     "no_opportunity_count": 0, "candidate_count": 0}
    collection_ids = set(all_acquisition_ids)
    broadside_context = None
    refinement_budget = None
    target_index = None
    parents = {a["acquisition_id"]: a for a in effective_acquisitions}
    stripmap = request["payload"]["mode"].strip().lower() == "stripmap"
    if independent and stripmap:
        from .broadside import prepare_broadside
        broadside_context = prepare_broadside(history, source.frames, history.times_s)
        refinement_budget = BroadsideRefinementBudget.from_limits(limits)
    elif independent:
        from .resources import _opportunity_window
        from .target_discovery import TargetDiscoveryIndex

        gap = min(_sampling_config(request, acq, history)["maximum_sample_gap_s"]
                  for acq in effective_acquisitions or [{}])
        if opportunity_epoch is None:
            start, end = _opportunity_window(request, history.times_s)
            target_index = TargetDiscoveryIndex.for_trajectory(history, source.frames, start, end, gap)
        else:
            # Interpolation inside an untrusted gap cannot establish even
            # the Earth horizon. Leave those cells to the support evaluator.
            position = int(np.searchsorted(history.times_s, opportunity_epoch))
            if history.times_s[position] == opportunity_epoch or (
                position > 0 and history.times_s[position] - history.times_s[position - 1] <= gap
            ):
                locations = [{"latitude_deg": lat, "longitude_deg": lon, "altitude_km": height}
                             for lat, lon, height in selected]
                target_index = TargetDiscoveryIndex.at_epoch(history, source.frames, locations, opportunity_epoch)
    default_scene = request.get("scene")
    default_compiled_scene = _compile_surface_scene(default_scene) if opportunity_view else None
    for (lat, lon, height), (point, cell) in selected.items():
        product_id = _digest([physics_id, lat, lon, height])
        evaluated.append({"latitude_deg": lat, "longitude_deg": lon, "altitude_km": height,
                          "point_product_id": product_id, "cell_index": cell})
        point_request = request
        discovery_points += 1
        generated_opportunity_ids = set()
        opportunity_result = None
        refined_support = {}
        if opportunity_view:
            # Free-start search is authoritative for this view. Candidate
            # windows are immediately evaluated by the same point evaluator
            # below, so this helper never creates a second sensor model.
            opportunity_result = search_opportunities(
                history, source.frames, point, search_request,
                maximum_sample_gap_s=request.get("maximum_sample_gap_s"),
                transition_tolerance_s=request.get("transition_tolerance_s"),
                candidate_cadence_s=request.get("opportunity_cadence_s", request.get("discovery_cadence_s")),
                _broadside_context=broadside_context,
                _refinement_budget=refinement_budget,
                _target_discovery_index=target_index,
                max_candidates=int(request.get("max_candidates", 10_000)),
                max_windows_per_interval=int(request.get("max_windows_per_interval", 256)),
            )
            evaluated[-1]["opportunity_search"] = opportunity_result.to_dict()
            search_counts["point_count"] += 1
            search_counts[opportunity_result.status + "_count"] += 1
            search_counts["candidate_count"] += len(opportunity_result.candidates)
            generated_acquisitions = []
            for candidate in opportunity_result.candidates:
                # Candidate IDs include the literal point, preserving distinct
                # alternatives when multiple map points share one interval.
                candidate_id = f"{candidate.candidate_id}:{_digest([lat, lon, height])[:16]}"
                if independent:
                    parent = parents.get(candidate.acquisition_id, {})
                    generated = candidate.resolved_acquisition(request, parent, candidate_id)
                    refined_support[candidate_id] = candidate.support
                    source_scene = scene_sources.get(candidate.acquisition_id, default_scene)
                    compiled = compiled_scenes.get(candidate.acquisition_id, default_compiled_scene)
                else:
                    generated = {
                        "acquisition_id": candidate_id, "start_s": candidate.start_s,
                        "end_s": candidate.end_s, "payload": dict(request["payload"]),
                        "opportunity": candidate.to_dict(),
                    }
                    source_scene, compiled = default_scene, default_compiled_scene
                generated_acquisitions.append(generated)
                scene_sources[candidate_id] = source_scene
                compiled_scenes[candidate_id] = compiled
                generated_opportunity_ids.add(candidate_id)
                if candidate_id not in collection_ids:
                    collection_ids.add(candidate_id)
                    collection_modes[candidate_id] = candidate.mode
                    candidate_start_utc, candidate_end_utc = utc_interval(candidate.start_s, candidate.end_s)
                    collections.append({
                        "collection_id": candidate_id,
                        "spacecraft_id": request["object_id"],
                        "payload_id": request["payload_id"],
                        "mode": candidate.mode,
                        "view_kind": request["view_kind"],
                        "start_s": candidate.start_s,
                        "end_s": candidate.end_s,
                        "start_utc": candidate_start_utc,
                        "end_utc": candidate_end_utc,
                        "acquisition": generated_acquisitions[-1],
                    })
            effective_point_acquisitions = generated_acquisitions
            eligible_ids = tuple(generated_opportunity_ids)
            discovery_evaluated_acquisitions += len(eligible_ids)
        elif abs(float(height)) > 1.0e-12:
            # CollectionBound is a surface WGS84 bound.  Elevated targets may
            # extend beyond its proven footprint, so use the exhaustive path.
            eligible_ids = all_acquisition_ids
            discovery_elevation_fallback_points += 1
        elif discovery_index is None:
            eligible_ids = all_acquisition_ids
        else:
            eligible_ids = discovery_index.pick_ids(lat, lon, start_s=first, end_s=last)
        if not opportunity_view and len(eligible_ids) < len(all_acquisition_ids):
            discovery_filtered_points += 1
            discovery_filtered_acquisitions += len(all_acquisition_ids) - len(eligible_ids)
        if not opportunity_view:
            discovery_evaluated_acquisitions += len(eligible_ids)
        eligible_set = set(eligible_ids)
        point_acquisitions = []
        scene_evidence = {}
        for acq in (effective_point_acquisitions if opportunity_view else effective_acquisitions):
            acquisition_id = str(acq["acquisition_id"])
            if acquisition_id not in eligible_set:
                continue
            point_acquisition = dict(acq)
            source_scene = scene_sources[acquisition_id]
            sampled_scene, literal_scene_evidence = _sample_compiled_scene(
                compiled_scenes[acquisition_id], source_scene, lat, lon,
            )
            scene_evidence[acquisition_id] = literal_scene_evidence
            if compiled_scenes[acquisition_id] is not None or source_scene is None:
                point_acquisition["scene"] = sampled_scene
            if opportunity_view and str(request["payload"].get("mode", "")).lower() == "spotlight":
                # A free opportunity treats the queried literal point as the
                # candidate scene center. The fixed scene center in a supplied
                # raster remains scene provenance and is not silently used as
                # the steering target for every candidate point.
                point_acquisition["scene_center"] = {
                    "latitude_deg": lat, "longitude_deg": lon, "altitude_km": height,
                }
            elif isinstance(source_scene, Mapping) and source_scene.get("center") is not None:
                point_acquisition["scene_center"] = source_scene["center"]
            point_acquisitions.append(point_acquisition)
        point_request = {
            **point_request,
            "acquisitions": point_acquisitions,
        }
        if not independent:
            rows = evaluate_point(history, source.frames, point, point_request)
        elif point_acquisitions:
            # The candidate supplies the concrete pointing law and its support.
            point_request["pointing"] = point_acquisitions[0]["pointing"]
            point_request.pop("opportunity_epoch_s", None)
            point_request.pop("opportunity_epoch_utc", None)
            rows = _evaluate_resolved_point(history, source.frames, point, point_request, refined_support)
        else:
            rows = []
        for result in rows:
            acquisition_id = result["acquisition_id"]
            start, end = result["start_s"], result["end_s"]
            start_utc, end_utc = utc_interval(start, end)
            result_metadata = dict(result.get("metadata") or {})
            if acquisition_id in scene_evidence:
                result_metadata["scene_sampling"] = scene_evidence[acquisition_id]
            row = {
                **result,
                "metadata": result_metadata,
                "point_product_id": product_id,
                "observation_id": _digest([product_id, acquisition_id, start, end]),
                "spacecraft_id": request["object_id"], "payload_id": request["payload_id"],
                "mode": collection_modes[acquisition_id], "view_kind": request["view_kind"],
                "point_lat_deg": lat, "point_lon_deg": lon, "point_height_km": height,
                "start_utc": start_utc, "end_utc": end_utc,
            }
            row["provenance"] = {**row.get("provenance", {}), **result_metadata}
            observations.append(row)
            if cell is not None:
                # Keep one detailed quality ledger on the point row. The map
                # retains the metric projection and a join to that exact row.
                cell_row = {key: row.get(key) for key in (
                    "point_product_id", "observation_id", "point_lat_deg", "point_lon_deg", "point_height_km",
                    "start_s", "end_s", "start_utc", "end_utc", "view_kind", "resolution_criterion",
                    "ground_resolution_convention",
                    "disposition", "reason_code", "geometry_pass", "aperture_pass",
                )}
                cells.append({
                    **cell_row, "cell_index": cell, "collection_id": acquisition_id,
                    "metrics": {key: row[key] for key in _MAP_METRICS if row.get(key) is not None},
                })

    analysis = {
        "analysis_id": request["analysis_id"], "source_run_id": source.identity["run_id"],
        "source_database_sha256": source.identity["source_sha256"],
        "source_config_sha256": source.identity["config_sha256"], "source": source.identity,
        "model_version": MODEL_VERSION, "implementation": implementation, "request": request, "time_start_s": first, "time_end_s": last,
        "scene": request.get("scene", {}), "pointing": request["pointing"],
    }
    discovery_metadata = {
        "enabled": True,
        "points_considered": discovery_points,
        "points_with_filtered_acquisitions": discovery_filtered_points,
        "filtered_acquisitions": discovery_filtered_acquisitions,
        "evaluator_acquisitions": discovery_evaluated_acquisitions,
        "elevation_world_fallback_points": discovery_elevation_fallback_points,
        "request_failure_world_fallback": discovery_error,
    }
    if broadside_context is not None:
        discovery_metadata.update({"contract": "oel.independent-broadside.v1",
                                   "search": "retained_earth_relative_broadside_crossings",
                                   "prepared_epoch_count": len(broadside_context.times_s),
                                   "beam_predicate_evaluations": refinement_budget.used,
                                   "dot_samples": refinement_budget.dot_samples})
    elif independent:
        discovery_metadata.update({"contract": "oel.retrospective-imaging-opportunities.v1",
                                   "search": "per_location_opportunity_search"})
        if target_index is not None:
            discovery_metadata["horizon_screen"] = target_index.to_dict()
    elif discovery_index is not None:
        discovery_metadata.update(dict(discovery_index.provenance))
        discovery_metadata["fallback_reasons"] = {
            bound.collection_id: bound.fallback_reason
            for bound in discovery_index.bounds
            if bound.world_fallback
        }
    else:
        discovery_metadata.update({
            "contract": "oel.imaging-candidate-discovery.v1",
            "guarantee": "world_fallback_due_to_discovery_error",
            "fallback_count": len(effective_acquisitions),
        })
    ground_track, ground_track_breaks = _ground_track(
        source,
        segments=request.get("segments"),
        maximum_sample_gap_s=request.get("maximum_sample_gap_s"),
        return_breaks=True,
    )
    metadata = {"analysis_identity": identity, "initial_jd_utc": history.initial_jd_utc,
                "initial_epoch_utc": None if epoch is None else initial_epoch_text_from_jd(history.initial_jd_utc),
                "utc_time_contract": IMAGING_UTC_CONTRACT if epoch is not None else None,
                "utc_provenance_disposition": "supported" if epoch is not None else "elapsed_only",
                "utc_provenance_error": utc_error,
                "evaluated_points": evaluated, "ground_track": ground_track,
                "ground_track_break_before_s": ground_track_breaks,
                "grid": request.get("grid"),
                **({"opportunity_epoch_s": opportunity_epoch} if opportunity_epoch is not None else {}),
                "discovery": discovery_metadata,
                "resource_estimate": resource_estimate.to_dict()}
    if opportunity_view:
        metadata["opportunity_search"] = {
            "contract": "oel.retrospective-imaging-opportunities.v1",
            **search_counts,
        }
    manifest = write_imaging_product(destination, analysis=analysis, collections=collections,
                                     point_observations=observations, cell_observations=cells, metadata=metadata)
    return {"product_dir": str(destination), "database_path": str(destination / DATABASE_NAME), "manifest": manifest}


def derive_imaging(run_dir, request, *, output_dir=None):
    """Post-process a completed trajectory without running the propagator."""
    from .source import load_source

    normalized = validate_imaging_request(request)
    return _derive(load_source(run_dir, normalized["object_id"]), run_dir, normalized, output_dir)


def query_imaging(
    product_dir,
    request,
    *,
    protected=None,
    max_value_bytes=None,
    max_result_bytes=None,
):
    """Read materialized imaging evidence through its typed point query."""
    return read_imaging_evidence(
        product_dir,
        request,
        protected=protected,
        max_value_bytes=max_value_bytes,
        max_result_bytes=max_result_bytes,
    )


def _product_point_id(store, point):
    """Resolve one exact materialized location and ellipsoid height."""
    coordinates = (point["latitude_deg"], point["longitude_deg"], point["altitude_km"])
    if store.has_table("imaging_evaluated_points"):
        rows = store.query(
            "SELECT point_product_id FROM imaging_evaluated_points "
            "WHERE analysis_id=? AND point_lat_deg=? AND point_lon_deg=? AND point_height_km=? LIMIT 2",
            (store.manifest["analysis_id"], *coordinates),
        )
    else:
        rows = [row for row in store.manifest.get("metadata", {}).get("evaluated_points", ())
                if (row["latitude_deg"], row["longitude_deg"], row.get("altitude_km", 0.0)) == coordinates]
    if len(rows) > 1:
        raise ValueError("Ambiguous stored point identity at the requested coordinates and height.")
    return rows[0].get("point_product_id") if rows else None


def evaluate_imaging_point(run_dir, product_dir, latitude_deg, longitude_deg, *, output_dir=None,
                           selection=None, altitude_km=0.0, **options):
    """Evaluate a literal point and optionally select its best observation in the same call."""
    point = {"latitude_deg": latitude_deg, "longitude_deg": longitude_deg, "altitude_km": altitude_km}
    _point(point)
    if selection is not None and (
        not isinstance(selection, Mapping)
        or {"latitude_deg", "longitude_deg", "point_product_id", "point_height_km"} & set(selection)
    ):
        raise ValueError("The selection must use the coordinates supplied to point evaluation.")
    from .evaluator import _pointing_mode
    from .query import _normalise_request

    selected_epoch = {}
    if selection is not None:
        normalized = _normalise_request({**selection, "latitude_deg": latitude_deg, "longitude_deg": longitude_deg})
        if normalized["time_selector"] == "at_time":
            if "time_utc" in normalized:
                selected_epoch["opportunity_epoch_utc"] = normalized["time_utc"]
            else:
                selected_epoch["opportunity_epoch_s"] = normalized["time_s"]

    if product_dir is None:
        request = dict(options)
        if "object_id" not in request:
            raise ValueError("A new point analysis must identify its source object.")
        parent = None
    else:
        if options:
            raise ValueError("An existing imaging product already binds its request.")
        with ImagingReviewStore(product_dir) as store:
            parent = store.manifest
            (row,) = store.query("SELECT request_json FROM imaging_analyses")
            request = json.loads(row["request_json"])
            cached_id = _product_point_id(store, point) if selection is not None and output_dir is None else None
        exact_target = _pointing_mode(request.get("pointing")) == "independent_target" and selected_epoch
        cached_epoch_matches = all(request.get(key) == value for key, value in selected_epoch.items())
        if cached_id and (not exact_target or cached_epoch_matches):
            point_dir = Path(product_dir).resolve()
            if point_dir.is_file():
                point_dir = point_dir.parent
            return {
                "product_dir": str(point_dir), "database_path": str(point_dir / DATABASE_NAME),
                "manifest": parent, "answer": query_imaging(point_dir, {
                    **selection, **{key: point[key] for key in ("latitude_deg", "longitude_deg")},
                    "point_height_km": altitude_km, "point_product_id": cached_id,
                }),
            }
    from .source import load_source

    source = load_source(run_dir, request["object_id"])
    if parent is not None:
        bound = _apply_replay(source, request)
        if source.identity["source_sha256"] != parent["source_database_sha256"]:
            raise ValueError("Point evaluation source differs from the parent product.")
        if _digest([_implementation_identity(), bound.identity, request]) != parent["metadata"].get("analysis_identity"):
            raise ValueError("Point evaluation cannot reproduce the parent model, frame, and request identity.")
    if selected_epoch and _pointing_mode(request.get("pointing")) == "independent_target":
        bound_epoch = resolve_opportunity_epoch(request, source.history)
        if bound_epoch is None or parent is not None:
            # The parent identity has been verified above. The source-backed
            # child changes the spatial and temporal selections together.
            request.pop("opportunity_epoch_s", None)
            request.pop("opportunity_epoch_utc", None)
            request.update(selected_epoch)
        elif bound_epoch != resolve_opportunity_epoch(selected_epoch, source.history):
            raise ValueError("The selected epoch differs from the explicitly bound opportunity epoch.")
    request.pop("grid", None)
    request["points"] = [point]
    product = _derive(source, run_dir, request, output_dir)
    if selection is not None:
        product["answer"] = query_imaging(product["product_dir"], {
            **selection, "latitude_deg": latitude_deg, "longitude_deg": longitude_deg,
            "point_height_km": altitude_km,
        })
    return product
