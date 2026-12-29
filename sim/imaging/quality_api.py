"""Native quality-qualified intervals over a completed imaging trajectory."""

from __future__ import annotations

import errno
import hashlib
import json
import math
from collections.abc import Mapping
from contextlib import ExitStack
from pathlib import Path

from . import api
from .quality_intervals import reduce_quality_intervals
from .quality_recorded import QualityGate, recorded_quality_intervals
from .quality_search import search_quality_intervals
from .quality_store import (
    QUALITY_DATABASE_NAME,
    QUALITY_MANIFEST_NAME,
    query_quality_product,
    validate_quality_product,
    write_quality_product,
)
from .resources import _opportunity_window, normalize_resource_limits
from .source import load_source
from .store import ImagingReviewStore

_OPTIONS = {
    "thresholds", "resolution_criterion", "ground_resolution_convention",
    "start_s", "end_s", "start_utc", "end_utc", "include_end_gaps", "cadence_s", "tolerance_s",
    "max_evaluations", "points", "imaging_request", "analysis_id",
}


def _finite(raw, name):
    if type(raw) not in (int, float) or not math.isfinite(raw):
        raise ValueError(f"{name} must be a finite number.")
    return float(raw)


def _options(request, parent, source):
    if not isinstance(request.get("thresholds"), Mapping) or not request["thresholds"]:
        raise ValueError("Interval analysis requires a nonempty mapping of quality thresholds.")
    first, last = map(float, (source.history.times_s[0], source.history.times_s[-1]))
    window = _opportunity_window(parent, source.history.times_s)
    elapsed = {}
    if "start_utc" in request or "end_utc" in request:
        from .time import elapsed_seconds_from_utc, epoch_from_jd_utc, format_utc_interval

        epoch = epoch_from_jd_utc(source.history.initial_jd_utc)
        for field in ("start", "end"):
            if field + "_utc" in request:
                if field + "_s" in request:
                    raise ValueError(f"Specify one {field} bound in elapsed seconds or UTC.")
                value = elapsed_seconds_from_utc(request[field + "_utc"], initial_epoch=epoch)
                format_utc_interval(min(0.0, value), max(0.0, value), initial_epoch=epoch)
                elapsed[field + "_s"] = value
    start = _finite(elapsed.get("start_s", request.get("start_s", window[0])), "start_s")
    end = _finite(elapsed.get("end_s", request.get("end_s", window[1])), "end_s")
    if not first <= start < end <= last:
        raise ValueError("The interval window must have positive duration inside the retained trajectory.")
    cadence = _finite(request.get("cadence_s", parent.get("opportunity_cadence_s", 30.0)), "cadence_s")
    tolerance = _finite(request.get("tolerance_s", parent.get("transition_tolerance_s", 0.001)), "tolerance_s")
    if not 0 < tolerance <= cadence:
        raise ValueError("Require 0 < tolerance_s <= cadence_s.")
    ends = request.get("include_end_gaps", False)
    budget = request.get("max_evaluations", 100_000)
    if not isinstance(ends, bool) or type(budget) is not int or budget < 0:
        raise ValueError("include_end_gaps must be boolean and max_evaluations a nonnegative integer.")
    config = dict(thresholds=dict(request["thresholds"]), start_s=start, end_s=end,
                  cadence_s=cadence, tolerance_s=tolerance, max_evaluations=budget, include_end_gaps=ends)
    for name in ("resolution_criterion", "ground_resolution_convention"):
        if name in request:
            if not isinstance(request[name], str) or not request[name].strip():
                raise ValueError(f"{name} must be a nonempty string.")
            config[name] = request[name].strip()
    if "analysis_id" in request:
        name = request["analysis_id"]
        if not isinstance(name, str) or not name.strip() or len(name) > 128:
            raise ValueError("analysis_id must be a nonempty string of at most 128 characters.")
        config["analysis_id"] = name
    if "points" in request:
        points = request["points"]
        if not isinstance(points, list) or not points:
            raise ValueError("points must be a nonempty list of literal locations.")
        if len(points) > normalize_resource_limits(parent.get("limits"))["max_points"]:
            raise ValueError("Interval point selection exceeds the parent max_points limit.")
        keys = sorted({_coords(api._point(point)) for point in points})
        config["points"] = [dict(latitude_deg=lat, longitude_deg=lon, altitude_km=h) for lat, lon, h in keys]
    return config


def _coords(point):
    return point.latitude_deg, point.longitude_deg, point.altitude_km


def _payload_definitions(parent):
    """Return physical resolution definitions and payload modes in a parent.

    The quality request can omit a criterion when the parent payload has one
    unambiguous native definition.  Keep this resolution of defaults next to
    the existing mixed-definition guard so derived products carry the same
    physical meaning that was used during evaluation.
    """
    from .electro_optical import EOPayload
    from .evaluator import _eo_payload_mapping, _sar_mode

    definitions = set()
    modes = set()
    for acq in parent.get("acquisitions") or [{}]:
        payload = api._effective_acquisition(parent, acq)["payload"]
        payload_mode = str(payload["mode"]).strip().lower()
        modes.add(payload_mode)
        if payload_mode in {"stripmap", "spotlight"}:
            mode = _sar_mode(payload, request=parent)
            definitions.add((mode.resolution_criterion, mode.ground_resolution_convention))
        else:
            mode = EOPayload.from_mapping(_eo_payload_mapping(payload))
            default = "measured_response" if mode.response is not None else "first_order_diffraction_sampling"
            definitions.add((mode.resolution_criterion or default, None))
    return definitions, modes


def _check_definitions(parent, gate):
    """Use the same payload defaults and acquisition overrides as point evaluation."""
    from .mapping import _is_ground_resolution_metric, _is_resolution_metric

    if not any(_is_resolution_metric(metric) for metric in gate.thresholds):
        return
    definitions, _ = _payload_definitions(parent)
    if gate.resolution_criterion is None and len({criterion for criterion, _ in definitions}) > 1:
        raise ValueError("Mixed resolution criteria require an explicit resolution_criterion.")
    conventions = {convention for criterion, convention in definitions
                   if gate.resolution_criterion is None or criterion == gate.resolution_criterion}
    if (gate.ground_resolution_convention is None and len(conventions) > 1
            and any(_is_ground_resolution_metric(metric) for metric in gate.thresholds)):
        raise ValueError("Mixed ground resolution conventions require an explicit ground_resolution_convention.")


def _resolved_definition_metadata(parent, gate):
    """Resolve one native definition for product metadata when it is unique."""
    from .mapping import _is_ground_resolution_metric, _is_resolution_metric

    definitions, modes = _payload_definitions(parent)
    if not any(_is_resolution_metric(metric) for metric in gate.thresholds):
        return {"sensor_modes": sorted(modes)}
    criteria = {criterion for criterion, _ in definitions}
    criterion = gate.resolution_criterion
    if criterion is None and len(criteria) == 1:
        criterion = next(iter(criteria))
    conventions = {
        convention for definition_criterion, convention in definitions
        if criterion is None or definition_criterion == criterion
    }
    convention = gate.ground_resolution_convention
    if convention is None and len(conventions) == 1:
        convention = next(iter(conventions))
    resolved = {"sensor_modes": sorted(modes)}
    if criterion is not None:
        resolved["resolution_criterion"] = criterion
    if convention is not None and any(_is_ground_resolution_metric(metric) for metric in gate.thresholds):
        resolved["ground_resolution_convention"] = convention
    return resolved


def _cell(key, detail, grid):
    if "cell_index" in detail or grid is None:
        return detail.get("cell_index")
    from bisect import bisect_left

    from .mapping import _evaluated_grid_cell_index

    lat, lon, height = key
    if grid.bounds and not grid.bounds.contains(lat, lon):
        return None
    cell = _evaluated_grid_cell_index(lat, lon, height, {}, order=grid.order)
    if cell is not None and grid.cell_indices is not None:
        i = bisect_left(grid.cell_indices, cell)
        if i == len(grid.cell_indices) or grid.cell_indices[i] != cell:
            return None
    return cell


def _target_rows(store, points):
    sql = ("SELECT point_lat_deg,point_lon_deg,point_height_km,point_product_id,extra_json "
           "FROM imaging_evaluated_points WHERE analysis_id=? ")
    args = (store.manifest["analysis_id"],)
    if points is None:
        yield from store.connection.execute(sql + "ORDER BY point_lat_deg,point_lon_deg,point_height_km", args)
    else:
        for point in points:
            yield from store.connection.execute(
                sql + "AND point_lat_deg=? AND point_lon_deg=? AND point_height_km=?",
                (*args, *_coords(api._point(point))),
            )


def _observation(raw):
    record = dict(raw)
    extra = json.loads(record.pop("extra_json", "{}"))
    for label in ("quality", "provenance"):
        record[label] = json.loads(record.pop(label + "_json", "{}"))
    # Typed columns own their fields even on older products with extra metadata.
    return {**extra, **record}


def _numerics():
    # The imaging derive identity includes numerical and storage owners. The
    # threshold and query conventions used by this analysis also affect its output.
    path = Path(__file__).parent
    names = ("quality_api", "quality_intervals", "quality_search", "quality_recorded",
             "quality_store", "mapping", "query")
    return {"imaging": api._implementation_identity(),
            "interval_files_sha256": {n: hashlib.sha256((path / (n + ".py")).read_bytes()).hexdigest() for n in names}}


def _read_analysis(store):
    analysis = store.connection.execute("SELECT * FROM imaging_analyses").fetchone()
    request = json.loads(analysis["request_json"])
    if api._digest(request) != analysis["request_sha256"]:
        raise ValueError("Stored imaging request disagrees with its digest.")
    return api.validate_imaging_request(request), json.loads(analysis["extra_json"])


def _replay_store(stack, source, run_dir, parent, directory):
    key = api._digest([api._implementation_identity(), source.identity, parent])
    destination = directory / "imaging-interval-evidence" / key
    try:
        product = api._derive(source, run_dir, parent, destination)
    except OSError as exc:
        if exc.errno not in {errno.EEXIST, errno.ENOTEMPTY} or not destination.is_dir():
            raise
        product = api._derive(source, run_dir, parent, destination)
    return stack.enter_context(ImagingReviewStore(product["product_dir"]))


def _results(store, bound, effective, options, gate, original_cells):
    points = options.get("points")
    grid, _ = api._grid_config(effective.get("grid"))
    opportunity = effective["view_kind"] == "collection_opportunities"
    remaining = options["max_evaluations"]
    bounds = options["start_s"], options["end_s"]
    horizon = None
    broadside = None
    policy = None
    if opportunity:
        from .evaluator import _pointing_mode, _sampling_config
        from .opportunities import _has_untrusted_gap
        from .target_discovery import TargetDiscoveryIndex

        policy = _pointing_mode(effective["pointing"])
        if policy in {"independent_target", "independent_broadside"} and not effective["acquisitions"]:
            max_gap = _sampling_config(effective, {}, bound.history)["maximum_sample_gap_s"]
            if not _has_untrusted_gap(bound.history, *bounds, max_gap):
                horizon = TargetDiscoveryIndex.for_trajectory(bound.history, bound.frames, *bounds, max_gap)
    for raw in _target_rows(store, points):
        lat, lon, height = raw["point_lat_deg"], raw["point_lon_deg"], raw["point_height_km"]
        point = api._point(dict(latitude_deg=lat, longitude_deg=lon, altitude_km=height))
        detail = json.loads(raw["extra_json"])
        rows = [_observation(r) for r in store.connection.execute(
            "SELECT * FROM imaging_point_observations WHERE analysis_id=? AND point_product_id=? "
            "ORDER BY start_s,end_s,observation_id", (store.manifest["analysis_id"], raw["point_product_id"]),
        )]
        location = dict(latitude_deg=lat, longitude_deg=lon, altitude_km=height)
        if horizon is not None and not horizon.may_contain(location, start_s=bounds[0], end_s=bounds[1]):
            yes, unknown = [], []
            search = {"evidence_basis": "certified_horizon_exclusion", "evaluations": 0,
                      "searched_start_s": bounds[0], "searched_end_s": bounds[1], "partial": False}
        elif opportunity:
            if (broadside is None and remaining and effective["payload"]["mode"] == "stripmap"
                    and policy in {"independent_target", "independent_broadside"}):
                from .broadside import prepare_broadside
                broadside = prepare_broadside(bound.history, bound.frames)
            yes, unknown, search = search_quality_intervals(
                bound, effective, point, detail.get("opportunity_search"), rows, gate, *bounds,
                cadence_s=options["cadence_s"], tolerance_s=options["tolerance_s"], max_evaluations=remaining,
                broadside_context=broadside, include_end_gaps=options["include_end_gaps"],
            )
            remaining -= search["evaluations"]
            if remaining < 0:
                raise RuntimeError("Quality interval search exceeded its evaluation budget.")
        else:
            yes, unknown, search = recorded_quality_intervals(bound, effective, point, rows, gate, *bounds)
        result = reduce_quality_intervals(yes, unknown, *bounds, include_end_gaps=options["include_end_gaps"])
        # Preserve one completion witness per physical acquisition before the
        # interval reducer unions overlapping support.  A merged qualifying
        # span is a continuous support statement, not an arbitrary new
        # acquisition with the merged end time.
        completion_events = []
        possible_completion_events = []
        for event_index, item in enumerate(yes):
            if not isinstance(item, Mapping):
                continue
            try:
                start_event = float(item["start_s"])
                end_event = float(item["end_s"])
            except (KeyError, TypeError, ValueError, OverflowError):
                continue
            evidence = item.get("completion_event", item.get("evidence", {}))
            evidence = dict(evidence) if isinstance(evidence, Mapping) else {"detail": str(evidence)}
            metrics = evidence.get("metrics", {})
            if not isinstance(metrics, Mapping):
                metrics = {}
            numeric_metrics = {}
            for key, value in metrics.items():
                try:
                    number = float(value)
                except (TypeError, ValueError, OverflowError):
                    continue
                if math.isfinite(number):
                    numeric_metrics[str(key)] = number
            physical_end = evidence.get(
                "completion_s", evidence.get("acquisition_end_s", evidence.get("aperture_end_s", end_event))
            )
            try:
                physical_end = float(physical_end)
            except (TypeError, ValueError, OverflowError):
                physical_end = end_event
            completion_source = evidence.get("completion_source")
            has_physical_witness = (
                completion_source in {"recorded_observation", "native_candidate", "native_probe"}
                and bool(evidence.get("observation_id"))
                and bool(numeric_metrics)
                and math.isfinite(physical_end)
            )
            event_record = {
                "event_index": event_index,
                "start_s": start_event,
                "end_s": end_event,
                "completion_s": physical_end,
                "observation_id": evidence.get("observation_id"),
                "acquisition_id": evidence.get("acquisition_id", item.get("acquisition_id")),
                "candidate_id": evidence.get("candidate_id"),
                "mode": evidence.get("mode"),
                "completion_source": completion_source,
                "start_censored": bool(item.get("start_censored", False)),
                "end_censored": bool(item.get("end_censored", False)),
                "metrics": numeric_metrics,
                "witness": evidence,
            }
            if has_physical_witness:
                completion_events.append(event_record)
            else:
                possible_completion_events.append({
                    **event_record,
                    "reason": "physical_completion_witness_unavailable",
                })
        result["completion_events"] = completion_events
        result["possible_completion_events"] = possible_completion_events
        result["completion_domain"] = {
            "kind": "physical_acquisition_end_witnesses",
            "continuous_certified": bool(search.get("quality_continuity_established")),
            "event_count": len(completion_events),
        }
        # The native search keeps private candidate objects for the
        # next evaluator pass. They are useful in memory but cannot
        # cross the immutable JSON review-store boundary.
        result["search"] = {
            key: value for key, value in search.items() if not str(key).startswith("_")
        }
        key = lat, lon, height
        cell = original_cells[key] if key in original_cells else _cell(key, detail, grid)
        yield {"latitude_deg": lat, "longitude_deg": lon, "altitude_km": height,
               "cell_index": cell, "result": result}


def derive_imaging_intervals(run_dir, product_dir, request, *, output_dir=None):
    """Derive an immutable interval product for elapsed or UTC reporting bounds."""
    if not isinstance(request, Mapping) or set(request) - _OPTIONS:
        raise ValueError("Invalid or unknown fields in the quality interval request.")
    if (product_dir is None) != ("imaging_request" in request):
        raise ValueError("Supply either a parent product or an imaging_request for a fresh derivation.")
    base = Path(run_dir)
    if base.is_file():
        base = base.parent
    if base.name == "review":
        base = base.parent
    directory = Path(output_dir).resolve().parent if output_dir else base / "orbital_analysis" / "imaging-intervals"
    with ExitStack() as stack:
        if product_dir is not None:
            original = stack.enter_context(ImagingReviewStore(product_dir))
            parent, provenance = _read_analysis(original)
        else:
            parent = api.validate_imaging_request(request["imaging_request"])
        source = load_source(run_dir, parent["object_id"])
        bound = api._apply_replay(source, parent)
        options = _options(request, parent, bound)
        gate = QualityGate(options["thresholds"], options.get("resolution_criterion"),
                           options.get("ground_resolution_convention"))
        _check_definitions(parent, gate)
        resolved_definition = _resolved_definition_metadata(parent, gate)
        if product_dir is None:
            original = _replay_store(stack, source, run_dir, parent, directory)
            parent, provenance = _read_analysis(original)
        manifest = original.manifest
        if (manifest["source_database_sha256"] != source.identity["source_sha256"]
                or manifest["source_config_sha256"] != source.identity["config_sha256"]
                or manifest["source_run_id"] != source.identity["run_id"]
                or ("source" in provenance and provenance["source"] != bound.identity)):
            raise ValueError("The supplied trajectory, configuration or frame differs from the bound parent.")
        points = options.get("points")
        has_targets = original.has_table("imaging_evaluated_points")
        original_cells = {}
        missing = False
        grid, _ = api._grid_config(parent.get("grid"))
        if points is not None and has_targets:
            for row in _target_rows(original, points):
                key = (row["point_lat_deg"], row["point_lon_deg"], row["point_height_km"])
                if key in original_cells:
                    raise ValueError("Ambiguous point identity in parent imaging product.")
                original_cells[key] = _cell(key, json.loads(row["extra_json"]), grid)
            missing = len(original_cells) != len(points)
        elif points is not None and grid is not None:
            for point in points:
                key = _coords(api._point(point))
                original_cells[key] = _cell(key, {}, grid)

        opportunity = parent["view_kind"] == "collection_opportunities"
        replay = not has_targets or missing
        if opportunity:
            # A single-epoch search or an obsolete numerical implementation
            # cannot supply a new time series intermixed with fresh evaluations.
            replay |= ("opportunity_epoch_s" in parent or "opportunity_epoch_utc" in parent
                       or provenance.get("implementation") != api._implementation_identity()
                       or not manifest.get("metadata", {}).get("opportunity_search"))
        store = original
        effective = dict(parent)
        if replay:
            if points is not None:
                effective.pop("grid", None)
                effective["points"] = points
            if opportunity:
                effective.pop("opportunity_epoch_s", None)
                effective.pop("opportunity_epoch_utc", None)
            store = _replay_store(stack, source, run_dir, effective, directory)

        metadata = {
            "analysis_id": options.get("analysis_id", parent["analysis_id"]),
            "time_start_s": options["start_s"], "time_end_s": options["end_s"],
            "parent_manifest_sha256": manifest["manifest_sha256"],
            "evidence_manifest_sha256": store.manifest["manifest_sha256"],
            "source_database_sha256": manifest["source_database_sha256"],
            "source_config_sha256": manifest["source_config_sha256"], "source_run_id": manifest["source_run_id"],
            "parent_request_sha256": manifest["request_sha256"], "view_kind": effective["view_kind"],
            "grid": parent.get("grid"), "request": options, "implementation": _numerics(),
            "start_s": options["start_s"], "end_s": options["end_s"],
            # Bind the absolute epoch to the derived product.  Elapsed-only
            # callers can still create a product, but the absence is explicit
            # and prevents a fleet adapter from guessing an epoch from paths.
            "initial_jd_utc": source.history.initial_jd_utc,
            "utc_time_contract": "oel.imaging-utc.v1" if source.history.initial_jd_utc is not None else None,
            "source_identity": bound.identity,
        }
        # Persist the producer's resolved physical definition.  A request may
        # omit a criterion/convention when the parent payload has one native,
        # unambiguous choice; the adapter must not later guess from a path or
        # from a merged interval.  Payload modes are provenance only and do
        # not make otherwise comparable metric definitions incompatible.
        metadata.update(resolved_definition)
        if source.history.initial_jd_utc is not None:
            try:
                from .time import initial_epoch_text_from_jd

                metadata["initial_epoch_utc"] = initial_epoch_text_from_jd(source.history.initial_jd_utc)
            except (TypeError, ValueError, OverflowError):
                metadata["initial_epoch_utc"] = None
        metadata["analysis_identity"] = api._digest(metadata)
        destination = Path(output_dir) if output_dir else directory / metadata["analysis_identity"]
        if (destination / QUALITY_MANIFEST_NAME).is_file():
            receipt = validate_quality_product(destination)
            if receipt.get("metadata", {}).get("analysis_identity") != metadata["analysis_identity"]:
                raise ValueError("This destination contains a different quality interval analysis.")
        else:
            targets = _results(store, bound, effective, options, gate, original_cells)
            receipt = write_quality_product(destination, metadata, targets)
        return {"product_dir": str(destination.resolve()),
                "database_path": str(destination.resolve() / QUALITY_DATABASE_NAME),
                "manifest": receipt, "evidence_product_dir": str(store.database.parent)}


def query_imaging_intervals(product_dir, *, latitude_deg=None, longitude_deg=None, altitude_km=0.0, cell_index=None):
    """Read the map or resolve an exact stored location and its boundary witnesses."""
    return query_quality_product(product_dir, latitude_deg=latitude_deg, longitude_deg=longitude_deg,
                                 altitude_km=altitude_km, cell_index=cell_index)
