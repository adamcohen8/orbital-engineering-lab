"""Review-facing facade for completed-run Earth-imaging products.

The numerical evaluator lives in :mod:`sim.imaging.api`.  Keeping this
module as a small lazy facade lets the CLI and MCP surfaces share exactly the
same post-processing entry points while avoiding an imaging dependency for
ordinary review-store queries.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import replace
from pathlib import Path
from typing import Any, Mapping


def derive_imaging(
    run_dir: str,
    request: Mapping[str, Any],
    *,
    output_dir: str | None = None,
) -> dict[str, Any]:
    """Derive a content-bound imaging product from a completed OEL run."""

    from sim.imaging.api import derive_imaging as evaluator

    return dict(evaluator(run_dir, dict(request), output_dir=output_dir))


def query_imaging(
    product_dir: str,
    request: Mapping[str, Any],
    *,
    protected: bool | None = None,
    max_value_bytes: int | None = None,
    max_result_bytes: int | None = None,
) -> dict[str, Any]:
    """Read an imaging product using a typed, read-only review request."""

    from sim.imaging.api import query_imaging as evaluator

    return dict(evaluator(
        product_dir,
        dict(request),
        protected=protected,
        max_value_bytes=max_value_bytes,
        max_result_bytes=max_result_bytes,
    ))


def derive_imaging_intervals(
    run_dir: str,
    product_dir: str | None,
    request: Mapping[str, Any],
    *,
    output_dir: str | None = None,
) -> dict[str, Any]:
    """Derive quality-qualified imaging intervals from a completed trajectory.

    The quality interval evaluator owns threshold classification, interval
    completeness, trajectory-gap handling, and review-product persistence.
    This facade keeps those semantics available through the same review entry
    point as ordinary imaging products. ``product_dir`` may bind the request
    to an existing imaging product when the evaluator supports that route.
    """

    from sim.imaging.quality_api import derive_imaging_intervals as evaluator

    return dict(evaluator(
        run_dir,
        product_dir,
        dict(request),
        output_dir=output_dir,
    ))


def query_imaging_intervals(
    product_dir: str,
    *,
    latitude_deg: float | None = None,
    longitude_deg: float | None = None,
    altitude_km: float = 0.0,
    cell_index: int | None = None,
) -> dict[str, Any]:
    """Read quality-qualified interval evidence for a cell or literal point."""

    from sim.imaging.quality_api import query_imaging_intervals as evaluator

    return dict(evaluator(
        product_dir,
        latitude_deg=latitude_deg,
        longitude_deg=longitude_deg,
        altitude_km=float(altitude_km),
        cell_index=cell_index,
    ))


def plot_imaging_intervals(
    product_dir: str,
    output_path: str | Path,
    *,
    latitude_deg: float | None = None,
    longitude_deg: float | None = None,
    altitude_km: float = 0.0,
    cell_index: int | None = None,
    title: str | None = None,
    draw_earth_map: bool = True,
    scenario_name: str = "",
    style_name: str = "oel_light",
) -> dict[str, Any]:
    """Render a quality-gap map or exact-target interval timeline.

    With no spatial selector this reads compact target summaries and renders a
    whole-Earth gap map. A cell index or exact coordinate selects one target
    and renders its qualifying and unresolved interval evidence.
    """

    from sim.imaging.quality_plot import write_quality_gap_map, write_quality_gap_point_plot

    has_point = cell_index is not None or latitude_deg is not None or longitude_deg is not None
    if cell_index is not None and (latitude_deg is not None or longitude_deg is not None):
        raise ValueError("Select either cell_index or latitude/longitude for a quality plot.")
    if (latitude_deg is None) != (longitude_deg is None):
        raise ValueError("Quality point plots require both latitude and longitude.")
    if has_point:
        result = query_imaging_intervals(
            product_dir,
            latitude_deg=latitude_deg,
            longitude_deg=longitude_deg,
            altitude_km=float(altitude_km),
            cell_index=cell_index,
        )
        if result.get("status") != "completed" or not isinstance(result.get("target"), Mapping):
            raise ValueError("The requested quality target is not present in the product.")
        rendered = write_quality_gap_point_plot(
            result,
            output_path,
            title=title,
            scenario_name=scenario_name,
            style_name=style_name,
        )
        kind = "point"
    else:
        result = query_imaging_intervals(product_dir)
        rendered = write_quality_gap_map(
            result,
            output_path,
            title=title,
            draw_earth_map=draw_earth_map,
            scenario_name=scenario_name,
            style_name=style_name,
        )
        kind = "map"
    rendered_path = Path(rendered).expanduser().resolve()
    quality_path = rendered_path.with_suffix(".quality.json")
    receipt = {
        "schema": "oel.imaging.quality-intervals.plot.v1",
        "status": "completed",
        "kind": kind,
        "product_dir": str(Path(product_dir).expanduser().resolve()),
        "plot_path": str(rendered_path),
        "quality_path": str(quality_path),
        "plot_sha256": _sha256_path(rendered_path),
        "quality_sha256": _sha256_path(quality_path),
        "query": {
            "cell_index": cell_index,
            "latitude_deg": latitude_deg,
            "longitude_deg": longitude_deg,
            "altitude_km": float(altitude_km),
        },
    }
    receipt_path = rendered_path.with_suffix(".receipt.json")
    receipt_path.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return {**receipt, "receipt_path": str(receipt_path)}


_MAP_FIELDS = {
    "analysis_id", "order", "metric", "metric_direction", "ranking_metric", "rank_direction",
    "window_start_s", "window_end_s", "at_time_s", "thresholds", "threshold_directions",
    "view_kind", "allowed_modes", "require_same_collection", "include_empty_grid", "cell_indices",
    "time_selector", "time_s", "time_utc", "at_time_utc", "from_s", "to_s", "from_utc", "to_utc",
    "completed_by_s", "completed_by_utc",
    "table", "where_sql", "parameters",
    "region_cell_indices", "denominator_cell_indices", "window_start_jd_utc", "window_end_jd_utc",
    "at_time_jd_utc", "from_jd_utc", "to_jd_utc", "time_jd_utc", "completed_by_jd_utc",
    "resolution_criterion",
}


def _map_request(request: Mapping[str, Any], *, analysis_id: str | None = None) -> tuple[Any, dict[str, Any]]:
    """Build one strict map configuration from a review request mapping."""

    if not isinstance(request, Mapping):
        raise ValueError("Imaging map request must be a mapping.")
    raw = dict(request)
    selection = raw.pop("selection", None)
    if selection is not None:
        if not isinstance(selection, Mapping):
            raise ValueError("Imaging map selection must be a mapping.")
        for key, value in selection.items():
            if key in raw and raw[key] != value:
                raise ValueError(f"Imaging map request conflicts on {key!r} between request and selection.")
            raw.setdefault(key, value)
    unknown = set(raw) - _MAP_FIELDS
    if unknown:
        raise ValueError(f"Unknown imaging map request field(s): {', '.join(sorted(unknown))}.")
    if "ranking_metric" in raw:
        if "metric" in raw and raw["metric"] != raw["ranking_metric"]:
            raise ValueError("Specify only one of metric and ranking_metric.")
        raw.setdefault("metric", raw.pop("ranking_metric"))
    if "rank_direction" in raw:
        if "metric_direction" in raw and raw["metric_direction"] != raw["rank_direction"]:
            raise ValueError("Specify only one of metric_direction and rank_direction.")
        raw.setdefault("metric_direction", raw.pop("rank_direction"))
    selector = raw.pop("time_selector", None)
    instant_fields = ("time_s", "time_utc", "at_time_s", "at_time_utc", "time_jd_utc", "at_time_jd_utc")
    range_fields = ("from_s", "to_s", "from_utc", "to_utc", "from_jd_utc", "to_jd_utc")
    completed_fields = ("completed_by_s", "completed_by_utc", "completed_by_jd_utc")
    if selector is None:
        # Let a temporal bound select the same review operation users already
        # use for point queries.  A request containing one instant is an
        # at-time view, while a pair of endpoints is a range view.  An
        # unbounded request remains a whole-run view.
        if any(key in raw for key in completed_fields):
            selector = "completed_by"
        elif any(key in raw for key in instant_fields):
            selector = "at"
        elif any(key in raw for key in range_fields):
            selector = "range"
        else:
            selector = "whole_run"
    if selector == "at_time":
        selector = "at"
    if selector not in {"whole_run", "at", "range", "completed_by"}:
        raise ValueError(f"Unsupported imaging map time_selector: {selector!r}.")
    # Do not silently discard a temporal field when a caller supplies an
    # incompatible selector.  The previous behavior turned, for example,
    # ``{time_selector: whole_run, time_s: 10}`` into an unbounded map, which
    # was especially dangerous for review requests because the response still
    # looked successful.
    selector_fields = {
        "whole_run": instant_fields + range_fields + completed_fields,
        "at": range_fields + completed_fields,
        "range": instant_fields + completed_fields,
        "completed_by": instant_fields + range_fields,
    }[selector]
    conflicting = sorted(key for key in selector_fields if key in raw)
    if conflicting:
        raise ValueError(
            f"{selector} map selection cannot include incompatible time field(s): {', '.join(conflicting)}."
        )
    if selector == "at" and any(key in raw for key in ("time_utc", "at_time_utc")):
        if any(key in raw for key in ("time_s", "at_time_s", "time_jd_utc", "at_time_jd_utc")):
            raise ValueError("Specify one at-time source: elapsed seconds, ISO UTC, or Julian UTC.")
    if selector == "range":
        if any(key in raw for key in ("from_utc", "to_utc")) and any(
            key in raw for key in ("from_s", "to_s", "from_jd_utc", "to_jd_utc")
        ):
            raise ValueError("Specify one range source: elapsed seconds, ISO UTC, or Julian UTC.")
    if "completed_by_jd_utc" in raw:
        value = raw["completed_by_jd_utc"]
        if isinstance(value, bool):
            raise ValueError("completed_by_jd_utc must be finite.")
        try:
            finite = math.isfinite(float(value))
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError("completed_by_jd_utc must be finite.") from exc
        if not finite:
            raise ValueError("completed_by_jd_utc must be finite.")
    if selector is not None:
        if selector == "at":
            if "at_time_jd_utc" in raw or "time_jd_utc" in raw:
                if "at_time_jd_utc" in raw and "time_jd_utc" in raw and raw["at_time_jd_utc"] != raw["time_jd_utc"]:
                    raise ValueError("Specify only one of at_time_jd_utc and time_jd_utc for an at-time map selection.")
                raw["at_time_jd_utc"] = raw.pop("time_jd_utc", raw.get("at_time_jd_utc"))
            elif "time_utc" in raw:
                if "at_time_utc" in raw and raw["at_time_utc"] != raw["time_utc"]:
                    raise ValueError("Specify only one of time_utc and at_time_utc for an at-time map selection.")
                raw["at_time_jd_utc"] = _utc_text_to_jd(raw["time_utc"])
            elif "at_time_utc" in raw:
                raw["at_time_jd_utc"] = _utc_text_to_jd(raw["at_time_utc"])
            elif "at_time_s" in raw or "time_s" not in raw:
                if "at_time_s" in raw and "time_s" in raw and raw["at_time_s"] != raw["time_s"]:
                    raise ValueError("Specify only one of at_time_s and time_s for an at-time map selection.")
                if "at_time_s" not in raw and "time_s" not in raw:
                    raise ValueError("An at-time map selection requires time_s.")
            else:
                raw["at_time_s"] = raw.pop("time_s")
        elif selector == "range":
            if "from_jd_utc" in raw or "to_jd_utc" in raw:
                if "from_jd_utc" not in raw or "to_jd_utc" not in raw:
                    raise ValueError("An absolute UTC range map selection requires from_jd_utc and to_jd_utc.")
                raw["window_start_jd_utc"] = raw.pop("from_jd_utc")
                raw["window_end_jd_utc"] = raw.pop("to_jd_utc")
            elif "from_utc" in raw or "to_utc" in raw:
                if "from_utc" not in raw or "to_utc" not in raw:
                    raise ValueError("An absolute UTC range map selection requires from_utc and to_utc.")
                raw["window_start_jd_utc"] = _utc_text_to_jd(raw["from_utc"])
                raw["window_end_jd_utc"] = _utc_text_to_jd(raw["to_utc"])
            else:
                if "from_s" not in raw or "to_s" not in raw:
                    raise ValueError("A range map selection requires from_s and to_s.")
                raw["window_start_s"] = raw.pop("from_s")
                raw["window_end_s"] = raw.pop("to_s")
        elif selector == "completed_by":
            if "completed_by_jd_utc" in raw:
                if "completed_by_utc" in raw or "completed_by_s" in raw:
                    raise ValueError("Specify one completed-by source: elapsed seconds, ISO UTC, or Julian UTC.")
            else:
                if "completed_by_utc" in raw:
                    raw["completed_by_jd_utc"] = _utc_text_to_jd(raw.pop("completed_by_utc"))
                elif "completed_by_s" not in raw:
                    raise ValueError("A completed_by map selection requires completed_by_s.")
                else:
                    raw["window_end_s"] = raw.pop("completed_by_s")
    raw.pop("time_s", None)
    raw.pop("time_utc", None)
    raw.pop("at_time_utc", None)
    raw.pop("from_s", None)
    raw.pop("to_s", None)
    raw.pop("from_utc", None)
    raw.pop("to_utc", None)
    raw.pop("completed_by_s", None)
    if raw.get("analysis_id") in (None, ""):
        if analysis_id is None:
            raise ValueError("Imaging map request requires analysis_id when no product binding is available.")
        raw["analysis_id"] = analysis_id
    if raw.get("order") is None:
        raw.pop("order", None)
    if raw.get("cell_indices") is not None:
        raw["cell_indices"] = tuple(int(value) for value in raw["cell_indices"])
    if raw.get("allowed_modes") is not None:
        modes = raw["allowed_modes"]
        if isinstance(modes, str):
            modes = (modes,)
        raw["allowed_modes"] = tuple(str(value) for value in modes)
    config_fields = {
        "analysis_id", "order", "metric", "metric_direction", "window_start_s", "window_end_s", "at_time_s",
        "thresholds", "threshold_directions", "view_kind", "allowed_modes", "require_same_collection",
        "include_empty_grid", "cell_indices", "window_start_jd_utc", "window_end_jd_utc", "at_time_jd_utc",
        "resolution_criterion",
    }
    config_data = {key: value for key, value in raw.items() if key in config_fields}
    from sim.imaging.mapping import ImagingMapConfig

    return ImagingMapConfig(**config_data), raw


def _utc_text_to_jd(value: Any) -> float:
    """Convert an ISO UTC selector to the map reader's absolute-JD form.

    This uses the same frame-time/leap-second owner as point review.  In
    particular, a UTC leap-second instant cannot be represented by a scalar
    Julian date, so it fails closed instead of silently shifting the map
    boundary.
    """

    from sim.dynamics.orbit.frame_time import TimeScale, epoch_julian_date
    from sim.imaging.time import epoch_from_utc_text

    try:
        return float(epoch_julian_date(epoch_from_utc_text(str(value)), TimeScale.UTC))
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"Invalid or unsupported UTC map selector: {value!r}.") from exc


def _jsonable(value: Any) -> Any:
    """Convert map dataclass arrays/scalars to finite JSON-compatible values."""

    if isinstance(value, Mapping):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if hasattr(value, "tolist"):
        return _jsonable(value.tolist())
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if hasattr(value, "item"):
        return _jsonable(value.item())
    return value


def _map_result(product: Any, request: Mapping[str, Any]) -> dict[str, Any]:
    result = product.result
    summary = dict(result.summary)
    if request.get("time_basis") is not None:
        summary["time_basis"] = request["time_basis"]
    return _jsonable({
        "schema": "oel.imaging.map.review.v1",
        "status": "completed",
        "request": dict(request),
        "analysis_id": result.config.analysis_id,
        "summary": summary,
        "grid": {
            "order": result.config.order,
            "cell_indices": result.cell_indices,
            "latitude_deg": result.latitude_deg,
            "longitude_deg": result.longitude_deg,
            "covered": result.covered,
            "best_metric": result.best_metric,
            "winner_observation_id": result.winner_observation_id,
            "winner_acquisition_id": result.winner_acquisition_id,
            "winner_end_s": result.winner_end_s,
            "cell_status": result.cell_status,
            "qualifying_observation_count": result.qualifying_observation_count,
            "metric_values": result.metric_values,
        },
        "ground_track": {
            "time_s": product.ground_track_time_s,
            "latitude_deg": product.ground_track_latitude_deg,
            "longitude_deg": product.ground_track_longitude_deg,
        },
        "metadata": product.metadata,
        "manifest": product.manifest,
        "reference_epoch_jd_utc": product.reference_epoch_jd_utc,
    })


def _bound_map_request(
    product_dir: str | Path,
    request: Mapping[str, Any],
) -> tuple[dict[str, Any], Any, dict[str, Any]]:
    """Bind one user map request to the product's immutable grid contract.

    Querying and rendering must use the same order, metric, and temporal
    selection.  Keeping this binding in one helper prevents a plot request
    from silently falling back to a different grid than the review result.
    """

    from sim.imaging.store import ImagingReviewStore, read_imaging_manifest

    product_path = Path(product_dir)
    manifest = read_imaging_manifest(product_path)
    metadata = manifest.get("metadata", {}) if isinstance(manifest, Mapping) else {}
    grid = metadata.get("grid", {}) if isinstance(metadata, Mapping) else {}
    default_order = grid.get("order") if isinstance(grid, Mapping) else None
    bound_request = dict(request)
    original_request = dict(request)
    if bound_request.get("order") in (None, "") and default_order is not None:
        bound_request["order"] = default_order
    if "view_kind" not in bound_request:
        # The map is a projection of the product's shared imaging capability.
        # Recover its view from the bound analysis request so callers do not
        # have to know whether the product came from simulated acquisitions
        # or independently searched collection opportunities.
        with ImagingReviewStore(product_path) as store:
            rows = store.query("SELECT request_json FROM imaging_analyses LIMIT 2")
        if len(rows) == 1:
            try:
                product_request = json.loads(str(rows[0]["request_json"]))
            except (TypeError, ValueError) as exc:
                raise ValueError("Imaging analysis request contains invalid JSON.") from exc
            if isinstance(product_request, Mapping) and product_request.get("view_kind") in {
                "simulated_acquisitions", "collection_opportunities",
            }:
                bound_request["view_kind"] = product_request["view_kind"]
    config, normalized = _map_request(
        bound_request,
        analysis_id=str(manifest.get("analysis_id") or ""),
    )
    original_selector = original_request.get("time_selector")
    if original_selector in (None, "at_time"):
        if original_selector is None:
            if any(key in original_request for key in ("completed_by_utc", "completed_by_s", "completed_by_jd_utc")):
                original_selector = "completed_by"
            elif any(key in original_request for key in ("from_utc", "to_utc", "from_s", "to_s")):
                original_selector = "range"
            elif any(
                key in original_request
                for key in ("time_utc", "at_time_utc", "time_s", "at_time_s", "time_jd_utc", "at_time_jd_utc")
            ):
                original_selector = "at_time"
            else:
                original_selector = "whole_run"
        else:
            original_selector = "at_time"
    if original_selector == "range":
        iso_values = (original_request.get("from_utc"), original_request.get("to_utc"))
    elif original_selector == "at_time":
        iso_values = (original_request.get("time_utc", original_request.get("at_time_utc")),)
    else:
        iso_values = ()
    if any(value is not None for value in iso_values):
        metadata = manifest.get("metadata", {})
        if not isinstance(metadata, Mapping):
            raise ValueError("UTC map selection requires absolute initial UTC provenance.")
        initial_epoch_text = metadata.get("initial_epoch_utc") or metadata.get("epoch_utc")
        initial_jd = (
            metadata.get("reference_epoch_jd_utc")
            or metadata.get("epoch_jd_utc")
            or metadata.get("jd_utc_start")
            or metadata.get("initial_jd_utc")
        )
        try:
            from sim.imaging.time import elapsed_seconds_from_utc, epoch_from_jd_utc, epoch_from_utc_text

            initial_epoch = (
                epoch_from_utc_text(str(initial_epoch_text))
                if initial_epoch_text
                else epoch_from_jd_utc(initial_jd)
            )
            elapsed_values = tuple(
                elapsed_seconds_from_utc(str(value), initial_epoch=initial_epoch)
                for value in iso_values
            )
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError(
                "UTC map selection requires supported absolute initial UTC provenance."
            ) from exc
        if original_selector == "at_time":
            config = replace(
                config,
                at_time_s=elapsed_values[0],
                at_time_jd_utc=None,
                window_start_s=None,
                window_end_s=None,
                boundary_tolerance_s=0.0,
            )
            normalized["time_selector"] = "at_time"
            normalized["time_utc"] = iso_values[0]
        else:
            config = replace(
                config,
                window_start_s=elapsed_values[0],
                window_end_s=elapsed_values[1],
                window_start_jd_utc=None,
                window_end_jd_utc=None,
                boundary_tolerance_s=0.0,
            )
            normalized["time_selector"] = "range"
            normalized["from_utc"] = iso_values[0]
            normalized["to_utc"] = iso_values[1]
        normalized["time_basis"] = "utc"
    if original_selector == "completed_by" and any(
        key in original_request for key in ("completed_by_utc", "completed_by_jd_utc")
    ):
        metadata = manifest.get("metadata", {})
        if not isinstance(metadata, Mapping):
            raise ValueError("UTC map selection requires absolute initial UTC provenance.")
        initial_epoch_text = metadata.get("initial_epoch_utc") or metadata.get("epoch_utc")
        initial_jd = (
            metadata.get("reference_epoch_jd_utc")
            or metadata.get("epoch_jd_utc")
            or metadata.get("jd_utc_start")
            or metadata.get("initial_jd_utc")
        )
        try:
            from sim.imaging.time import elapsed_seconds_from_utc, epoch_from_jd_utc, epoch_from_utc_text

            initial_epoch = (
                epoch_from_utc_text(str(initial_epoch_text))
                if initial_epoch_text
                else epoch_from_jd_utc(initial_jd)
            )
            if original_request.get("completed_by_utc") is not None:
                completed_by_s = elapsed_seconds_from_utc(
                    str(original_request["completed_by_utc"]), initial_epoch=initial_epoch
                )
                normalized["completed_by_utc"] = original_request["completed_by_utc"]
            else:
                target_epoch = epoch_from_jd_utc(float(original_request["completed_by_jd_utc"]))
                completed_by_s = float(target_epoch.tai_seconds - initial_epoch.tai_seconds)
                normalized["completed_by_jd_utc"] = original_request["completed_by_jd_utc"]
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError(
                "UTC map selection requires supported absolute initial UTC provenance."
            ) from exc
        config = replace(
            config,
            window_end_s=completed_by_s,
            window_end_jd_utc=None,
            # A scalar Julian date has millisecond-scale spacing at modern
            # epochs.  Keep the same bounded edge tolerance used by direct
            # absolute map selections so a JD that rounds an exact aperture
            # completion does not change ``completed_by`` membership.
            boundary_tolerance_s=1.0e-3 if original_request.get("completed_by_jd_utc") is not None else 0.0,
        )
        normalized["time_selector"] = "completed_by"
        normalized["time_basis"] = "utc"
    if (
        config.at_time_jd_utc is not None
        or config.window_start_jd_utc is not None
        or config.window_end_jd_utc is not None
    ):
        metadata = manifest.get("metadata", {})
        if not isinstance(metadata, Mapping):
            raise ValueError("UTC map selection requires absolute initial UTC provenance.")
        initial_epoch_text = metadata.get("initial_epoch_utc") or metadata.get("epoch_utc")
        initial_jd = (
            metadata.get("reference_epoch_jd_utc")
            or metadata.get("epoch_jd_utc")
            or metadata.get("jd_utc_start")
            or metadata.get("initial_jd_utc")
        )
        try:
            if initial_epoch_text:
                from sim.imaging.time import epoch_from_utc_text

                epoch_from_utc_text(str(initial_epoch_text))
            else:
                from sim.imaging.time import epoch_from_jd_utc

                epoch_from_jd_utc(initial_jd)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError(
                "UTC map selection requires supported absolute initial UTC provenance."
            ) from exc
    return manifest, config, normalized


def query_imaging_map(product_dir: str, request: Mapping[str, Any]) -> dict[str, Any]:
    """Read one immutable imaging product as a metric-colored review map."""

    from sim.imaging.mapping import read_imaging_product_map
    manifest, config, normalized = _bound_map_request(product_dir, request)
    product = read_imaging_product_map(
        product_dir,
        config,
        table=str(normalized.get("table") or "imaging_cell_observations"),
        where_sql=str(normalized.get("where_sql") or ""),
        parameters=tuple(normalized.get("parameters", ()) or ()),
    )
    return _map_result(product, normalized)


def _sha256_path(path: Path) -> str | None:
    if not path.is_file():
        return None
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def plot_imaging_map(
    product_dir: str,
    request: Mapping[str, Any],
    output_path: str | Path,
    *,
    title: str | None = None,
    draw_earth_map: bool = True,
    scenario_name: str = "",
    style_name: str = "oel_light",
) -> dict[str, Any]:
    """Render a stored imaging map and emit a content-bound receipt.

    This is deliberately a thin review facade over
    :func:`sim.imaging.mapping.write_imaging_product_map_plot`.  The product
    is read through the same bound configuration as :func:`query_imaging_map`,
    so the image includes the selected metric layer and that product's
    retained ground track rather than re-evaluating trajectory physics.
    """

    from sim.imaging.mapping import write_imaging_product_map_plot

    manifest, config, normalized = _bound_map_request(product_dir, request)
    destination = Path(output_path).expanduser().resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    grid = manifest.get("metadata", {}).get("grid") or {}
    rendered = write_imaging_product_map_plot(
        product_dir,
        config,
        destination,
        table=str(normalized.get("table") or "imaging_cell_observations"),
        where_sql=str(normalized.get("where_sql") or ""),
        parameters=tuple(normalized.get("parameters", ()) or ()),
        title=title,
        region=grid.get("bounds"),
        draw_earth_map=bool(draw_earth_map),
        scenario_name=str(scenario_name or ""),
        style_name=str(style_name or "oel_light"),
    )
    rendered_path = Path(rendered).expanduser().resolve()
    quality_path = rendered_path.with_suffix(".quality.json")
    receipt_path = rendered_path.with_suffix(".receipt.json")
    receipt = _jsonable({
        "schema": "oel.imaging.map.receipt.v1",
        "status": "completed",
        "analysis_id": str(manifest.get("analysis_id") or config.analysis_id),
        "product_dir": str(Path(product_dir).expanduser().resolve()),
        "product_manifest_sha256": manifest.get("manifest_sha256"),
        "request": normalized,
        "plot_path": str(rendered_path),
        "quality_path": str(quality_path),
        "plot_sha256": _sha256_path(rendered_path),
        "quality_sha256": _sha256_path(quality_path),
        "ground_track_included": True,
    })
    receipt_path.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return {
        "schema": "oel.imaging.map.plot.v1",
        "status": "completed",
        "path": str(rendered_path),
        "quality": str(quality_path),
        "receipt": str(receipt_path),
        "request": normalized,
        "analysis_id": str(manifest.get("analysis_id") or config.analysis_id),
        "ground_track_included": True,
    }


def write_imaging_inspection(
    product_dir: str,
    output_path: str | Path,
    request: Mapping[str, Any] | None = None,
    *,
    title: str | None = None,
    source_run_dir: str | Path | None = None,
    max_rows: int = 20_000,
    max_track_points: int = 1_200,
) -> dict[str, Any]:
    """Write a standalone offline click-through view of a stored imaging map."""

    from sim.imaging.inspection import write_imaging_inspection as renderer

    return dict(
        renderer(
            product_dir,
            output_path,
            request=request,
            title=title,
            source_run_dir=source_run_dir,
            max_rows=max_rows,
            max_track_points=max_track_points,
        )
    )


def query_imaging_fleet(product_dirs: list[str] | tuple[str, ...], request: Mapping[str, Any]) -> dict[str, Any]:
    """Read and union immutable imaging products as one fleet review map."""

    from sim.imaging.mapping import read_imaging_fleet_map
    from sim.imaging.store import read_imaging_manifest

    config, normalized = _map_request(request, analysis_id=str(request.get("analysis_id") or "fleet"))
    # A fleet request is bound to multiple immutable products, so it has no
    # single product facade that can supply the grid order during
    # ``_map_request``.  Infer an omitted order from the first member's bound
    # grid; an explicitly supplied order remains subject to the strict
    # per-product check in ``read_imaging_product_map``.
    if "order" not in normalized:
        if not product_dirs:
            raise ValueError("At least one imaging product path is required.")
        manifest = read_imaging_manifest(product_dirs[0])
        metadata = manifest.get("metadata", {})
        grid = metadata.get("grid") if isinstance(metadata, Mapping) else None
        if isinstance(grid, Mapping) and grid.get("order") is not None:
            try:
                inferred_order = int(grid["order"])
            except (TypeError, ValueError, OverflowError) as exc:
                raise ValueError("Imaging product grid metadata has an invalid order.") from exc
            config = replace(config, order=inferred_order)
            normalized["order"] = inferred_order
    result = read_imaging_fleet_map(
        product_dirs,
        config,
        table=str(normalized.get("table") or "imaging_cell_observations"),
        region_cell_indices=normalized.get("region_cell_indices"),
        denominator_cell_indices=normalized.get("denominator_cell_indices"),
    )
    return _jsonable({
        "schema": "oel.imaging.fleet-map.review.v1",
        "status": "completed",
        "request": normalized,
        "summary": dict(result.summary),
        "member_analysis_ids": result.member_analysis_ids,
        "reference_epoch_jd_utc": result.reference_epoch_jd_utc,
        "grid": {
            "order": result.order,
            "metric": result.metric,
            "metric_direction": result.metric_direction,
            "cell_indices": result.cell_indices,
            "latitude_deg": result.latitude_deg,
            "longitude_deg": result.longitude_deg,
            "covered": result.covered,
            "best_metric": result.best_metric,
            "winner_analysis_id": result.winner_analysis_id,
            "winner_observation_id": result.winner_observation_id,
            "winner_acquisition_id": result.winner_acquisition_id,
            "winner_completion_jd_utc": result.winner_completion_jd_utc,
        },
        "covered_area_km2": result.covered_area_km2,
        "denominator_area_km2": result.denominator_area_km2,
        "covered_fraction": result.covered_fraction,
        "member_reference_epochs_jd_utc": getattr(result, "member_reference_epochs_jd_utc", ()),
    })


def analyze_fleet_windows(
    products: Mapping[str, str],
    tested_subsets: Any,
    windows: Any,
    *,
    variant: Any = None,
    **options: Any,
) -> dict[str, Any]:
    """Analyze explicit completed-product fleet subsets over rolling windows."""

    from sim.imaging.fleet_windows import analyze_fleet_windows as evaluator

    report = evaluator(
        products,
        tested_subsets,
        windows,
        variant=variant,
        **options,
    )
    return report.to_dict()


def analyze_fleet_variants(
    products: Mapping[str, str],
    tested_subsets: Any,
    windows: Any,
    variants: Any,
    **options: Any,
) -> list[dict[str, Any]]:
    """Analyze explicitly named geometry/aperture/quality fleet variants."""

    from sim.imaging.fleet_windows import analyze_fleet_variants as evaluator

    return [report.to_dict() for report in evaluator(products, tested_subsets, windows, variants, **options)]


def evaluate_imaging_point(
    run_dir: str,
    product_dir: str | None,
    latitude_deg: float,
    longitude_deg: float,
    *,
    output_dir: str | None = None,
    **request: Any,
) -> dict[str, Any]:
    """Evaluate one literal WGS84 point and retain its derived evidence."""

    from sim.imaging.api import evaluate_imaging_point as evaluator

    return dict(
        evaluator(
            run_dir,
            product_dir,
            float(latitude_deg),
            float(longitude_deg),
            output_dir=output_dir,
            **request,
        )
    )


def validate_imaging_request(request: Mapping[str, Any]) -> dict[str, Any]:
    """Validate an imaging request without opening a completed-run store."""

    from sim.imaging.api import validate_imaging_request as validator

    return dict(validator(dict(request)))


def validate_imaging_map_request(
    request: Mapping[str, Any],
    *,
    analysis_id: str = "scenario",
) -> dict[str, Any]:
    """Validate map selection syntax without opening a product or run store."""

    _config, normalized = _map_request(request, analysis_id=str(analysis_id or "scenario"))
    return _jsonable(normalized)


__all__ = [
    "derive_imaging",
    "query_imaging",
    "query_imaging_map",
    "plot_imaging_map",
    "write_imaging_inspection",
    "query_imaging_fleet",
    "analyze_fleet_windows",
    "analyze_fleet_variants",
    "evaluate_imaging_point",
    "derive_imaging_intervals",
    "query_imaging_intervals",
    "plot_imaging_intervals",
    "validate_imaging_request",
    "validate_imaging_map_request",
]
