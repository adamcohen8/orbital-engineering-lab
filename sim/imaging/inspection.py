"""Offline, click-through inspection for a derived imaging map.

This module is deliberately a review renderer, not an imaging evaluator.  It
reads the immutable cell and acquisition rows from a verified imaging product,
embeds a bounded snapshot in one HTML file, and lets a browser rank those
already-computed rows.  In particular, the browser always chooses one row
before displaying its metrics and provenance; it cannot combine metrics from
different acquisitions into a synthetic winner.

The artifact has no server, network, telemetry, external JavaScript, map
tiles, or orbital-physics dependency.  Collection-opportunity access requests
also retain a compact evaluated-cell mask and render complete no-opportunity
centers without materializing one DOM polygon per global grid cell.  An exact
arbitrary coordinate remains
the responsibility of ``sim.review imaging point`` and is intentionally
labelled as distinct from the HEALPix grid-center preview shown here.
"""

from __future__ import annotations

import base64
import html
import json
import math
import os
import tempfile
from pathlib import Path
from typing import Any, Mapping

import numpy as np

from sim.analysis.healpix import (
    cached_healpix_wgs84_centers,
    healpix_npix,
)
from sim.imaging.mapping import (
    _imaging_healpix_cell_corners,
    _imaging_split_polygon_dateline,
    _store_evaluated_cell_evidence,
    coerce_observation,
)
from sim.imaging.store import ImagingReviewStore, ImagingStoreError

INSPECTION_SCHEMA_VERSION = "oel.imaging.inspection.v1"
DEFAULT_MAX_ROWS = 20_000
DEFAULT_MAX_TRACK_POINTS = 1_200
_MAX_EMBEDDED_RESULT_BYTES = 16_000_000
_SUPPORTED_INITIAL_REQUEST_FIELDS = frozenset(
    {
        "analysis_id",
        "allowed_modes",
        "cell_indices",
        "completed_by_s",
        "from_s",
        "metric",
        "metric_direction",
        "order",
        "rank_direction",
        "ranking_metric",
        "resolution_criterion",
        "selection",
        "threshold_directions",
        "thresholds",
        "time_s",
        "time_selector",
        "to_s",
        "view_kind",
    }
)

_METRIC_INFO: dict[str, tuple[str, str, str]] = {
    "access": ("Access (qualifying collection)", "", "max"),
    "coarser_axis_m": ("Coarser resolution axis", "m", "min"),
    "resolution_axis_1_m": ("Resolution axis 1", "m", "min"),
    "resolution_axis_2_m": ("Resolution axis 2", "m", "min"),
    "ground_range_m": ("Ground-range resolution", "m", "min"),
    "ground_range_resolution_m": ("Ground-range resolution", "m", "min"),
    "azimuth_m": ("Azimuth resolution", "m", "min"),
    "azimuth_resolution_m": ("Azimuth resolution", "m", "min"),
    "gsd_axis_1_m": ("GSD axis 1", "m", "min"),
    "gsd_axis_2_m": ("GSD axis 2", "m", "min"),
    "snr_db": ("Signal-to-noise ratio", "dB", "max"),
    "cnr_db": ("Clutter-to-noise ratio", "dB", "max"),
    "scr_db": ("Signal-to-clutter ratio", "dB", "max"),
    "nesz_db": ("Noise-equivalent sigma zero", "dB", "min"),
}


def _float32_base64(values: np.ndarray) -> str:
    """Encode a numeric vector compactly for a bounded offline artifact."""

    raw = np.asarray(values, dtype="<f4").tobytes(order="C")
    return base64.b64encode(raw).decode("ascii")


def _bitset_base64(indices: set[int], *, size: int) -> str:
    """Encode a cell-index membership mask without embedding one JSON row/cell."""

    if not indices:
        return ""
    mask = bytearray((size + 7) // 8)
    for index in indices:
        if 0 <= int(index) < size:
            mask[int(index) // 8] |= 1 << (int(index) % 8)
    return base64.b64encode(bytes(mask)).decode("ascii")


def _finite(value: Any, default: float | None = None) -> float | None:
    if value is None:
        return default
    try:
        result = float(value)
    except (TypeError, ValueError, OverflowError):
        return default
    return result if math.isfinite(result) else default


def _json_value(value: Any) -> Any:
    """Make a bounded product value JSON-safe without silently emitting NaN."""

    if isinstance(value, Mapping):
        return {str(key): _json_value(child) for key, child in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_value(child) for child in value]
    if hasattr(value, "tolist"):
        return _json_value(value.tolist())
    if hasattr(value, "item"):
        return _json_value(value.item())
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, (str, int, bool)) or value is None:
        return value
    return str(value)


def _json_script(value: Any) -> str:
    """Serialize embedded data without allowing a label to close ``<script>``."""

    encoded = json.dumps(_json_value(value), ensure_ascii=True, allow_nan=False, separators=(",", ":"))
    return (
        encoded.replace("<", "\\u003c")
        .replace(">", "\\u003e")
        .replace("&", "\\u0026")
        .replace("\u2028", "\\u2028")
        .replace("\u2029", "\\u2029")
    )


def _decode_json(value: Any, fallback: Any) -> Any:
    if value in (None, ""):
        return fallback
    try:
        parsed = json.loads(str(value))
    except (TypeError, ValueError):
        return fallback
    return parsed


def _normalize_initial_request(request: Mapping[str, Any] | None) -> dict[str, Any]:
    """Normalize the subset of map selection fields the browser can honor."""

    if request is None:
        return {}
    if not isinstance(request, Mapping):
        raise TypeError("inspection request must be a mapping when provided.")
    raw = dict(request)
    unknown = set(raw) - _SUPPORTED_INITIAL_REQUEST_FIELDS
    if unknown:
        raise ValueError(
            "Interactive inspection does not support initial request field(s): "
            + ", ".join(sorted(unknown))
        )
    selection = raw.pop("selection", None)
    if selection is not None:
        if not isinstance(selection, Mapping):
            raise ValueError("inspection selection must be a mapping.")
        for key, value in selection.items():
            if key in raw and raw[key] != value:
                raise ValueError(f"inspection request conflicts on {key!r} between request and selection.")
            raw.setdefault(key, value)
    unknown = set(raw) - (_SUPPORTED_INITIAL_REQUEST_FIELDS - {"selection"})
    if unknown:
        raise ValueError(
            "Interactive inspection does not support initial request field(s): "
            + ", ".join(sorted(unknown))
        )
    if "ranking_metric" in raw:
        if "metric" in raw and raw["metric"] != raw["ranking_metric"]:
            raise ValueError("Specify only one of metric and ranking_metric.")
        raw["metric"] = raw.pop("ranking_metric")
    if "rank_direction" in raw:
        if "metric_direction" in raw and raw["metric_direction"] != raw["rank_direction"]:
            raise ValueError("Specify only one of metric_direction and rank_direction.")
        raw["metric_direction"] = raw.pop("rank_direction")
    selector = str(raw.get("time_selector", "whole_run"))
    if selector == "at_time":
        selector = "at"
    if selector not in {"whole_run", "at", "range", "completed_by"}:
        raise ValueError(f"Unsupported inspection time_selector: {selector!r}.")
    raw["time_selector"] = selector
    if selector == "at":
        if "time_s" not in raw:
            raise ValueError("An at-time inspection requires time_s.")
    elif selector == "range":
        if "from_s" not in raw or "to_s" not in raw:
            raise ValueError("A range inspection requires from_s and to_s.")
    elif selector == "completed_by" and "completed_by_s" not in raw:
        raise ValueError("A completed_by inspection requires completed_by_s.")
    if raw.get("allowed_modes") is not None:
        if not isinstance(raw["allowed_modes"], (list, tuple, set, frozenset)):
            raise ValueError("allowed_modes must be a sequence.")
        raw["allowed_modes"] = [str(value) for value in raw["allowed_modes"]]
    if raw.get("cell_indices") is not None:
        raw["cell_indices"] = [int(value) for value in raw["cell_indices"]]
    if raw.get("view_kind") not in (None, "simulated_acquisitions", "collection_opportunities"):
        raise ValueError("view_kind must be simulated_acquisitions or collection_opportunities.")
    if raw.get("thresholds") is not None and not isinstance(raw["thresholds"], Mapping):
        raise ValueError("thresholds must be a mapping.")
    if raw.get("threshold_directions") is not None and not isinstance(raw["threshold_directions"], Mapping):
        raise ValueError("threshold_directions must be a mapping.")
    if raw.get("metric_direction") is not None and str(raw["metric_direction"]).lower() not in {"min", "max"}:
        raise ValueError("metric_direction must be 'min' or 'max'.")
    if raw.get("metric_direction") is not None:
        # ImagingMapConfig canonicalizes this selector before ranking.  Keep
        # the embedded browser request in the same canonical form.
        raw["metric_direction"] = str(raw["metric_direction"]).lower()
    if raw.get("resolution_criterion") is not None:
        # Resolution criteria are canonicalized by ImagingMapConfig as well;
        # preserve the same comparison semantics in the offline renderer.
        raw["resolution_criterion"] = str(raw["resolution_criterion"]).strip().lower() or None
    if raw.get("thresholds") is not None:
        thresholds: dict[str, float] = {}
        for name, value in raw["thresholds"].items():
            finite = _finite(value)
            if finite is None:
                raise ValueError("thresholds must be finite.")
            thresholds[str(name)] = finite
        raw["thresholds"] = thresholds
    if raw.get("threshold_directions") is not None:
        raw["threshold_directions"] = {
            str(name): str(direction).lower() for name, direction in raw["threshold_directions"].items()
        }
        if any(direction not in {"min", "max"} for direction in raw["threshold_directions"].values()):
            raise ValueError("threshold directions must be 'min' or 'max'.")
    return raw


def _downsample_track(rows: list[Mapping[str, Any]], limit: int) -> list[dict[str, float]]:
    if len(rows) <= limit:
        selected = rows
    else:
        selected = [rows[round(index * (len(rows) - 1) / (limit - 1))] for index in range(limit)]
    return [
        {
            "time_s": float(row["time_s"]),
            "latitude_deg": float(row["point_lat_deg"]),
            "longitude_deg": float(row["point_lon_deg"]),
        }
        for row in selected
    ]


def _metric_rows(rows: list[Mapping[str, Any]], *, order: int) -> tuple[list[dict[str, Any]], list[str]]:
    """Normalize stored cell rows, retaining each row's provenance together."""

    normalized: list[dict[str, Any]] = []
    metric_names: set[str] = set()
    for row in rows:
        extras = _decode_json(row.get("extra_json"), {})
        if not isinstance(extras, Mapping):
            extras = {}
        metrics = _decode_json(row.get("metric_json"), {})
        if not isinstance(metrics, Mapping):
            metrics = {}
        metrics = {
            str(key): number
            for key, raw in metrics.items()
            if (number := _finite(raw)) is not None
        }
        metric_names.update(metrics)
        collection_id = str(row.get("collection_id") or extras.get("acquisition_id") or "")
        observation_id = str(
            extras.get("observation_id")
            or f"{row.get('analysis_id', 'analysis')}:{row.get('cell_index')}:{collection_id}:{row.get('start_s')}"
        )
        acquisition_id = str(extras.get("acquisition_id") or collection_id or f"cell-{int(row['cell_index'])}-unassigned")
        mode = str(row.get("mode") or extras.get("mode") or "")
        spacecraft_id = str(row.get("spacecraft_id") or extras.get("spacecraft_id") or "")
        payload_id = str(row.get("payload_id") or extras.get("payload_id") or "")
        metadata = dict(extras)
        metadata["collection_id"] = collection_id
        metadata["spacecraft_id"] = spacecraft_id
        metadata["payload_id"] = payload_id
        metadata["mode"] = mode
        latitude = _finite(row.get("point_lat_deg"))
        longitude = _finite(row.get("point_lon_deg"))
        if latitude is None or longitude is None:
            centers = cached_healpix_wgs84_centers(order, np.asarray([int(row["cell_index"])], dtype=np.int64))
            latitude = float(np.rad2deg(centers.geodetic_latitude_rad[0]))
            longitude = float(np.rad2deg(centers.longitude_rad[0]))
        record = {
            "observation_id": observation_id,
            "acquisition_id": acquisition_id,
            "cell_index": int(row["cell_index"]),
            "latitude_deg": latitude,
            "longitude_deg": longitude,
            "start_s": float(row["start_s"]),
            "end_s": float(row["end_s"]),
            "collection_start_s": float(
                row["collection_start_s"] if row.get("collection_start_s") is not None else row["start_s"]
            ),
            "collection_end_s": float(
                row["collection_end_s"] if row.get("collection_end_s") is not None else row["end_s"]
            ),
            "collection_utc_start": row.get("collection_start_utc"),
            "collection_utc_end": row.get("collection_end_utc"),
            "utc_start": row.get("start_utc") or extras.get("start_utc"),
            "utc_end": row.get("end_utc") or extras.get("end_utc"),
            "metrics": metrics,
            "disposition": str(row.get("disposition") or extras.get("reason_code") or "unavailable").lower(),
            "reason": extras.get("reason") or extras.get("reason_code"),
            "mode": mode,
            "spacecraft_id": spacecraft_id,
            "sensor_id": payload_id,
            "view_kind": str(row.get("view_kind") or "simulated_acquisitions"),
            "resolution_criterion": extras.get("resolution_criterion"),
            "support": metadata,
        }
        # ``coerce_observation`` is used as a store-boundary validation pass;
        # its normalized values are then serialized rather than trusted raw.
        observation = coerce_observation(
            {
                "observation_id": observation_id,
                "acquisition_id": acquisition_id,
                "cell_index": record["cell_index"],
                "latitude_deg": record["latitude_deg"],
                "longitude_deg": record["longitude_deg"],
                "start_s": record["start_s"],
                "end_s": record["end_s"],
                "metrics": metrics,
                "disposition": record["disposition"],
                "mode": mode,
                "source_asset_id": spacecraft_id,
                "sensor_id": payload_id,
                "utc_start": record["utc_start"],
                "utc_end": record["utc_end"],
                "reason": record["reason"],
                "metadata": metadata,
                "resolution_criterion": record["resolution_criterion"],
            },
            order=29,
        )
        record.update(
            {
                "latitude_deg": observation.latitude_deg,
                "longitude_deg": observation.longitude_deg,
                "metrics": dict(observation.metrics),
                "disposition": observation.disposition,
                "support": dict(observation.metadata),
            }
        )
        normalized.append(record)
    # Access is a logical figure of merit derived from a qualifying stored
    # row. Keep it in the inspector even when the product has no explicit
    # access column, so a complete no-opportunity cell remains visible as
    # zero instead of disappearing from the metric control.
    return normalized, sorted(metric_names | {"coarser_axis_m", "access"})


def _rows_and_product(
    product_path: Path,
    *,
    max_rows: int,
    max_track_points: int,
    include_evaluated_points: bool = False,
    initial_request: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    with ImagingReviewStore(product_path) as store:
        count_row = store.query("SELECT COUNT(*) AS n FROM imaging_cell_observations", max_rows=2)[0]
        row_count = int(count_row["n"])
        if row_count > max_rows:
            raise ImagingStoreError(
                f"Interactive inspection is bounded to {max_rows} cell rows; product has {row_count}."
            )
        rows = store.query(
            "SELECT cells.analysis_id, cells.cell_index, cells.collection_id, cells.view_kind, "
            "cells.start_s, cells.end_s, cells.point_lat_deg, cells.point_lon_deg, cells.metric_json, "
            "cells.disposition, cells.extra_json, collections.spacecraft_id, collections.payload_id, "
            "collections.mode, collections.start_s AS collection_start_s, collections.end_s AS collection_end_s, "
            "collections.start_utc AS collection_start_utc, collections.end_utc AS collection_end_utc "
            "FROM imaging_cell_observations AS cells "
            "LEFT JOIN imaging_collections AS collections ON collections.analysis_id = cells.analysis_id "
            "AND collections.collection_id = cells.collection_id "
            "ORDER BY cells.cell_index, cells.start_s, cells.collection_id",
            max_rows=max_rows,
            max_value_bytes=1_000_000,
            max_result_bytes=_MAX_EMBEDDED_RESULT_BYTES,
        )
        metadata_rows = store.query(
            "SELECT key, value_json FROM imaging_product_metadata ORDER BY key",
            max_rows=256,
            max_value_bytes=1_000_000,
            max_result_bytes=_MAX_EMBEDDED_RESULT_BYTES,
        )
        metadata = {
            str(row["key"]): _decode_json(row["value_json"], None)
            for row in metadata_rows
        }
        grid = metadata.get("grid", {})
        order = int(grid.get("order", 6)) if isinstance(grid, Mapping) else 6
        normalized_rows, metric_names = _metric_rows(rows, order=order)
        no_access_cells = ()
        if include_evaluated_points and store.has_table("imaging_evaluated_points"):
            _, no_access_cells = _store_evaluated_cell_evidence(store, {}, order=order)
        analysis_rows = store.query(
            "SELECT analysis_id, source_run_id, model_version, request_json, time_start_s, time_end_s, "
            "status, completeness_disposition FROM imaging_analyses LIMIT 2",
            max_rows=2,
            max_value_bytes=1_000_000,
            max_result_bytes=_MAX_EMBEDDED_RESULT_BYTES,
        )
        if len(analysis_rows) != 1:
            raise ImagingStoreError("Interactive inspection requires exactly one analysis row.")
        analysis = dict(analysis_rows[0])
        analysis["request"] = _decode_json(analysis.pop("request_json", "{}"), {})
        if store.has_table("imaging_ground_track"):
            track_count = int(
                store.query(
                    "SELECT COUNT(*) AS n FROM imaging_ground_track",
                    max_rows=2,
                )[0]["n"]
            )
            # Sample the immutable track in SQL before applying the final
            # renderer downsampling.  Querying every retained trajectory row
            # would make a full-orbit inspection exceed the review-store row
            # budget even though the browser only embeds a short preview.
            track_stride = max(1, int(math.ceil(track_count / max_track_points)))
            track_rows = store.query(
                "SELECT time_s, point_lat_deg, point_lon_deg "
                "FROM imaging_ground_track "
                "WHERE sample_index % ? = 0 "
                "OR sample_index = (SELECT MAX(sample_index) FROM imaging_ground_track) "
                "ORDER BY sample_index",
                (track_stride,),
                # The modulo sample plus the final retained row is bounded by
                # max_track_points + 1; leave one row of headroom for the
                # store's overflow sentinel.
                max_rows=max_track_points + 2,
                max_value_bytes=100_000,
                max_result_bytes=_MAX_EMBEDDED_RESULT_BYTES,
            )
        else:
            track_rows = []
        manifest = dict(store.manifest)

    cells: dict[int, dict[str, Any]] = {}
    for row in normalized_rows:
        cell = cells.setdefault(
            int(row["cell_index"]),
            {
                "cell_index": int(row["cell_index"]),
                "latitude_deg": row["latitude_deg"],
                "longitude_deg": row["longitude_deg"],
                "rows": [],
            },
        )
        # A row's metrics, support, criterion, and identity remain together.
        # The JS renderer later ranks this list as one atomic observation row.
        cell["rows"].append(row)
    access_no_opportunity_cells = set(no_access_cells).difference(cells)
    access_no_opportunity_latitudes = np.empty(0, dtype=np.float32)
    access_no_opportunity_longitudes = np.empty(0, dtype=np.float32)
    if include_evaluated_points:
        if access_no_opportunity_cells:
            no_access_indices = np.asarray(sorted(access_no_opportunity_cells), dtype=np.int64)
            centers = cached_healpix_wgs84_centers(order, no_access_indices)
            access_no_opportunity_latitudes = np.asarray(
                np.rad2deg(centers.geodetic_latitude_rad), dtype=np.float32
            )
            access_no_opportunity_longitudes = np.asarray(
                np.rad2deg(centers.longitude_rad), dtype=np.float32
            )
        metric_names = sorted(set(metric_names) | {"access"})
    grid = metadata.get("grid", {})
    order = int(grid.get("order", 6)) if isinstance(grid, Mapping) else 6
    for cell in cells.values():
        latitudes, longitudes = _imaging_healpix_cell_corners(order, int(cell["cell_index"]))
        pieces = _imaging_split_polygon_dateline(longitudes, latitudes, center_deg=0.0)
        cell["polygons"] = [
            [
                {"latitude_deg": float(point[1]), "longitude_deg": float(point[0])}
                for point in piece
            ]
            for piece in pieces
        ]
        # Keep a singular alias for compatibility with tiny consumers that
        # only need the ordinary non-dateline case.
        cell["polygon"] = cell["polygons"][0] if cell["polygons"] else []
    collections: dict[str, dict[str, Any]] = {}
    for row in normalized_rows:
        collections.setdefault(
            row["acquisition_id"],
            {
                "acquisition_id": row["acquisition_id"],
                "spacecraft_id": row["spacecraft_id"],
                "sensor_id": row["sensor_id"],
                "mode": row["mode"],
                "start_s": row["start_s"],
                "end_s": row["end_s"],
            },
        )
    return {
        "manifest": manifest,
        "analysis": analysis,
        "metadata": metadata,
        "cells": [cells[key] for key in sorted(cells)],
        "access_no_opportunity_count": len(access_no_opportunity_cells),
        "access_no_opportunity_mask_base64": _bitset_base64(
            access_no_opportunity_cells,
            size=healpix_npix(order),
        ),
        "access_no_opportunity_latitudes_base64": _float32_base64(access_no_opportunity_latitudes),
        "access_no_opportunity_longitudes_base64": _float32_base64(access_no_opportunity_longitudes),
        "collections": [collections[key] for key in sorted(collections)],
        "metric_names": metric_names,
        "order": order,
        "ground_track": _downsample_track(track_rows, max_track_points),
        "track_break_before_s": metadata.get("ground_track_break_before_s", ()),
        "row_count": row_count,
        "opportunity_epoch_s": metadata.get("opportunity_epoch_s"),
    }


def _html_document(payload: Mapping[str, Any], *, title: str) -> str:
    """Build one self-contained HTML document; dynamic labels use textContent."""

    safe_title = html.escape(title, quote=True)
    embedded = _json_script(payload)
    return f'''<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>{safe_title}</title>
<style>
:root {{ color-scheme: light; font-family: system-ui,-apple-system,Segoe UI,sans-serif; background:#f4f7fb; color:#152235; }}
body {{ margin:0; padding:1rem; }}
main {{ max-width:1400px; margin:auto; }}
h1 {{ margin:.1rem 0 .35rem; font-size:1.35rem; }}
.note {{ margin:.2rem 0 .85rem; color:#475569; font-size:.88rem; }}
.controls {{ display:flex; flex-wrap:wrap; gap:.55rem .8rem; align-items:end; padding:.75rem; background:#fff; border:1px solid #d7e0ed; border-radius:.55rem; box-shadow:0 1px 2px #172b4d10; }}
label {{ display:flex; flex-direction:column; gap:.2rem; font-size:.78rem; color:#475569; }}
select,input {{ min-height:2rem; border:1px solid #b8c5d6; border-radius:.3rem; padding:.15rem .35rem; background:#fff; color:#152235; }}
.layout {{ display:grid; grid-template-columns:minmax(0,2fr) minmax(280px,1fr); gap:1rem; margin-top:1rem; }}
.panel {{ background:#fff; border:1px solid #d7e0ed; border-radius:.55rem; padding:.7rem; box-shadow:0 1px 2px #172b4d10; }}
#map {{ width:100%; min-height:420px; background:#eaf1f8; border-radius:.35rem; display:block; }}
.track {{ fill:none; stroke:#64748b; stroke-width:1.2; opacity:.55; }}
.cell {{ stroke:#fff; stroke-width:.7; cursor:pointer; }}
.cell:hover,.cell.selected {{ stroke:#111827; stroke-width:2.2; }}
.empty {{ fill:#cbd5e1; }}
.covered {{ fill:#0f766e; }}
dl {{ display:grid; grid-template-columns:max-content 1fr; gap:.35rem .7rem; margin:.2rem 0 0; font-size:.84rem; }}
dt {{ color:#64748b; }} dd {{ margin:0; overflow-wrap:anywhere; }}
pre {{ white-space:pre-wrap; overflow-wrap:anywhere; font-size:.73rem; background:#f8fafc; padding:.45rem; border-radius:.3rem; }}
.legend {{ display:flex; gap:1rem; flex-wrap:wrap; font-size:.75rem; color:#475569; margin-top:.4rem; }}
.swatch {{ display:inline-block; width:.8rem; height:.8rem; margin-right:.25rem; vertical-align:-.1rem; border-radius:50%; }}
.track-swatch {{ display:inline-block; width:1rem; border-top:2px solid #374151; margin:0 .25rem .18rem 0; vertical-align:middle; }}
code {{ font-size:.78rem; }}
@media (max-width:850px) {{ .layout {{ grid-template-columns:1fr; }} #map {{ min-height:340px; }} }}
</style></head><body><main>
<h1 id="heading"></h1>
<p class="note" id="provenance"></p>
<div class="controls">
<label>Headline metric<select id="metric"></select></label>
<label>Mode<select id="mode"></select></label>
<label>Acquisition<select id="acquisition"></select></label>
<label>Resolution criterion<select id="criterion"></select></label>
<label>Time/window<select id="timeSelector"><option value="whole_run">Whole run</option><option value="at">At time (s)</option><option value="range">Contained in range</option><option value="completed_by">Completed by (s)</option></select></label>
<label id="atLabel" hidden>Time (s)<input id="atTime" type="number" step="any"></label>
<label id="fromLabel" hidden>From (s)<input id="fromTime" type="number" step="any"></label>
<label id="toLabel" hidden>To (s)<input id="toTime" type="number" step="any"></label>
</div>
<div class="layout"><section class="panel"><svg id="map" viewBox="0 0 1000 560" role="img" aria-label="HEALPix imaging inspection map"></svg><div class="legend"><span><span class="swatch" style="background:#0f766e"></span>qualifying row</span><span><span class="swatch" style="background:#cbd5e1"></span>no qualifying row</span><span><span class="track-swatch"></span>retained subsatellite track</span><span id="metricLegend">metric color</span><span>click a cell for the same-row evidence</span></div><p class="note" id="summary"></p></section>
<aside class="panel"><h2 style="font-size:1rem;margin:.1rem 0 .5rem">Selected HEALPix cell</h2><p class="note">This is a grid-center preview. A cell center is not an arbitrary literal coordinate.</p><dl id="detail"></dl><h3 style="font-size:.9rem;margin:.9rem 0 .3rem">Exact coordinate review</h3><p class="note">For an uncached latitude/longitude, run the deterministic point route against the completed trajectory:</p><pre id="literalCommand"></pre><h3 style="font-size:.9rem;margin:.9rem 0 .3rem">Stored assumptions/support</h3><pre id="assumptions"></pre></aside></div>
</main>
<script id="oel-inspection-data" type="application/json">{embedded}</script>
<script>
(() => {{
  "use strict";
  const data = JSON.parse(document.getElementById("oel-inspection-data").textContent);
  const metricInfo = {json.dumps(_METRIC_INFO, separators=(',', ':'))};
  const cells = data.cells || [];
  const allRows = cells.flatMap(cell => cell.rows || []);
  function decodeFloat32(encoded) {{
    const binary = atob(encoded || ""), bytes = new Uint8Array(binary.length);
    for (let index = 0; index < binary.length; index++) bytes[index] = binary.charCodeAt(index);
    return new Float32Array(bytes.buffer);
  }}
  const noAccessLatitudes = decodeFloat32(data.access_no_opportunity_latitudes_base64);
  const noAccessLongitudes = decodeFloat32(data.access_no_opportunity_longitudes_base64);
  const accessMaskBinary = atob(data.access_no_opportunity_mask_base64 || "");
  const opportunityEpoch = data.opportunity_epoch_s == null ? null : Number(data.opportunity_epoch_s);
  function hasCompleteNoAccess(cellIndex) {{
    const index = Number(cellIndex), byte = Math.floor(index / 8);
    return byte >= 0 && byte < accessMaskBinary.length && (accessMaskBinary.charCodeAt(byte) & (1 << (index % 8))) !== 0;
  }}
  const byId = new Map(cells.map(cell => [String(cell.cell_index), cell]));
  const metric = document.getElementById("metric");
  const mode = document.getElementById("mode");
  const acquisition = document.getElementById("acquisition");
  const criterion = document.getElementById("criterion");
  const timeSelector = document.getElementById("timeSelector");
  const atTime = document.getElementById("atTime");
  const fromTime = document.getElementById("fromTime");
  const toTime = document.getElementById("toTime");
  const svg = document.getElementById("map");
  const detail = document.getElementById("detail");
  let selectedCell = cells[0] || null;
  const initial = data.initial_request || {{}};
  const initialMetric = initial.metric || initial.ranking_metric || "coarser_axis_m";
  const initialAllowedModes = Array.isArray(initial.allowed_modes) ? initial.allowed_modes.map(String) : [];
  const initialViewKind = initial.view_kind || "simulated_acquisitions";
  const initialThresholds = initial.thresholds || {{}};
  const initialThresholdDirections = initial.threshold_directions || {{}};
  const initialCriterion = initial.resolution_criterion || "";
  const knownMetrics = [...new Set([...(data.metric_names || []), ...Object.keys(metricInfo)])].filter(name =>
    allRows.some(row => Object.prototype.hasOwnProperty.call(row.metrics || {{}}, name)) || ["access", "coarser_axis_m"].includes(name));
  function option(select, value, label) {{ const item = document.createElement("option"); item.value = value; item.textContent = label; select.appendChild(item); }}
  function labelFor(name) {{ return (metricInfo[name] || [name, "", "min"])[0]; }}
  function unitFor(name) {{ return (metricInfo[name] || [name, "", "min"])[1]; }}
  function directionFor(name) {{ return (metricInfo[name] || [name, "", "min"])[2]; }}
  function rankingDirection(name) {{ return name === initialMetric && initial.metric_direction ? initial.metric_direction : directionFor(name); }}
  function isResolutionMetric(name) {{ return ["coarser_axis_m", "resolution_axis_1_m", "resolution_axis_2_m", "ground_range_m", "ground_range_resolution_m", "azimuth_m", "azimuth_resolution_m", "resolution_m"].includes(name); }}
  knownMetrics.sort().forEach(name => option(metric, name, `${{labelFor(name)}} (${{name}})`));
  metric.value = knownMetrics.includes(initialMetric) ? initialMetric : (knownMetrics[0] || "coarser_axis_m");
  [...new Set(allRows.map(row => row.mode).filter(Boolean))].sort().forEach(value => option(mode, value, value));
  option(mode, "", "All modes"); mode.value = "";
  [...new Set(allRows.map(row => row.acquisition_id).filter(Boolean))].sort().forEach(value => option(acquisition, value, value));
  option(acquisition, "", "All acquisitions"); acquisition.value = "";
  [...new Set(allRows.map(row => row.resolution_criterion).filter(Boolean))].sort().forEach(value => option(criterion, value, value));
  option(criterion, "", "All criteria"); criterion.value = "";
  const criteriaValues = [...new Set(allRows.map(row => row.resolution_criterion).filter(Boolean))].sort();
  if (initialCriterion) criterion.value = initialCriterion;
  else if (isResolutionMetric(metric.value) && criteriaValues.length > 1) criterion.value = criteriaValues[0];
  const times = allRows.flatMap(row => [Number(row.start_s), Number(row.end_s)]).filter(Number.isFinite);
  const lo = times.length ? Math.min(...times) : 0, hi = times.length ? Math.max(...times) : 0;
  atTime.value = String(lo); fromTime.value = String(lo); toTime.value = String(hi);
  if (initial.time_selector === "at_time" || initial.time_selector === "at") {{ timeSelector.value = "at"; atTime.value = String(initial.time_s ?? lo); }}
  if (initial.time_selector === "range") {{ timeSelector.value = "range"; fromTime.value = String(initial.from_s ?? lo); toTime.value = String(initial.to_s ?? hi); }}
  if (initial.time_selector === "completed_by") {{ timeSelector.value = "completed_by"; atTime.value = String(initial.completed_by_s ?? initial.time_s ?? hi); }}
  function timeAllowed(row) {{
    const kind = timeSelector.value;
    if (kind === "at") {{ const t = Number(atTime.value); return Number.isFinite(t) && row.start_s <= t && t < row.end_s; }}
    if (kind === "range") {{ const a = Number(fromTime.value), b = Number(toTime.value); return Number.isFinite(a) && Number.isFinite(b) && a <= b && row.start_s >= a && row.end_s <= b; }}
    if (kind === "completed_by") {{ const t = Number(atTime.value); return Number.isFinite(t) && row.end_s <= t; }}
    return true;
  }}
  function noAccessAllowed() {{
    if (opportunityEpoch == null || !Number.isFinite(opportunityEpoch)) return true;
    const kind = timeSelector.value;
    if (kind === "at") {{ const t = Number(atTime.value); return Number.isFinite(t) && Math.abs(t - opportunityEpoch) <= 1e-3; }}
    if (kind === "range") {{ const a = Number(fromTime.value), b = Number(toTime.value); return Number.isFinite(a) && Number.isFinite(b) && a <= opportunityEpoch + 1e-3 && b >= opportunityEpoch - 1e-3; }}
    // A completed-by query does not establish that the target was evaluated
    // at every earlier instant, so an epoch-specific zero is withheld.
    return kind === "whole_run";
  }}
  function valueFor(row, name) {{
    if (name === "access") return row.disposition === "qualifying" ? 1 : 0;
    if (name === "coarser_axis_m" && row.metrics && row.metrics.coarser_axis_m == null) {{
      const values = [row.metrics.resolution_axis_1_m, row.metrics.resolution_axis_2_m, row.metrics.ground_range_m, row.metrics.azimuth_m].filter(value => Number.isFinite(value));
      return values.length ? Math.max(...values) : null;
    }}
    const value = row.metrics ? row.metrics[name] : null;
    return Number.isFinite(value) ? value : null;
  }}
  function qualityAllowed(row) {{
    if (row.view_kind !== initialViewKind || (initialAllowedModes.length && !initialAllowedModes.includes(row.mode))) return false;
    return Object.entries(initialThresholds).every(([name, threshold]) => {{
      const value = valueFor(row, name); const direction = initialThresholdDirections[name] || "min";
      return value != null && (direction === "max" ? value <= Number(threshold) : value >= Number(threshold));
    }});
  }}
  function winner(cell) {{
    const candidates = (cell.rows || []).filter(row => row.disposition === "qualifying" && qualityAllowed(row) && timeAllowed(row) &&
      (!mode.value || row.mode === mode.value) && (!acquisition.value || row.acquisition_id === acquisition.value) &&
      (!criterion.value || row.resolution_criterion === criterion.value) && valueFor(row, metric.value) != null);
    const direction = rankingDirection(metric.value);
    candidates.sort((a, b) => {{ const av = valueFor(a, metric.value), bv = valueFor(b, metric.value); return (direction === "max" ? bv - av : av - bv) || a.end_s - b.end_s || String(a.observation_id).localeCompare(String(b.observation_id)); }});
    return candidates[0] || null;
  }}
  function projection() {{
    // Deliberately fit the HEALPix product cells, not the full retained orbit.
    // Track samples outside this product footprint remain useful context and
    // are clipped by the SVG viewport instead of shrinking the cells to dots.
    const points = cells.flatMap(cell => (cell.polygons || (cell.polygon ? [cell.polygon] : [[{{longitude_deg: cell.longitude_deg, latitude_deg: cell.latitude_deg}}]])).flatMap(piece => (piece || []).map(point => [point.longitude_deg, point.latitude_deg])));
    if (noAccessAllowed() && noAccessLatitudes.length === noAccessLongitudes.length) {{
      for (let index = 0; index < noAccessLatitudes.length; index++) points.push([noAccessLongitudes[index], noAccessLatitudes[index]]);
    }}
    const lons = points.map(point => point[0]), lats = points.map(point => point[1]);
    const minLon = lons.length ? Math.min(...lons) : -180, maxLon = lons.length ? Math.max(...lons) : 180;
    const minLat = lats.length ? Math.min(...lats) : -90, maxLat = lats.length ? Math.max(...lats) : 90;
    const dx = Math.max(maxLon - minLon, 1e-9), dy = Math.max(maxLat - minLat, 1e-9);
    return point => [35 + (point[0] - minLon) / dx * 930, 525 - (point[1] - minLat) / dy * 490];
  }}
  function color(value, values, direction) {{
    if (!Number.isFinite(value)) return "#cbd5e1";
    const min = Math.min(...values), max = Math.max(...values), span = Math.max(max - min, 1e-12);
    const fraction = direction === "max" ? (value - min) / span : (max - value) / span;
    return `hsl(${{165 - Math.max(0, Math.min(1, fraction)) * 140}} 70% 38%)`;
  }}
  function text(value) {{ return value == null || value === "" ? "—" : String(value); }}
  function renderDetail(cell, row) {{
    detail.replaceChildren();
    const fields = row ? [
      ["Cell", cell.cell_index], ["Center", `${{cell.latitude_deg.toFixed(6)}}°, ${{cell.longitude_deg.toFixed(6)}}°`],
      ["Metric", `${{labelFor(metric.value)}} = ${{Number(valueFor(row, metric.value)).toPrecision(7)}} ${{unitFor(metric.value)}}`],
      ["Observation", row.observation_id], ["Acquisition", row.acquisition_id], ["Spacecraft", row.spacecraft_id],
      ["Sensor/payload", row.sensor_id], ["Mode", row.mode],
      ["Collection interval", `${{row.collection_start_s}}–${{row.collection_end_s}} s`],
      ["Point support interval", `${{row.start_s}}–${{row.end_s}} s`],
      ["Collection UTC", `${{text(row.collection_utc_start)}} → ${{text(row.collection_utc_end)}}`],
      ["Point support UTC", `${{text(row.utc_start)}} → ${{text(row.utc_end)}}`],
      ["Criterion", row.resolution_criterion], ["Disposition", row.disposition],
    ] : [["Cell", cell ? cell.cell_index : "—"], ["Center", cell ? `${{cell.latitude_deg.toFixed(6)}}°, ${{cell.longitude_deg.toFixed(6)}}°` : "—"], ["Result", "No qualifying row for this selection"]];
    fields.forEach(([name, value]) => {{ const dt = document.createElement("dt"), dd = document.createElement("dd"); dt.textContent = name; dd.textContent = text(value); detail.append(dt, dd); }});
    if (row) {{
      const metricDt = document.createElement("dt"), metricDd = document.createElement("dd");
      metricDt.textContent = "Metrics (same row)"; metricDd.textContent = Object.entries(row.metrics || {{}}).map(([name, value]) => `${{name}}=${{value}}`).join(", ") || "—"; detail.append(metricDt, metricDd);
      const supportDt = document.createElement("dt"), supportDd = document.createElement("dd");
      supportDt.textContent = "Support checks"; supportDd.textContent = JSON.stringify(row.support || {{}}); detail.append(supportDt, supportDd);
    }}
  }}
  function render() {{
    const project = projection();
    svg.replaceChildren();
    const track = data.ground_track || [];
    if (track.length) {{
      const breaks = new Set((data.track_break_before_s || []).map(Number)); let segment = [];
      const flush = () => {{ if (segment.length > 1) {{ const path = document.createElementNS("http://www.w3.org/2000/svg", "polyline"); path.setAttribute("class", "track"); path.setAttribute("points", segment.map(point => project([point.longitude_deg, point.latitude_deg]).join(",")).join(" ")); svg.appendChild(path); }} segment = []; }};
      track.forEach((point, index) => {{ if (index && (breaks.has(Number(point.time_s)) || Math.abs(point.longitude_deg - track[index - 1].longitude_deg) > 180)) flush(); segment.push(point); }}); flush();
    }}
    if (metric.value === "access" && noAccessAllowed() && noAccessLatitudes.length === noAccessLongitudes.length && noAccessLatitudes.length) {{
      const maskPath = document.createElementNS("http://www.w3.org/2000/svg", "path");
      const commands = [];
      for (let index = 0; index < noAccessLatitudes.length; index++) {{
        const point = project([noAccessLongitudes[index], noAccessLatitudes[index]]);
        commands.push(`M${{point[0] - 1.1}},${{point[1] - 1.1}}h2.2v2.2h-2.2Z`);
      }}
      maskPath.setAttribute("d", commands.join(""));
      maskPath.setAttribute("fill", "#cbd5e1"); maskPath.setAttribute("fill-opacity", "0.82");
      maskPath.setAttribute("aria-label", `${{noAccessLatitudes.length}} complete no-opportunity cells`);
      svg.appendChild(maskPath);
    }}
    const winners = cells.map(cell => winner(cell)).filter(Boolean).map(row => valueFor(row, metric.value)).filter(Number.isFinite);
    cells.forEach(cell => {{
      const row = winner(cell);
      const pieces = cell.polygons || (cell.polygon ? [cell.polygon] : [[{{longitude_deg: cell.longitude_deg, latitude_deg: cell.latitude_deg}}]]);
      pieces.forEach(vertices => {{
        const polygon = document.createElementNS("http://www.w3.org/2000/svg", "polygon");
        polygon.setAttribute("points", vertices.map(point => project([point.longitude_deg, point.latitude_deg]).join(",")).join(" "));
        polygon.setAttribute("class", `cell ${{row ? "covered" : "empty"}} ${{selectedCell === cell ? "selected" : ""}}`);
        polygon.setAttribute("fill", row ? color(valueFor(row, metric.value), winners, rankingDirection(metric.value)) : "#cbd5e1");
        polygon.setAttribute("aria-label", `HEALPix cell ${{cell.cell_index}}`);
        polygon.addEventListener("click", () => {{ selectedCell = cell; render(); }}); svg.appendChild(polygon);
      }});
    }});
    if (!selectedCell && cells.length) selectedCell = cells[0];
    const selected = selectedCell ? winner(selectedCell) : null;
    renderDetail(selectedCell, selected);
    const covered = cells.filter(cell => winner(cell)).length;
    const noAccess = metric.value === "access" && noAccessAllowed() ? Number(data.access_no_opportunity_count || 0) : 0;
    const denominator = metric.value === "access" ? cells.length + noAccess : cells.length;
    document.getElementById("summary").textContent = metric.value === "access"
      ? `${{covered}} of ${{denominator}} loaded HEALPix cells have qualifying access; ${{noAccess}} complete no-opportunity cells are explicit access=0. Ranking direction: ${{rankingDirection(metric.value)}}.`
      : `${{covered}} of ${{cells.length}} loaded HEALPix cells have a qualifying ${{labelFor(metric.value)}} row under this selection. Ranking direction: ${{rankingDirection(metric.value)}}.`;
    document.getElementById("metricLegend").textContent = metric.value === "access"
      ? "access: qualifying=1; complete no opportunity=0"
      : `color: better ${{labelFor(metric.value)}} (${{unitFor(metric.value)}}; ${{rankingDirection(metric.value)}})`;
    document.getElementById("atLabel").hidden = !["at", "completed_by"].includes(timeSelector.value);
    document.getElementById("fromLabel").hidden = timeSelector.value !== "range"; document.getElementById("toLabel").hidden = timeSelector.value !== "range";
  }}
  metric.addEventListener("change", () => {{ if (isResolutionMetric(metric.value) && !criterion.value && criteriaValues.length > 1) criterion.value = criteriaValues[0]; render(); }});
  [mode, acquisition, criterion, timeSelector, atTime, fromTime, toTime].forEach(control => control.addEventListener("change", render));
  document.getElementById("heading").textContent = `Offline OEL imaging inspection — ${{data.product.analysis_id}}`;
  document.getElementById("provenance").textContent = `Loaded ${{data.row_count}} stored cell rows from ${{data.product.source_run_id}}; no trajectory recomputation or network resources are used.`;
  const sourceRun = data.product.source_run_dir || "<completed-run-dir>";
  const productDir = data.product.product_dir || "<product-dir>";
  document.getElementById("literalCommand").textContent = `python -m sim.review imaging point ${{sourceRun}} ${{productDir}} <LATITUDE_DEG> <LONGITUDE_DEG> --output-dir ${{productDir}}/../literal-point --request-json '{{"selection":{{"time_selector":"whole_run"}}}}' --json`;
  document.getElementById("assumptions").textContent = JSON.stringify(data.assumptions || {{}}, null, 2);
  render();
}})();
</script></body></html>'''


def write_imaging_inspection(
    product_dir: str | Path,
    output_path: str | Path,
    *,
    request: Mapping[str, Any] | None = None,
    title: str | None = None,
    source_run_dir: str | Path | None = None,
    max_rows: int = DEFAULT_MAX_ROWS,
    max_track_points: int = DEFAULT_MAX_TRACK_POINTS,
) -> dict[str, Any]:
    """Write a bounded, standalone HTML inspection artifact for one product.

    ``request`` only sets the initial controls.  All metric/time/mode changes
    in the artifact operate on the embedded immutable cell rows.  No request
    causes a new propagation or imaging evaluation. ``source_run_dir`` is only
    a display hint for the exact-coordinate command; it is never opened.
    """

    product_path = Path(product_dir).expanduser().resolve()
    destination = Path(output_path).expanduser().resolve()
    if destination.suffix.lower() != ".html":
        raise ValueError("Interactive inspection output_path must end with .html; scientific stores are never overwritten.")
    if max_rows < 1:
        raise ValueError("max_rows must be positive.")
    if max_track_points < 2:
        raise ValueError("max_track_points must be at least 2.")
    initial_request = _normalize_initial_request(request)
    include_access_mask = (
        str(initial_request.get("metric") or initial_request.get("ranking_metric") or "").strip().lower() == "access"
        and str(initial_request.get("view_kind") or "simulated_acquisitions") == "collection_opportunities"
    )
    payload = _rows_and_product(
        product_path,
        max_rows=int(max_rows),
        max_track_points=int(max_track_points),
        include_evaluated_points=include_access_mask,
        initial_request=initial_request,
    )
    analysis = payload["analysis"]
    manifest = payload["manifest"]
    if initial_request.get("analysis_id") not in (None, "", manifest.get("analysis_id")):
        raise ValueError("inspection request analysis_id does not match the product.")
    if initial_request.get("order") not in (None, payload["order"]):
        raise ValueError("inspection request order does not match the product grid.")
    selected_cells = payload["cells"]
    if initial_request.get("cell_indices") is not None:
        requested_cells = set(initial_request["cell_indices"])
        selected_cells = [cell for cell in selected_cells if cell["cell_index"] in requested_cells]
    payload = {
        "schema": INSPECTION_SCHEMA_VERSION,
        "product": {
            "analysis_id": manifest.get("analysis_id") or analysis.get("analysis_id"),
            "source_run_id": analysis.get("source_run_id"),
            "source_run_dir": str(source_run_dir) if source_run_dir is not None else "<completed-run-dir>",
            "product_dir": str(product_path),
            "model_version": analysis.get("model_version"),
            "manifest_sha256": manifest.get("manifest_sha256"),
        },
        "initial_request": initial_request,
        "metric_names": payload["metric_names"],
        "order": payload["order"],
        "cells": selected_cells,
        "access_no_opportunity_count": payload["access_no_opportunity_count"],
        "access_no_opportunity_mask_base64": payload["access_no_opportunity_mask_base64"],
        "access_no_opportunity_latitudes_base64": payload["access_no_opportunity_latitudes_base64"],
        "access_no_opportunity_longitudes_base64": payload["access_no_opportunity_longitudes_base64"],
        "collections": payload["collections"],
        "ground_track": payload["ground_track"],
        "track_break_before_s": payload["track_break_before_s"],
        "row_count": payload["row_count"],
        "opportunity_epoch_s": payload.get("opportunity_epoch_s"),
        "assumptions": {
            "analysis": analysis,
            "product_metadata": payload["metadata"],
            "same_row_semantics": True,
            "grid_center_preview": True,
            "literal_point_route": "sim.review imaging point",
        },
    }
    encoded_size = len(_json_script(payload).encode("utf-8"))
    if encoded_size > _MAX_EMBEDDED_RESULT_BYTES:
        raise ImagingStoreError(
            f"Interactive inspection payload exceeds the {_MAX_EMBEDDED_RESULT_BYTES}-byte bound."
        )
    destination.parent.mkdir(parents=True, exist_ok=True)
    staged_name: str | None = None
    try:
        staged_fd, staged_name = tempfile.mkstemp(
            prefix=f".{destination.stem}.", suffix=".html.tmp", dir=str(destination.parent)
        )
        with os.fdopen(staged_fd, "w", encoding="utf-8") as stream:
            stream.write(_html_document(payload, title=title or f"OEL imaging inspection — {payload['product']['analysis_id']}"))
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(staged_name, destination)
        staged_name = None
    finally:
        if staged_name is not None:
            try:
                os.unlink(staged_name)
            except FileNotFoundError:
                pass
    return {
        "schema": INSPECTION_SCHEMA_VERSION,
        "status": "completed",
        "path": str(destination),
        "product_dir": str(product_path),
        "source_run_dir": payload["product"]["source_run_dir"],
        "analysis_id": payload["product"]["analysis_id"],
        "manifest_sha256": payload["product"]["manifest_sha256"],
        "cell_count": len(payload["cells"]),
        "row_count": payload["row_count"],
        "metric_names": payload["metric_names"],
        "mode_count": len({row["mode"] for cell in payload["cells"] for row in cell["rows"] if row["mode"]}),
        "network_free": True,
        "physics_recomputed": False,
        "grid_center_preview": True,
    }


__all__ = ["DEFAULT_MAX_ROWS", "DEFAULT_MAX_TRACK_POINTS", "INSPECTION_SCHEMA_VERSION", "write_imaging_inspection"]
