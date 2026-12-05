"""Review plots for quality-qualified imaging intervals.

The interval reducer and review store own the meaning of a quality gap.  This
module only renders their typed result.  In particular, cells whose maximum
gap is not established are shown with a separate visual treatment instead of
being converted to a numeric value.
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from sim.plotting.ground_track_plots import _setup_ground_track_axes
from sim.plotting.quality import STRICT_AGENT_PLOT_QUALITY, apply_plot_quality_policy
from sim.plotting.style import (
    add_artifact_footer,
    artifact_metadata,
    oel_plot_context,
    role_color,
    save_oel_figure,
)
from sim.runtime_environment import configure_headless_runtime
from sim.utils.ground_track import split_ground_track_dateline

_VERIFIED = frozenset({"verified", "complete", "established", "qualifying"})
_UNKNOWN = frozenset(
    {
        "unknown",
        "unresolved",
        "partial",
        "insufficient_evidence",
        "insufficient-evidence",
        "history_gap",
        "source_gap",
        "search_truncated",
        "truncated",
    }
)
_NO_PAIR = frozenset(
    {
        "no_two_qualifying_looks",
        "no_two_qualifying_looks_found",
        "no_qualifying_pair",
        "no_pair",
        "no_opportunity",
        "no_qualifying_look",
        "no_qualifying_interval",
        "one_qualifying_look",
        "no_evidence",
        "complete_no_qualifying_interval",
    }
)


def _status(value: Any) -> str:
    text = str(value or "unknown").strip().lower().replace(" ", "_")
    if text in _VERIFIED:
        return "verified"
    if text in _NO_PAIR:
        return "no_two_qualifying_looks"
    if text in _UNKNOWN or any(token in text for token in ("unknown", "unresolved", "partial", "truncat", "gap")):
        return "unknown"
    return text


def _float(value: Any) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return float("nan")
    return number if math.isfinite(number) else float("nan")


def _sampled_basis(value: Any) -> bool:
    """Return whether evidence is a sampled upper bound, not a verified value."""

    if isinstance(value, Mapping):
        kind = str(value.get("kind", "")).strip().lower().replace("-", "_")
        return (
            "sample" in kind
            or value.get("sampling_verified") is False
            or "sample_cadence_s" in value
            or "upper_bound_s" in value
        )
    text = str(value or "").strip().lower()
    return "sample" in text or "upper_bound" in text or "upper-bound" in text


def _format_basis(value: Any) -> str:
    if _sampled_basis(value):
        cadence = value.get("cadence_s") if isinstance(value, Mapping) else None
        if cadence is None and isinstance(value, Mapping):
            cadence = value.get("sample_cadence_s")
        if cadence is not None:
            return f"sampled upper bound (candidate cadence {_float(cadence):g} s)"
        return "sampled upper bound"
    if isinstance(value, Mapping):
        return json.dumps(dict(value), sort_keys=True, separators=(",", ":"))
    return str(value)


def _normalize_grid_row(row: Mapping[str, Any]) -> dict[str, Any]:
    """Normalize store target status without changing its numeric evidence."""

    normalized = dict(row)
    if normalized.get("latitude_deg") is None:
        normalized["latitude_deg"] = normalized.get("point_lat_deg", normalized.get("lat_deg"))
    if normalized.get("longitude_deg") is None:
        normalized["longitude_deg"] = normalized.get("point_lon_deg", normalized.get("lon_deg"))
    explicit = normalized.get("status")
    maximum = str(normalized.get("maximum_gap_status", "")).strip().lower()
    gap = normalized.get(
        "longest_verified_gap_s",
        normalized.get("verified_max_gap_s", normalized.get("longest_gap_s")),
    )
    normalized["longest_verified_gap_s"] = gap
    normalized["estimated_max_gap_s"] = normalized.get(
        "estimated_max_gap_s", normalized.get("maximum_gap_estimate_s")
    )
    try:
        unknown_count = int(normalized.get("unknown_count", 0) or 0)
    except (TypeError, ValueError):
        unknown_count = 0
    try:
        qualifying_count = int(normalized.get("qualifying_count", 0) or 0)
    except (TypeError, ValueError):
        qualifying_count = 0
    if _sampled_basis(normalized.get("evidence_basis")) and (qualifying_count > 0 or unknown_count > 0):
        normalized["status"] = "unknown"
        normalized["evidence_class"] = "sampled_upper_bound"
        return normalized
    if maximum in {"undetermined", "unknown"} or unknown_count > 0:
        normalized["status"] = "unknown"
    elif gap is not None and math.isfinite(_float(gap)):
        normalized["status"] = "verified"
    elif (
        _status(explicit) == "no_two_qualifying_looks"
        or _status(maximum) == "no_two_qualifying_looks"
        or (
            qualifying_count < 2
            and _status(explicit) != "unknown"
            and _status(maximum) != "unknown"
        )
    ):
        normalized["status"] = "no_two_qualifying_looks"
    elif explicit is None:
        normalized["status"] = "unknown"
    elif _status(explicit) not in {"verified", "unknown", "no_two_qualifying_looks"}:
        normalized["status"] = "unknown"
    return normalized


def _grid_rows(result: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Normalize either columnar or row-oriented interval map responses."""

    grid = result.get("grid")
    # ``query_quality_product`` deliberately returns a compact top-level
    # ``targets`` relation for map reads.  Normalize it into the same grid
    # rows used by the plotter without loading any target result JSON.
    if grid is None and isinstance(result.get("targets"), Sequence):
        rows = []
        for target in result["targets"]:
            if not isinstance(target, Mapping):
                continue
            status = target.get("status")
            if target.get("maximum_gap_status") in {"undetermined", "unknown"}:
                status = "unknown"
            elif target.get("verified_max_gap_s") is not None:
                status = "verified"
            elif int(target.get("unknown_count", 0) or 0) > 0:
                status = "unknown"
            elif int(target.get("qualifying_count", 0) or 0) == 0:
                status = "no_two_qualifying_looks"
            rows.append(_normalize_grid_row({
                "cell_index": target.get("cell_index"),
                "latitude_deg": target.get("point_lat_deg", target.get("latitude_deg")),
                "longitude_deg": target.get("point_lon_deg", target.get("longitude_deg")),
                "status": status,
                "maximum_gap_status": target.get("maximum_gap_status"),
                "unknown_count": target.get("unknown_count"),
                "qualifying_count": target.get("qualifying_count"),
                "longest_verified_gap_s": target.get("verified_max_gap_s", target.get("longest_verified_gap_s")),
                "estimated_max_gap_s": target.get("estimated_max_gap_s", target.get("maximum_gap_estimate_s")),
                "evidence_basis": target.get("evidence_basis"),
            }))
        if rows:
            if any(row.get("cell_index") is None for row in rows):
                raise ValueError("Quality-gap maps require canonical grid cell indices; use a point query for literal targets.")
            return rows
    if not isinstance(grid, Mapping):
        raise ValueError("Quality-gap plotting requires a grid result.")
    rows = grid.get("cells")
    if isinstance(rows, Sequence) and not isinstance(rows, (str, bytes)):
        normalized = [_normalize_grid_row(row) for row in rows if isinstance(row, Mapping)]
        if any(row.get("cell_index") is None for row in normalized):
            raise ValueError("Quality-gap maps require canonical grid cell indices; use a point query for literal targets.")
        return normalized
    indices = grid.get("cell_indices", grid.get("cell_index"))
    latitudes = grid.get("latitude_deg", grid.get("latitudes_deg"))
    longitudes = grid.get("longitude_deg", grid.get("longitudes_deg"))
    statuses = grid.get("status", grid.get("cell_status", ()))
    gaps = grid.get(
        "longest_verified_gap_s",
        grid.get("longest_gap_s", grid.get("max_verified_gap_s", grid.get("max_gap_s", ()))),
    )
    estimated_gaps = grid.get("estimated_max_gap_s", grid.get("maximum_gap_estimate_s", ()))
    if indices is None or latitudes is None or longitudes is None:
        raise ValueError("Quality-gap grid requires cell indices, latitudes, and longitudes.")
    arrays = [list(value) if isinstance(value, Sequence) and not isinstance(value, (str, bytes)) else [] for value in (indices, latitudes, longitudes)]
    size = len(arrays[0])
    if any(len(value) != size for value in arrays):
        raise ValueError("Quality-gap grid coordinate columns must have equal lengths.")
    status_values = list(statuses) if isinstance(statuses, Sequence) and not isinstance(statuses, (str, bytes)) else [statuses] * size
    gap_values = list(gaps) if isinstance(gaps, Sequence) and not isinstance(gaps, (str, bytes)) else [gaps] * size
    estimated_values = list(estimated_gaps) if isinstance(estimated_gaps, Sequence) and not isinstance(estimated_gaps, (str, bytes)) else [estimated_gaps] * size
    if len(status_values) not in (0, size) or len(gap_values) not in (0, size) or len(estimated_values) not in (0, size):
        raise ValueError("Quality-gap status and value columns must match the grid length.")
    if not status_values:
        status_values = ["unknown"] * size
    if not gap_values:
        gap_values = [None] * size
    if not estimated_values:
        estimated_values = [None] * size
    normalized = [
        _normalize_grid_row({
            "cell_index": int(indices[index]),
            "latitude_deg": _float(latitudes[index]),
            "longitude_deg": _float(longitudes[index]),
            "status": status_values[index],
            "longest_verified_gap_s": gap_values[index],
            "estimated_max_gap_s": estimated_values[index],
        })
        for index in range(size)
    ]
    if any(row.get("cell_index") is None for row in normalized):
        raise ValueError("Quality-gap maps require canonical grid cell indices; use a point query for literal targets.")
    return normalized


def _declared_grid_order(result: Mapping[str, Any]) -> int | None:
    """Return the explicitly declared HEALPix order, if present.

    A quality response can be assembled from the compact query response or
    from a persisted manifest.  We only accept an order from one of those
    declared grid fields; cell indices and center coordinates are never used
    to infer a grid resolution.
    """

    candidates: list[Any] = []
    grid = result.get("grid")
    if isinstance(grid, Mapping):
        candidates.extend((grid.get("order"), grid.get("nside_order")))
    request = result.get("request")
    if isinstance(request, Mapping):
        candidates.append(request.get("order"))
        request_grid = request.get("grid")
        if isinstance(request_grid, Mapping):
            candidates.extend((request_grid.get("order"), request_grid.get("nside_order")))
    manifest = result.get("manifest")
    if isinstance(manifest, Mapping):
        candidates.append(manifest.get("order"))
        manifest_grid = manifest.get("grid")
        if isinstance(manifest_grid, Mapping):
            candidates.extend((manifest_grid.get("order"), manifest_grid.get("nside_order")))
        metadata = manifest.get("metadata")
        if isinstance(metadata, Mapping):
            metadata_grid = metadata.get("grid")
            if isinstance(metadata_grid, Mapping):
                candidates.extend((metadata_grid.get("order"), metadata_grid.get("nside_order")))
    for candidate in candidates:
        if candidate is None or isinstance(candidate, (bool, np.bool_)):
            continue
        try:
            order = int(candidate)
        except (TypeError, ValueError, OverflowError):
            continue
        if order == candidate and order >= 0:
            return order
    return None


def _declared_grid_cell_rows(
    rows: Sequence[Mapping[str, Any]],
    order: int,
    latitude_deg: np.ndarray,
    longitude_deg: np.ndarray,
) -> np.ndarray:
    """Assign WGS84 points to the selected declared HEALPix rows."""

    from sim.analysis.healpix import wgs84_points_to_healpix_nested

    row_by_cell: dict[int, int] = {}
    for row_index, row in enumerate(rows):
        cell_value = row.get("cell_index")
        if cell_value is None or isinstance(cell_value, (bool, np.bool_)):
            raise ValueError("Quality-gap maps require canonical grid cell indices.")
        cell = int(cell_value)
        if cell != cell_value:
            raise ValueError("Quality-gap map cell indices must be integers.")
        if not 0 <= cell < 12 * 4 ** order:
            raise ValueError("Quality-gap map cell index lies outside the declared order.")
        if cell in row_by_cell:
            raise ValueError(f"Quality-gap map repeats HEALPix cell {cell}.")
        row_by_cell[cell] = row_index
    cells = np.asarray(wgs84_points_to_healpix_nested(order, latitude_deg, longitude_deg), dtype=np.int64)
    assigned = np.full(cells.shape, -1, dtype=np.int64)
    if row_by_cell:
        # Sparse regional grids can have very large cell IDs. Search only
        # the selected IDs, once per display pixel, regardless of grid order.
        selected = np.array(sorted(row_by_cell), dtype=np.int64)
        row_ids = np.array([row_by_cell[int(cell)] for cell in selected], dtype=np.int64)
        idx = np.minimum(np.searchsorted(selected, cells), selected.size - 1)
        match = selected[idx] == cells
        assigned[match] = row_ids[idx[match]]
    return assigned


def _grid_raster_assignments(
    rows: Sequence[Mapping[str, Any]],
    order: int,
    *,
    width: int = 720,
    height: int = 360,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return a bounded lon/lat raster assigned by the canonical HEALPix inverse."""

    if width < 2 or height < 2:
        raise ValueError("Quality-gap raster dimensions must be at least 2 pixels per axis.")
    longitude = np.linspace(-180.0 + 180.0 / width, 180.0 - 180.0 / width, int(width))
    latitude = np.linspace(-90.0 + 90.0 / height, 90.0 - 90.0 / height, int(height))
    longitude_grid, latitude_grid = np.meshgrid(longitude, latitude)
    row_indices = _declared_grid_cell_rows(rows, order, latitude_grid, longitude_grid)
    return longitude, latitude, row_indices


def _map_evidence_values(
    rows: Sequence[Mapping[str, Any]],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Separate strict verified values from explicit sampled estimates."""

    status = np.asarray([_status(row.get("status")) for row in rows], dtype=object)
    reported = np.asarray([_float(row.get("longest_verified_gap_s")) for row in rows], dtype=float)
    estimated = np.asarray(
        [_float(row.get("estimated_max_gap_s", row.get("maximum_gap_estimate_s"))) for row in rows],
        dtype=float,
    )
    verified = (status == "verified") & np.isfinite(reported) & (reported >= 0.0)
    sampled = np.asarray(
        [status_value == "unknown" and row.get("evidence_class") == "sampled_upper_bound" for status_value, row in zip(status, rows)],
        dtype=bool,
    )
    sampled_values = np.where(sampled, estimated, np.nan)
    unknown = (status == "unknown") & ~sampled
    no_pair = status == "no_two_qualifying_looks"
    return status, reported, sampled_values, verified, sampled, unknown, no_pair


def _plot_metadata(result: Mapping[str, Any], *, artifact_id: str, scenario_name: str) -> dict[str, Any]:
    # Plot metadata is intentionally the common OEL artifact envelope.  The
    # interval schema and evidence basis remain in the adjacent result receipt
    # and are displayed in the figure annotation.
    return artifact_metadata(scenario_name=scenario_name, artifact_id=artifact_id)


def _save_quality(figure: Any, destination: Path, *, metadata: Mapping[str, Any], artifact_id: str, style_name: str) -> None:
    quality = apply_plot_quality_policy(figure, policy=STRICT_AGENT_PLOT_QUALITY)
    save_oel_figure(
        figure,
        destination,
        dpi=180,
        metadata=metadata,
        artifact_id=artifact_id,
        style_name=style_name,
        bbox_inches="tight",
    )
    destination.with_suffix(".quality.json").write_text(
        json.dumps(quality.to_dict(), indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )


def write_quality_gap_map(
    result: Mapping[str, Any],
    output_path: str | Path,
    *,
    title: str | None = None,
    draw_earth_map: bool = True,
    scenario_name: str = "",
    style_name: str = "oel_light",
) -> Path:
    """Render a whole-Earth longest-verified-quality-gap heat map.

    Verified values are colored by elapsed seconds.  When the response carries
    a declared HEALPix order, every declared cell is rendered on a bounded
    WGS84 raster using the canonical inverse cell assignment (including
    dateline and polar cells).  Unknown values use a warning layer, sampled
    upper bounds use a separately labeled scale, and cells with no pair of
    qualifying looks use neutral filled regions.  Responses without a
    declared order retain the center-marker fallback.  These classes prevent
    an unproven long gap from being confused with a measured gap.
    """

    rows = _grid_rows(result)
    if not rows:
        raise ValueError("Quality-gap map requires at least one grid cell.")
    destination = Path(output_path).expanduser().resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    configure_headless_runtime()
    import matplotlib

    matplotlib.use("Agg", force=True)
    import matplotlib.pyplot as plt
    from matplotlib.colors import Normalize
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    lat = np.asarray([_float(row.get("latitude_deg")) for row in rows])
    lon = np.asarray([_float(row.get("longitude_deg")) for row in rows])
    status, reported_gap, sampled_gap, verified, sampled, unknown, no_pair = _map_evidence_values(rows)
    if not np.any(verified | unknown | sampled | no_pair):
        raise ValueError("Quality-gap map contains no recognized cell statuses.")
    declared_order = _declared_grid_order(result)
    figure, axes, projected = _setup_ground_track_axes(
        title=title or "Quality-qualified imaging gap",
        draw_earth_map=draw_earth_map,
    )
    metadata = _plot_metadata(result, artifact_id="imaging_quality_gap_map", scenario_name=scenario_name)
    with oel_plot_context(style_name=style_name, metadata=metadata):
        transform = None
        if projected:
            from cartopy.crs import PlateCarree

            transform = PlateCarree()
        coordinate_kwargs = {} if transform is None else {"transform": transform}
        track = result.get("ground_track")
        if isinstance(track, Mapping):
            track_lon = track.get("longitude_deg", track.get("longitudes_deg", ()))
            track_lat = track.get("latitude_deg", track.get("latitudes_deg", ()))
            if isinstance(track_lon, Sequence) and isinstance(track_lat, Sequence) and len(track_lon) == len(track_lat) and len(track_lon) >= 2:
                track_lon_array, track_lat_array = split_ground_track_dateline(
                    lon_deg=np.asarray(track_lon, dtype=float), lat_deg=np.asarray(track_lat, dtype=float)
                )
                axes.plot(track_lon_array, track_lat_array, color=role_color("actual"), linewidth=0.75, alpha=0.72, zorder=4, label="Ground track", **coordinate_kwargs)
        handles: list[Any] = []
        if declared_order is not None:
            _, _, raster_rows = _grid_raster_assignments(rows, declared_order)
            raster_shape = raster_rows.shape
            verified_raster = np.full(raster_shape, np.nan, dtype=float)
            sampled_raster = np.full(raster_shape, np.nan, dtype=float)
            sampled_unvalued = np.zeros(raster_shape, dtype=bool)
            unknown_raster = np.zeros(raster_shape, dtype=bool)
            no_pair_raster = np.zeros(raster_shape, dtype=bool)
            valid_pixels = raster_rows >= 0
            safe_rows = np.where(valid_pixels, raster_rows, 0)
            verified_pixels = valid_pixels & verified[safe_rows]
            verified_raster[verified_pixels] = reported_gap[safe_rows[verified_pixels]]
            sampled_pixels = valid_pixels & sampled[safe_rows]
            sampled_numeric_pixels = sampled_pixels & np.isfinite(sampled_gap[safe_rows]) & (sampled_gap[safe_rows] >= 0.0)
            sampled_raster[sampled_numeric_pixels] = sampled_gap[safe_rows[sampled_numeric_pixels]]
            sampled_unvalued[sampled_pixels & ~sampled_numeric_pixels] = True
            unknown_raster[valid_pixels & unknown[safe_rows]] = True
            no_pair_raster[valid_pixels & no_pair[safe_rows]] = True
            raster_extent = (-180.0, 180.0, -90.0, 90.0)
            raster_kwargs = {
                "extent": raster_extent,
                "origin": "lower",
                "interpolation": "nearest",
                "aspect": "auto",
            }
            raster_kwargs.update(coordinate_kwargs)
            if np.any(no_pair_raster):
                axes.imshow(
                    np.ma.masked_where(~no_pair_raster, np.ones(raster_shape)),
                    cmap="Greys_r",
                    norm=Normalize(vmin=0.0, vmax=1.0),
                    alpha=0.52,
                    zorder=3.0,
                    **raster_kwargs,
                )
                handles.append(Patch(facecolor="#e5e7eb", edgecolor=role_color("coast"), alpha=0.5, label="No two qualifying looks"))
            if np.any(unknown_raster):
                axes.imshow(
                    np.ma.masked_where(~unknown_raster, np.ones(raster_shape)),
                    cmap="Reds",
                    norm=Normalize(vmin=0.0, vmax=1.0),
                    alpha=0.42,
                    zorder=3.5,
                    **raster_kwargs,
                )
                handles.append(Patch(facecolor="#fee2e2", edgecolor=role_color("warning"), hatch="xx", alpha=0.48, label="Unknown / incomplete evidence"))
            if np.any(sampled_unvalued):
                axes.imshow(
                    np.ma.masked_where(~sampled_unvalued, np.ones(raster_shape)),
                    cmap="YlOrRd",
                    norm=Normalize(vmin=0.0, vmax=1.0),
                    alpha=0.54,
                    zorder=4.0,
                    **raster_kwargs,
                )
            sampled_numeric = np.isfinite(sampled_raster)
            if np.any(sampled_numeric):
                sampled_vmax = max(float(np.nanmax(sampled_raster)), 1.0)
                sampled_image = axes.imshow(
                    np.ma.masked_where(~sampled_numeric, sampled_raster),
                    cmap="YlOrRd",
                    norm=Normalize(vmin=0.0, vmax=sampled_vmax),
                    alpha=0.7,
                    zorder=4.5,
                    **raster_kwargs,
                )
                sampled_colorbar = figure.colorbar(sampled_image, ax=axes, pad=0.08, fraction=0.04)
                sampled_colorbar.set_label("Sampled upper-bound gap (s; not verified)")
            if np.any(sampled) or np.any(sampled_unvalued):
                handles.append(Patch(facecolor=role_color("warning"), edgecolor="black", hatch="///", alpha=0.5, label="Sampled upper bound (not verified)"))
            if np.any(np.isfinite(verified_raster)):
                verified_vmax = max(float(np.nanmax(verified_raster)), 1.0)
                verified_image = axes.imshow(
                    np.ma.masked_invalid(verified_raster),
                    cmap="magma_r",
                    norm=Normalize(vmin=0.0, vmax=verified_vmax),
                    alpha=0.88,
                    zorder=5.0,
                    **raster_kwargs,
                )
                colorbar = figure.colorbar(verified_image, ax=axes, pad=0.02, fraction=0.04)
                colorbar.set_label("Longest verified qualifying gap (s)")
                handles.append(Patch(facecolor="#8c2d04", edgecolor="black", label="Verified gap value"))
        else:
            if np.any(verified):
                vmax = max(float(np.max(reported_gap[verified])), 1.0)
                norm = Normalize(vmin=0.0, vmax=vmax)
                points = axes.scatter(lon[verified], lat[verified], c=reported_gap[verified], cmap="magma_r", norm=norm, s=24, linewidths=0.25, edgecolors="black", zorder=5, **coordinate_kwargs)
                colorbar = figure.colorbar(points, ax=axes, pad=0.02, fraction=0.04)
                colorbar.set_label("Longest verified qualifying gap (s)")
            if np.any(unknown):
                axes.scatter(lon[unknown], lat[unknown], marker="x", color=role_color("warning"), s=30, linewidths=1.1, zorder=7, label="Unknown / incomplete evidence", **coordinate_kwargs)
            if np.any(sampled):
                axes.scatter(lon[sampled], lat[sampled], marker="^", color=role_color("warning"), s=34, linewidths=0.7, edgecolors="black", zorder=7, label="Sampled upper bound", **coordinate_kwargs)
            if np.any(no_pair):
                axes.scatter(lon[no_pair], lat[no_pair], marker="o", facecolors="none", edgecolors=role_color("coast"), s=32, linewidths=0.8, zorder=6, label="No two qualifying looks", **coordinate_kwargs)
            if np.any(verified):
                handles.append(Line2D([], [], marker="o", linestyle="", markerfacecolor="#8c2d04", markeredgecolor="black", markersize=6, label="Verified gap value"))
            if np.any(unknown):
                handles.append(Line2D([], [], marker="x", linestyle="", color=role_color("warning"), markersize=7, label="Unknown / incomplete evidence"))
            if np.any(sampled):
                handles.append(Line2D([], [], marker="^", linestyle="", color=role_color("warning"), markeredgecolor="black", markersize=7, label="Sampled upper bound"))
            if np.any(no_pair):
                handles.append(Line2D([], [], marker="o", linestyle="", markerfacecolor="none", markeredgecolor=role_color("coast"), markersize=7, label="No two qualifying looks"))
        if handles:
            axes.legend(handles=handles, loc="lower left", fontsize=8, framealpha=0.88)
        summary = result.get("summary")
        basis = summary.get("evidence_basis") if isinstance(summary, Mapping) else None
        row_bases = [row.get("evidence_basis") for row in rows if row.get("evidence_basis")]
        if any(_sampled_basis(candidate) for candidate in row_bases):
            basis = next(candidate for candidate in row_bases if _sampled_basis(candidate))
        elif basis is None and row_bases:
            basis = row_bases[0]
        if basis:
            axes.text(0.985, 0.965, f"Evidence: {_format_basis(basis)}", transform=axes.transAxes, ha="right", va="top", fontsize=7.5, bbox={"facecolor": "white", "alpha": 0.75, "edgecolor": "none", "pad": 3.0}, zorder=10)
        figure.tight_layout(rect=(0.0, 0.035, 1.0, 1.0))
        add_artifact_footer(figure, metadata=metadata, artifact_id="imaging_quality_gap_map")
        _save_quality(figure, destination, metadata=metadata, artifact_id="imaging_quality_gap_map", style_name=style_name)
        plt.close(figure)
    return destination


def _point_intervals(result: Mapping[str, Any]) -> tuple[list[Mapping[str, Any]], list[Mapping[str, Any]]]:
    payload: Mapping[str, Any] = result
    target = result.get("target")
    if isinstance(target, Mapping):
        nested = target.get("result")
        if isinstance(nested, Mapping):
            payload = nested
    qualifying = payload.get("qualifying_intervals", payload.get("qualifying", ()))
    unknown = payload.get("unknown_intervals", payload.get("unknown", ()))
    if not isinstance(qualifying, Sequence) or isinstance(qualifying, (str, bytes)):
        qualifying = ()
    if not isinstance(unknown, Sequence) or isinstance(unknown, (str, bytes)):
        unknown = ()
    return [row for row in qualifying if isinstance(row, Mapping)], [row for row in unknown if isinstance(row, Mapping)]


def _point_payload(result: Mapping[str, Any]) -> Mapping[str, Any]:
    target = result.get("target")
    if isinstance(target, Mapping) and isinstance(target.get("result"), Mapping):
        return target["result"]
    return result


def _point_longest_gap(payload: Mapping[str, Any]) -> Mapping[str, Any] | None:
    """Select the actual gap span from reducer witnesses or gap candidates."""

    for key in ("maximum_gap", "longest_verified_gap", "longest_gap"):
        value = payload.get(key)
        if isinstance(value, Mapping) and np.isfinite(_float(value.get("start_s"))) and np.isfinite(_float(value.get("end_s"))):
            return value
    candidates = payload.get("gaps")
    if isinstance(candidates, Sequence) and not isinstance(candidates, (str, bytes)):
        verified = [
            item
            for item in candidates
            if isinstance(item, Mapping)
            and str(item.get("disposition", "verified")).lower() == "verified"
            and np.isfinite(_float(item.get("duration_s")))
        ]
        if verified:
            return max(verified, key=lambda item: (_float(item.get("duration_s")), -_float(item.get("start_s"))))
    return None


def _point_collection_intervals(
    payload: Mapping[str, Any],
    qualifying: Sequence[Mapping[str, Any]],
) -> list[Mapping[str, Any]]:
    """Return qualifying collection spans, including reducer witnesses.

    Persisted interval products may expose ordinary ``qualifying_intervals``
    for a point query, while the durable reducer contract stores the two
    qualifying looks around each gap as ``gaps[*].before`` and
    ``gaps[*].after``.  Keep both forms visible in the timeline so a plot of
    a real product shows the observations that bound its reported gap.
    """

    rows = list(qualifying)
    candidates = payload.get("gaps")
    if not isinstance(candidates, Sequence) or isinstance(candidates, (str, bytes)):
        return rows
    seen = {
        (_float(row.get("start_s")), _float(row.get("end_s")))
        for row in rows
        if isinstance(row, Mapping)
    }
    for gap in candidates:
        if not isinstance(gap, Mapping):
            continue
        for key in ("before", "after"):
            witness = gap.get(key)
            if not isinstance(witness, Mapping):
                continue
            start, end = _float(witness.get("start_s")), _float(witness.get("end_s"))
            if not (np.isfinite(start) and np.isfinite(end) and end >= start):
                continue
            if (start, end) not in seen:
                rows.append(witness)
                seen.add((start, end))
    return rows


def write_quality_gap_point_plot(
    result: Mapping[str, Any],
    output_path: str | Path,
    *,
    title: str | None = None,
    scenario_name: str = "",
    style_name: str = "oel_light",
) -> Path:
    """Render qualifying intervals and unknown spans for one literal point."""

    qualifying, unknown = _point_intervals(result)
    payload = _point_payload(result)
    collection_intervals = _point_collection_intervals(payload, qualifying)
    if not qualifying and not unknown and not (
        isinstance(payload, Mapping)
        and _float(payload.get("start_s")) == _float(payload.get("end_s"))
    ):
        # An empty, complete result is still a meaningful point answer: it
        # means that no qualifying interval was established in the searched
        # window.  Keep that distinction visible instead of making a no-look
        # target impossible to render.
        if not isinstance(payload, Mapping) or not (
            np.isfinite(_float(payload.get("start_s")))
            and np.isfinite(_float(payload.get("end_s")))
            and _float(payload.get("end_s")) > _float(payload.get("start_s"))
        ):
            raise ValueError("Quality-gap point result contains no intervals or searched time window.")
    destination = Path(output_path).expanduser().resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    configure_headless_runtime()
    import matplotlib

    matplotlib.use("Agg", force=True)
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    metadata = _plot_metadata(result, artifact_id="imaging_quality_gap_point", scenario_name=scenario_name)
    figure, axes = plt.subplots(figsize=(10.5, 3.8))
    with oel_plot_context(style_name=style_name, metadata=metadata):
        for row in collection_intervals:
            start, end = _float(row.get("start_s")), _float(row.get("end_s"))
            if np.isfinite(start) and np.isfinite(end) and end >= start:
                axes.plot([start, end], [1.0, 1.0], color=role_color("desired"), linewidth=8, solid_capstyle="butt")
        for row in unknown:
            start, end = _float(row.get("start_s")), _float(row.get("end_s"))
            if np.isfinite(start) and np.isfinite(end) and end >= start:
                axes.axvspan(start, end, facecolor=role_color("warning"), alpha=0.16, hatch="///", edgecolor=role_color("warning"), linewidth=0.0)
        target = result.get("target")
        basis = target.get("evidence_basis") if isinstance(target, Mapping) else payload.get("evidence_basis")
        if basis is None and isinstance(payload.get("search"), Mapping):
            basis = payload["search"].get("evidence_basis")
        if basis:
            axes.text(
                0.02,
                0.96,
                _format_basis(basis).replace("_", " ").capitalize(),
                transform=axes.transAxes,
                ha="left",
                va="top",
                fontsize=8,
                bbox={"facecolor": "white", "alpha": 0.75, "edgecolor": "none", "pad": 3.0},
            )
        longest = _point_longest_gap(payload)
        if isinstance(longest, Mapping):
            start, end = _float(longest.get("start_s")), _float(longest.get("end_s"))
            if np.isfinite(start) and np.isfinite(end) and end >= start:
                axes.axvspan(start, end, facecolor="#7f1d1d", alpha=0.12, zorder=0)
                duration = _float(longest.get("duration_s", end - start))
                if np.isfinite(duration):
                    axes.text(
                        (start + end) / 2.0,
                        1.015,
                        f"Verified gap of {duration:g} s",
                        ha="center",
                        va="bottom",
                        fontsize=8,
                        color="#7f1d1d",
                        clip_on=False,
                    )
                for key, epoch, side, align in (
                    ("before", start, "end_witness", "left"),
                    ("after", end, "start_witness", "right"),
                ):
                    interval = longest.get(key)
                    if not isinstance(interval, Mapping):
                        continue
                    witness = interval.get(side) or {}
                    if not isinstance(witness, Mapping):
                        continue
                    if witness and interval:
                        axes.plot(epoch, 1.0, "|", markersize=12, color=role_color("desired"))
                        label = witness.get("acquisition_id")
                        if label:
                            axes.annotate(str(label), (epoch, 1.0), xytext=(0, -12),
                                          textcoords="offset points", ha=align, va="top", fontsize=8)
        axes.set_ylim(0.95, 1.06)
        axes.yaxis.set_visible(False)
        start_s = _float(payload.get("start_s"))
        end_s = _float(payload.get("end_s"))
        if np.isfinite(start_s) and np.isfinite(end_s) and end_s > start_s:
            # Keep short qualifying witness spans visible when they occur at
            # the searched-window boundaries (the durable fixture uses
            # 20-ms looks around a 30-s internal gap).
            pad = max((end_s - start_s) * 0.03, 0.05)
            axes.set_xlim(start_s - pad, end_s + pad)
        if not collection_intervals and not unknown:
            axes.text(
                0.5,
                0.5,
                "No qualifying interval established in the searched window",
                transform=axes.transAxes,
                ha="center",
                va="center",
                fontsize=9,
                color=role_color("coast"),
            )
        axes.set_xlabel("Elapsed time (s)")
        axes.set_title(title or "Quality-qualified imaging intervals")
        axes.grid(axis="x", alpha=0.25)
        axes.legend(handles=[Patch(facecolor=role_color("desired"), label="Qualifying"), Patch(facecolor=role_color("warning"), alpha=0.16, hatch="///", label="Unknown / incomplete")], loc="upper right", fontsize=8, framealpha=0.88)
        figure.tight_layout(rect=(0.0, 0.035, 1.0, 1.0))
        add_artifact_footer(figure, metadata=metadata, artifact_id="imaging_quality_gap_point")
        _save_quality(figure, destination, metadata=metadata, artifact_id="imaging_quality_gap_point", style_name=style_name)
        plt.close(figure)
    return destination


__all__ = ["write_quality_gap_map", "write_quality_gap_point_plot"]
