"""Plots for native constellation figure-of-merit products.

The optimizer owns the meaning and persistence of a fleet score.  This module
only turns a result returned by ``sim.imaging.constellation_optimization.query``
into an inspectable map or point timeline.  It deliberately accepts the small
row-oriented forms used by both the score API and its evidence packet, so a
plot never has to reconstruct a score from member products.
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from html import escape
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


def _number(value: Any, default: float = float("nan")) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError, OverflowError):
        return default
    return result if math.isfinite(result) else default


def _mapping(value: Any) -> Mapping[str, Any] | None:
    return value if isinstance(value, Mapping) else None


def _rows(result: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Extract map rows from a score or a query response."""

    candidates: list[Any] = []
    for key in ("cells", "cell_results", "targets"):
        value = result.get(key)
        if isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
            candidates = list(value)
            break
    if not candidates:
        for parent_key in ("map", "grid", "coverage", "score", "result"):
            parent = _mapping(result.get(parent_key))
            if parent is None:
                continue
            for key in ("cells", "cell_results", "targets"):
                value = parent.get(key)
                if isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
                    candidates = list(value)
                    break
            if candidates:
                break
    rows: list[dict[str, Any]] = []
    for index, candidate in enumerate(candidates):
        row = _mapping(candidate)
        if row is None:
            continue
        # A nested cell/result pair is common for exact point queries.
        nested = _mapping(row.get("cell")) or _mapping(row.get("target"))
        if nested is not None:
            merged = dict(nested)
            merged.update(row)
            row = merged
        item = dict(row)
        item.setdefault("cell_id", item.get("id", item.get("cell_index", index)))
        if item.get("latitude_deg") is None:
            item["latitude_deg"] = item.get("point_lat_deg", item.get("lat_deg"))
        if item.get("longitude_deg") is None:
            item["longitude_deg"] = item.get("point_lon_deg", item.get("lon_deg"))
        rows.append(item)
    return rows


def _grid_order(result: Mapping[str, Any]) -> int | None:
    for parent in (
        result,
        _mapping(result.get("score")),
        _mapping(result.get("grid")),
        _mapping(result.get("map")),
        _mapping(result.get("manifest")),
    ):
        if parent is None:
            continue
        for key in ("order", "nside_order", "grid_order"):
            value = parent.get(key)
            if value is None:
                continue
            try:
                integer = int(value)
            except (TypeError, ValueError, OverflowError):
                continue
            if integer == value and integer >= 0:
                return integer
        metadata = _mapping(parent.get("metadata"))
        if metadata is not None:
            nested = _grid_order(metadata)
            if nested is not None:
                return nested
        grid = _mapping(parent.get("grid"))
        if grid is not None:
            nested = _grid_order(grid)
            if nested is not None:
                return nested
    return None


def _metric_value(row: Mapping[str, Any], metric: str) -> float:
    aliases = {
        "service_fraction": ("service_fraction", "fraction", "coverage_fraction", "lower_fraction"),
        "lower_fraction": ("lower_fraction", "service_fraction", "fraction"),
        "upper_fraction": ("upper_fraction", "service_fraction", "fraction"),
        "gap_s": ("worst_gap_s", "maximum_gap_s", "longest_gap_s", "gap_s", "max_gap_s"),
    }
    for key in aliases.get(metric, (metric,)):
        value = _number(row.get(key))
        if math.isfinite(value):
            return value
    if metric in {"service_fraction", "lower_fraction"} and "lower_pass" in row:
        return 1.0 if bool(row.get("lower_pass")) else 0.0
    if metric == "upper_fraction" and "upper_pass" in row:
        return 1.0 if bool(row.get("upper_pass")) else 0.0
    if metric == "gap_s":
        maximum_gap = _mapping(row.get("maximum_gap"))
        if maximum_gap is not None:
            for key in ("duration_s", "maximum_gap_s", "longest_gap_s", "gap_s"):
                value = _number(maximum_gap.get(key))
                if math.isfinite(value):
                    return value
    score = _mapping(row.get("score"))
    if score is not None:
        return _metric_value(score, metric)
    return float("nan")


def _observed_side_bound(row: Mapping[str, Any], metric: str) -> bool:
    """Whether a numeric gap is an observed-run boundary, not a verified gap."""

    if metric != "gap_s":
        return False
    value = row.get("worst_gap_is_observed_side_bound")
    if isinstance(value, bool):
        return value
    maximum_gap = _mapping(row.get("maximum_gap"))
    if maximum_gap is not None:
        kind = str(maximum_gap.get("kind", "")).strip().lower().replace("-", "_")
        if kind in {"observed_side_bound", "observed_bound", "side_bound"}:
            return True
        if maximum_gap.get("unknown_intersects") is True:
            return True
    score = _mapping(row.get("score"))
    return _observed_side_bound(score, metric) if score is not None else False


def _metric_label(metric: str) -> str:
    return {
        "service_fraction": "Service fraction (0–1)",
        "lower_fraction": "Verified lower service fraction (0–1)",
        "upper_fraction": "Optimistic upper service fraction (0–1)",
        "gap_s": "Maximum gap (s)",
    }.get(metric, metric.replace("_", " ").title())


def _status(row: Mapping[str, Any]) -> str:
    text = (
        str(row.get("status", row.get("disposition", row.get("classification", "unresolved"))))
        .strip()
        .lower()
        .replace("-", "_")
    )
    if text in {"pass", "passed", "qualifying", "verified", "complete", "covered"}:
        return "pass"
    if text in {"fail", "failed", "nonqualifying", "no_opportunity", "uncovered"}:
        return "fail"
    if row.get("unknown") is True or row.get("unresolved") is True:
        return "unresolved"
    return "unresolved" if text in {"", "unknown", "partial", "incomplete"} else text


def _save(figure: Any, destination: Path, *, artifact_id: str, metadata: Mapping[str, Any], style_name: str) -> None:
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


def _integer_cell_id(value: Any) -> int | None:
    """Return a HEALPix-compatible integer id, or ``None`` for labels."""

    if value is None or isinstance(value, (bool, np.bool_)):
        return None
    try:
        integer = int(value)
    except (TypeError, ValueError, OverflowError):
        return None
    if isinstance(value, str):
        text = value.strip()
        if not text.lstrip("+-").isdigit():
            return None
    elif integer != value:
        return None
    return integer


def _raster_assignments(
    rows: Sequence[Mapping[str, Any]], order: int, width: int = 720, height: int = 360
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Assign display pixels with OEL's canonical HEALPix inverse."""

    from sim.analysis.healpix import wgs84_points_to_healpix_nested

    longitude = np.linspace(-180.0 + 180.0 / width, 180.0 - 180.0 / width, width)
    latitude = np.linspace(-90.0 + 90.0 / height, 90.0 - 90.0 / height, height)
    lon_grid, lat_grid = np.meshgrid(longitude, latitude)
    requested = np.asarray(wgs84_points_to_healpix_nested(order, lat_grid, lon_grid), dtype=np.int64)
    index: dict[int, int] = {}
    for position, row in enumerate(rows):
        cell = _integer_cell_id(row.get("cell_id"))
        if cell is None:
            continue
        index[cell] = position
    assigned = np.full(requested.shape, -1, dtype=np.int64)
    if index:
        selected = np.asarray(sorted(index), dtype=np.int64)
        positions = np.asarray([index[int(value)] for value in selected], dtype=np.int64)
        nearest = np.minimum(np.searchsorted(selected, requested), selected.size - 1)
        match = selected[nearest] == requested
        assigned[match] = positions[nearest[match]]
    return longitude, latitude, assigned


def write_constellation_fom_map(
    result: Mapping[str, Any],
    output_path: str | Path,
    *,
    metric: str = "service_fraction",
    title: str | None = None,
    scenario_name: str = "",
    style_name: str = "oel_light",
    draw_earth_map: bool = True,
) -> Path:
    """Render the per-cell fleet figure-of-merit map.

    Finite values remain on the numeric color scale even when their evidence
    is bounded by an observed run edge.  Those cells receive a plus marker so
    the map preserves both the reported value and the scorer's distinction
    between verified evidence and an observed-side bound.  Missing values and
    unresolved values without a numeric witness receive an explicit x marker.
    """

    rows = _rows(result)
    if not rows:
        raise ValueError("Constellation FOM map requires at least one cell row.")
    destination = Path(output_path).expanduser().resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    configure_headless_runtime()
    import matplotlib

    matplotlib.use("Agg", force=True)
    import matplotlib.pyplot as plt
    from matplotlib.colors import Normalize
    from matplotlib.lines import Line2D

    figure, axes, projected = _setup_ground_track_axes(
        title=title or f"Constellation {_metric_label(metric)}", draw_earth_map=draw_earth_map
    )
    metadata = artifact_metadata(scenario_name=scenario_name, artifact_id="constellation_fom_map")
    with oel_plot_context(style_name=style_name, metadata=metadata):
        transform = None
        if projected:
            from cartopy.crs import PlateCarree

            transform = PlateCarree()
        coordinate_kwargs = {} if transform is None else {"transform": transform}
        values = np.asarray([_metric_value(row, metric) for row in rows], dtype=float)
        statuses = np.asarray([_status(row) for row in rows], dtype=object)
        valid = np.isfinite(values)
        observed_bounds = np.asarray([_observed_side_bound(row, metric) for row in rows], dtype=bool)
        unknown_numeric = valid & (statuses == "unresolved") & ~observed_bounds
        missing = ~valid
        order = _grid_order(result)
        if order is not None and all(_integer_cell_id(row.get("cell_id")) is not None for row in rows):
            _, _, assigned = _raster_assignments(rows, order)
            raster = np.full(assigned.shape, np.nan, dtype=float)
            good = (assigned >= 0) & valid[np.maximum(assigned, 0)]
            raster[good] = values[assigned[good]]
            if np.any(np.isfinite(raster)):
                finite = raster[np.isfinite(raster)]
                lo, hi = float(np.min(finite)), float(np.max(finite))
                constant = lo == hi
                if lo == hi:
                    span = max(1.0, abs(lo) * 0.01)
                    lo, hi = lo - span, hi + span
                image = axes.imshow(
                    np.ma.masked_invalid(raster),
                    extent=(-180, 180, -90, 90),
                    origin="lower",
                    interpolation="nearest",
                    aspect="auto",
                    cmap="viridis",
                    norm=Normalize(lo, hi),
                    alpha=0.88,
                    zorder=3,
                    **coordinate_kwargs,
                )
                colorbar = figure.colorbar(image, ax=axes, pad=0.02, fraction=0.04, label=_metric_label(metric))
                # The plot-quality formatter otherwise treats the colorbar as
                # a second data axis and replaces its deliberate constant
                # value tick with a generic locator.
                colorbar.ax._oel_categorical_y = True
                if constant:
                    colorbar.set_ticks([float(np.mean(finite))])
        else:
            if np.any(valid):
                scatter = axes.scatter(
                    [_number(row.get("longitude_deg")) for row, good in zip(rows, valid) if good],
                    [_number(row.get("latitude_deg")) for row, good in zip(rows, valid) if good],
                    c=values[valid],
                    cmap="viridis",
                    s=24,
                    edgecolors="black",
                    linewidths=0.25,
                    zorder=4,
                    **coordinate_kwargs,
                )
                finite = values[valid]
                colorbar = figure.colorbar(scatter, ax=axes, pad=0.02, fraction=0.04, label=_metric_label(metric))
                colorbar.ax._oel_categorical_y = True
                if np.min(finite) == np.max(finite):
                    colorbar.set_ticks([float(finite[0])])

        def _points(mask: np.ndarray) -> tuple[list[float], list[float]]:
            coordinates = [
                (_number(row.get("longitude_deg")), _number(row.get("latitude_deg")))
                for row, selected in zip(rows, mask)
                if selected
            ]
            finite_coordinates = [(lon, lat) for lon, lat in coordinates if math.isfinite(lon) and math.isfinite(lat)]
            return [lon for lon, _ in finite_coordinates], [lat for _, lat in finite_coordinates]

        observed_lon, observed_lat = _points(observed_bounds & valid)
        if observed_lon:
            axes.scatter(
                observed_lon,
                observed_lat,
                marker="+",
                color=role_color("warning"),
                s=34,
                linewidths=1.1,
                zorder=6,
                **coordinate_kwargs,
            )
        unknown_lon, unknown_lat = _points(unknown_numeric)
        if unknown_lon:
            axes.scatter(
                unknown_lon,
                unknown_lat,
                marker="x",
                color=role_color("warning"),
                s=28,
                linewidths=1.0,
                zorder=6,
                **coordinate_kwargs,
            )
        missing_lon, missing_lat = _points(missing)
        if missing_lon:
            axes.scatter(
                missing_lon,
                missing_lat,
                marker="x",
                color=role_color("warning"),
                s=28,
                linewidths=1.0,
                zorder=6,
                **coordinate_kwargs,
            )
        observed_count = int(np.sum(valid & observed_bounds))
        unknown_count = int(np.sum(unknown_numeric))
        missing_count = int(np.sum(missing))
        legend_handles = []
        if observed_count:
            legend_handles.append(
                Line2D(
                    [],
                    [],
                    marker="+",
                    linestyle="",
                    color=role_color("warning"),
                    label=f"Observed-side bound, not verified ({observed_count})",
                )
            )
        legend_handles.append(
            Line2D(
                [],
                [],
                marker="x",
                linestyle="",
                color=role_color("warning"),
                label=f"Missing / unknown ({unknown_count + missing_count})",
            )
        )
        axes.legend(handles=legend_handles, loc="lower left", fontsize=8, framealpha=0.88)
        track = _mapping(result.get("ground_track"))
        if track is not None:
            track_lon = track.get("longitude_deg", track.get("longitudes_deg", ()))
            track_lat = track.get("latitude_deg", track.get("latitudes_deg", ()))
            if (
                isinstance(track_lon, Sequence)
                and isinstance(track_lat, Sequence)
                and len(track_lon) == len(track_lat)
                and len(track_lon) > 1
            ):
                split_lon, split_lat = split_ground_track_dateline(
                    lon_deg=np.asarray(track_lon, dtype=float), lat_deg=np.asarray(track_lat, dtype=float)
                )
                axes.plot(
                    split_lon,
                    split_lat,
                    color=role_color("actual"),
                    linewidth=0.7,
                    alpha=0.65,
                    zorder=5,
                    label="Ground track",
                    **coordinate_kwargs,
                )
        figure.tight_layout(rect=(0.0, 0.035, 1.0, 1.0))
        add_artifact_footer(figure, metadata=metadata, artifact_id="constellation_fom_map")
        _save(figure, destination, artifact_id="constellation_fom_map", metadata=metadata, style_name=style_name)
        plt.close(figure)
    return destination


def _point_payload(result: Mapping[str, Any]) -> Mapping[str, Any]:
    outer = dict(result)
    for key in ("cell", "target", "point", "cell_result"):
        nested = _mapping(result.get(key))
        if nested is not None:
            outer.update(nested)
            result = outer
    nested = _mapping(result.get("result"))
    return nested if nested is not None else result


def _spans(payload: Mapping[str, Any], key: str) -> list[Mapping[str, Any]]:
    values = payload.get(key, ())
    return (
        [value for value in values if isinstance(value, Mapping)]
        if isinstance(values, Sequence) and not isinstance(values, (str, bytes))
        else []
    )


def write_constellation_cell_plot(
    result: Mapping[str, Any],
    output_path: str | Path,
    *,
    title: str | None = None,
    scenario_name: str = "",
    style_name: str = "oel_light",
) -> Path:
    """Render one cell's qualifying spans, unknown spans, and limiting gap."""

    payload = _point_payload(result)
    qualifying = (
        _spans(payload, "qualifying")
        + _spans(payload, "qualifying_intervals")
        + _spans(payload, "qualified")
        + _spans(payload, "qualified_witnesses")
    )
    unknown = _spans(payload, "unknown") + _spans(payload, "unknown_intervals") + _spans(payload, "unknown_witnesses")
    gaps = _spans(payload, "gaps")
    if not gaps:
        for key in ("limiting_gap", "maximum_gap", "longest_gap"):
            gap = _mapping(payload.get(key))
            if gap is not None:
                gaps = [gap]
                break
    if not gaps:
        worst = _number(payload.get("worst_gap_s"))
        run_start = _number(payload.get("run_start_s"), 0.0)
        run_end = _number(payload.get("run_end_s"), run_start + max(worst, 0.0))
        if math.isfinite(worst) and worst >= 0.0 and math.isfinite(run_start) and math.isfinite(run_end):
            gaps = [
                {
                    "start_s": run_start,
                    "end_s": run_end,
                    "duration_s": worst,
                    "evidence": {"kind": "observed_side_bound", "cell_id": payload.get("cell_id", payload.get("id"))},
                }
            ]
    rows = qualifying + unknown + gaps
    if not rows:
        raise ValueError("Constellation cell plot requires interval or gap evidence.")
    starts = [_number(row.get("start_s")) for row in rows]
    ends = [_number(row.get("end_s", row.get("time_s"))) for row in rows]
    starts = [value for value in starts if math.isfinite(value)]
    ends = [value for value in ends if math.isfinite(value)]
    if not starts or not ends:
        raise ValueError("Constellation cell evidence has no finite times.")
    destination = Path(output_path).expanduser().resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    configure_headless_runtime()
    import matplotlib

    matplotlib.use("Agg", force=True)
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    figure, axes = plt.subplots(figsize=(10.5, 3.8))
    metadata = artifact_metadata(scenario_name=scenario_name, artifact_id="constellation_cell_timeline")
    with oel_plot_context(style_name=style_name, metadata=metadata):
        for row in qualifying:
            start, end = _number(row.get("start_s")), _number(row.get("end_s"), _number(row.get("start_s")))
            if math.isfinite(start) and math.isfinite(end) and end >= start:
                axes.plot([start, end], [1, 1], color=role_color("desired"), linewidth=8, solid_capstyle="butt")
        for row in unknown:
            start, end = _number(row.get("start_s")), _number(row.get("end_s"), _number(row.get("start_s")))
            if math.isfinite(start) and math.isfinite(end) and end >= start:
                axes.plot(
                    [start, end],
                    [0.5, 0.5],
                    color=role_color("warning"),
                    linewidth=8,
                    alpha=0.42,
                    solid_capstyle="butt",
                )
        for row in gaps:
            start, end = _number(row.get("start_s")), _number(row.get("end_s"))
            if math.isfinite(start) and math.isfinite(end) and end >= start:
                axes.plot([start, end], [0, 0], color=role_color("warning"), linewidth=8, solid_capstyle="butt")
                axes.axvline(start, color=role_color("warning"), linewidth=0.8, alpha=0.7)
                axes.axvline(end, color=role_color("warning"), linewidth=0.8, alpha=0.7)
        axes.set_xlim(min(starts), max(ends) if max(ends) > min(starts) else min(starts) + 1.0)
        axes.set_ylim(-0.6, 1.45)
        axes.set_yticks([0, 0.5, 1], ["Limiting gap", "Unknown", "Qualifying"])
        axes.set_xlabel("Elapsed time (s)")
        axes.set_title(title or "Constellation cell evidence")
        axes.legend(
            handles=[
                Patch(facecolor=role_color("desired"), label="Qualifying"),
                Patch(facecolor=role_color("warning"), alpha=0.42, label="Unknown / incomplete"),
                Patch(facecolor=role_color("warning"), label="Limiting gap"),
            ],
            loc="upper right",
            fontsize=8,
            framealpha=0.88,
        )
        figure.tight_layout(rect=(0.0, 0.035, 1.0, 1.0))
        add_artifact_footer(figure, metadata=metadata, artifact_id="constellation_cell_timeline")
        _save(figure, destination, artifact_id="constellation_cell_timeline", metadata=metadata, style_name=style_name)
        plt.close(figure)
    return destination


def plot_constellation_output(
    output_dir: str | Path,
    output_path: str | Path,
    *,
    candidate_id: str | None = None,
    cell_id: str | int | None = None,
    latitude_deg: float | None = None,
    longitude_deg: float | None = None,
    metric: str = "service_fraction",
    style_name: str = "oel_light",
) -> Path:
    """Query a completed optimizer output and render its map or point view."""

    from sim.imaging.constellation_optimization import query

    response = query(
        output_dir, candidate_id=candidate_id, cell_id=cell_id, latitude_deg=latitude_deg, longitude_deg=longitude_deg
    )
    if cell_id is not None or latitude_deg is not None or longitude_deg is not None:
        return write_constellation_cell_plot(response, output_path, style_name=style_name)
    return write_constellation_fom_map(response, output_path, metric=metric, style_name=style_name)


def write_constellation_evidence_html(
    result: Mapping[str, Any],
    output_path: str | Path,
    *,
    title: str = "Constellation figure-of-merit evidence",
) -> Path:
    """Write a self-contained offline cell-and-witness inspector."""

    rows = _rows(result)
    if not rows:
        raise ValueError("Constellation evidence inspector requires cell rows.")
    destination = Path(output_path).expanduser().resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    record = {str(row.get("cell_id", row.get("id", index))): dict(row) for index, row in enumerate(rows)}
    buttons = []
    markers = []
    for cell_id, row in record.items():
        status = escape(str(row.get("status", "unresolved")))
        limiting = " · limiting" if row.get("maximum_gap") or row.get("limiting_witnesses") else ""
        label = escape(f"cell {cell_id} · {status}{limiting}")
        buttons.append(f'<button class="cell" data-cell="{escape(cell_id, quote=True)}">{label}</button>')
        latitude = _number(row.get("latitude_deg", row.get("lat_deg")))
        longitude = _number(row.get("longitude_deg", row.get("lon_deg")))
        if math.isfinite(latitude) and math.isfinite(longitude):
            x = max(0.0, min(720.0, (longitude + 180.0) * 2.0))
            y = max(0.0, min(360.0, (90.0 - latitude) * 2.0))
            fill = {"pass": "#047857", "fail": "#dc2626"}.get(str(row.get("status", "")).lower(), "#d97706")
            markers.append(
                f'<circle class="marker" data-cell="{escape(cell_id, quote=True)}" '
                f'cx="{x:.3f}" cy="{y:.3f}" r="3" fill="{fill}" />'
            )
    payload = json.dumps(record, sort_keys=True, allow_nan=False).replace("<", "\\u003c")
    candidate_id = escape(str(result.get("candidate_id", "")))
    html = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>{escape(title)}</title>
<body><h1>{escape(title)}</h1><small>Candidate {candidate_id or "recommended"} · offline evidence view</small>
<style>body{{font:14px system-ui,sans-serif;margin:2rem;color:#172033;background:#f8fafc}}main{{display:grid;grid-template-columns:minmax(14rem,22rem) minmax(22rem,1fr);gap:1rem}}aside,section{{background:white;border:1px solid #cbd5e1;border-radius:.5rem;padding:1rem}}button{{display:block;width:100%;text-align:left;border:1px solid #cbd5e1;background:#fff;border-radius:.25rem;padding:.45rem;margin:.25rem 0;cursor:pointer}}button:hover,button.selected{{background:#e0f2fe;border-color:#0369a1}}.map{{display:block;width:100%;height:auto;background:#eef2ff;border:1px solid #94a3b8;border-radius:.25rem;margin-bottom:1rem}}.grid{{stroke:#cbd5e1;stroke-width:.5}}.marker{{cursor:pointer;stroke:#172033;stroke-width:.5}}.marker:hover,.marker.selected{{stroke:#0f172a;stroke-width:2}}pre{{white-space:pre-wrap;overflow:auto;max-height:55vh}}small{{color:#475569}}</style></head>
<main><aside><h2>Cells</h2>{"".join(buttons)}</aside><section><h2 id="heading">Select a cell</h2><svg class="map" viewBox="0 0 720 360" role="img" aria-label="Clickable cell figure-of-merit map"><rect width="720" height="360" fill="#eef2ff"/><path class="grid" d="M0 90H720M0 180H720M0 270H720M180 0V360M360 0V360M540 0V360"/>{"".join(markers)}</svg><pre id="detail">Click a map cell or list item to inspect its limiting and qualifying witnesses.</pre></section></main>
<script>const cells={payload};const detail=document.getElementById('detail');const heading=document.getElementById('heading');document.querySelectorAll('[data-cell]').forEach(item=>item.addEventListener('click',()=>{{document.querySelectorAll('[data-cell]').forEach(other=>other.classList.remove('selected'));document.querySelectorAll('[data-cell="'+item.dataset.cell+'"]').forEach(other=>other.classList.add('selected'));const id=item.dataset.cell;heading.textContent='Cell '+id+' evidence';detail.textContent=JSON.stringify(cells[id],null,2);}}));</script>
</body></html>
"""
    destination.write_text(html, encoding="utf-8")
    return destination


write_constellation_map_inspector = write_constellation_evidence_html
write_fleet_fom_map = write_constellation_fom_map
write_fleet_cell_plot = write_constellation_cell_plot


__all__ = [
    "plot_constellation_output",
    "write_constellation_cell_plot",
    "write_constellation_fom_map",
    "write_fleet_cell_plot",
    "write_fleet_fom_map",
    "write_constellation_evidence_html",
    "write_constellation_map_inspector",
]
