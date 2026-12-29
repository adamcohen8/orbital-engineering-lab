"""Focused renderers for spacecraft-resource review evidence.

The review plotting façade owns query validation and artifact persistence.  This
module owns the thermal-specific presentation details so that the façade does
not become a second thermal-model implementation.  Every mark is derived from
retained review rows or an explicitly supplied, synthetic face-layout fixture.
"""

from __future__ import annotations

import json
from bisect import bisect_left
from pathlib import Path
from typing import Any, Mapping

import numpy as np

from sim.plotting.static_layout import layout_static_panels


def _finite_float(value: Any) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return number if np.isfinite(number) else None


def _ordered_unique(values: Any) -> list[str]:
    seen: set[str] = set()
    result: list[str] = []
    for value in values:
        text = str(value)
        if text in seen:
            continue
        seen.add(text)
        result.append(text)
    return result


def _row_kind(row: Mapping[str, Any], fallback: str = "") -> str:
    return str(row.get("row_kind") or fallback).strip().lower()


def _safe_text(value: Any, default: str = "") -> str:
    text = str(value or "").strip()
    return text if text else default


def _surface_faces(payload: Any) -> dict[str, dict[str, Any]]:
    """Normalize a public face-layout payload into finite 2-D polygons."""

    if isinstance(payload, Mapping) and "faces" in payload:
        payload = payload.get("faces")
    if not isinstance(payload, (list, tuple)):
        raise ValueError("A thermal surface mesh fixture must contain a faces list.")
    result: dict[str, dict[str, Any]] = {}
    for index, raw in enumerate(payload):
        if not isinstance(raw, Mapping):
            raise ValueError(f"Thermal surface mesh face {index} must be an object.")
        face_id = _safe_text(raw.get("face_id"))
        if not face_id or face_id in result:
            raise ValueError(f"Thermal surface mesh face {index} must have a unique face_id.")
        vertices = raw.get("vertices_m", raw.get("vertices"))
        if not isinstance(vertices, (list, tuple)) or len(vertices) < 3:
            raise ValueError(f"Thermal surface mesh face {face_id!r} needs at least three vertices.")
        points: list[tuple[float, float]] = []
        for point_index, point in enumerate(vertices):
            if not isinstance(point, (list, tuple)) or len(point) < 2:
                raise ValueError(f"Thermal surface mesh face {face_id!r} vertex {point_index} is invalid.")
            x_value = _finite_float(point[0])
            y_value = _finite_float(point[1])
            if x_value is None or y_value is None:
                raise ValueError(f"Thermal surface mesh face {face_id!r} has a non-finite vertex.")
            points.append((x_value, y_value))
        result[face_id] = {
            "vertices": points,
            "node_id": _safe_text(raw.get("node_id")),
            "label": _safe_text(raw.get("label"), face_id),
        }
    return result


def load_surface_mesh_fixture(path: str | Path) -> dict[str, dict[str, Any]]:
    """Load an explicit JSON face-to-node layout used by the surface plot.

    The fixture supplies presentation geometry only.  It never supplies a
    temperature and therefore cannot turn a face heat-loading plot into a
    resolved surface-temperature result.
    """

    fixture_path = Path(path)
    try:
        payload = json.loads(fixture_path.read_text(encoding="utf-8"))
    except OSError as exc:
        raise ValueError(f"Unable to read thermal surface mesh fixture {fixture_path}: {exc}") from exc
    except json.JSONDecodeError as exc:
        raise ValueError(f"Thermal surface mesh fixture {fixture_path} is not valid JSON: {exc}") from exc
    return _surface_faces(payload)


def _surface_geometry(spec: Any, result: Any) -> dict[str, dict[str, Any]]:
    extra = dict(getattr(spec, "extra", {}) or {})
    supplied = extra.get("surface_mesh")
    path = extra.get("surface_mesh_path")
    if path:
        return load_surface_mesh_fixture(path)
    if supplied is not None:
        if isinstance(supplied, (str, Path)):
            return load_surface_mesh_fixture(supplied)
        return _surface_faces(supplied)
    # A custom query can carry geometry directly.  This is intentionally
    # explicit: no geometry is inferred from face area or identifier text.
    geometry: dict[str, dict[str, Any]] = {}
    if "vertices_json" in getattr(result, "columns", ()):
        for row in getattr(result, "rows", ()):
            face_id = _safe_text(row.get("face_id"))
            if not face_id or face_id in geometry:
                continue
            raw_vertices = row.get("vertices_json")
            try:
                vertices = json.loads(raw_vertices) if isinstance(raw_vertices, str) else raw_vertices
            except json.JSONDecodeError:
                continue
            if not isinstance(vertices, (list, tuple)):
                continue
            try:
                normalized = _surface_faces([{"face_id": face_id, "vertices": vertices, "node_id": row.get("node_id")}])
            except ValueError:
                continue
            geometry.update(normalized)
    return geometry


def draw_thermal_network(plt: Any, result: Any, spec: Any) -> Any:
    """Draw bulk thermal nodes and recorded signed conductive link flows."""

    required = {"node_id", "temperature_k"}
    missing = sorted(required - set(result.columns))
    if missing:
        raise ValueError("The thermal-network renderer requires query columns: " + ", ".join(missing))
    node_rows = [
        row for row in result.rows
        if _safe_text(row.get("node_id"))
        and _finite_float(row.get("temperature_k")) is not None
    ]
    if not node_rows:
        raise ValueError("The thermal-network renderer requires at least one finite node temperature.")
    node_ids = _ordered_unique(row.get("node_id") for row in node_rows)
    values: dict[str, list[float]] = {node: [] for node in node_ids}
    for row in node_rows:
        value = _finite_float(row.get("temperature_k"))
        if value is not None:
            values[str(row["node_id"])].append(value)
    means = np.asarray([float(np.mean(values[node])) for node in node_ids], dtype=float)

    links: dict[tuple[str, str, str], dict[str, Any]] = {}
    for row in result.rows:
        source = _safe_text(row.get("source_node_id"))
        target = _safe_text(row.get("target_node_id"))
        if not source or not target or source not in node_ids or target not in node_ids:
            continue
        link_id = _safe_text(row.get("link_id"), f"{source}→{target}")
        key = (source, target, link_id)
        flow = _finite_float(row.get("conductive_heat_w", row.get("conducted_heat_w")))
        if flow is None:
            flow = _finite_float(row.get("heat_w"))
        if key not in links or flow is not None:
            links[key] = {"source": source, "target": target, "link_id": link_id, "flow": flow}

    # A compact deterministic layered layout keeps arrow direction readable
    # without pretending that review evidence includes physical coordinates.
    positions: dict[str, int] = {node: 0 for node in node_ids}
    for _ in range(max(1, len(node_ids))):
        changed = False
        for link in links.values():
            source = link["source"]
            target = link["target"]
            if source == target:
                continue
            candidate = min(len(node_ids) - 1, positions[source] + 1)
            if candidate > positions[target]:
                positions[target] = candidate
                changed = True
        if not changed:
            break
    max_level = max(positions.values(), default=0)
    y_positions = {node: float(len(node_ids) - index - 1) for index, node in enumerate(node_ids)}
    x_positions = {node: float(positions[node]) for node in node_ids}

    fig, ax = plt.subplots(figsize=(10.5, max(4.8, 0.62 * len(node_ids) + 1.9)))
    cmap = plt.get_cmap("inferno")
    lower = float(np.min(means))
    upper = float(np.max(means))
    if np.isclose(lower, upper):
        upper = lower + 1.0
    colors = cmap((means - lower) / (upper - lower))

    if links:
        from matplotlib.patches import FancyArrowPatch

        finite_flows = [abs(float(link["flow"])) for link in links.values() if link["flow"] is not None]
        max_flow = max(finite_flows, default=1.0)
        for link_index, link in enumerate(links.values()):
            source = link["source"]
            target = link["target"]
            flow = link["flow"]
            color = "#38BDF8" if flow is None or flow >= 0.0 else "#F97316"
            # A link can be in equilibrium or have topology only. Neither
            # supplies a direction of transfer, even in an all-zero network.
            directed = flow is not None and flow != 0.0
            width = 1.25 + 2.75 * abs(float(flow)) / max_flow if directed else 1.25
            arrow_source, arrow_target = source, target
            if flow is not None and flow < 0.0:
                arrow_source, arrow_target = target, source
            same_level = np.isclose(x_positions[arrow_source], x_positions[arrow_target])
            rad = 0.18 if same_level else 0.0
            if same_level and link_index % 2:
                rad = -rad
            ax.add_patch(
                FancyArrowPatch(
                    (x_positions[arrow_source], y_positions[arrow_source]),
                    (x_positions[arrow_target], y_positions[arrow_target]),
                    arrowstyle="-|>" if directed else "-",
                    mutation_scale=14,
                    linewidth=width,
                    color=color,
                    alpha=0.82,
                    connectionstyle=f"arc3,rad={rad}",
                    shrinkA=22,
                    shrinkB=22,
                    zorder=1,
                )
            )
            if flow is not None:
                midpoint_x = (x_positions[source] + x_positions[target]) / 2.0
                midpoint_y = (y_positions[source] + y_positions[target]) / 2.0
                ax.text(
                    midpoint_x,
                    midpoint_y + (0.12 if link_index % 2 else -0.12),
                    f"{flow:.3g} W",
                    ha="center",
                    va="center",
                    fontsize=7,
                    color=color,
                    bbox={"facecolor": "#111827", "alpha": 0.78, "edgecolor": "none", "pad": 1.5},
                    zorder=4,
                )

    ax.scatter(
        [x_positions[node] for node in node_ids],
        [y_positions[node] for node in node_ids],
        s=720,
        c=colors,
        edgecolors="#F8FAFC",
        linewidths=1.0,
        zorder=3,
    )
    for node, value in zip(node_ids, means, strict=True):
        ax.text(
            x_positions[node],
            y_positions[node],
            f"{value:.4g} K",
            ha="center",
            va="center",
            fontsize=8,
            color="#111827",
            zorder=4,
        )
    ax.set_xlim(-0.65, max(0.65, float(max_level) + 0.65))
    ax.set_ylim(-1.0, max(0.0, len(node_ids) - 1) + 1.0)
    ax.set_yticks([y_positions[node] for node in node_ids], node_ids)
    ax._oel_categorical_y = True
    ax.set_ylabel("Thermal node")
    if max_level:
        ax.set_xlabel("Recorded network level (layout only)")
        ax.set_xticks(range(max_level + 1), [f"Level {index}" for index in range(max_level + 1)])
    else:
        ax.set_xticks([])
        ax.xaxis.set_visible(False)
    ax.set_title(getattr(spec, "title", "") or "Thermal network state")
    subtitle = getattr(spec, "subtitle", "") or (
        "Signed conductive heat flows; arrow direction follows the recorded sign"
        if links else "Bulk-node temperatures; no link-flow records were retained"
    )
    fig.suptitle(subtitle, fontsize=9)
    ax.grid(False)
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(vmin=lower, vmax=upper))
    sm.set_array(means)
    fig.colorbar(sm, ax=ax, label="Mean bulk temperature (K)", pad=0.08, fraction=0.05)
    layout_static_panels(fig, right=0.91)
    return fig


def draw_thermal_surface(plt: Any, result: Any, spec: Any) -> Any:
    """Render face loading, mapping faces only through explicit geometry."""

    required = {"face_id", "applied_flux_w_m2", "area_m2"}
    missing = sorted(required - set(result.columns))
    if missing:
        raise ValueError("The thermal-surface renderer requires query columns: " + ", ".join(missing))
    rows = [
        row for row in result.rows
        if _finite_float(row.get("applied_flux_w_m2")) is not None
        and _finite_float(row.get("area_m2")) is not None
    ]
    if not rows:
        raise ValueError("The thermal-surface renderer requires finite face loading evidence.")
    final: dict[str, dict[str, Any]] = {}
    for row in rows:
        final[str(row.get("face_id"))] = row
    faces = list(final)
    values = np.asarray([float(final[name]["applied_flux_w_m2"]) for name in faces], dtype=float)
    # A single color scale must have a single physical unit. When some
    # temperatures are unavailable use the recorded flux for every face.
    has_temperature = "temperature_k" in result.columns and all(
        _finite_float(row.get("temperature_k")) is not None for row in final.values()
    )
    color_values = np.asarray([final[name]["temperature_k"] for name in faces], dtype=float) if has_temperature else values
    cmap = plt.get_cmap("inferno")
    low = float(np.min(color_values))
    high = float(np.max(color_values))
    if np.isclose(low, high):
        high = low + 1.0
    norm = plt.Normalize(vmin=low, vmax=high)
    geometry = _surface_geometry(spec, result)
    mapped = [face for face in faces if face in geometry]
    if mapped:
        from matplotlib.patches import Polygon

        fig, ax = plt.subplots(figsize=(10.0, 6.3))
        for index, face in enumerate(faces):
            if face not in geometry:
                continue
            patch = Polygon(
                geometry[face]["vertices"],
                closed=True,
                facecolor=cmap(norm(color_values[index])),
                edgecolor="#CBD5E1",
                linewidth=1.0,
                alpha=0.9,
                zorder=2,
            )
            ax.add_patch(patch)
            vertices = np.asarray(geometry[face]["vertices"], dtype=float)
            centroid = np.mean(vertices, axis=0)
            node_id = _safe_text(geometry[face].get("node_id"))
            label = face if not node_id else f"{face}\n{node_id}"
            ax.text(float(centroid[0]), float(centroid[1]), label, ha="center", va="center", fontsize=8, zorder=3)
        if len(mapped) != len(faces):
            missing_faces = ", ".join(face for face in faces if face not in geometry)
            ax.text(
                0.01,
                0.02,
                f"Unmapped recorded faces: {missing_faces}",
                transform=ax.transAxes,
                ha="left",
                va="bottom",
                fontsize=8,
                color="#CBD5E1",
            )
        ax.autoscale_view()
        ax.set_aspect("equal", adjustable="box")
        ax.set_xlabel("Illustrative body-frame x (m)")
        ax.set_ylabel("Illustrative body-frame y (m)")
        ax.set_title(getattr(spec, "title", "") or "Thermal surface loading")
        if has_temperature:
            subtitle = getattr(spec, "subtitle", "") or "Explicit face-to-node mesh mapping; color = recorded face temperature"
            color_label = "Face temperature (K)"
        else:
            subtitle = getattr(spec, "subtitle", "") or "Explicit synthetic face-to-node mesh mapping; color = recorded applied flux"
            color_label = "Applied heat flux (W/m²)"
        fig.suptitle(subtitle, fontsize=9)
        sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
        sm.set_array(color_values)
        fig.colorbar(sm, ax=ax, label=color_label, pad=0.03)
        ax.grid(True, alpha=0.25)
        layout_static_panels(fig, right=0.91)
        return fig

    # Without an explicit mapping preserve the useful face-level loading view,
    # while making the absence of geometry visible in the subtitle.
    fig, ax = plt.subplots(figsize=(10.0, 5.5))
    x_positions = np.arange(len(faces), dtype=float)
    widths = np.asarray([max(0.28, min(0.9, np.sqrt(float(final[name]["area_m2"])))) for name in faces])
    ax.bar(x_positions, values, width=widths, color=cmap(norm(color_values)), edgecolor="#F8FAFC", linewidth=0.7)
    ax.set_xticks(x_positions, faces)
    ax._oel_categorical_x = True
    ax.tick_params(axis="x", labelrotation=35)
    ax.set_xlabel("Thermal face")
    ax.set_ylabel(getattr(spec, "y_label", "") or "Applied heat flux (W/m²)")
    ax.set_title(getattr(spec, "title", "") or "Thermal surface loading")
    if has_temperature:
        subtitle = getattr(spec, "subtitle", "") or "Face loading colored by recorded face temperature; geometry not supplied"
        color_label = "Face temperature (K)"
    else:
        subtitle = getattr(spec, "subtitle", "") or "No resolved surface temperature map is available. Colors show applied flux."
        color_label = "Applied heat flux (W/m²)"
    fig.suptitle(subtitle, fontsize=9)
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
    sm.set_array(color_values)
    fig.colorbar(sm, ax=ax, label=color_label, pad=0.03)
    ax.grid(True, axis="y", alpha=0.3)
    layout_static_panels(fig, right=0.91)
    return fig


def _nearest_temperature(histories: Mapping[str, list[tuple[float, float]]], component: str, time_s: float) -> float | None:
    values = histories.get(component) or []
    if not values:
        return None
    # The renderer stably sorts finite samples by time. The first sample
    # on the right wins only if strictly nearer than every earlier sample.
    right = bisect_left(values, (time_s,))
    if right == 0:
        return values[0][1]
    left = right - 1
    distance = abs(values[left][0] - time_s)
    if right < len(values) and abs(values[right][0] - time_s) < distance:
        return values[right][1]

    # Distances decrease toward the query on the left. Find the first
    # minimum, including duplicates and ties from rounded subtraction.
    lo = 0
    while lo < left:
        mid = (lo + left) // 2
        if abs(values[mid][0] - time_s) > distance:
            lo = mid + 1
        else:
            left = mid
    return values[lo][1]


def draw_thermal_temperature_activity(plt: Any, result: Any, spec: Any) -> Any:
    """Draw node temperature histories with retained control evidence overlays."""

    required = {"node_id", "temperature_k", "time_s"}
    missing = sorted(required - set(result.columns))
    if missing:
        raise ValueError("The thermal-temperature renderer requires query columns: " + ", ".join(missing))
    node_rows = [
        row for row in result.rows
        if _safe_text(row.get("node_id")) and _finite_float(row.get("temperature_k")) is not None
    ]
    if not node_rows:
        raise ValueError("The thermal-temperature renderer requires finite node temperature evidence.")
    histories: dict[str, list[tuple[float, float]]] = {}
    for row in node_rows:
        time_s = _finite_float(row.get("time_s"))
        temperature = _finite_float(row.get("temperature_k"))
        if time_s is not None and temperature is not None:
            histories.setdefault(str(row["node_id"]), []).append((time_s, temperature))
    for rows in histories.values():
        rows.sort(key=lambda item: item[0])

    events = [row for row in result.rows if _row_kind(row) == "event" or row.get("event_id") is not None]
    limits = [row for row in result.rows if _row_kind(row) == "limit" or row.get("limit_id") is not None]
    activities = [row for row in result.rows if _row_kind(row) == "activity" or row.get("activity_id") is not None]
    fig, ax = plt.subplots(figsize=(10.0, 5.8))
    palette = ("#38BDF8", "#F97316", "#A78BFA", "#22C55E", "#EAB308", "#EC4899")
    node_ids = list(histories)
    show_node_labels = len(node_ids) <= 8
    for index, (node_id, samples) in enumerate(histories.items()):
        x_values = np.asarray([item[0] for item in samples], dtype=float)
        y_values = np.asarray([item[1] for item in samples], dtype=float)
        ax.plot(
            x_values,
            y_values,
            linewidth=1.65,
            color=palette[index % len(palette)],
            label=node_id if show_node_labels else "_nolegend_",
        )

    overlay_present = False
    event_kinds: set[str] = set()
    event_markers = {"thermal_limit": "X", "thermal_restart": "o", "thermal_excursion": "^"}
    event_colors = {"thermal_limit": "#EF4444", "thermal_restart": "#22C55E", "thermal_excursion": "#F59E0B"}
    for row in events:
        time_s = _finite_float(row.get("time_s"))
        if time_s is None:
            continue
        component = _safe_text(row.get("component_id") or row.get("event_component_id"))
        value = _finite_float(row.get("event_value", row.get("value")))
        if value is None:
            value = _nearest_temperature(histories, component, time_s)
        if value is None:
            continue
        kind = _safe_text(row.get("event_kind", row.get("kind")), "event")
        ax.scatter(
            [time_s],
            [value],
            marker=event_markers.get(kind, "D"),
            s=58,
            facecolor=event_colors.get(kind, "#F59E0B"),
            edgecolor="#F8FAFC",
            linewidth=0.8,
            zorder=5,
            label="_nolegend_",
        )
        event_kinds.add(kind)
        overlay_present = True

    limit_groups: dict[tuple[str, str], list[tuple[float, float, str]]] = {}
    for row in limits:
        time_s = _finite_float(row.get("time_s"))
        component = _safe_text(row.get("component_id") or row.get("limit_component_id"), "thermal limit")
        limit_id = _safe_text(row.get("limit_id"), component)
        if time_s is None:
            continue
        for bound_name, linestyle in (("upper", "--"), ("lower", ":")):
            bound = _finite_float(row.get(bound_name) if row.get(bound_name) is not None else row.get("limit_" + bound_name))
            if bound is None:
                continue
            limit_groups.setdefault((limit_id, bound_name), []).append((time_s, bound, linestyle))
    for (_limit_id, bound_name), samples in limit_groups.items():
        samples.sort(key=lambda item: item[0])
        xs = np.asarray([item[0] for item in samples], dtype=float)
        ys = np.asarray([item[1] for item in samples], dtype=float)
        color = "#EF4444" if bound_name == "upper" else "#22C55E"
        if len(samples) == 1:
            ax.axhline(float(ys[0]), color=color, linewidth=1.15, linestyle=samples[0][2], alpha=0.82, label="_nolegend_")
        else:
            ax.step(xs, ys, where="post", color=color, linewidth=1.15, linestyle=samples[0][2], alpha=0.82, label="_nolegend_")
        overlay_present = True

    activity_ids: set[str] = set()
    for row in activities:
        activity_id = _safe_text(row.get("activity_id"), f"activity-{len(activity_ids) + 1}")
        if activity_id in activity_ids:
            continue
        start_s = _finite_float(row.get("actual_start_s"))
        if start_s is None:
            start_s = _finite_float(row.get("planned_start_s"))
        end_s = _finite_float(row.get("actual_end_s"))
        if end_s is None:
            end_s = _finite_float(row.get("planned_end_s"))
        if start_s is None or end_s is None or end_s <= start_s:
            continue
        activity_ids.add(activity_id)
        ax.axvspan(start_s, end_s, color="#22C55E", alpha=0.12, zorder=0, label="_nolegend_")
        overlay_present = True

    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    handles, labels = ax.get_legend_handles_labels()
    if event_kinds:
        for kind in sorted(event_kinds):
            handles.append(Line2D([], [], linestyle="", marker=event_markers.get(kind, "D"), markersize=7,
                                  markerfacecolor=event_colors.get(kind, "#F59E0B"), markeredgecolor="#F8FAFC",
                                  label=kind.replace("_", " ")))
            labels.append(kind.replace("_", " "))
    if any(bound == "upper" for _, bound in limit_groups):
        handles.append(Line2D([], [], color="#EF4444", linestyle="--", linewidth=1.2, label="upper limit"))
        labels.append("upper limit")
    if any(bound == "lower" for _, bound in limit_groups):
        handles.append(Line2D([], [], color="#22C55E", linestyle=":", linewidth=1.2, label="lower limit"))
        labels.append("lower limit")
    if activity_ids:
        handles.append(Patch(facecolor="#22C55E", alpha=0.18, edgecolor="none", label="activity span"))
        labels.append("activity span")
    if handles:
        ax.legend(handles, labels, loc="best", ncol=2 if len(labels) > 4 else 1)
    ax.set_title(getattr(spec, "title", "") or "Thermal component temperature and activity")
    subtitle = getattr(spec, "subtitle", "") or (
        "Bulk-node temperatures with recorded control events, limits, and activity spans"
        if overlay_present else "Bulk-node temperatures; no sparse control records were retained"
    )
    fig.suptitle(subtitle, fontsize=9)
    ax.set_xlabel(getattr(spec, "x_label", "") or "Time (s)")
    ax.set_ylabel(getattr(spec, "y_label", "") or "Bulk node temperature (K)")
    ax.grid(True, alpha=0.3)
    layout_static_panels(fig)
    return fig


def draw_thermal_heat_flow(plt: Any, result: Any, spec: Any) -> Any:
    """Separate heat rates, interval link transfers and cumulative energies."""

    if "time_s" not in result.columns:
        raise ValueError("The thermal-heat renderer requires a time_s column.")
    rate_terms = tuple(
        name for name in ("absorbed_heat_w", "internal_heat_w", "conducted_heat_w", "radiated_heat_w")
        if name in result.columns and any(_finite_float(row.get(name)) is not None for row in result.rows)
    )
    energy_terms = tuple(
        name for name in ("heat_energy_j", "applied_heat_energy_j", "atmospheric_heat_energy_j")
        if name in result.columns and any(_finite_float(row.get(name)) is not None for row in result.rows)
    )
    if not rate_terms and not energy_terms:
        raise ValueError("The thermal-heat renderer requires finite rate or energy evidence.")
    by_time: dict[float, dict[str, float]] = {}
    for row in result.rows:
        time_s = _finite_float(row.get("time_s"))
        if time_s is None:
            continue
        bucket = by_time.setdefault(time_s, {})
        for name in (*rate_terms, *energy_terms):
            value = _finite_float(row.get(name))
            if value is not None:
                bucket[name] = bucket.get(name, 0.0) + value
    times = sorted(by_time)
    if not times:
        raise ValueError("The thermal-heat renderer requires finite time samples.")
    interval_terms = tuple(name for name in energy_terms if name == "heat_energy_j")
    cumulative_terms = tuple(name for name in energy_terms if name != "heat_energy_j")
    panels = [
        (terms, title, ylabel) for terms, title, ylabel in (
            (rate_terms, "Heat-flow rates", "Heat-flow rate (W)"),
            (interval_terms, "Interval-integrated heat", "Recorded interval energy (J)"),
            (cumulative_terms, "Accumulated heat", "Cumulative energy (J)"),
        ) if terms
    ]
    panel_count = len(panels)
    fig, axes = plt.subplots(panel_count, 1, figsize=(10.0, 2.6 + 2.2 * panel_count), sharex=True, squeeze=False)
    axes_flat = axes[:, 0]
    palette = ("#38BDF8", "#F97316", "#A78BFA", "#22C55E", "#EAB308", "#EC4899")
    labels = {
        "absorbed_heat_w": "absorbed", "internal_heat_w": "internal", "conducted_heat_w": "conducted",
        "radiated_heat_w": "radiated", "heat_energy_j": "link heat energy", "applied_heat_energy_j": "applied heat energy",
        "atmospheric_heat_energy_j": "atmospheric heat energy",
    }
    x_values = np.asarray(times, dtype=float)
    for axis, (terms, title, ylabel) in zip(axes_flat, panels, strict=True):
        for index, name in enumerate(terms):
            values = np.asarray([by_time[t].get(name, np.nan) for t in times], dtype=float)
            axis.plot(x_values, values, linewidth=1.55, color=palette[index % len(palette)], label=labels.get(name, name))
        axis.axhline(0.0, color="#94A3B8", linewidth=0.8, alpha=0.65)
        axis.set_title(title, loc="left", fontsize=10)
        axis.set_ylabel(ylabel)
        axis.grid(True, alpha=0.3)
        axis.legend(loc="best", ncol=min(2, len(terms)))
    axes_flat[-1].set_xlabel(getattr(spec, "x_label", "") or "Time (s)")
    fig.suptitle(getattr(spec, "title", "") or "Thermal heat flow")
    subtitle = getattr(spec, "subtitle", "") or (
        "Link transfers cover one interval. Applied and atmospheric energy accumulate over time."
        if energy_terms else
        "The saved samples contain heat-flow rates in watts."
    )
    note = fig.text(0.5, 1, subtitle, ha="center", va="top", fontsize=9)
    layout_static_panels(fig, subtitle=note)
    return fig


def draw_thermal_energy_balance(plt: Any, result: Any, spec: Any) -> Any:
    """Draw thermal and electrical balance rates in separate panels."""

    if "time_s" not in result.columns:
        raise ValueError("The thermal-energy renderer requires query columns: time_s")
    thermal_terms = tuple(
        name for name in ("solar_heat_w", "internal_heat_w", "radiated_heat_w", "stored_heat_w")
        if name in result.columns and any(_finite_float(row.get(name)) is not None for row in result.rows)
    )
    balance_terms = tuple(
        name for name in ("atmospheric_heat_w", "electrical_heat_w", "thermal_balance_residual_w", "power_balance_residual_w")
        if name in result.columns and any(_finite_float(row.get(name)) is not None for row in result.rows)
    )
    if not thermal_terms and not balance_terms:
        raise ValueError("The thermal-energy renderer requires at least one finite energy-balance term.")
    by_time: dict[float, dict[str, float]] = {}
    for row in result.rows:
        time_value = _finite_float(row.get("time_s"))
        if time_value is None:
            continue
        bucket = by_time.setdefault(time_value, {})
        for name in (*thermal_terms, *balance_terms):
            value = _finite_float(row.get(name))
            if value is not None:
                bucket[name] = bucket.get(name, 0.0) + value
    times = sorted(by_time)
    if not times:
        raise ValueError("The thermal-energy renderer requires finite time samples.")
    fig, axes = plt.subplots(2, 1, figsize=(10.0, 7.0), sharex=True, squeeze=False)
    axes_flat = axes[:, 0]
    palette = ("#38BDF8", "#F97316", "#A78BFA", "#22C55E", "#EAB308", "#EC4899")
    labels = {
        "solar_heat_w": "solar absorption", "internal_heat_w": "internal heat", "radiated_heat_w": "radiated",
        "stored_heat_w": "stored", "atmospheric_heat_w": "atmospheric input", "electrical_heat_w": "electrical load heat",
        "thermal_balance_residual_w": "thermal residual", "power_balance_residual_w": "power residual",
    }
    x_values = np.asarray(times, dtype=float)
    panels = (
        (axes_flat[0], thermal_terms, "Thermal terms", "Thermal power term (W)"),
        (axes_flat[1], balance_terms, "Electrical and residual terms", "Power / residual term (W)"),
    )
    for axis, terms, title, ylabel in panels:
        if not terms:
            axis.set_visible(False)
            continue
        for index, name in enumerate(terms):
            y_values = np.asarray([by_time[t].get(name, np.nan) for t in times], dtype=float)
            axis.plot(x_values, y_values, linewidth=1.55, color=palette[index % len(palette)], label=labels.get(name, name))
        axis.axhline(0.0, color="#94A3B8", linewidth=0.8, alpha=0.65)
        axis.set_title(title, loc="left", fontsize=10)
        axis.set_ylabel(ylabel)
        axis.grid(True, alpha=0.3)
        axis.legend(loc="best", ncol=min(2, len(terms)))
    axes_flat[-1].set_xlabel(getattr(spec, "x_label", "") or "Time (s)")
    fig.suptitle(getattr(spec, "title", "") or "Spacecraft thermal and electrical energy balance")
    subtitle = getattr(spec, "subtitle", "")
    note = fig.text(0.5, 1, subtitle, ha="center", va="top", fontsize=9) if subtitle else None
    layout_static_panels(fig, subtitle=note)
    return fig


__all__ = [
    "draw_thermal_energy_balance",
    "draw_thermal_heat_flow",
    "draw_thermal_network",
    "draw_thermal_surface",
    "draw_thermal_temperature_activity",
    "load_surface_mesh_fixture",
]
