"""Draw the planner's explicit projections without a second camera transform."""

from __future__ import annotations

import textwrap

import numpy as np
from matplotlib.collections import LineCollection, PolyCollection
from matplotlib.colors import to_rgb
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from sim.plotting.scientific_marks import _encoding


def _paths(lines):
    for line in lines:
        current = []
        for p in line:
            if p is None:
                if current:
                    yield current
                current = []
            else:
                current.append(p)
        if current:
            yield current


def _label(layer, item):
    mark = layer["mark"]
    name = layer.get("label", mark.capitalize())
    if mark == "vector":
        suffix = " s" if item["scale_unit"] == "s" else ""
        name += f" × {layer['scale']:g}{suffix}"
        if item["zero"]:
            name += " (zero marked ×)"
    if mark == "body":
        name += f" · R {layer['radius_km']:g} km"
        if layer.get("exaggeration", 1) != 1:
            name += f" · drawn ×{layer['exaggeration']:g}"
    if mark == "ellipsoid":
        name += f" · covariance r={layer['radius']:g}"
    return name


def _marks(ax, layer, item, theme, colors):
    mark = layer["mark"]
    label = _label(layer, item)
    if mark in ("point", "trajectory"):
        groups = {}
        multiple = len(set(item["objects"])) > 1
        for j, (i, xy) in enumerate(item["projected"]):
            ids = [item["objects"][j]] if "label" not in layer or multiple else []
            ids.extend(item[k][j] for k in ("groups", "color", "highlight") if k in item)
            key = " / ".join(str(v) for v in dict.fromkeys(ids) if v is not None)
            groups.setdefault(key, {})[i] = xy
        if len(groups) > 12:
            raise ValueError("Limit spatial series with where")
        for key, points in groups.items():
            lines = [[points[i] for i in part] for part in item.get("drawn_paths", []) if part[0] in points]
            name = (
                label
                + (" · " + key if key else "")
                + (" (symbols not to scale)" if lines else " · samples only (unscaled markers)")
            )
            style = _encoding(name, layer, theme, colors)
            xy = [p for p in points.values() if p is not None]
            if not xy:
                continue
            if lines:
                ax.add_collection(
                    LineCollection(
                        lines,
                        colors=style["color"],
                        linewidths=style["linewidth"],
                        linestyles=style["linestyle"],
                        alpha=style["alpha"],
                        zorder=style["zorder"],
                    )
                )
            else:
                style["linestyle"] = "none"
            ax.plot(*np.array(xy).T, **dict(style, linestyle="none"))
            yield name, Line2D([], [], **style)
        return
    style = _encoding(label, layer, theme, colors)
    common = {k: style[k] for k in ("color", "alpha", "zorder")}
    if mark == "vector":
        for (i, start), tip in zip(item["projected"], item["tips"], strict=True):
            if start is None or tip is None:
                continue
            if np.allclose(start, tip, rtol=0, atol=1e-14):
                ax.plot(*start, marker="x" if i in item["zero"] else "o", **common)
            else:
                ax.update_datalim([start, tip])
                ax.annotate(
                    "",
                    tip,
                    xytext=start,
                    arrowprops=dict(
                        arrowstyle="-|>", shrinkA=0, shrinkB=0, color=common["color"], alpha=common["alpha"], lw=1.8
                    ),
                    zorder=common["zorder"],
                )
        ax.autoscale_view()
        yield label, Line2D([], [], marker=">", **common)
    elif mark == "body":
        if item["visible"]:
            ax.fill(*np.array(item["silhouette"]).T, **dict(common, zorder=1))
            yield label, Patch(**common)
    elif mark == "ellipsoid":
        lines = [line for line in _paths(item["sections"]) if len(line) > 1]
        ax.add_collection(LineCollection(lines, linewidths=1, **common))
        ax.autoscale_view()
        yield label, Line2D([], [], **common)
    else:
        polygons = [[item["corners"][i] for i in face] for face in item["faces"]]
        faces = [p for p in polygons if None not in p]
        color = common.pop("color")
        alpha = common.pop("alpha")
        fill = "none" if mark == "mesh" else (*to_rgb(color), 0.18 * alpha)
        ax.add_collection(PolyCollection(faces, edgecolors=color, facecolors=fill, linewidths=1.3, **common))
        ax.autoscale_view()
        yield label, Patch(edgecolor=color, facecolor=fill)


def draw_spatial(fig, slot, panel, series, state, theme, colors, handles):
    ax = fig.add_subplot(slot)
    labels = set()
    for layer, item in zip(panel["layers"], series, strict=True):
        for name, artist in _marks(ax, layer, item, theme, colors):
            signature = (layer["mark"], "km", layer.get("style", {}))
            if name in labels or name in handles and handles[name][0] != signature:
                raise ValueError("Give different spatial layers distinct labels")
            labels.add(name)
            handles.setdefault(name, (signature, artist))
    frame = state["frame"]
    axes = "RIC" if frame["axes"] == "chief RIC" else "XYZ"
    title = panel.get("title", panel["id"].replace("_", " ").capitalize())
    frame_label = {"cr3bp_rotating": "Rotating", "eci": "ECI", "chief RIC": "RIC"}.get(
        frame["axes"], frame["axes"].replace("_", " ")
    )
    info = f"{frame_label} · origin {frame['origin']}"
    roles = list(dict.fromkeys(s["role"] for s in series))
    if any(role not in ("geometry", "simulation") for role in roles):
        info += " · " + ", ".join(roles)
    if panel["type"] == "spatial_2d":
        a, b = [axes["xyz".index(k)] for k in panel["plane"]]
        names = {"R": "Radial R", "I": "In-track I", "C": "Cross-track C"}
        x, y = names.get(a, a), names.get(b, b)
    else:
        title += f"  ·  {state['azimuth_deg']:g}° az, {state['elevation_deg']:g}° el"
        if state["roll_deg"]:
            title += f", {state['roll_deg']:g}° roll"
        info += " · " + state["projection"]
        x, y = "Camera right", "Camera up"
        if state["projection"] == "perspective":
            x += " at focus"
            y += " at focus"
    hidden = sum(s["visibility"].count(k) for k in ("occluded", "clipped") for s in series)
    if hidden:
        info += f" · {hidden} hidden"
    ax.set_title(textwrap.fill(title, 48) + "\n" + textwrap.fill(info, 58), loc="left", fontsize=11, pad=8)
    ax.set_xlabel(x + " (km)", labelpad=7)
    ax.set_ylabel(y + " (km)", labelpad=8)
    origin = state["origin_xy"]
    if origin is not None:
        limits = [ax.get_xlim(), ax.get_ylim()]
        padding = 2 if axes == "RIC" and panel["type"] == "spatial_2d" else 0.25
        if "half_span_km" in state or all(
            lo - padding * (hi - lo) <= p <= hi + padding * (hi - lo)
            for p, (lo, hi) in zip(origin, limits, strict=True)
        ):
            name = "Reference · " + frame["origin"]
            marker = ax.plot(
                *origin,
                marker="*",
                linestyle="none",
                markersize=11,
                markerfacecolor="none",
                markeredgecolor="#333F55" if theme == "light" else "#EFF4FF",
                zorder=5,
            )[0]
            handles.setdefault(name, (("origin", "km", {}), marker))
    ax.margins(0.08)
    if "half_span_km" in state:
        span = state["half_span_km"]
        ax.set(xlim=(-span, span), ylim=(-span, span))
        ax.set_aspect("equal", adjustable="box")
    else:
        if panel["type"] == "spatial_3d":
            # Keep the focus at screen centre even when tracking an endpoint.
            ax.update_datalim(-ax.dataLim.get_points())
            ax.autoscale_view()
        ax.set_aspect("equal", adjustable="datalim")
    return {"left": ax}
