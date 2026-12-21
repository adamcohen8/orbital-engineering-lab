"""Cartesian artists over prevalidated, source-indexed arrays."""

from __future__ import annotations

import textwrap

import numpy as np
from matplotlib.patches import Ellipse, Patch

COLORS = {
    "light": ("#00689B", "#BD4800", "#007B63", "#7947A4", "#AA3157", "#776000", "#303E59", "#247E93"),
    "dark": ("#56C7FF", "#FFAB63", "#46E4B3", "#C0A6FF", "#FF8DA9", "#FFDE68", "#DFE8FD", "#76DFEE"),
}
SYMBOLS = ("o", "s", "^", "D", "v", "P", "X", "*")
LINES = ("-", "--", "-.", ":")


def _series(layer, values):
    by_id = {r[0]: r for r in values["rows"]}
    groups = {}
    for i, row in enumerate(values["rows"]):
        key = tuple(dict.fromkeys(values[k][i] for k in ("groups", "color", "highlight") if k in values))
        groups.setdefault(key, []).append(row[0])
    if len(groups) > 12:
        raise ValueError("More than twelve series. Filter or group into fewer categories")
    for key, ids in groups.items():
        label = layer.get("label", layer.get("y", layer["x"]).replace("_", " "))
        if key:
            label += " · " + " / ".join(map(str, key))
        if layer["mark"] == "line":
            keep = set(ids)
            points = []
            for segment in values["segments"]:
                previous = False
                for i in segment:
                    if i not in keep:
                        previous = False
                        continue
                    if points and not previous:
                        points.append((np.nan, np.nan))
                    points.append(by_id[i][1:])
                    previous = True
        else:
            points = [by_id[i][1:] for i in ids if None not in by_id[i]]
        yield label, points


def _encoding(label, layer, theme, encodings):
    index = encodings.setdefault(label, len(encodings))
    style = layer.get("style", {})
    color = style.get("color", COLORS[theme][index % 8])
    return dict(
        color=color,
        alpha=style.get("opacity", 1),
        zorder=style.get("order", 3),
        linewidth=style.get("width", 2),
        linestyle=style.get("line_style", LINES[index % 4]),
        marker=style.get("symbol", SYMBOLS[index % 8]),
        markersize=style.get("size", 5),
    )


def _segments(layer, values):
    result = []
    last = None
    for i, (row, bounds) in enumerate(zip(values["rows"], values["limits"], strict=True)):
        if not bounds:
            last = None
            continue
        if (
            last is None
            or not 0 < row[1] - last <= layer["max_gap"]
            or ("membership" not in values and row[0] != values["rows"][i - 1][0] + 1)
        ):
            result.append([])
        result[-1].append([row[1], *bounds])
        last = row[1]
    return result


def _uncertainty(layer):
    desc = layer["interval"]
    suffix = desc["kind"].replace("_", " ")
    if "level" in desc:
        suffix = f"{desc['level']:.1%} " + suffix
    elif "quantiles" in layer:
        suffix += " " + "–".join(f"{q:g}" for q in layer["quantiles"])
    elif "radius" in layer:
        suffix += f" · radius {layer['radius']:g}"
    return suffix


def draw_mark(ax, layer, values, theme, encodings):
    mark = layer["mark"]
    if mark in ("point", "line"):
        for label, points in _series(layer, values):
            if not points:
                raise ValueError("No visible coordinates for a series. Inspect pending or missing samples")
            style = _encoding(label, layer, theme, encodings)
            if mark == "point" or all(len(s) == 1 for s in values["segments"]):
                style["linestyle"] = "none"
                style["markeredgewidth"] = layer.get("style", {}).get("width", 1)
            step = max(1, len(points) // 14) if mark == "line" and "max_gap_s" in layer else 1
            if mark == "line" and any(len(s) == 1 for s in values["segments"]):
                step = 1
            (artist,) = ax.plot(*zip(*points, strict=True), markevery=step, label=label, **style)
            yield label, artist
        return
    label = layer.get("label", layer.get("y", layer["x"]).replace("_", " "))
    if "interval" in layer:
        label += " · " + _uncertainty(layer) + {"band": " band", "errorbar": " bars", "ellipse": ""}[mark]
    style = _encoding(label, layer, theme, encodings)
    color = style["color"]
    opts = dict(alpha=style["alpha"], zorder=style["zorder"])
    proxy = Patch(facecolor=color, alpha=style["alpha"])
    rows = values["rows"]
    if mark == "distribution":
        ax.stairs(values["counts"], values["edges"], fill=True, edgecolor=color, facecolor=color, **opts)
    elif mark in ("band", "errorbar"):
        valid = [(row, lim) for row, lim in zip(rows, values["limits"], strict=True) if lim]
        if not valid:
            raise ValueError("No complete bounds to draw")
        if mark == "band":
            opts.update(
                alpha=layer.get("style", {}).get("opacity", 0.26), zorder=layer.get("style", {}).get("order", 2)
            )
            for part in _segments(layer, values):
                x, lo, hi = zip(*part, strict=True)
                if len(x) > 1:
                    ax.fill_between(x, lo, hi, color=color, **opts)
                else:
                    ax.vlines(x, lo, hi, color=color, linewidth=3, **opts)
        else:
            x, y, low, high = zip(*[(r[1], r[2], r[2] - limit[0], limit[1] - r[2]) for r, limit in valid], strict=True)
            proxy = ax.errorbar(
                x,
                y,
                yerr=[low, high],
                fmt=style["marker"],
                ms=style["markersize"],
                capsize=4,
                color=color,
                linewidth=style["linewidth"],
                **opts,
            )
    elif mark == "ellipse":
        for (_, x, y), (xx, xy, yy) in zip(rows, values["components"], strict=True):
            eig, basis = np.linalg.eigh([[xx, xy], [xy, yy]])
            radii = np.sqrt(np.maximum(eig, 0)) * layer["radius"]
            angle = np.degrees(np.arctan2(basis[1, 1], basis[0, 1]))
            ax.add_patch(
                Ellipse(
                    (x, y),
                    2 * radii[1],
                    2 * radii[0],
                    angle=angle,
                    fill=False,
                    edgecolor=color,
                    linewidth=style["linewidth"],
                    **opts,
                )
            )
            ax.plot(x, y, marker=style["marker"], ms=style["markersize"], color=color, **opts)
    elif mark == "vector":
        x, y = zip(*(r[1:] for r in rows), strict=True)
        u, v = zip(*values["components"], strict=True)
        ax.quiver(x, y, u, v, angles="xy", scale_units="xy", scale=1, color=color, **opts)
        ax.update_datalim(np.column_stack((np.add(x, u), np.add(y, v))))
        ax.autoscale_view()
    elif mark in ("density", "contour"):
        if mark == "density":
            artist = ax.pcolormesh(layer["x_edges"], layer["y_edges"], values["grid"], cmap="viridis", **opts)
            key = layer.get("weight", "count")
        else:
            artist = ax.contour(
                values["xs"],
                values["ys"],
                values["grid"],
                levels=layer["levels"],
                linewidths=style["linewidth"],
                cmap="plasma" if theme == "dark" else "viridis",
                **opts,
            )
            key = layer["z"] + (" (" + values["z_unit"] + ")" if values["z_unit"] else "")
        if "label" in layer:
            key = layer["label"] + " · " + key
        if mark == "contour" and len(layer["levels"]) == 1:
            ax.clabel(artist, fmt=lambda value: f"{key} = {value:g}")
        else:
            colorbar = ax.figure.colorbar(artist, ax=ax, label=key, pad=0.025)
            # Matplotlib rasterizes long color scales by default, which invalidates vector exports.
            if colorbar.solids is not None:
                colorbar.solids.set_rasterized(False)
        return
    else:
        raise ValueError("Unsupported static mark")
    yield label, proxy


def annotations(axes, panel, layers):
    for note in panel.get("annotations", []):
        kind = note["kind"]
        label = note.get("text", "")
        if kind in ("text", "equation"):
            ax = axes["left"]
            prefix = "Interpretation · " if kind == "text" else "Equation · "
            ax.text(
                *note["at"],
                textwrap.fill(prefix + label, 40),
                transform=ax.transAxes,
                fontsize=9,
                va="center",
                ha="center",
                fontstyle="italic",
            )
            continue
        index = note["layer"]
        ax = axes[panel["layers"][index].get("axis", "left")]
        values = layers[index]
        rows = {r[0]: r for r in values["rows"]}
        _, x, y = rows[note["row"]]
        color = ax.yaxis.label.get_color()
        if kind in ("event", "interval"):
            if kind == "interval":
                end = rows[note["end"]][1]
                ax.axvspan(x, end, color=color, alpha=0.09, zorder=1)
                x = (x + end) / 2
            else:
                ax.axvline(x, color=color, ls=":", lw=1.6, zorder=2)
            if label:
                if "at" in note:
                    ax.text(*note["at"], label, transform=ax.transAxes, fontsize=9, ha="center")
                else:
                    ax.text(x, 0.94, label, transform=ax.get_xaxis_transform(), fontsize=9, ha="center", va="top")
        else:
            if kind == "measurement":
                formatter = ax.yaxis.get_major_formatter()
                # A log tick formatter may suppress every non-decade label.
                if ax.get_yscale() == "log":
                    number, exponent = f"{y:.3g}", ""
                else:
                    number, exponent = formatter(y), formatter.get_offset()
                label = " ".join(s for s in (label, number, exponent, values["units"][1]) if s)
            else:
                label = "Interpretation · " + label
            ax.annotate(
                textwrap.fill(label, 36),
                (x, y),
                xytext=note.get("at", [0.5, 0.78]),
                textcoords="axes fraction",
                fontsize=9,
                ha="center",
                va="center",
                bbox=dict(boxstyle="round,pad=0.4", fc=ax.get_facecolor(), ec=color, lw=0.6),
                arrowprops=dict(arrowstyle="->", color=color, lw=1.2),
                zorder=105,
            )
