"""Offline document assembly and fixed scientific plots from one resolved linked state."""

from __future__ import annotations

import base64
import hashlib
import json
import math
from importlib.resources import files

import matplotlib as mpl
import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.collections import LineCollection
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator

from sim.plotting.animation_quality import _camera_state, _formatter_signature
from sim.plotting.quality import apply_plot_quality_policy
from sim.plotting.style import oel_plot_context


def document(model, *, embed=False):
    """Only the fixed viewer code can execute. The JSON data block cannot close itself."""
    return offline_document("linked_viewer.html", model, embed=embed)


def offline_document(name, model, *, embed=False):
    template = files("sim.plotting").joinpath(name).read_text(encoding="utf8")
    for tag in ("style", "script"):
        body = template.split("<" + tag + ">")[1].split("</" + tag + ">")[0]
        digest = base64.b64encode(hashlib.sha256(body.encode()).digest()).decode()
        template = template.replace("@" + tag.upper() + "@", digest)
    raw = (
        json.dumps(model, ensure_ascii=True, separators=(",", ":"), allow_nan=False)
        .replace("<", r"\u003c")
        .replace("&", r"\u0026")
    )
    return template.replace("@MODE@", "embedded" if embed else "standalone").replace("@MODEL@", raw)


def _series(ax, item, accent):
    color = item["layer"]["color"]
    points = []
    lines = []
    selected_paths = []
    marked = []
    active = []
    limits = []
    for index, row in enumerate(item["rows"]):
        p = row["xy"]
        if p is None:
            continue
        if row["join"]:
            lines.append([points[-1], p])
            if row["selected"] and item["rows"][index - 1]["selected"]:
                selected_paths.append(lines[-1])
        if row.get("bounds"):
            limits.append([[p[0], y] for y in row["bounds"]])
        # Avoid drawing a pile of overlapping rings over a dense trajectory.
        if row["selected"] and (not row["join"] or not item["rows"][index - 1]["selected"]):
            marked.append(p)
        if row["active"]:
            active.append(p)
        points.append(p)
    if selected_paths:
        ax.add_collection(
            LineCollection(selected_paths, colors=accent, linewidths=item["layer"]["width"] + 5, alpha=0.28, zorder=1)
        )
    if lines or limits:
        ax.add_collection(LineCollection([*lines, *limits], colors=color, linewidths=item["layer"]["width"]))
    if points:
        ax.scatter(*np.array(points).T, s=item["layer"]["size"] ** 2, color=color, zorder=3)
    for group, marker, size in ((marked, "o", 105), (active, "s", 165)):
        if group:
            ax.scatter(
                *np.array(group).T,
                s=size,
                marker=marker,
                facecolors="none",
                edgecolors=accent,
                linewidths=1.8,
                zorder=5,
            )


def _caption(item):
    layer = item["layer"]
    label = layer["label"]
    interval = layer["interval"]
    if interval:
        label += " · " + interval["kind"].replace("_", " ")
        if "level" in interval:
            label += f" {interval['level']:.1%}"
    return label


def pixels(model, view, *, root=None, outputs=()):
    state = view["state"]
    ncols = model["columns"]
    nrows = math.ceil(len(model["panels"]) / ncols)
    height = 800 if nrows == 1 else 1088
    accent = "#ffca64" if model["theme"] == "dark" else "#a23667"
    with (
        oel_plot_context(style_name="oel_" + model["theme"]),
        mpl.rc_context(
            {"text.usetex": False, "text.parse_math": False, "svg.hashsalt": "oel-linked", "path.simplify": False}
        ),
    ):
        fig = Figure(figsize=(14.4, height / 100), dpi=100)
        FigureCanvasAgg(fig)
        try:

            def text(x, y, value, **kw):
                fig.text(x, 1 - y / height, value, va="center", **kw)

            text(0.038, 29, model["title"], weight="bold", fontsize=17)
            text(0.96, 29, view["heading"][0], ha="right", fontsize=13, weight="bold")
            text(0.038, 60, view["heading"][1], fontsize=10)
            filters = "  ·  ".join(f"{k} = {v}" for k, v in state["where"].items()) or "All records"
            unit = "ID" if view["denominator"] == 1 else "IDs"
            counts = (
                f"{len(view['selected'])} selected  /  {view['denominator']} {unit}    ·    {view['excluded']} excluded"
            )
            if view["omitted"]:
                counts += f"    ·    {view['omitted']} omitted marks"
            text(0.038, 88, counts + "    ·    " + filters, fontsize=11, weight="bold")
            text(0.96, 88, f"Display {state['mode']}   /   Mean {state['summary']}", fontsize=10, ha="right")
            grid = fig.add_gridspec(
                nrows,
                ncols,
                left=0.083,
                right=0.958,
                top=1 - 155 / height,
                bottom=155 / height,
                hspace=0.45,
                wspace=0.26,
            )
            handles = []
            for index, (name, panel) in enumerate(model["panels"].items()):
                ax = fig.add_subplot(grid[index])
                xlim, ylim = state["zoom"].get(name, panel["bounds"])
                ax.set(xlabel=panel["labels"][0], ylabel=panel["labels"][1], xlim=xlim, ylim=ylim)
                title = panel["title"]
                if panel["frame"]:
                    title += "  ·  " + panel["frame"]
                    ax.set_aspect("equal", adjustable="box")
                    if panel["poses"]:
                        title += f"  ·  pose {state['camera'].get(name, 0) + 1}"
                ax.set_title(title, loc="left", weight="bold", fontsize=12, pad=9)
                for axis in (ax.xaxis, ax.yaxis):
                    axis.set_major_locator(MaxNLocator(nbins=5))
                visible = [s for s in view["series"] if s["layer"]["panel"] == name and s["visible"]]
                if len(visible) == 1 and visible[0]["mean"] is not None:
                    a = visible[0]
                    ax.set_title(f"Mean {a['mean']:.5g}   ·   n = {a['n']}", loc="right", fontsize=10, pad=9)
                for item in visible:
                    if item["layer"]["cursor"]:
                        ax.axvline(view["tick"] * item["layer"]["cursor"], color=accent, linestyle="--", linewidth=1.3)
                    _series(ax, item, accent)
                    handles.append(
                        Line2D([], [], color=item["layer"]["color"], linestyle="none", marker="o", label=_caption(item))
                    )
                if not any(p["xy"] for item in visible for p in item["rows"]):
                    ax.text(0.5, 0.5, "No visible samples", ha="center", va="center", transform=ax.transAxes)
            if handles:
                fig.legend(
                    handles=handles,
                    ncols=len(handles),
                    loc="center",
                    bbox_to_anchor=(0.5, 74 / height),
                    frameon=False,
                    fontsize=10,
                )
            ids = ", ".join(" / ".join(map(str, i)) for i in view["selected"][:5])
            if len(view["selected"]) > 5:
                ids += " …"
            text(0.038, height - 43, "Selected IDs   " + (ids or "None"), fontsize=10, weight="bold", color=accent)
            text(
                0.038,
                height - 17,
                "   ·   ".join(v for v in (view["event"], state["note"]) if v) or "Exploratory selection",
                fontsize=10,
            )
            text(0.96, height - 17, "OEL   /   " + view["state_id"][:10], ha="right", fontsize=9)
            quality = apply_plot_quality_policy(fig)
            if quality.automated_status != "passed":
                raise ValueError(
                    f"Linked layout failed. Shorten labels or split panels: {quality.to_dict()['issues'][:3]}"
                )
            fig.canvas.draw()
            signature = dict(
                limits=_camera_state(fig),
                formatters=_formatter_signature(fig),
                boxes=[list(map(float, ax.bbox.bounds)) for ax in fig.axes],
            )
            rgb = np.asarray(fig.canvas.buffer_rgba())[:, :, :3].copy()
            if root:
                meta = json.dumps(
                    {k: view[k] for k in ("state_id", "selected", "tick", "cameras", "heading", "event", "state")},
                    allow_nan=False,
                )
                for fmt in ("svg", "png"):
                    if fmt in outputs:
                        fig.savefig(
                            root / ("figure." + fmt),
                            format=fmt,
                            dpi=100,
                            metadata={"Description": meta, **({"Date": None} if fmt == "svg" else {})},
                        )
            return rgb, signature
        finally:
            fig.clear()
