"""Fixed-layout scientific frames shared by playback, rewind and still export."""

from __future__ import annotations

import math

import matplotlib as mpl
import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator

from sim.plotting.animation_quality import _camera_state, _formatter_signature
from sim.plotting.quality import apply_plot_quality_policy
from sim.plotting.scientific_marks import COLORS, SYMBOLS, draw_mark
from sim.plotting.scientific_view import _axis
from sim.plotting.spatial_view import _marks
from sim.plotting.style import oel_plot_context
from sim.review.visual_transforms import UNITS


def _headings(state):
    clock = state["clock"]
    kind = clock["field"]
    key = {"wall_s": "Wall time", "cost": "Measured cost", "attempts": "Trial count"}.get(
        clock.get("resource"), kind.replace("_", " ").capitalize()
    )
    tick = state["tick"]
    text = state.get("tick_text", tick)
    label = f"{key}   {tick}" if isinstance(tick, str) else f"{key}   {text} {state['unit']}"
    detail = ["As issued" if clock["mode"] == "as_issued" else "Retrospective"]
    if any("smooth" in role.lower() for role in state["roles"].values()):
        detail.append("Smoothed")
    if kind == "observation_cutoff":
        timing = state["observation"]
        count = timing["released_epoch_count"]
        if count == 0:
            detail.append("No releases at this cutoff")
        elif count <= 3:
            detail.append("Released now from " + ", ".join(f"{t} s" for t in timing["released_acquisition_s"]))
        else:
            detail.append(f"Released now from {count} acquisition times")
        if not timing["acquisition_at_tick_visible"]:
            detail.append(f"No acquisition shown at {tick} s")
    if state["secondary"]:
        detail.append(f"{state['secondary']['field']} = {state['secondary']['value']}")
    if state["vintage"]:
        vintage = next(iter(state["vintage"].values()))
        detail.append(
            f"{vintage['revision']}   ·   issued {vintage['issued_s']:g} s   ·   cutoff {vintage['cutoff_s']:g} s"
        )
        resource = vintage.get("resource")
        if resource:
            detail.append(
                f"{resource['disposition']}   ·   {resource['attempts']} attempts   ·   {resource['failed']} failed   ·   {resource['reused']} reused"
            )
    return label, "   /   ".join(detail)


def _labels(panel, items):
    layer = panel["layers"][0]
    if panel["type"] == "cartesian":
        return [
            _axis(panel.get(k + "_label", layer[k].replace("_", " ")), unit)
            for k, unit in zip("xy", items[0]["units"], strict=True)
        ]
    if panel["type"] == "spatial_3d":
        return ["Camera right at focus (km)", "Camera up at focus (km)"]
    names = "RIC" if panel["frame"] == "chief RIC" else "XYZ"
    return [names["xyz".index(k)] + " (km)" for k in panel["plane"]]


def _panel(ax, panel, state, theme, legend):
    items = state["panels"][panel["id"]]
    spatial = panel["type"] != "cartesian"
    title = panel.get("title", panel["id"].replace("_", " ").capitalize())
    if spatial:
        title += "  ·  " + panel["frame"].replace("_", " ")
        camera = state["cameras"].get(panel["id"])
        if camera and camera["frame"]["origin"] != panel["frame"].split()[0]:
            title += "  ·  " + camera["frame"]["origin"]
    ax.set_title(title, loc="left", fontsize=12, fontweight="bold", pad=10)
    x, y = _labels(panel, items)
    ax.set(xlabel=x, ylabel=y, xlim=panel["sync"]["xlim"], ylim=panel["sync"]["ylim"])
    if spatial:
        ax.set_aspect("equal", adjustable="box")
    ax.xaxis.set_major_locator(MaxNLocator(nbins=5))
    ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
    accent = "#ffdb78" if theme == "dark" else "#803f9c"
    pending = sum(i["pending"] for i in items)
    if not any(i["visible"] for i in items):
        ax.text(
            0.5,
            0.5,
            "Pending" if pending else "No available samples",
            transform=ax.transAxes,
            ha="center",
            va="center",
            fontsize=12,
            bbox=dict(facecolor=ax.get_facecolor(), edgecolor="none"),
        )
    for original, item in zip(panel["layers"], items, strict=True):
        label = original.get("label", original.get("y", original["mark"]).replace("_", " "))
        if original["mark"] == "body":
            label += f" · R {original['radius_km']:g} km × {original.get('exaggeration', 1):g}"
        if original["mark"] == "ellipsoid":
            label += f" · covariance r={original['radius']:g}"
        if original["mark"] == "vector":
            label += f" × {original['scale']:g}" + (" s" if original["components"][0].startswith("v") else "")
        style = original.get("style", {})
        if label in legend and legend[label][0] != style:
            raise ValueError("Give differently styled movie layers distinct labels")
        j = list(legend).index(label) if label in legend else len(legend)
        color = style.get("color", COLORS[theme][j % 8])
        symbol = style.get("symbol", SYMBOLS[j % 8])
        legend[label] = (style, Line2D([], [], marker=symbol, linestyle="none", color=color, markersize=7))
        layer = dict(original, style=dict(style, color=color))
        if original["mark"] in ("point", "line", "trajectory"):
            layer["style"]["symbol"] = symbol
        if not spatial:
            x = original["x"]
            clock = state["clock"]["field"]
            if (
                clock == "simulation_time"
                and x in ("time_s", "simulation_time")
                or clock == "observation_cutoff"
                and x in ("available_s", "time_s")
                or clock == "forecast_horizon"
                and x == "horizon_s"
            ):
                scale = UNITS.get(("s", item["units"][0]), (1, 0))[0]
                ax.axvline(state["tick"] * scale, color=accent, alpha=0.75, linewidth=1.6, linestyle="--", zorder=2)
        if not item["visible"]:
            continue
        if spatial:
            list(_marks(ax, layer, item, theme, {}))
            points = dict(item["projected"])
        else:
            list(draw_mark(ax, layer, item, theme, {}))
            points = {r[0]: r[1:] for r in item["rows"]}
        selected = [points[i] for i in item["active"] if points.get(i) is not None]
        if selected:
            ax.scatter(*np.array(selected).T, s=105, facecolors="none", edgecolors=accent, linewidths=1.7, zorder=101)
    count = sum(i["visible"] for i in items)
    note = f"{count} shown"
    if pending:
        note += f"  ·  {pending} pending"
    elif count and not any(i["active"] for i in items):
        note += "  ·  No new samples"
    ax.set_title(note, loc="right", fontsize=10, pad=10)


def frame_pixels(state):
    """Only the isolated state determines the pixels, including all labels and scales."""
    view = state["view"]
    theme = view.get("style", {}).get("theme", "light")
    cols = view["layout"]["columns"]
    rows = math.ceil(len(view["panels"]) / cols)
    height = 720 if rows == 1 else 1024
    with (
        oel_plot_context(style_name="oel_" + theme),
        mpl.rc_context({"text.usetex": False, "text.parse_math": False, "path.simplify": False}),
    ):
        fig = Figure(figsize=(12.8, height / 100), dpi=100)
        FigureCanvasAgg(fig)
        try:
            clock, detail = _headings(state)
            fig.text(
                0.037,
                1 - 31 / height,
                view.get("title", "Scientific playback"),
                fontsize=17,
                weight="bold",
                va="center",
            )
            fig.text(0.963, 1 - 31 / height, clock, ha="right", va="center", fontsize=14, family="monospace")
            fig.text(0.037, 1 - 66 / height, detail, fontsize=11, va="center")
            grid = fig.add_gridspec(
                rows, cols, left=0.092, right=0.964, bottom=128 / height, top=1 - 133 / height, hspace=0.44, wspace=0.29
            )
            legend = {}
            for i, panel in enumerate(view["panels"]):
                _panel(fig.add_subplot(grid[i]), panel, state, theme, legend)
            fig.legend(
                [v[1] for v in legend.values()],
                list(legend),
                ncols=len(legend),
                loc="center",
                bbox_to_anchor=(0.5, 47 / height),
                fontsize=10,
                frameon=False,
            )
            fig.text(0.037, 15 / height, state["event"] or "Recorded samples", fontsize=10, weight="bold", va="center")
            fig.text(0.963, 15 / height, "OEL   /   " + state["state_id"][:10], fontsize=9, ha="right", va="center")
            report = apply_plot_quality_policy(fig)
            if report.automated_status != "passed":
                raise ValueError(
                    f"Playback layout failed. Shorten labels or split panels: {report.to_dict()['issues'][:3]}"
                )
            fig.canvas.draw()
            signature = dict(
                formatters=_formatter_signature(fig),
                limits=_camera_state(fig),
                boxes=[list(map(float, ax.bbox.bounds)) for ax in fig.axes],
                labels=[(ax.get_xlabel(), ax.get_ylabel()) for ax in fig.axes],
            )
            return np.asarray(fig.canvas.buffer_rgba())[:, :, :3].copy(), signature
        finally:
            fig.clear()
