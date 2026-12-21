"""Headless static composition for frozen scientific panels."""

from __future__ import annotations

import math
import textwrap
from contextlib import contextmanager

import matplotlib as mpl
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

from sim.plotting.quality import apply_plot_quality_policy, apply_stable_axis_format
from sim.plotting.scientific_marks import annotations, draw_mark
from sim.plotting.spatial_view import draw_spatial
from sim.plotting.static_layout import layout_static_panels, panel_legend
from sim.plotting.style import add_artifact_footer, apply_oel_style_to_figure, artifact_metadata, oel_plot_context


def _axis(label, unit):
    if unit and label.lower().endswith(" " + unit.lower()):
        label = label[: -len(unit) - 1]
    if label.islower():
        label = label[:1].upper() + label[1:]
    return textwrap.fill(label, 40) + (f" ({unit})" if unit and unit != "1" and not label.endswith(f"({unit})") else "")


def _panel(fig, slot, panel, series, shared, layout, theme, colors, handles):
    zoom = panel.get("inset")
    if zoom:
        slot, detail = slot.subgridspec(1, 2, width_ratios=[3, 1.3])
    first = shared[0] if shared else None
    ax = fig.add_subplot(
        slot, sharex=first if layout.get("share_x") else None, sharey=first if layout.get("share_y") else None
    )
    shared.append(ax)
    axes = {"left": ax}
    if any(layer.get("axis") == "right" for layer in panel["layers"]):
        axes["right"] = ax.twinx()
    if zoom:
        inset = fig.add_subplot(detail)
        inset.set_title(zoom["title"], fontsize=10)
    ax.set_title(
        textwrap.fill(panel.get("title", panel["id"].replace("_", " ").capitalize()), 54),
        loc="left",
        weight="bold",
        pad=8,
    )
    labels = set()
    for layer, values in zip(panel["layers"], series, strict=True):
        target = axes[layer.get("axis", "left")]
        for label, artist in draw_mark(target, layer, values, theme, colors):
            if label in labels:
                raise ValueError(
                    "Use distinct layer labels within each panel. Lines already mark samples. Remove redundant points."
                )
            labels.add(label)
            signature = (layer["mark"], values["units"][1], layer.get("style", {}))
            if label in handles and handles[label][0] != signature:
                raise ValueError("Use distinct labels for different units, marks or styles")
            handles.setdefault(label, (signature, artist))
        if zoom:
            list(draw_mark(inset, layer, values, theme, colors))
        if not target.get_ylabel():
            key = "y_label" if target is ax else "right_label"
            name = layer.get("y", "Weight" if layer.get("weight") else "Count").replace("_", " ")
            target.set_ylabel(_axis(panel.get(key, name), values["units"][1]), labelpad=8)
        if not ax.get_xlabel():
            ax.set_xlabel(_axis(panel.get("x_label", layer["x"].replace("_", " ")), values["units"][0]), labelpad=7)
    # Resetting an already linear scale discards Matplotlib's categorical tick identities.
    if panel.get("x_scale", "linear") != ax.get_xscale():
        ax.set_xscale(panel.get("x_scale", "linear"))
    ax.set_yscale(panel.get("y_scale", "linear"))
    if "right" in axes:
        axes["right"].set_yscale(panel.get("right_scale", "linear"))
    if zoom:
        if inset.get_xscale() != ax.get_xscale():
            inset.set_xscale(ax.get_xscale())
        inset.set_yscale(ax.get_yscale())
        inset.set_xlim(*zoom["x_range"])
        inset.set_xlabel(ax.get_xlabel())
        inset.set_ylabel(ax.get_ylabel())
    return axes


def _compose(fig, data, metadata, theme):
    spec = data["spec"]
    panels = spec["panels"]
    columns = spec["layout"]["columns"]
    grid = fig.add_gridspec(math.ceil(len(panels) / columns), columns)
    shared, colors, handles, groups = [], {}, {}, []
    for slot, panel in enumerate(panels):
        series = data["panels"][panel["id"]]
        if panel["type"] == "cartesian":
            axes = _panel(fig, grid[slot], panel, series, shared, spec["layout"], theme, colors, handles)
        else:
            axes = draw_spatial(fig, grid[slot], panel, series, data["cameras"][panel["id"]], theme, colors, handles)
        groups.append((axes, panel, series))
    title = spec.get("title")
    if title:
        fig.suptitle(title, fontsize=17, fontweight="bold")
    if len(handles) > 16:
        raise ValueError("Too many legend entries. Filter the input or split the view")
    legend = panel_legend(
        fig,
        [item[1] for item in handles.values()],
        [textwrap.fill(name, 42 if "cameras" in data else 29) for name in handles],
        fontsize=9,
        frameon=False,
        handlelength=2.7,
        columnspacing=1.7,
    )
    apply_oel_style_to_figure(fig, style_name="oel_" + theme)
    add_artifact_footer(fig, metadata=metadata)
    layout_static_panels(fig, legend=legend, constrained=True)
    fig.canvas.draw()
    for axes, panel, series in groups:
        if panel["type"] != "cartesian":
            # Autoscale first to fit a long arc into the grid. Matplotlib permits a
            # small aspect error in datalim mode. Lock the box for exact unit scale.
            axes["left"].set_adjustable("box")
        for ax in axes.values():
            apply_stable_axis_format(ax, "y", axes_index=fig.axes.index(ax))
        annotations(axes, panel, series)
    report = apply_plot_quality_policy(fig)
    fig.set_layout_engine("none")
    return report


@contextmanager
def scientific_figure(saved):
    """Internal renderer. The review owner verifies inputs before drawing."""
    data = saved["data"]
    spec = data["spec"]
    if set(spec["outputs"]) - {"png", "svg"}:
        raise ValueError("Static rendering requires only PNG or SVG targets")
    if spec.get("interactions") or "selection" in spec:
        raise ValueError("Freeze the selection and remove live controls before static rendering")
    columns = spec["layout"]["columns"]
    rows = math.ceil(len(spec["panels"]) / columns)
    if columns > 4 or rows > 6:
        raise ValueError("Use at most four columns and six rows per static figure")
    theme = spec.get("style", {}).get("theme", "light")
    metadata = artifact_metadata(artifact_id=saved["sha256"][:12])
    with (
        oel_plot_context(style_name="oel_" + theme, metadata=metadata),
        mpl.rc_context(
            {
                "text.usetex": False,
                "svg.fonttype": "path",
                "svg.hashsalt": saved["sha256"],
                "path.simplify": False,
                "axes.axisbelow": True,
            }
        ),
    ):
        fig = Figure(figsize=(max(10, 6.45 * columns), max(5.8, 3.35 * rows + 1.65)), dpi=115, layout="constrained")
        FigureCanvasAgg(fig)
        try:
            report = _compose(fig, data, metadata, theme)
            yield fig, metadata, report
        finally:
            fig.clear()
