"""Count density, empirical intervals and a deliberately separate display sample."""

from __future__ import annotations

import base64

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.colors import LinearSegmentedColormap, LogNorm
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator

from sim.plotting.linked_view import offline_document
from sim.plotting.style import oel_plot_context


def _range(a, b):
    if a == b:
        pad = max(1, abs(a) * 0.01)
        return a - pad, b + pad
    return a, b


def _history(ax, model):
    for trace in model["histories"]:
        xs, ys = [], []
        for p in trace["points"]:
            if p["split"]:
                xs.append(np.nan)
                ys.append(np.nan)
            if p["valid"]:
                xs.append(p["time_s"])
                ys.append(p["y"])
                if p["event"]:
                    ax.scatter(p["time_s"], p["y"], edgecolors="#b92052", facecolors="none", s=80, zorder=4)
        ax.plot(xs, ys, marker=".", ms=4, lw=1.5, linestyle="-" if model["spec"].get("gap_s") else "none")
    count = len(model["histories"])
    ax.set_title(
        f"Selected histories   /   {count} {'run' if count == 1 else 'runs'} · display sample, extremes favored",
        loc="left",
        fontsize=12,
    )
    ax.set_xlabel("Time (s)")


def draw(root, model, digest):
    spec = model["spec"]
    n = spec["bins"]
    x, y = spec["x"], spec["y"]

    def label(k):
        unit = model["units"][k]
        return k.removesuffix("_" + unit).replace("_", " ").capitalize() + f" ({unit})"

    has_history = any(h["rows"] > 1 for h in model["histories"])
    with oel_plot_context(style_name="oel_light"):
        fig = Figure(figsize=(12, 7.6 if has_history else 4.9), dpi=120)
        FigureCanvasAgg(fig)
        fig.set_facecolor("white")
        grid = fig.add_gridspec(
            2 if has_history else 1,
            2,
            left=0.083,
            right=0.972,
            wspace=0.23,
            hspace=0.54,
            bottom=0.13 if has_history else 0.19,
            top=0.85 if has_history else 0.77,
        )
        left, right = fig.add_subplot(grid[0, 0]), fig.add_subplot(grid[0, 1])
        fig.text(0.035, 0.94 if has_history else 0.915, "Ensemble overview", fontsize=19, weight="bold")
        pop = model["population"]
        fig.text(
            0.965,
            0.94 if has_history else 0.915,
            f"{model['complete']:,} complete pairs  /  {pop['rows']:,} rows in scope",
            ha="right",
            weight="bold",
            fontsize=12,
        )
        low, high = _range(*model["bounds"][:2])
        bot, top = _range(*model["bounds"][2:])
        grid_counts = np.zeros((n, n))
        for i, j, count, _ in model["cells"]:
            grid_counts[j, i] = count
        colors = LinearSegmentedColormap.from_list("count", ["#74cdc5", "#009593", "#144d7c", "#132746"])
        left.grid(False)
        left.pcolormesh(
            np.linspace(low, high, n + 1),
            np.linspace(bot, top, n + 1),
            np.ma.masked_equal(grid_counts, 0),
            norm=LogNorm(vmin=1, vmax=max(2, grid_counts.max())),
            cmap=colors,
        )
        left.set_title(
            f"Rows per cell   /   1 – {int(grid_counts.max()):,} · log scale", loc="left", y=1.0, fontsize=12
        )
        ramp = left.inset_axes([0.74, 1.042, 0.26, 0.032])
        ramp.pcolormesh(np.linspace(0.0, 1.0, 128)[None, :], cmap=colors)
        ramp.axis("off")
        for name in ("y_max", "y_min"):
            i, j = model["extremes"][name]["cell"]
            direction = 1 if name == "y_max" else -1
            if (
                grid_counts[j, i] == 1
                and n >= 16
                and j in (0, n - 1)
                and not grid_counts[[j - direction * k for k in range(1, min(n, 8))]].any()
            ):
                point = (low + (i + 0.5) * (high - low) / n, bot + (j + 0.5) * (top - bot) / n)
                left.annotate(
                    f"1 row   ·   {model['extremes'][name]['value']:.6g}",
                    point,
                    xytext=(10 if i < n / 2 else -10, -direction * 22),
                    textcoords="offset points",
                    ha="left" if i < n / 2 else "right",
                    va="center",
                    color="#9c1948",
                    weight="bold",
                    fontsize=10,
                    arrowprops={"arrowstyle": "-", "color": "#9c1948"},
                )
        cells = [(i, q) for i, q in enumerate(model["quantiles"]["by_x"]) if q]
        for i, (q05, q50, q95) in cells:
            mid = low + (i + 0.5) * (high - low) / n
            right.vlines(mid, q05, q95, color="#86c9c5", lw=min(10, 210 / n))
            right.plot(mid, q50, "o", color="#143b60", ms=min(6, 220 / n))
        if not cells:
            right.text(0.5, 0.5, "Undefined · zero total weight", transform=right.transAxes, ha="center")
        right.set_title(
            ("Weighted" if spec["weighted"] else "Empirical") + " median   /   5th to 95th percentiles",
            loc="left",
            fontsize=12,
        )
        for ax in (left, right):
            ax.set_xlim(low, high)
            ax.set_xlabel(label(x))
            ax.set_ylabel(label(y))
            ax.xaxis.set_major_locator(MaxNLocator(6, prune="both"))
            ax.yaxis.set_major_locator(MaxNLocator(6))
        if has_history:
            ax = fig.add_subplot(grid[1, :])
            _history(ax, model)
            ax.set_ylabel(label(y))
        fig.text(
            0.035,
            0.033,
            f"Missing pairs {model['missing']:,}     Failed {pop['failed']:,}     Invalid {pop['invalid']:,}     Deferred {pop['deferred']:,}     Rejected {pop['rejected']:,}",
            fontsize=10,
        )
        fig.text(0.965, 0.033, "OEL    /    " + digest[:12], ha="right", fontsize=10)
        scope = [f"{k}={v}" for k, v in spec["where"].items()]
        if spec["through"] is not None:
            scope.append(f"Available through {spec['through']} s")
        if scope:
            msg = "    ·    ".join(scope)
            fig.text(
                0.035,
                0.906 if has_history else 0.865,
                msg if len(msg) < 112 else "Filtered population    /    See summary.json for the exact scope",
                fontsize=10,
            )
        fig.savefig(root / "figure.png")
        fig.savefig(root / "figure.svg", metadata={"Date": None})
        rects = []
        for ax in (left, right):
            a, b, w, h = ax.get_position().bounds
            rects.append([a, 1 - b - h, w, h])
        return rects


def viewer(root, model, digest, rects):
    png = base64.b64encode((root / "figure.png").read_bytes()).decode()
    data = dict(overview=model, overview_sha256=digest, rects=rects, png=png)
    (root / "viewer.html").write_text(offline_document("ensemble_viewer.html", data), encoding="utf8")
