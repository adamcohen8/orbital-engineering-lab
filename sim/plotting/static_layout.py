"""Physical spacing for static panel grids with figure-level titles and legends."""

from __future__ import annotations

import textwrap
from typing import Any

from sim.plotting.style import tight_layout_oel_figure

# All distances are typographic points. Keep spacing independent of grid height.
_EDGE = 8
_GAP = 10
_FOOTER_GAP = 6
_SUBTITLE_GAP = 5


def _fit_heading(artist, width_px):
    """Keep authored line breaks and font size. Measure before wrapping."""
    original = artist.get_text()
    if not original or "$" in original:
        return
    lines = original.splitlines()
    columns = max(map(len, lines))
    for _ in range(8):
        width = artist.get_window_extent().width
        if width <= width_px or columns <= 1:
            break
        columns = max(1, min(columns - 1, int(columns * width_px / width)))
        artist.set_text("\n".join(textwrap.fill(line, columns) for line in lines))


def panel_legend(fig: Any, handles, labels, *, max_columns=6, **options):
    """Fit the widest column count that leaves room on both sides of the page."""
    if not labels:
        return None
    limit = fig.bbox.width - 2 * _GAP * fig.dpi / 72
    for columns in range(min(len(labels), max_columns), 0, -1):
        legend = fig.legend(
            handles,
            labels,
            ncols=columns,
            loc="lower center",
            borderaxespad=0,
            **options,
        )
        if legend.get_window_extent().width <= limit or columns == 1:
            return legend
        legend.remove()


def layout_static_panels(fig: Any, *, subtitle=None, legend=None, above=False, right=1.0, constrained=False) -> None:
    """Reserve the actual label stack once, then give the remaining area to axes."""
    height = fig.get_figheight() * 72
    pt = 72 / fig.dpi
    footer = next((t for t in fig.texts if t.get_gid() == "oel_artifact_footer"), None)
    # Review renderers attach their 6.5 pt footer only after constructing the grid.
    bottom = footer.get_window_extent().y1 * pt if footer is not None else 0.005 * height + 8
    title = getattr(fig, "_suptitle", None)
    for heading in (title, subtitle):
        if heading is not None:
            _fit_heading(heading, fig.bbox.width - 2 * _GAP / pt)
    extra_top = 0.0
    if title is not None and not constrained:
        title.set_y(1 - _EDGE / height)
        if subtitle is not None:
            subtitle.set_y((title.get_window_extent().y0 * pt - _SUBTITLE_GAP) / height)
            extra_top += _SUBTITLE_GAP + subtitle.get_window_extent().height * pt
    if legend is not None:
        legend_height = legend.get_window_extent().height * pt
        if above:
            legend.set_loc("upper center")
            start = title.get_window_extent().y0 * pt - extra_top if title is not None else height - _EDGE
            legend.set_bbox_to_anchor((0.5, (start - _SUBTITLE_GAP) / height))
            extra_top += _SUBTITLE_GAP + legend_height
        else:
            bottom += _FOOTER_GAP
            legend.set_bbox_to_anchor((0.5, bottom / height))
            bottom += legend_height

    if constrained:
        # Constrained layout adds a pad at each adjoining edge of the title
        # and grid, but only one pad below the last axis. It handles the title.
        pad = 6
        base = (bottom + _GAP - pad) / height
        if base > 0.43:
            raise ValueError("Legend too large for the layout. Shorten labels or split panels")
        fig.get_layout_engine().set(rect=(0.018, base, 0.964, 1 - base), h_pad=pad / 72, w_pad=0.13)
    else:
        # tight_layout already accounts for the suptitle and its padding.
        fig._oel_panel_rect = (0.0, bottom / height, right, 1 - extra_top / height)
        refit_static_panels(fig)


def refit_static_panels(fig: Any, *, reserve_right=False) -> None:
    """Preserve figure reservations when quality checks move a legend or rotate ticks."""
    from matplotlib import rcParams

    left, bottom, right, top = fig._oel_panel_rect
    if reserve_right:
        right = min(right, 0.78)
    tight_layout_oel_figure(fig, rect=(left, bottom, right, top), pad=_GAP / rcParams["font.size"], h_pad=1.3)
