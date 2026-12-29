from __future__ import annotations

import pytest

try:
    import matplotlib

    matplotlib.use("Agg")
except Exception as exc:  # pragma: no cover - depends on the optional plotting stack
    pytest.skip(f"matplotlib is not usable in this environment: {exc}", allow_module_level=True)

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.transforms import Bbox

from sim.plotting import quality
from sim.plotting.quality import (
    PlotQualityPolicy,
    StableEngineeringFormatter,
    apply_plot_quality_policy,
    apply_stable_axis_format,
    assess_plot_quality,
)
from sim.plotting.style import add_artifact_footer, artifact_metadata


def test_fixed_resolution_formatter_is_axis_wide_and_suppresses_negative_zero() -> None:
    formatter = StableEngineeringFormatter(decimal_places=2, scale_exponent=0)

    assert formatter(1.2) == "1.20"
    assert formatter(1.234) == "1.23"
    assert formatter(-0.0001) == "0.00"
    assert formatter.get_offset() == ""


def test_shared_engineering_formatter_uses_one_axis_exponent() -> None:
    formatter = StableEngineeringFormatter(decimal_places=1, scale_exponent=-6)

    assert formatter(2.5e-6) == "2.5"
    assert formatter(4.0e-6) == "4.0"
    assert formatter.get_offset() == r"$\times 10^{-6}$"


def test_axis_formatting_derives_precision_from_one_nice_tick_interval() -> None:
    fig, ax = plt.subplots(figsize=(5, 3))
    ax.plot([0.0, 1.0], [0.0, 0.01])

    decision = apply_stable_axis_format(ax, "y")
    fig.canvas.draw()
    labels = [label.get_text() for label in ax.get_yticklabels() if label.get_text()]
    plt.close(fig)

    assert decision is not None
    assert decision.formatter_kind == "fixed_resolution"
    assert decision.decimal_places >= 2
    assert labels
    assert len({len(label.partition(".")[2]) for label in labels}) == 1


def test_axis_formatting_uses_shared_engineering_scale_for_small_values() -> None:
    fig, ax = plt.subplots(figsize=(5, 3))
    ax.plot([0.0, 1.0], [1.0e-7, 8.0e-7])

    decision = apply_stable_axis_format(ax, "y")
    fig.canvas.draw()
    offset = ax.yaxis.get_major_formatter().get_offset()
    plt.close(fig)

    assert decision is not None
    assert decision.formatter_kind == "shared_engineering"
    assert decision.scale_exponent == -6
    assert offset == r"$\times 10^{-6}$"


def test_quality_policy_formats_after_equal_aspect_resolves_final_limits() -> None:
    fig, ax = plt.subplots(figsize=(5, 3))
    ax.plot([-3.0, -2.5], [0.0, 0.1])
    ax.set_aspect("equal", adjustable="datalim")

    report = apply_plot_quality_policy(fig)
    labels = [
        label.get_text()
        for value, label in zip(ax.get_yticks(), ax.get_yticklabels())
        if min(ax.get_ylim()) <= float(value) <= max(ax.get_ylim()) and label.get_text()
    ]
    plt.close(fig)

    assert report.automated_status == "passed"
    assert len(labels) == len(set(labels))


def test_quality_assessment_detects_overlapping_and_clipped_text() -> None:
    fig, ax = plt.subplots(figsize=(4, 3))
    ax.plot([0.0, 1.0], [0.0, 1.0])
    fig.text(0.5, 0.5, "first overlapping label", ha="center")
    fig.text(0.5, 0.5, "second overlapping label", ha="center")
    fig.text(-0.10, 0.8, "clipped label")

    issues = assess_plot_quality(fig)
    plt.close(fig)

    check_ids = {issue.check_id for issue in issues}
    assert "text_overlap" in check_ids
    assert "text_inside_canvas" in check_ids


def test_text_overlaps_preserve_issue_order_padding_and_legend_exclusions() -> None:
    boxes = [
        quality._TextBox("a", "title", None, Bbox.from_extents(0, 0, 10, 10)),
        quality._TextBox("b", "legend", None, Bbox.from_extents(0, 0, 10, 10)),
        quality._TextBox("c", "annotation", None, Bbox.from_extents(3, 2, 12, 14)),
        quality._TextBox("d", "legend", None, Bbox.from_extents(5, 6, 8, 12)),
        quality._TextBox("e", "annotation", None, Bbox.from_extents(9, 2, 12, 6)),
    ]

    issues = quality._text_overlap_issues(boxes, policy=PlotQualityPolicy(collision_padding_px=1.0))

    assert [(issue.artists, issue.value["overlap_width_px"], issue.value["overlap_height_px"]) for issue in issues] == [
        (("a", "c"), 7.0, 8.0),
        (("b", "d"), 3.0, 4.0),
        (("c", "e"), 3.0, 4.0),
    ]


@pytest.mark.parametrize("vertical", [False, True])
@pytest.mark.parametrize("padding", [0.0, 1.0, np.nextafter(1.0, 0.0)])
def test_text_overlap_sweep_matches_display_order_all_pairs(vertical, padding):
    boxes = []
    for i in range(120):
        position = (i * 41) % 120
        x, y = float(position * 5), float(i % 3)
        width, height = (6.0 if i % 2 else 15.0), 8.0
        if vertical:
            x, y, width, height = y, x, height, width
        box = Bbox.from_bounds(x, y, width, height)
        boxes.append(quality._TextBox(str(i), "legend" if i % 5 == 0 else "x_tick", None, box))

    expected = []
    for i, a in enumerate(boxes):
        for b in boxes[i + 1:]:
            if a.kind != b.kind:
                continue
            w = float(min(a.bbox.x1, b.bbox.x1) - max(a.bbox.x0, b.bbox.x0))
            h = float(min(a.bbox.y1, b.bbox.y1) - max(a.bbox.y0, b.bbox.y0))
            if w > padding and h > padding:
                expected.append(((a.key, b.key), w, h))
    issues = quality._text_overlap_issues(boxes, policy=PlotQualityPolicy(collision_padding_px=padding))
    assert expected
    assert [(issue.artists, issue.value["overlap_width_px"], issue.value["overlap_height_px"])
            for issue in issues] == expected


def test_text_overlap_nonfinite_bounds_keep_scalar_orientation():
    boxes = [
        quality._TextBox(str(i), "annotation", None, Bbox.from_extents(0, i * 20, 10, i * 20 + 10))
        for i in range(40)
    ]
    boxes.append(quality._TextBox("nan", "annotation", None, Bbox.from_extents(0, np.nan, 10, 10)))
    issues = quality._text_overlap_issues(boxes, policy=PlotQualityPolicy())
    assert [(issue.artists, issue.value) for issue in issues] == [
        (("0", "nan"), {"overlap_width_px": 10.0, "overlap_height_px": 10.0})
    ]


def test_legend_coverage_matches_scalar_containment_at_edges_and_gaps() -> None:
    vertices = np.array([
        [0, -1], [1, 1], [0, 1], [1, -1], [0.5, 0], [np.nextafter(1.0, 2.0), 0],
        [np.nan, 0], [1, np.nan], [np.inf, 1], [0, -np.inf],
    ])

    class OpenBox(Bbox):
        def contains(self, x, y):
            return self.fully_contains(x, y)

    for bbox in (Bbox([[0, -1], [1, 1]]), Bbox([[1, 1], [0, -1]]), OpenBox([[0, -1], [1, 1]])):
        for points in (vertices, vertices[::-2], vertices[:0], np.ma.array(vertices, mask=False)):
            expected = sum(1 for x, y in points if bbox.contains(float(x), float(y)))
            assert quality._count_legend_vertices(points, bbox) == expected


def test_quality_policy_reflows_axis_margins_after_formatting() -> None:
    fig, ax = plt.subplots(figsize=(8, 4))
    try:
        ax.plot([0.0, 10.0], [2145.0005, 2145.0025])
        ax.set_ylabel("Recorded distance (m)")
        fig.tight_layout()
        limits = ax.get_ylim()
        report = apply_plot_quality_policy(fig)
        assert report.automated_status == "passed", report.issues
        assert "reflowed layout for clipped axis text" in report.repairs
        assert ax.get_ylim() == limits
    finally:
        plt.close(fig)


def test_quality_assessment_detects_below_minimum_font_size() -> None:
    fig, ax = plt.subplots(figsize=(4, 3))
    ax.plot([0.0, 1.0], [0.0, 1.0])
    fig.text(0.5, 0.5, "too small", fontsize=5)

    issues = assess_plot_quality(fig)
    plt.close(fig)

    assert any(issue.check_id == "minimum_font_size" for issue in issues)


def test_quality_policy_allows_readable_compact_provenance_footer() -> None:
    fig, ax = plt.subplots(figsize=(6, 3))
    ax.plot([0.0, 1.0], [0.0, 1.0])
    add_artifact_footer(
        fig,
        metadata=artifact_metadata(scenario_name="quality", version_text="0.25.0"),
        artifact_id="quality_footer",
    )

    issues = assess_plot_quality(fig)
    plt.close(fig)

    assert not any(issue.check_id == "minimum_font_size" and "footer" in issue.artists[0] for issue in issues)


def test_quality_policy_moves_obstructive_legend_and_records_repair() -> None:
    fig, ax = plt.subplots(figsize=(5, 3))
    x_values = [0.0, 0.5, 1.0]
    for index in range(5):
        ax.plot(x_values, [0.4 + index * 0.01] * 3, label=f"series {index}")
    ax.legend(loc="center")

    report = apply_plot_quality_policy(fig)
    legend = ax.get_legend()
    plt.close(fig)

    assert legend is not None
    assert any("moved legend outside" in repair for repair in report.repairs)
    assert report.policy_version == 1
    assert report.visual_qa_status == "pending_agent_review"
    assert report.numeric_formatting


def test_quality_assessment_detects_figure_legend_over_axes() -> None:
    fig, axes = plt.subplots(1, 2, figsize=(6, 3))
    for index, ax in enumerate(axes):
        ax.plot([0.0, 1.0], [float(index), float(index + 1)], label=f"series {index}")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="center")

    issues = assess_plot_quality(fig)
    plt.close(fig)

    assert any(issue.check_id == "figure_legend_axes_obstruction" for issue in issues)


def test_quality_policy_repairs_long_categorical_tick_labels() -> None:
    fig, ax = plt.subplots(figsize=(5, 3))
    labels = [
        "very long category alpha",
        "very long category beta",
        "very long category gamma",
        "very long category delta",
    ]
    ax.bar(labels, [1.0, 2.0, 3.0, 4.0])
    ax.set_title("Long category labels")

    report = apply_plot_quality_policy(fig)
    rotations = {float(label.get_rotation()) for label in ax.get_xticklabels()}
    plt.close(fig)

    assert report.automated_status == "passed"
    assert any("rotated categorical" in repair for repair in report.repairs)
    assert rotations == {65.0}


def test_quality_report_is_manifest_ready_and_preserves_unresolved_failures() -> None:
    fig, ax = plt.subplots(figsize=(4, 3))
    ax.plot([0.0, 1.0], [0.0, 1.0])
    fig.text(0.5, 0.5, "same location")
    fig.text(0.5, 0.5, "same location")
    policy = PlotQualityPolicy(auto_repair=False)

    payload = apply_plot_quality_policy(fig, policy=policy).to_dict()
    plt.close(fig)

    assert payload["policy_id"] == "oel.agent_strict"
    assert payload["policy_version"] == 1
    assert payload["automated_status"] == "failed"
    assert "text_overlap" in payload["failed_checks"]
    assert payload["visual_review_required"] is True
    assert payload["visual_qa_status"] == "pending_agent_review"


def test_small_density_axis_excludes_outside_ticks():
    from sim.plotting.quality import _tick_is_in_view
    assert not _tick_is_in_view(2.30e-10, (2.25e-10, 2.29e-10))
    assert _tick_is_in_view(2.27e-10, (2.25e-10, 2.29e-10))


def test_figure_legend_cannot_cover_axis_label_outside_data_area() -> None:
    fig, ax = plt.subplots(figsize=(6, 4))
    try:
        fig.subplots_adjust(bottom=0.35)
        ax.set_xlabel("Time in seconds")
        ax.plot([0, 1], [0, 1], label="Range")
        fig.canvas.draw()
        label = ax.xaxis.label.get_window_extent()
        center = fig.transFigure.inverted().transform(label.get_points().mean(axis=0))
        fig.legend(loc="center", bbox_to_anchor=center)
        issues = assess_plot_quality(fig)
        assert any(i.check_id == "figure_legend_text_obstruction" and "axes[0].x_label" in i.artists for i in issues)
        assert not any(i.check_id == "figure_legend_axes_obstruction" for i in issues)
    finally:
        plt.close(fig)


@pytest.mark.parametrize("dpi", [90, 160, 240])
@pytest.mark.parametrize("above", [True, False])
def test_panel_margins_survive_legend_repair_at_multiple_resolutions(dpi, above):
    from sim.plotting.static_layout import layout_static_panels, panel_legend

    fig, ax = plt.subplots(figsize=(8, 5), dpi=dpi)
    try:
        (line,) = ax.plot([0, 0.5, 1], [0, 0.5, 1], label="Signal")
        ax.set_xlabel("Time (s)")
        ax.set_title("Recorded history")
        ax.legend(loc="center")
        heading = fig.suptitle("A comparison\nover the full record")
        note = fig.text(0.5, 1, "Retained samples only", ha="center", va="top", fontsize=9)
        legend = panel_legend(fig, [line], ["Series"])
        layout_static_panels(fig, subtitle=note, legend=legend, above=above)
        add_artifact_footer(fig, metadata=artifact_metadata(artifact_id="spacing"))
        report = apply_plot_quality_policy(fig)
        assert report.automated_status == "passed"
        assert any("moved legend outside" in repair for repair in report.repairs)
        r = fig.canvas.get_renderer()
        box = ax.get_tightbbox(r)
        key = legend.get_window_extent(r)
        description = note.get_window_extent(r)
        pt = 72 / dpi
        assert 3 <= (heading.get_window_extent(r).y0 - description.y1) * pt <= 7
        if above:
            assert 3 <= (description.y0 - key.y1) * pt <= 7
            assert 8 <= (key.y0 - box.y1) * pt <= 16
        else:
            assert 8 <= (description.y0 - box.y1) * pt <= 16
            assert 7 <= (box.y0 - key.y1) * pt <= 14
            assert (key.y0 - fig.texts[-1].get_window_extent(r).y1) * pt >= 4
    finally:
        plt.close(fig)
