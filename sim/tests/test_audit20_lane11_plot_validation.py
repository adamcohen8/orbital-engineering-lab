from __future__ import annotations

import json
import sqlite3
from contextlib import closing
from pathlib import Path

import pytest

from sim.plotting.animation_quality import AnimationQualityPolicy
from sim.plotting.quality import PlotQualityPolicy
from sim.review.plot import main as review_plot_main
from sim.review.plotting import EvidencePlotter, ReviewPlotSpec, _validate_plot_spec
from sim.review.workspace import ReviewQueryResult, ReviewWorkspace


def _result(rows: list[dict[str, object]]) -> ReviewQueryResult:
    return ReviewQueryResult(
        columns=list(rows[0]) if rows else [],
        rows=rows,
        row_count=len(rows),
        truncated=False,
    )


def test_plot_validation_rejects_rows_without_plottable_x_values() -> None:
    spec = ReviewPlotSpec(sql="SELECT", x_column="time_s", y_columns=["value"])

    with pytest.raises(ValueError, match="no finite value paired"):
        _validate_plot_spec(spec, _result([{"time_s": None, "value": 1.0}]))


def test_plot_validation_rejects_degenerate_heatmap_categories() -> None:
    spec = ReviewPlotSpec(
        sql="SELECT",
        x_column="time_s",
        y_columns=["value"],
        group_column="series",
        plot_type="heatmap",
    )

    with pytest.raises(ValueError, match="non-null x category"):
        _validate_plot_spec(
            spec,
            _result([{"time_s": None, "series": None, "value": 1.0}]),
        )

    with pytest.raises(ValueError, match="non-null x category"):
        _validate_plot_spec(
            spec,
            _result([{"time_s": float("nan"), "series": "A", "value": 1.0}]),
        )


def test_heatmap_rejects_multiple_color_columns() -> None:
    spec = ReviewPlotSpec(
        sql="SELECT", x_column="category", y_columns=["value", "other"],
        group_column="series", plot_type="heatmap",
    )
    result = _result([{"category": "x", "series": "y", "value": 1.0, "other": 2.0}])
    with pytest.raises(ValueError, match="exactly one y_column"):
        _validate_plot_spec(spec, result)


def test_heatmap_rejects_conflicting_finite_cells_and_accepts_missing_values() -> None:
    spec = ReviewPlotSpec(
        sql="SELECT", x_column="category", y_columns=["value"], group_column="series", plot_type="heatmap"
    )
    rows = [
        {"category": "x", "series": "y", "value": None},
        {"category": "x", "series": "y", "value": 2.0},
    ]
    _validate_plot_spec(spec, _result(rows))
    with pytest.raises(ValueError, match="Aggregate duplicate cells"):
        _validate_plot_spec(spec, _result([*rows, {**rows[1], "value": 3.0}]))


@pytest.fixture
def auto_plot_sql(tmp_path: Path) -> str:
    review_dir = tmp_path / "review"
    review_dir.mkdir()
    with closing(sqlite3.connect(review_dir / "run.sqlite")) as connection:
        connection.execute("CREATE TABLE samples (time_s REAL, range_km REAL)")
        connection.executemany("INSERT INTO samples VALUES (?, ?)", [(0, 3), (1, 2)])
        connection.commit()
    return "SELECT time_s, range_km FROM samples ORDER BY time_s"


def test_review_auto_plot_respects_explicit_y_when_inferring_x(tmp_path: Path, auto_plot_sql: str) -> None:
    with ReviewWorkspace.open(tmp_path) as workspace:
        artifact = EvidencePlotter(workspace).auto(sql=auto_plot_sql, y="time_s")
    assert artifact.spec.x_column == "range_km"
    assert artifact.spec.y_columns == ["time_s"]
    assert artifact.spec.title == "time_s vs range_km"


@pytest.mark.parametrize("dry_run", [True, False])
def test_review_plot_cli_infers_from_one_query_with_explicit_x(
    tmp_path: Path, auto_plot_sql: str, monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str], dry_run: bool,
) -> None:
    original_query = ReviewWorkspace.query
    calls = []

    def query(workspace, sql, *args, **kwargs):
        if sql == auto_plot_sql:
            calls.append(sql)
        return original_query(workspace, sql, *args, **kwargs)

    monkeypatch.setattr(ReviewWorkspace, "query", query)
    args = [str(tmp_path), "--sql", auto_plot_sql, "--x", "range_km", "--json"]
    if dry_run:
        args.append("--dry-run")
    assert review_plot_main(args) == 0
    payload = json.loads(capsys.readouterr().out)
    assert calls == [auto_plot_sql]
    assert payload["row_count"] == 2
    assert payload["spec"]["x_column"] == "range_km"
    assert payload["spec"]["y_columns"] == ["time_s"]
    assert payload["spec"]["title"] == "time_s vs range_km"
    if not dry_run:
        assert Path(payload["path"]).is_file()


def test_plot_validation_rejects_nonpositive_render_bounds() -> None:
    result = _result([{"time_s": 0.0, "value": 1.0}])

    with pytest.raises(ValueError, match="max_rows"):
        _validate_plot_spec(
            ReviewPlotSpec(sql="SELECT", x_column="time_s", y_columns=["value"], max_rows=0),
            result,
        )
    with pytest.raises(ValueError, match="dpi"):
        _validate_plot_spec(
            ReviewPlotSpec(sql="SELECT", x_column="time_s", y_columns=["value"], dpi=0),
            result,
        )


@pytest.mark.parametrize(
    "kwargs",
    [
        {"collision_padding_px": -1.0},
        {"canvas_margin_px": float("nan")},
        {"max_inside_legend_entries": -1},
    ],
)
def test_plot_quality_policy_rejects_invalid_geometry_limits(kwargs: dict[str, object]) -> None:
    with pytest.raises(ValueError):
        PlotQualityPolicy(**kwargs)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"contact_sheet_thumbnail_width_px": 0},
        {"camera_span_relative_tolerance": -1.0},
        {"max_reported_failed_frames": -1},
    ],
)
def test_animation_quality_policy_rejects_invalid_limits(kwargs: dict[str, object]) -> None:
    with pytest.raises(ValueError):
        AnimationQualityPolicy(**kwargs)


def test_categorical_renderers_preserve_display_labels_after_quality_formatting() -> None:
    import matplotlib

    matplotlib.use("Agg", force=True)
    import matplotlib.pyplot as plt

    from sim.review.plotting import _draw_plot

    bar_fig, bar_ax = plt.subplots()
    bar_spec = ReviewPlotSpec(sql="SELECT", x_column="category", y_columns=["value"], plot_type="bar")
    bar_result = _result([
        {"category": "alpha", "value": 1.0},
        {"category": "beta", "value": 2.0},
    ])
    _draw_plot(bar_ax, bar_result, bar_spec)
    bar_labels_before = [label.get_text() for label in bar_ax.get_xticklabels()]
    from sim.plotting.quality import apply_plot_quality_policy

    apply_plot_quality_policy(bar_fig)
    bar_labels_after = [label.get_text() for label in bar_ax.get_xticklabels()]
    plt.close(bar_fig)

    heat_fig, heat_ax = plt.subplots()
    heat_spec = ReviewPlotSpec(
        sql="SELECT", x_column="time_s", y_columns=["value"], group_column="series", plot_type="heatmap"
    )
    heat_result = _result([
        {"time_s": "t0", "series": "A", "value": 1.0},
        {"time_s": "t0", "series": "B", "value": 2.0},
    ])
    _draw_plot(heat_ax, heat_result, heat_spec)
    apply_plot_quality_policy(heat_fig)
    heat_x_labels = [label.get_text() for label in heat_ax.get_xticklabels()]
    heat_y_labels = [label.get_text() for label in heat_ax.get_yticklabels()]
    plt.close(heat_fig)

    assert bar_labels_before == ["alpha", "beta"]
    assert bar_labels_after == bar_labels_before
    assert heat_x_labels == ["t0"]
    assert heat_y_labels == ["A", "B"]


def test_heatmap_quality_does_not_create_colorbar_x_tick_labels() -> None:
    import matplotlib

    matplotlib.use("Agg", force=True)
    import matplotlib.pyplot as plt

    from sim.plotting.quality import apply_plot_quality_policy
    from sim.review.plotting import _draw_plot

    result = _result([
        {"time_s": "t0", "series": "A", "value": 1.0},
        {"time_s": "t0", "series": "B", "value": 2.0},
    ])
    spec = ReviewPlotSpec(
        sql="SELECT", x_column="time_s", y_columns=["value"], group_column="series", plot_type="heatmap"
    )
    fig, ax = plt.subplots()
    _draw_plot(ax, result, spec)
    apply_plot_quality_policy(fig)
    colorbar = next(axis for axis in fig.axes if axis.get_label() == "<colorbar>")
    assert not any(label.get_text() for label in colorbar.get_xticklabels())
    plt.close(fig)


def test_grouped_review_bars_use_shared_categories_and_group_labels() -> None:
    from matplotlib.figure import Figure

    from sim.review.plotting import _draw_plot

    spec = ReviewPlotSpec(
        sql="SELECT", x_column="category", y_columns=["value"], group_column="series", plot_type="bar"
    )
    result = _result([
        {"category": "alpha", "series": 0, "value": 1.0},
        {"category": "beta", "series": 0, "value": 2.0},
        {"category": "beta", "series": 1, "value": 4.0},
    ])
    ax = Figure().subplots()
    _draw_plot(ax, result, spec)
    assert len(ax.lines) == 0
    assert [label.get_text() for label in ax.get_xticklabels()] == ["alpha", "beta"]
    first, second = ax.containers
    assert (first.get_label(), second.get_label()) == ("0", "1")
    assert [patch.get_height() for patch in first] == [1.0, 2.0]
    assert [patch.get_height() for patch in second] == [4.0]
    assert first[1].get_x() < second[0].get_x()


def test_grouped_review_bar_validation_rejects_duplicate_category_in_group() -> None:
    spec = ReviewPlotSpec(
        sql="SELECT", x_column="category", y_columns=["value"], group_column="series", plot_type="bar"
    )
    with pytest.raises(ValueError, match="one row per x category and group"):
        _validate_plot_spec(spec, _result([
            {"category": "alpha", "series": "A", "value": 1.0},
            {"category": "alpha", "series": "A", "value": 2.0},
        ]))


def test_grouped_review_histograms_render_counts_on_shared_bins() -> None:
    from matplotlib.figure import Figure

    from sim.review.plotting import _draw_plot

    spec = ReviewPlotSpec(
        sql="SELECT", x_column="", y_columns=["value"], group_column="series", plot_type="histogram"
    )
    result = _result([
        {"series": "low", "value": 1.0}, {"series": "low", "value": 1.5},
        {"series": "high", "value": 5.0}, {"series": "high", "value": 5.0},
        {"series": "missing", "value": None},
    ])
    ax = Figure().subplots()
    _draw_plot(ax, result, spec)
    assert len(ax.lines) == 0
    low, high, missing = ax.containers
    assert ax.get_legend_handles_labels()[1] == ["low", "high", "missing"]
    assert sum(patch.get_height() for patch in low) == 2
    assert sum(patch.get_height() for patch in high) == 2
    assert low[0].get_height() == 2
    assert high[-1].get_height() == 2
    assert all(patch.get_height() == 0 for patch in missing)
    assert [right.get_x() - left.get_x() for left, right in zip(low, high)] == pytest.approx(
        [patch.get_width() for patch in low]
    )


def test_sparse_review_heatmap_rejects_excessive_dense_grid() -> None:
    spec = ReviewPlotSpec(
        sql="SELECT", x_column="category", y_columns=["value"], group_column="series", plot_type="heatmap"
    )
    result = _result([{"category": i, "series": i, "value": 1.0} for i in range(1001)])
    with pytest.raises(ValueError, match="Filter or bin categories.*1,000,000 cells"):
        _validate_plot_spec(spec, result)


def test_review_heatmap_limits_tick_labels_without_discarding_cells() -> None:
    import numpy as np
    from matplotlib.figure import Figure

    from sim.review.plotting import _draw_plot

    spec = ReviewPlotSpec(
        sql="SELECT", x_column="category", y_columns=["value"], group_column="series", plot_type="heatmap",
        y_label="Group",
    )
    result = _result([
        {"category": f"C{i}", "series": f"G{i}", "value": i + 1.0}
        for i in range(20)
    ])
    fig = Figure()
    ax = fig.subplots()
    _draw_plot(ax, result, spec)
    pixels = ax.images[0].get_array()
    assert pixels.shape == (20, 20)
    assert np.ma.count(pixels) == 20
    assert pixels[-1, -1] == 20.0
    assert len(ax.get_xticklabels()) <= 10
    assert len(ax.get_yticklabels()) <= 10
    assert ax.get_xticklabels()[-1].get_text() == "C19"
    assert ax.get_yticklabels()[-1].get_text() == "G19"
    assert fig.axes[1].get_ylabel() == "value"
