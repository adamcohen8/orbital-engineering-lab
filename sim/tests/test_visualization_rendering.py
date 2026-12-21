"""Compare the drawn artists with hand-counted evidence and verify portable bundles."""

import json
from xml.etree import ElementTree

import numpy as np
import pytest

from sim.plotting.scientific_view import scientific_figure
from sim.review.visual_rendering import render, verify_bundle
from sim.review.visual_science import sample_packet
from sim.review.visualization import inspect_source, main, plan


def packet(**cols):
    units = dict(time_s="s", heat="K", xx="m^2", xy="m*m", yy="m^2", status=None)
    roles = dict(time_s="coordinate", w="weight", score="relative_support", status="status", p="probability")
    fields = {
        k: dict(
            role=roles.get(k, "measurement"), unit=units.get(k, "1" if k in ("w", "score", "p") else "m"), definition=k
        )
        for k in cols
    }
    rows = [dict(zip(cols, r, strict=True)) for r in zip(*cols.values(), strict=True)]
    return sample_packet(fields, rows, provenance="Hand-counted fixture")


def layer(mark="point", x="time_s", y="y", **params):
    return dict(source="arc", mark=mark, x=x, **({} if mark == "distribution" else dict(y=y)), **params)


def panel(*layers, **opts):
    return dict(type="cartesian", layers=list(layers), **opts)


def view(src, *panels, **opts):
    spec = inspect_source(src)["example_spec"]
    spec.update(panels=[dict(p, id=f"chart{i}") for i, p in enumerate(panels)], outputs=["png", "svg"])
    spec.update(opts)
    return plan(spec, {"arc": src})


def test_weighted_edges_quantiles_and_sparse_table(tmp_path):
    src = packet(
        time_s=[0, 0, 0, 1, 2, 2, 2],
        y=[4, 0, 2, None, 3, 1, 5],
        w=[2, 1, 1, 1, 1, 1, 2],
        status=["ok"] * 3 + ["failed", "ok", "ok", "ok"],
    )
    band = layer(
        "band",
        quantiles=[0.25, 0.75],
        max_gap=3,
        weight="w",
        interval=dict(kind="empirical_quantiles", definition="inverse CDF"),
    )
    dist = layer("distribution", x="y", edges=[0, 2, 4, 5], weight="w")
    saved = view(src, panel(band), panel(dist))
    series = saved["data"]["panels"]["chart0"][0]
    assert series["limits"] == [[0, 4], None, [1, 5]]
    assert series["membership"][0] == dict(indices=[1, 2, 0], weights=[1, 1, 2], total_weight=4)
    with scientific_figure(saved) as (fig, _, _):
        a, b = fig.axes
        assert len(a.collections) == 2
        np.testing.assert_allclose(a.collections[1].get_segments()[0], [[2, 1], [2, 5]])
        np.testing.assert_array_equal(b.patches[0].get_data().values, [2, 2, 4])
    root = tmp_path / "plot"
    receipt = render(saved, {"arc": src}, expected_sha256=saved["sha256"], output=root)
    first, second = json.loads((root / "table.json").read_text())
    assert first["statuses"] == second["statuses"] == dict(ok=6, failed=1)
    assert first["total"] == 7 and second["values"]["missing"] == 1
    assert all(c["automated_status"] == "passed" for c in receipt["quality"].values())
    assert not ElementTree.parse(root / "figure.svg").findall(".//{*}image")
    assert (root / "figure.png").read_bytes().startswith(b"\x89PNG")
    assert receipt["visual_review_required"]
    kwargs = dict(expected_receipt_sha256=receipt["receipt_sha256"])
    verify_bundle(root, {"arc": src}, **kwargs)
    with pytest.raises(ValueError, match="new output"):
        render(saved, {"arc": src}, expected_sha256=saved["sha256"], output=root)
    (root / "table.json").write_text("[]")
    with pytest.raises(ValueError, match="Changed artifact"):
        verify_bundle(root, {"arc": src}, **kwargs)


def test_phase_gaps_and_zoom():
    src = packet(time_s=[0, 1, 2, 3, 4, 8], y=[-1, 361, 2, None, 2, 3])
    line = layer(
        "line",
        max_gap_s=1,
        wrap=dict(period=360, origin=0),
        style=dict(symbol="s", color="#00689b", order=5, line_style="--", width=1, opacity=0.8, size=4),
    )
    saved = view(src, panel(line, inset=dict(title="First pair", x_range=[0, 1])))
    with scientific_figure(saved) as (fig, _, _):
        a, b = fig.axes
        np.testing.assert_allclose(a.lines[0].get_ydata(), [359, np.nan, 1, 2, np.nan, 2, np.nan, 3])
        assert a.lines[0].get_marker() == "s" and a.lines[0].get_zorder() == 5
        assert b.get_xlim() == (0, 1)


def test_errorbar_limits_and_correlated_ellipse():
    src = packet(time_s=[0, 1], x=[-2, 3], y=[1, 0], lo=[-3, -1], hi=[2, 2], xx=[5, 5], xy=[4, -4], yy=[5, 5])
    bounds = dict(
        lower="lo",
        upper="hi",
        interval=dict(kind="prediction_interval", definition="supplied prediction limits", level=0.9),
    )
    ellipse = layer(
        "ellipse",
        x="x",
        xx="xx",
        xy="xy",
        yy="yy",
        radius=2,
        interval=dict(kind="covariance_region", definition="joint covariance"),
    )
    saved = view(src, panel(layer("errorbar", **bounds)), panel(ellipse), panel(layer("band", max_gap=1, **bounds)))
    with scientific_figure(saved) as (fig, _, _):
        a, b, c = fig.axes
        np.testing.assert_allclose(a.collections[0].get_segments(), [[[0, -3], [0, 2]], [[1, -1], [1, 2]]])
        for e, sign in zip(b.patches, [1, -1], strict=True):
            np.testing.assert_allclose([e.width, e.height, np.tan(np.radians(e.angle))], [12, 4, sign])
        assert set(map(tuple, c.collections[0].get_paths()[0].vertices)) == {(0, -3), (1, -1), (0, 2), (1, 2)}


@pytest.mark.parametrize("mark", ["density", "contour", "vector"])
def test_paired_grids_and_components(mark):
    src = packet(
        time_s=[0] * 4, x=[0, 2, 0, 2], y=[0, 0, 2, 2], z=[0, 2, 2, 4], w=[1, 2, 4, 8], u=[1, -2, 3, 0], v=[2, 3, -1, 1]
    )
    args = dict(
        density=dict(x_edges=[0, 1, 2], y_edges=[0, 1, 2], weight="w"),
        contour=dict(z="z", levels=[1, 3]),
        vector=dict(u="u", v="v"),
    )
    saved = view(src, panel(layer(mark, x="x", **args[mark])))
    with scientific_figure(saved) as (fig, _, _):
        artist = fig.axes[0].collections[0]
        if mark == "vector":
            np.testing.assert_array_equal(artist.U, [1, -2, 3, 0])
            np.testing.assert_array_equal(artist.V, [2, 3, -1, 1])
        elif mark == "density":
            np.testing.assert_array_equal(artist.get_array().reshape(2, 2), [[1, 2], [4, 8]])
        else:
            for path, level in zip(artist.get_paths(), [1, 3], strict=True):
                np.testing.assert_allclose(path.vertices.sum(axis=1), level)


def test_density_colorbar_stays_vector_in_svg(tmp_path):
    src = packet(time_s=[0, 1, 2, 3], y=[1, 2, 3, 4])
    saved = view(src, panel(layer("density", x_edges=[0, 2, 4], y_edges=[0, 2, 4])))
    root = tmp_path / "density"
    receipt = render(saved, {"arc": src}, expected_sha256=saved["sha256"], output=root)
    verify_bundle(root, {"arc": src}, expected_receipt_sha256=receipt["receipt_sha256"])
    svg = ElementTree.parse(root / "figure.svg")
    assert not svg.findall(".//{*}image")
    assert svg.findall(".//{*}path")


def test_shared_axes_mixed_scale_labels_and_links():
    src = packet(time_s=[0, 1, 2], y=[-1, 0, 2], heat=[300] * 3)
    notes = [
        dict(kind="measurement", layer=0, row=0, at=[0.4, 0.7]),
        dict(kind="interval", layer=1, row=0, end=1),
        dict(kind="equation", text="d = v t", at=[0.28, 0.88]),
        dict(kind="annotation", text="Rise", layer=0, row=2, at=[0.7, 0.4]),
        dict(kind="event", layer=0, row=1),
        dict(kind="text", text="Illustration", at=[0.3, 0.25]),
    ]
    a = layer(label="Long descriptive label for a retained measurement in the first panel")
    saved = view(
        src,
        panel(a, layer(y="heat", axis="right"), annotations=notes),
        panel(a),
        layout=dict(columns=1, share_x=True, share_y=True),
        style=dict(theme="dark"),
    )
    with scientific_figure(saved) as (fig, _, _):
        ax, right, other = fig.axes
        assert right.get_ylabel().endswith("(K)") and ax.get_ylabel().endswith("(m)")
        assert ax.get_shared_x_axes().joined(ax, other) and ax.get_shared_y_axes().joined(ax, other)
        assert len(fig.legends[0].texts) == 2
        assert ax.lines[0].get_marker() != right.lines[0].get_marker()
        texts = [t.get_text() for t in ax.texts]
        assert sum("Interpretation" in t for t in texts) == 2
        assert any("m" in t and "1" in t for t in texts)
        assert len(right.patches) == 1 and list(ax.lines[-1].get_xdata()) == [1, 1]


@pytest.mark.parametrize("ys", [[7], [-4, -4, -4], [1e-19, 2e-19], [1e19, 2e19]])
def test_static_cli_extremes(tmp_path, ys, capsys):
    src = packet(time_s=list(range(len(ys))), y=ys)
    saved = view(src, panel(layer()), outputs=["png"])
    for name, obj in [("source", src), ("plan", saved)]:
        (tmp_path / name).write_text(json.dumps(obj))
    assert (
        main(
            [
                "render",
                str(tmp_path / "plan"),
                "--source",
                f"arc={tmp_path / 'source'}",
                "--sha256",
                saved["sha256"],
                "--output",
                str(tmp_path / "out"),
            ]
        )
        == 0
    )
    assert json.loads(capsys.readouterr().out)["plan_sha256"] == saved["sha256"]


@pytest.mark.parametrize(
    "bad",
    [
        panel(layer(y="score", label="probability")),
        panel(layer(y="score"), y_label="Posterior probability"),
        panel(layer(), title="Confidence bounds"),
        panel(layer(), annotations=[dict(kind="text", at=[0.2, 0.3], text="Rise of 2 m")]),
        panel(layer(), annotations=[dict(kind="measurement", layer=0, row=1)]),
        panel(layer(), layer(y="heat")),
        panel(layer(), y_scale="log"),
        panel(
            layer("band", max_gap=1, lower="y", upper="lo", interval=dict(kind="bounded_envelope", definition="limits"))
        ),
        panel(
            layer("errorbar", lower="lo", upper="hi", interval=dict(kind="confidence_interval", definition="stated"))
        ),
        panel(layer("distribution", edges=[0, 1, 1])),
        panel(layer("distribution", edges=[0, 0.5])),
        panel(layer("density", x_edges=[0, 1], y_edges=[0, 1])),
        panel(layer("point", style=dict(opacity=2))),
    ],
)
def test_invalid_science_and_links(bad):
    src = packet(time_s=[0, 1], y=[-1, None], heat=[200, 300], score=[3, 4], lo=[-2, -3], hi=[1, 2])
    with pytest.raises(ValueError):
        view(src, bad)


def test_fail_closed_on_changed_evidence_or_excessive_legend(tmp_path):
    src = packet(time_s=[0], y=[1])
    saved = view(src, panel(*(layer(label=f"Series {i} " + "long descriptive entry " * 5) for i in range(16))))
    dest = tmp_path / "failed"
    with pytest.raises(ValueError, match="Legend"):
        render(saved, {"arc": src}, expected_sha256=saved["sha256"], output=dest)
    src["data"]["rows"][0]["y"] = 2
    with pytest.raises(ValueError, match="Changed sample"):
        render(saved, {"arc": src}, expected_sha256=saved["sha256"], output=dest)
    assert not list(tmp_path.iterdir())


def test_defined_coverage_and_complete_filtered_totals():
    src = packet(time_s=[0, 1, 2], y=[1, 2, None], lo=[0, None, None], hi=[2, 4, None], status=["ok", "ok", "failed"])
    interval = dict(kind="confidence_interval", level=0.95, definition="95% interval from supplied repeated samples")
    good = layer("errorbar", lower="lo", upper="hi", interval=interval, where=dict(status="ok"))
    result = view(src, panel(good))["data"]["panels"]["chart0"][0]
    assert result["population_status"] == {"ok": 2, "failed": 1}
    assert (result["visible"], result["missing"], result["excluded"]) == (1, 1, 1)
    with pytest.raises(ValueError, match="Percentage"):
        view(src, panel(good, title="99% confidence"))


def test_refuse_mismatched_scales_and_nonpositive_weights():
    src = packet(time_s=[0, 1], heat=[300, 400], y=[1, 2], w=[0, 0])
    with pytest.raises(ValueError, match="Shared axes"):
        view(src, panel(layer()), panel(layer(y="heat")), layout=dict(columns=1, share_y=True))
    with pytest.raises(ValueError, match="positive total"):
        view(src, panel(layer("distribution", x="y", weight="w", edges=[0, 3])))
    with pytest.raises(ValueError, match="seconds"):
        sample_packet(
            dict(
                time_s=dict(unit="min", role="coordinate", definition="clock"),
                y=dict(unit="m", role="measurement", definition="value"),
            ),
            [dict(time_s=3, y=2)],
            provenance="fixture",
        )


def test_reject_invalid_correlation_and_incomplete_grid():
    src = packet(time_s=[0, 1], x=[1, 2], y=[1, 2], xx=[1, 1], xy=[1, 2], yy=[1, 1])
    with pytest.raises(ValueError, match="semidefinite"):
        view(
            src,
            panel(
                layer(
                    "ellipse",
                    x="x",
                    xx="xx",
                    xy="xy",
                    yy="yy",
                    radius=1,
                    interval=dict(kind="covariance_region", definition="supplied"),
                )
            ),
        )
    with pytest.raises(ValueError, match="rectangular"):
        view(src, panel(layer("contour", x="x", z="xy", levels=[1.5])))


def test_log_measurement_never_disappears_between_ticks():
    src = packet(time_s=[0, 1, 2], y=[0.000042, 3, 999])
    note = dict(kind="measurement", layer=0, row=0)
    saved = view(src, panel(layer(), y_scale="log", annotations=[note]))
    with scientific_figure(saved) as (fig, _, report):
        assert report.automated_status == "passed"
        assert fig.axes[0].texts[0].get_text() == "4.2e-05 m"


def test_layout_row_count_and_disconnected_legend():
    src = packet(time_s=[0, 2], y=[1, 2])
    a = panel(layer("line"))
    with pytest.raises(ValueError, match="layout.rows"):
        view(src, a, layout=dict(rows=2, columns=1))
    saved = view(src, a, layout=dict(rows=1, columns=1))
    with scientific_figure(saved) as (fig, _, _):
        assert fig.legends[0].get_lines()[0].get_linestyle() == "None"
    with pytest.raises(ValueError, match="Use mark point"):
        view(src, panel(layer("line", x="y", y="time_s")))


def test_svg_preserves_glyph_transform_order_and_marker_positions(tmp_path):
    from sim.review.visual_rendering import _portable_svg

    path = tmp_path / "sample.svg"
    path.write_text(
        '<svg xmlns:xlink="http://www.w3.org/1999/xlink">'
        '<defs><path id="letter" transform="scale(0.015625)"/>'
        '<path id="point" transform="scale(3)"/></defs>'
        '<use xlink:href="#letter"/><use xlink:href="#letter" transform="translate(13 0)"/>'
        '<use xlink:href="#point" x="22" y="5"/></svg>'
    )
    _portable_svg(path)
    svg = ElementTree.parse(path).getroot()
    a, b, c = svg.findall("use")
    assert a.get("transform") == "scale(0.015625)"
    assert b.get("transform") == "translate(13 0) scale(0.015625)"
    assert svg.find("defs/path").get("transform") is None
    assert c.get("x") == "22" and c.get("transform") is None
    assert svg.findall("defs/path")[1].get("transform") == "scale(3)"


def test_absolute_differences_use_common_raw_rows_even_on_log_axes(tmp_path):
    src = packet(time_s=[0, 1, 2, 3], y=[10, 5, 1, None], other=[20, None, 4, 1])
    saved = view(src, panel(layer(), layer(y="other", order="descending"), y_scale="log"), outputs=["png"])
    receipt = render(saved, {"arc": src}, expected_sha256=saved["sha256"], output=tmp_path / "view")
    (pair,) = receipt["comparisons"]
    assert pair["units"] == ["s", "m"] and pair["paired_rows"] == 2
    assert pair["absolute_difference_at_last_x"] == "smaller"
    assert pair["endpoints"] == [
        dict(index=0, x=0, left=10, right=20, absolute_difference=10),
        dict(index=2, x=2, left=1, right=4, absolute_difference=3),
    ]


@pytest.mark.parametrize("rows, theme", [(1, "light"), (3, "dark"), (6, "light")])
def test_figure_spacing_does_not_grow_with_panel_count(rows, theme):
    src = packet(time_s=[0, 1], y=[1, 3])
    layers = [layer(label=name) for name in ("A", "B", "C", "D")]
    saved = view(
        src,
        panel(*layers),
        *(panel(layers[0]) for _ in range(rows - 1)),
        title="Recorded values",
        style={"theme": theme},
    )
    with scientific_figure(saved) as (fig, _, report):
        assert report.automated_status == "passed"
        r = fig.canvas.get_renderer()
        pt = 72 / fig.dpi
        heading, footer = fig.texts
        (legend,) = fig.legends
        panel_boxes = [ax.get_tightbbox(r) for ax in fig.axes]
        title_gap = heading.get_window_extent(r).y0 - panel_boxes[0].y1
        bottom_gap = panel_boxes[-1].y0 - legend.get_window_extent(r).y1
        assert 9 <= title_gap * pt <= 15
        assert 8 <= bottom_gap * pt <= 13
        assert (legend.get_window_extent(r).y0 - footer.get_window_extent(r).y1) * pt >= 4
        assert len({round(t.get_window_extent(r).y0) for t in legend.get_texts()}) == 1
        for ax in fig.axes:
            np.testing.assert_array_equal(ax.lines[0].get_xydata(), [[0, 1], [1, 3]])


def test_wrapped_title_and_legend_reclaim_space_from_data_rectangle():
    src = packet(time_s=[0, 1], y=[1, 3])
    title = "Comparison of several sampled quantities over the common observation window with retained missing cases"
    layers = [layer(label=f"Sample {i} with an extended label in a shared key") for i in range(6)]
    saved = view(src, panel(*layers), title=title)
    with scientific_figure(saved) as (fig, _, report):
        assert report.automated_status == "passed"
        r = fig.canvas.get_renderer()
        (legend,) = fig.legends
        assert "\n" in fig.texts[0].get_text()
        assert len({round(t.get_window_extent(r).y0) for t in legend.get_texts()}) >= 2
        axes = fig.axes[0].get_tightbbox(r)
        assert 8 <= (axes.y0 - legend.get_window_extent(r).y1) * 72 / fig.dpi <= 13
        assert 9 <= (fig.texts[0].get_window_extent(r).y0 - axes.y1) * 72 / fig.dpi <= 15
        assert legend.get_window_extent(r).width < fig.bbox.width
