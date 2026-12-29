"""Independent population, identity, cutoff and artifact checks for large evidence."""

import json
from collections import Counter

import pytest

from sim.review.ensemble import inspect_ensemble
from sim.review.ensemble_store import KEY, build
from sim.review.od import _digest
from sim.review.visualization import main, plan

META = dict(provenance="Synthetic lab observations", units=dict(signal="m", load="N"))
VIEW = dict(x="time_s", y="signal", bins=5)
SUMMARY = dict(action="overview", view=VIEW)


def observations():
    for i in range(128):
        yield dict(
            family="rare" if i == 97 else "A",
            variant=str(i // 64),
            run="1",
            sample=str(i),
            time_s=i,
            available_s=i + 2,
            weight=1 + i % 3,
            status=["invalid", "failed", "rejected", "deferred"][i] if i < 4 else "ok",
            signal=None if i == 5 else 999 if i == 0 else 99 if i == 97 else i % 7,
            load=i % 4,
            event="gap" if i == 58 else None,
        )


def make(path, rows=None, **kwargs):
    return path, build(path, META, observations() if rows is None else rows, **kwargs)["sha256"]


@pytest.fixture()
def index(tmp_path):
    return make(tmp_path / "data")


def test_full_reference_and_exact_pages(index):
    raw = list(observations())
    r = inspect_ensemble(*index, SUMMARY)
    m = r["overview"]
    assert m["population"] == dict(rows=128, ok=124, invalid=1, failed=1, rejected=1, deferred=1)
    assert m["complete"] == 123 and m["missing"] == 1
    eligible = [p for p in raw if p["status"] == "ok" and p["signal"] is not None]
    expected = Counter((min(4, int((p["time_s"] - 4) * 5 / 123)), min(4, int(p["signal"] * 5 / 99))) for p in eligible)
    assert {(i, j): n for i, j, n, w in m["cells"]} == expected
    assert m["extremes"]["y_max"] == dict(value=99, id=["rare", "1", "1", "97"], cell=[3, 4], tied_rows=1)
    assert [h["id"][0] for h in m["histories"]][:2] == ["rare", "A"]
    for i, j in expected:
        page = []
        offset = 0
        while offset is not None:
            res = inspect_ensemble(*index, dict(action="drill", view=VIEW, cell=[i, j], limit=12, offset=offset))
            page += res["rows"]
            offset = res["next_offset"]
        assert len(page) == expected[i, j]
        assert page == [
            p
            for p in eligible
            if min(4, int((p["time_s"] - 4) * 5 / 123)) == i and min(4, int(p["signal"] * 5 / 99)) == j
        ]


@pytest.mark.parametrize(
    "bins,values,expected",
    [
        (22, [0, 15, 22], [0, 15, 21]),
        (2, [-1e50, -1, 0, 1e50], [0, 0, 1, 1]),
        (3, [0, 1 / 3, 2 / 3, 1], [0, 0, 1, 2]),
    ],
)
def test_exact_bin_edges_and_drill(tmp_path, bins, values, expected):
    base = dict(next(observations()), status="ok")
    rows = [dict(base, sample=str(i), time_s=value, signal=value) for i, value in enumerate(values)]
    src = make(tmp_path / "edges", rows)
    view = dict(VIEW, bins=bins, through=2)
    m = inspect_ensemble(*src, dict(SUMMARY, view=view))["overview"]
    assert m["cells"] == [[i, i, n, n] for i, n in sorted(Counter(expected).items())]
    for i in set(expected):
        matches = [row for row, slot in zip(rows, expected) if slot == i]
        assert inspect_ensemble(*src, dict(action="drill", view=view, cell=[i, i]))["rows"] == matches
        assert m["quantiles"]["by_x"][i][0] == matches[0]["signal"]


def test_hierarchy_and_original_rows(index):
    for level in KEY:
        r = inspect_ensemble(*index, dict(action="inventory", level=level))
        assert r["groups"][0]["family"] == "A"
    r = inspect_ensemble(*index, dict(action="inventory", level="family", limit=1))
    assert r["next_offset"] == 1 and r["groups"][0]["rows"] == 127
    assert inspect_ensemble(*index, dict(action="rows", where={"status": "invalid"}))["rows"] == [next(observations())]
    assert [v["sample"] for v in inspect_ensemble(*index, dict(action="rows", through=5))["rows"]] == [
        "0",
        "1",
        "2",
        "3",
    ]


def test_sample_inventory_pages_preserve_identity_and_counts(tmp_path):
    rows = [dict(row, run=run) for row in observations() for run in ("2", "10")]
    src = make(tmp_path / "samples", reversed(rows))
    request = dict(action="inventory", level="sample", where={"family": "A"}, through=12, limit=5)
    expected = []
    for row in sorted(rows, key=lambda r: tuple(r[k] for k in KEY)):
        if row["family"] == "A" and row["available_s"] <= 12:
            group = {k: row[k] for k in KEY}
            group["rows"] = 1
            for status in ("ok", "failed", "invalid", "deferred", "rejected"):
                group[status] = int(row["status"] == status)
            expected.append(group)
    for offset in (0, 5, 10, 15, 20, 22):
        page = inspect_ensemble(*src, dict(request, offset=offset))
        assert page["next_offset"] == (offset + 5 if offset + 5 < len(expected) else None)
        assert json.dumps(page["groups"]) == json.dumps(expected[offset : offset + 5])


def test_weighted_cdf_ties_zero_and_missing(tmp_path, index):
    spec = dict(VIEW, weighted=True)
    m = inspect_ensemble(*index, dict(action="overview", view=spec))["overview"]
    values = sorted(
        p["signal"]
        for p in observations()
        if p["status"] == "ok" and p["signal"] is not None
        for _ in range(p["weight"])
    )
    assert m["mass"] == len(values)
    assert m["quantiles"]["overall"] == [values[(p * len(values) - 1) // 100] for p in (5, 50, 95)]
    src = make(tmp_path / "zero", (dict(r, weight=0, time_s=1, signal=3) for r in observations()))
    m = inspect_ensemble(*src, dict(action="overview", view=spec))["overview"]
    assert all(e["tied_rows"] == 124 for e in m["extremes"].values())
    assert m["quantiles"]["overall"] is None and m["cells"] == [[2, 2, 124, 0]]
    assert len(inspect_ensemble(*src, dict(action="drill", view=spec, cell=[2, 2], limit=200))["rows"]) == 124


def test_weighted_quantiles_preserve_fractional_ranks_and_exclusions(tmp_path):
    base = dict(next(observations()), status="ok", time_s=1, weight=0.1)
    rows = [dict(base, sample=str(i), signal=i) for i in range(1, 21)]
    rows += [dict(base, run="missing", signal=None, weight=100), dict(base, run="failed", status="failed", weight=100)]
    src = make(tmp_path / "fractional", rows)
    req = dict(SUMMARY, view=dict(VIEW, weighted=True, bins=2))
    m = inspect_ensemble(*src, req)["overview"]
    assert m["population"]["failed"] == m["missing"] == 1
    assert m["complete"] == 20 and m["mass"] == 2
    assert m["cells"] == [[1, 0, 10, 1], [1, 1, 10, 1]]
    assert m["quantiles"]["overall"] == [1, 10, 19]
    assert m["quantiles"]["by_x"] == [None, [1, 10, 19]]


def test_weighted_median_accounts_for_mass_below_roundoff(tmp_path):
    base = dict(next(observations()), status="ok", time_s=1)
    rows = [dict(base, sample=str(i), signal=i, weight=w) for i, w in enumerate((1, 1, 5e-324))]
    src = make(tmp_path / "tiny", rows)
    req = dict(SUMMARY, view=dict(VIEW, weighted=True))
    m = inspect_ensemble(*src, req)["overview"]
    # Any positive third weight puts the first row strictly below half the total.
    assert m["quantiles"]["overall"] == [0, 1, 1]


def test_order_workers_cutoff_and_history(tmp_path, index):
    reverse = make(tmp_path / "b", reversed(list(observations())), chunk=7)
    spec = dict(VIEW, resolution=1, gap_s=2, through=62)
    req = dict(action="overview", view=spec)
    a = inspect_ensemble(*index, req)["overview"]
    b = inspect_ensemble(*reverse, req, workers=3)["overview"]
    revised = make(
        tmp_path / "future",
        (dict(p, signal=1e9, weight=1e6, event="withheld") if p["available_s"] > 62 else p for p in observations()),
    )
    c = inspect_ensemble(*revised, req)["overview"]
    for m in (a, b, c):
        del m["source_sha256"]
    assert a == b == c and "withheld" not in json.dumps(c)
    trace = a["histories"][0]
    assert trace["rows"] == 61
    points = {p["time_s"]: p for p in trace["points"]}
    assert set(points) >= {4, 6, 57, 58, 59, 60}
    assert points[58]["event"] == "gap" and points[6]["split"]


def test_event_boundaries_and_resolution(tmp_path):
    rows = [
        dict(p, variant="a", family="x", time_s=p["time_s"] + (25 if p["time_s"] >= 80 else 0)) for p in observations()
    ]
    src = make(tmp_path / "gaps", rows)

    def view(r):
        return inspect_ensemble(*src, dict(action="overview", view=dict(VIEW, resolution=r, gap_s=2)))["overview"]

    coarse, fine = view(1), view(30)
    assert coarse["quantiles"] == fine["quantiles"]
    for m in (coarse, fine):
        pts = {p["sample"]: p for p in m["histories"][0]["points"]}
        assert set(pts) >= {"57", "58", "59", "79", "80", "97"}
        assert pts["80"]["split"] and pts["97"]["y"] == 99


def test_drill_to_linked_and_selection(index):
    pin = inspect_ensemble(*index, SUMMARY)["overview_sha256"]
    selection = dict(overview_sha256=pin, cell=[3, 4], count=1)
    req = dict(action="drill", view=VIEW, selection=selection, packet=True)
    packet = inspect_ensemble(*index, req)["packet"]
    spec = dict(
        schema="oel.visualization.v1",
        sources=dict(arc=dict(table="samples", sha256=packet["sha256"])),
        layout=dict(columns=1),
        outputs=["html"],
        panels=[
            dict(
                id="p",
                type="cartesian",
                title="Detail",
                layers=[dict(mark="point", source="arc", x="time_s", y="signal")],
            )
        ],
        explore=dict(key=list(KEY)),
    )
    assert plan(spec, dict(arc=packet))["data"]["model"]["frames"][0]["series"][0][0]["id"] == ["rare", "1", "1", "97"]
    with pytest.raises(ValueError, match="Selection"):
        inspect_ensemble(*index, dict(req, selection=dict(selection, count=2)))


@pytest.mark.parametrize(
    "args",
    [
        dict(bins=81),
        dict(representatives=-1),
        dict(x="unknown"),
        dict(where=None),
        dict(weighted=1),
        dict(resolution=0),
        dict(through=float("nan")),
        dict(gap_s=0),
        dict(where={"event": "none"}),
    ],
)
def test_reject_bad_projection(index, args):
    with pytest.raises(ValueError):
        inspect_ensemble(*index, dict(SUMMARY, view=VIEW | args))


def test_reject_legacy_rounded_weight_cache(index, tmp_path):
    req = dict(SUMMARY, view=dict(VIEW, weighted=True))
    overview = inspect_ensemble(*index, req)["overview"]
    saved = tmp_path / "weighted.json"
    saved.write_text(json.dumps(overview))
    assert inspect_ensemble(*index, req, reuse=(saved, _digest(overview)))["timings"]["cached"]
    del overview["quantiles"]["weight_algorithm"]
    saved.write_text(json.dumps(overview))
    with pytest.raises(ValueError, match="Stale"):
        inspect_ensemble(*index, req, reuse=(saved, _digest(overview)))


def test_binding_and_cache(index, tmp_path):
    r = inspect_ensemble(*index, SUMMARY)
    saved = tmp_path / "summary.json"
    saved.write_text(json.dumps(r["overview"]))
    reuse = (saved, r["overview_sha256"])
    cached = inspect_ensemble(*index, SUMMARY, reuse=reuse)
    assert cached["timings"]["cached"] and cached["overview"] == r["overview"]
    with pytest.raises(ValueError, match="Stale"):
        inspect_ensemble(*index, dict(SUMMARY, view=dict(VIEW, bins=9)), reuse=reuse)
    for key in ("signal", "weight"):
        updated = make(tmp_path / key, (p if p["sample"] != "97" else p | {key: 1.23} for p in observations()))
        with pytest.raises(ValueError, match="Stale"):
            inspect_ensemble(*updated, SUMMARY, reuse=reuse)
    legacy = dict(r["overview"])
    del legacy["bin_algorithm"]
    saved.write_text(json.dumps(legacy))
    with pytest.raises(ValueError, match="Stale"):
        inspect_ensemble(*index, SUMMARY, reuse=(saved, _digest(legacy)))
    saved.write_text("{}")
    with pytest.raises(ValueError, match="Stale"):
        inspect_ensemble(*index, SUMMARY, reuse=reuse)
    with pytest.raises(ValueError, match="Changed"):
        inspect_ensemble(index[0], "wrong", SUMMARY)


def test_budget_cancel_and_partial_output(tmp_path, index, monkeypatch):
    from sim.plotting import ensemble_view

    out = tmp_path / "out"
    with pytest.raises(ValueError, match="budget"):
        inspect_ensemble(*index, dict(SUMMARY, budget=dict(memory_mib=1)), output=out)
    with pytest.raises(InterruptedError):
        inspect_ensemble(*index, SUMMARY, output=out, cancel=lambda: True)

    def crash(*args):
        raise InterruptedError

    monkeypatch.setattr(ensemble_view, "viewer", crash)
    with pytest.raises(InterruptedError):
        inspect_ensemble(*index, SUMMARY, output=out)
    assert not out.exists() and not list(tmp_path.glob(".overview-*"))
    assert inspect_ensemble(*index, SUMMARY)["overview"]["complete"] == 123


def test_ingest_atomic(tmp_path, index):
    for rows in ([next(observations())] * 2, [dict(next(observations()), weight=-1)], []):
        with pytest.raises(ValueError):
            make(tmp_path / "other", rows)
    with pytest.raises(InterruptedError):
        make(tmp_path / "other", cancel=lambda: True, chunk=10)
    with pytest.raises(ValueError):
        make(index[0])
    assert not (tmp_path / "other").exists()
    assert inspect_ensemble(*index, dict(action="inspect"))["rows"] == 128


def test_cli(tmp_path, capsys):
    meta, rows, index, req, out = [tmp_path / k for k in ("meta", "input", "index", "request", "out")]
    meta.write_text(json.dumps(META))
    rows.write_text("".join(json.dumps(r) + "\n" for r in observations()))
    main(["ensemble-index", str(rows), "--metadata", str(meta), "--output", str(index)])
    pin = json.loads(capsys.readouterr().out)["sha256"]
    req.write_text(json.dumps(SUMMARY))
    cmd = ["ensemble", str(index), "--sha256", pin, "--request", str(req), "--output", str(out)]
    main(cmd)
    result = json.loads(capsys.readouterr().out)
    receipt = (out / "receipt.json").read_bytes()
    assert result["receipt_sha256"] == _digest(json.loads(receipt))
    summary = json.loads((out / "summary.json").read_text())
    intervals = [q for q in summary["quantiles"]["by_x"] if q]
    assert result["occupied_bin_checks"]["p05_p95_width_range"] == [
        min(q[2] - q[0] for q in intervals),
        max(q[2] - q[0] for q in intervals),
    ]
    assert result["median_by_x_bin"] == [q[1] if q else None for q in summary["quantiles"]["by_x"]]
    assert "OELEnsemble" in (out / "viewer.html").read_text()
    with pytest.raises(SystemExit):
        main(cmd)
    assert (out / "receipt.json").read_bytes() == receipt
