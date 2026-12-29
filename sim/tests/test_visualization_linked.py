"""Independent linked projection and interaction checks."""

import hashlib
import json
import runpy
from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from sim.review.linked_state import freeze, selection
from sim.review.visual_exploration import replay
from sim.review.visual_rendering import render, verify_bundle
from sim.review.visual_science import sample_packet
from sim.review.visualization import _document, inspect_source, main, plan, verify_plan


def evidence(duplicate=False):
    fields = {k: dict(role="identity", definition=k, unit=None) for k in ("run", "trial", "station")}
    fields.update(
        {
            k: dict(role=role, unit=unit, definition=k)
            for k, role, unit in (
                ("time_s", "coordinate", "s"),
                ("available_s", "coordinate", "s"),
                ("weight", "weight", "1"),
                ("drag", "estimate", "1"),
                ("height", "measurement", "km"),
                ("residual", "measurement", "m"),
                ("low", "bound", "m"),
                ("high", "bound", "m"),
                ("unrequested", "estimate", "1"),
            )
        }
    )
    rows = []
    for i, (run, trial, station) in enumerate([("A", "1", "X"), ("A", "2", "Y"), ("B", "1", "X"), ("B", "2", "Y")]):
        for t in range(3):
            value = i * 2 + t
            rows.append(
                dict(
                    run=run,
                    trial=trial,
                    station=station,
                    time_s=t,
                    available_s=t if t != 1 else 3,
                    weight=i + 1,
                    drag=1 + i,
                    height=410 + value,
                    residual=value,
                    low=value - 0.2,
                    high=value + 0.2,
                    unrequested=991127.75,
                )
            )
    if duplicate:
        rows.append(rows[-1].copy())
    return sample_packet(fields, rows, provenance="/private/not-for-distribution")


def view(packet):
    def panel(name, x, y, mark="point", **kw):
        return dict(id=name, type="cartesian", layers=[dict(source="arc", x=x, y=y, mark=mark, label=name, **kw)])

    return dict(
        schema="oel.visualization.v1",
        outputs=["html", "png", "svg", "embed"],
        layout=dict(columns=2),
        sources=dict(arc=dict(sha256=packet["sha256"], table="samples")),
        explore=dict(key=["run", "trial"], filters=["station"], weight="weight"),
        panels=[
            panel("cluster", "drag", "residual"),
            panel("arc", "time_s", "height", "line", max_gap_s=1),
            panel(
                "errors",
                "time_s",
                "residual",
                "errorbar",
                lower="low",
                upper="high",
                interval=dict(kind="bounded_envelope", definition="test range"),
            ),
        ],
    )


BRUSH = dict(op="brush", panel="cluster", x=[2.5, 4.5], y=[-1, 10], reason="Follow large estimates")
FILTER = dict(op="filter", where=dict(station="X"))


def test_replayed_selection_respects_replaced_handlers(monkeypatch):
    from sim.review import linked_state as ls

    def reject(*args):
        raise ValueError("action blocked")

    model = {"frames": [{"series": [[{"id": ["A"], "attrs": {}}]]}]}
    actions = [{"op": "select", "ids": [["A"]]}] * 2
    monkeypatch.setattr(ls, "apply", reject)
    with pytest.raises(ValueError, match="action blocked"):
        ls.replay_actions(model, actions)
    monkeypatch.setattr(ls, "replay_actions", reject)
    with pytest.raises(ValueError, match="action blocked"):
        ls.selection(model, [])


@pytest.mark.parametrize("custom", ["trace", "action", "nested", "series"])
def test_replayed_selection_custom_containers_can_change_population(custom):
    from sim.review.linked_state import replay_actions

    series = [[{"id": ["A"], "attrs": {}}]]
    model = {"key": ["id"], "frames": [{"series": series}]}
    pick = {"op": "select", "ids": [["A"]]}

    class Trace(list):
        def __iter__(self):
            yield pick
            series.clear()
            yield pick

    class Action(dict):
        def get(self, name, *args):
            series.clear()
            return super().get(name, *args)

    class IDs(list):
        def __iter__(self):
            series.clear()
            return super().__iter__()

    class Points(list):
        def __iter__(self):
            before = self[:]
            self.clear()
            return iter(before)

    if custom == "trace":
        actions = Trace([pick, pick])
    elif custom == "action":
        actions = [pick, Action(pick)]
    elif custom == "nested":
        actions = [dict(pick, ids=IDs(pick["ids"])), pick]
    else:
        series[0] = Points(series[0])
        actions = [pick, pick]
    with pytest.raises(ValueError, match="Unknown, excluded or duplicate"):
        replay_actions(model, actions)


def test_replayed_selection_preserves_frame_and_filter_order():
    from sim.review.linked_state import apply, initial, replay_actions

    spec, src = timed()
    model = plan(spec, src)["data"]["model"]
    # The first eligible row must not replace the first occurrence of the
    # identity in the unfiltered order. Seek also changes the frame order.
    first = model["frames"][0]["series"][0]
    first.append(dict(first[0], attrs={"station": "Y"}))
    model["frames"][2]["series"][0].reverse()
    actions = [
        dict(op="select", ids=[["A", "2"]]),
        dict(op="filter", where={"station": "Y"}),
        dict(op="select", ids=[["A", "2"], ["A", "1"]]),
        dict(op="select", ids=[["B", "2"]], combine="union"),
        dict(op="seek", tick=2),
        dict(op="select", ids=[["A", "2"]], combine="union"),
        dict(op="reset"),
        FILTER,
        dict(op="select", ids=[["B", "1"]]),
        dict(op="brush", panel="arc", x=[-1, 2], y=[408, 422], combine="intersect"),
    ]
    expected = initial(model)
    for i, action in enumerate(actions, 1):
        expected = apply(model, expected, action)
        assert replay_actions(model, actions[:i]) == expected
        if i == 3:
            assert expected["ids"] == [["A", "1"], ["A", "2"]]

    # A new filter, a new frame, or a separate replay must invalidate
    # eligibility even when an earlier action successfully chose this ID.
    with pytest.raises(ValueError, match="Unknown, excluded or duplicate"):
        replay_actions(model, actions[:3] + [dict(op="seek", tick=2), actions[2]])
    with pytest.raises(ValueError, match="Unknown, excluded or duplicate"):
        replay_actions(model, [actions[0], FILTER, actions[0]])
    assert replay_actions(model, [actions[0]])["ids"] == [["A", "2"]]
    first[:] = [p for p in first if p["id"] != ["A", "2"]]
    with pytest.raises(ValueError, match="Unknown, excluded or duplicate"):
        replay_actions(model, [actions[0]])


def test_selection_population_trace_and_statistics():
    packet = evidence()
    model = plan(view(packet), {"arc": packet})["data"]["model"]
    picked = selection(model, [BRUSH])
    assert picked["selected"] == [["B", "1"], ["B", "2"]]
    assert picked["weights"] == [3, 4]
    assert picked["state"]["reason"] == BRUSH["reason"]
    assert picked["denominator"] == 4 and picked["excluded"] == 0
    assert picked["disposition"] == "exploratory"
    for item in freeze(model, picked["state"])["series"]:
        assert [r["key"] for r in item["rows"] if r["selected"]] == [["B", k, t] for k in ("1", "2") for t in range(3)]
    assert freeze(model, picked["state"])["series"][0]["mean"] == 4
    restricted = selection(model, [BRUSH, FILTER, dict(op="mode", value="selected")])
    assert (restricted["selected"], restricted["weights"], restricted["excluded"]) == ([["B", "1"]], [3], 2)
    filtered = freeze(model, restricted["state"])["series"]
    assert [r["xy"] for r in filtered[1]["rows"]] == [[0, 414], [1, 415], [2, 416]]
    assert [r["bounds"] for r in filtered[2]["rows"]] == [[3.8, 4.2], [4.8, 5.2], [5.8, 6.2]]
    assert filtered[2]["mean"] == 3 and filtered[2]["n"] == 6
    changed = selection(model, restricted["actions"] + [dict(op="summary", value="selected")])
    stats = freeze(model, changed["state"])["series"][2]
    assert stats["n"] == 3 and stats["mean"] == 5
    assert selection(model, [BRUSH, dict(op="reset")])["state"] == model["initial"]["state"]


def test_intersection_union_empty_and_legend():
    packet = evidence()
    model = plan(view(packet), dict(arc=packet))["data"]["model"]
    trace = [BRUSH, dict(op="select", ids=[["A", "1"], ["B", "1"]], combine="intersect")]
    assert selection(model, trace)["selected"] == [["B", "1"]]
    trace.append(dict(op="select", ids=[["A", "2"]], combine="union"))
    trace.extend(
        [dict(op="zoom", panel="errors", x=[0, 1], y=[2, 6]), dict(op="legend", layer="cluster.0", visible=False)]
    )
    result = selection(model, trace)
    assert result["selected"] == [["A", "2"], ["B", "1"]]
    assert not freeze(model, result["state"])["series"][0]["visible"]
    empty = selection(model, trace + [dict(op="filter", where=dict(station="missing"))])
    assert empty["selected"] == [] and empty["excluded"] == empty["denominator"] == 4
    assert all(not a["rows"] and a["mean"] is None for a in freeze(model, empty["state"])["series"])


def test_include_preserves_source_order_epoch_keys_and_gaps():
    packet = evidence()
    spec = view(packet)
    requested = [["B", "2", 2.0], ["A", "1", 2], ["A", "1", 0]]
    spec["explore"].update(key=["run", "trial", "time_s"], include=requested)
    data = plan(spec, dict(arc=packet))["data"]
    assert data["spec"]["explore"]["include"] == requested
    frame = data["model"]["frames"][0]
    assert frame["omitted"] == 27
    for series in frame["series"]:
        assert [p["id"] for p in series] == [["A", "1", 0], ["A", "1", 2], ["B", "2", 2]]
        assert type(series[-1]["id"][-1]) is int
        assert not any(p["join"] for p in series)
    with pytest.raises(ValueError, match="Duplicate subset ID"):
        spec["explore"]["include"] = requested + [["B", "2", 2]]
        plan(spec, dict(arc=packet))


def test_include_still_checks_duplicate_rows_in_omitted_ids():
    packet = evidence(duplicate=True)
    spec = view(packet)
    spec["explore"]["include"] = [["A", "1"]]
    with pytest.raises(ValueError, match="Duplicate scientific row key"):
        plan(spec, dict(arc=packet))


def test_duplicate_and_subset():
    packet = evidence(True)
    with pytest.raises(ValueError, match="Duplicate"):
        plan(view(packet), dict(arc=packet))
    packet = evidence()
    spec = view(packet)
    spec["explore"]["key"] = ["trial"]
    with pytest.raises(ValueError, match="Duplicate|consistent"):
        plan(spec, dict(arc=packet))
    spec = view(packet)
    spec["explore"]["include"] = [["B", "2"]]
    model = plan(spec, dict(arc=packet))["data"]["model"]
    assert model["initial"]["omitted"] == 27 and model["initial"]["denominator"] == 1
    assert all(r["id"] == ["B", "2"] for series in model["frames"][0]["series"] for r in series)
    spec["explore"]["include"] = [["C", "9"]]
    with pytest.raises(ValueError, match="Unknown ID"):
        plan(spec, dict(arc=packet))


@pytest.mark.parametrize(
    "action",
    [
        dict(op="seek", tick=7),
        dict(op="filter", where={"unrequested": 1}),
        dict(op="select", ids=[["A", "4"]]),
        dict(op="brush", panel="cluster", x=[0, 1], y=[2, 2]),
        dict(op="select", ids=[["B", "2"]] * 2),
        dict(op="zoom", panel="arc", x=[2, 1], y=[0, 1]),
        dict(op="camera", panel="arc", pose=1),
        dict(op="legend", layer="x", visible=False),
        dict(op="reset", extra="x"),
        dict(op="eval", text="arbitrary"),
        dict(op="summary", value="all"),
        dict(op="reason", text="a" * 121),
    ],
)
def test_bounded_actions(action):
    packet = evidence()
    spec = view(packet)
    spec["explore"]["actions"] = [action]
    with pytest.raises(ValueError):
        plan(spec, dict(arc=packet))


def test_portable_exports_replay_cli_and_rejection(tmp_path, capsys):
    packet = evidence()
    src = dict(arc=packet)
    spec = view(packet)
    attack = '</script><img src=x onerror="alert(1)">'
    spec["explore"]["actions"] = [BRUSH, FILTER, dict(op="note", text=attack)]
    saved = plan(spec, src)
    out = tmp_path / "package"
    rec = render(saved, src, expected_sha256=saved["sha256"], output=out)
    verify_bundle(out, src, expected_receipt_sha256=rec["receipt_sha256"])
    for path in (out / "viewer.html", out / "embed.html"):
        html = path.read_text()
        assert "connect-src 'none'" in html and "sha256-" in html
        assert attack not in html and r"\u003c/script" in html
        assert all(v not in html for v in ("991127.75", "unrequested", packet["data"]["provenance"], str(tmp_path)))
    png = json.loads(Image.open(out / "figure.png").info["Description"])
    assert png["selected"] == [["B", "1"]] and png["state"]["note"] == attack
    assert png["state_id"] in (out / "figure.svg").read_text()
    record = json.loads((out / "selection.json").read_text())
    assert replay(saved, src, record, expected_sha256=saved["sha256"]) == saved
    (tmp_path / "arc.json").write_text(json.dumps(packet))
    main(
        [
            "replay",
            str(out / "plan.json"),
            "--source",
            f"arc={tmp_path / 'arc.json'}",
            "--sha256",
            saved["sha256"],
            "--selection",
            str(out / "selection.json"),
            "--outputs",
            "html",
        ]
    )
    assert json.loads(capsys.readouterr().out)["data"]["model"]["initial"] == record
    for updates in (
        dict(selected=[]),
        dict(weights=[0.01]),
        dict(denominator=5),
        dict(sources={}),
        dict(view_sha256="bad"),
    ):
        with pytest.raises(ValueError, match="Stale"):
            replay(saved, src, dict(record, **updates), expected_sha256=saved["sha256"])
    other = deepcopy(packet)
    other["data"]["rows"][0]["height"] = 0
    with pytest.raises(ValueError):
        replay(saved, dict(arc=other), record, expected_sha256=saved["sha256"])
    (out / "viewer.html").write_text("changed")
    with pytest.raises(ValueError, match="Changed artifact"):
        verify_bundle(out, src, expected_receipt_sha256=rec["receipt_sha256"])


def test_issued_candidate_links_and_camera():
    path = Path(__file__).resolve().parents[2] / "examples/tracking_od"
    src = runpy.run_path(str(path / "linked_evidence.py"))["fixtures"]()
    spec = _document(path / "linked_view.yaml")
    spec.pop("selection")
    spec.update(
        outputs=["html", "png"],
        explore=dict(
            key=["candidate_id"], actions=[dict(op="select", ids=[["b"]]), dict(op="camera", panel="geometry", pose=1)]
        ),
    )
    for panel in spec["panels"]:
        for k in ("highlight", "color", "group"):
            panel["layers"][0].pop(k)
    saved = plan(spec, src)
    model = saved["data"]["model"]
    assert model["initial"]["selected"] == [["b"]]
    assert model["initial"]["revision"]["tracks"]["revision"] == "issued_03"
    frozen = freeze(model, model["initial"]["state"])
    assert frozen["cameras"]["geometry"]["azimuth_deg"] == 30
    for item in frozen["series"]:
        assert sum(r["selected"] for r in item["rows"]) == 3
    assert frozen["series"][1]["rows"][-1]["status"] == "pending"
    assert frozen["series"][1]["rows"][-1]["xy"] is None
    assert verify_plan(saved, src, expected_sha256=saved["sha256"]) == saved


def timed():
    packet = evidence()
    spec = view(packet)
    spec["panels"] = spec["panels"][1:2]
    spec["layout"]["columns"] = 1
    spec["panels"][0]["sync"] = dict(show="history", xlim=[-0.3, 3.1], ylim=[405, 423])
    spec.update(clock=dict(field="observation_cutoff", mode="as_issued"), playback=dict(ticks=[0, 1, 2], fps=2))
    spec["explore"].update(through=2, actions=[dict(op="select", ids=[["B", "1"]]), dict(op="seek", tick=2)])
    return spec, dict(arc=packet)


def test_cutoff_and_unsupported_geometry():
    spec, src = timed()
    assert "linked" in inspect_source(src["arc"])["capabilities"]
    saved = plan(spec, src)
    frames = saved["data"]["model"]["frames"]
    assert [len(f["series"][0]) for f in frames] == [4, 4, 8]
    assert all(r["key"][2] != 1 for f in frames for r in f["series"][0])
    assert not any(r["join"] for r in frames[-1]["series"][0])
    for through in (False, 1, 5):
        spec["explore"]["through"] = through
        with pytest.raises(ValueError, match="through"):
            plan(spec, src)
    spec, src = timed()
    spec["panels"][0]["layers"][0]["mark"] = "density"
    with pytest.raises(ValueError, match="Linked views"):
        plan(spec, src)


def test_matching_movie_png_and_ledger(tmp_path):
    pytest.importorskip("imageio_ffmpeg")
    imageio = pytest.importorskip("imageio.v2")
    spec, src = timed()
    spec["outputs"] = ["html", "png", "mp4"]
    spec["playback"]["pauses"] = [dict(at=1, frames=1)]
    spec["playback"]["direction"] = "reverse"
    saved = plan(spec, src)
    dest = tmp_path / "film"
    rec = render(saved, src, expected_sha256=saved["sha256"], output=dest)
    verify_bundle(dest, src, expected_receipt_sha256=rec["receipt_sha256"])
    frames = json.loads((dest / "frames.json").read_text())
    assert [f["tick"] for f in frames] == [2, 1, 1, 0]
    assert all(f["selected"] == [["B", "1"]] and f["denominator"] == 4 for f in frames)
    assert frames[1]["state_id"] == frames[2]["state_id"]
    still = np.asarray(Image.open(dest / "figure.png").convert("RGB"))
    assert hashlib.sha256(still.tobytes()).hexdigest() == frames[0]["rgb_sha256"]
    with imageio.get_reader(str(dest / "movie.mp4")) as reader:
        assert np.abs(reader.get_data(0).astype(float) - still).mean() < 3
