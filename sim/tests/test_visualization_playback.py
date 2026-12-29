"""Independent controls for discrete scientific playback."""

import hashlib
import json
from copy import deepcopy

import numpy as np
import pytest

from sim.plotting.playback_view import frame_pixels
from sim.review.playback_rendering import export_frame
from sim.review.playback_timing import revision_history
from sim.review.spatial_evidence import spatial_packet
from sim.review.visual_playback import seek, states
from sim.review.visual_rendering import render, verify_bundle
from sim.review.visual_science import sample_packet
from sim.review.visual_snapshot import make_snapshot
from sim.review.visualization import inspect_source, main, plan

FRAME = dict(axes="earth_moon_rotating", origin="barycenter", epoch="model t=0", time_scale="ideal")
DATA = [(0, 0, 1), (1, 1, 2), (2, 5, 3), (4, 4, 5), (5, 5, 6)]


def samples(data=DATA, release=True):
    fields = dict(
        time_s=dict(unit="s", role="coordinate", definition="acquisition"),
        available_s=dict(unit="s", role="coordinate", definition="release including processing"),
        height=dict(unit="km", role="measurement", definition="height"),
    )
    if not release:
        fields.pop("available_s")
    rows = [
        {k: v for k, v in zip(("time_s", "available_s", "height"), row, strict=True) if k in fields} for row in data
    ]
    return sample_packet(fields, rows, provenance="synthetic test")


def view(packet, field="observation_cutoff", ticks=None, table="samples", x="time_s", y="height"):
    return dict(
        schema="oel.visualization.v1",
        title="Recorded history",
        sources=dict(arc=dict(sha256=packet["sha256"], table=table)),
        clock=dict(field=field, mode="as_issued"),
        playback=dict(ticks=ticks or list(range(6)), fps=2),
        outputs=["mp4"],
        layout=dict(columns=1),
        panels=[
            dict(
                type="cartesian",
                id="history",
                sync=dict(show="history", xlim=[-1, 7], ylim=[-1, 10]),
                layers=[dict(source="arc", mark="line", x=x, y=y, max_gap_s=1)],
            )
        ],
    )


def run(spec, packet):
    src = {"arc": packet}
    return list(states(plan(spec, src), src))


def layer(state):
    return state["panels"]["history"][0]


def test_current_plan_matches_replay_for_unordered_arrivals_and_secondary():
    packet = samples([(1, 4.0, 1), (0, 0, 4), (1, 4, 2), (3, 3, 7), (2, 4, 9)])
    spec = view(packet, ticks=[0, 1, 3, 4])
    spec["playback"].update(direction="reverse", secondary=dict(field="time_s", value=1))
    spec["panels"][0]["sync"]["show"] = "current"
    frames = run(spec, packet)  # Replay independently checks every compiled state digest.
    assert layer(frames[0])["rows"] == [[0, 1, 1], [1, 1, 2]]
    assert layer(frames[0])["active"] == [0, 1]
    assert all(not layer(frame)["rows"] for frame in frames[1:])


def test_current_plan_validates_unselected_clock_rows():
    packet = samples([(0, 0, 1), (1, 1, 2), (None, 2, 3)], release=False)
    spec = view(packet, field="simulation_time", ticks=[0, 1])
    spec["clock"]["mode"] = "retrospective"
    spec["panels"][0]["sync"]["show"] = "current"
    with pytest.raises(ValueError, match="Expected finite numbers"):
        plan(spec, dict(arc=packet))


def test_exact_arrivals_gaps_rewind_hold_and_visibility():
    src = samples()
    spec = view(src)
    spec["playback"].update(
        events=[dict(at=3, label="Missed"), dict(at=5, label="Release")], pauses=[dict(at=3, frames=2)]
    )
    panel = deepcopy(spec["panels"][0])
    panel.update(id="now")
    panel["sync"]["show"] = "current"
    spec["panels"].append(panel)
    spec["layout"]["columns"] = 2
    saved = plan(spec, dict(arc=src))
    frames = saved["data"]["frames"]
    assert [f["event"] for f in frames if f["event"]] == ["Missed", "Release"]
    assert [f["pts_s"] for f in frames] == [i / 2 for i in range(8)]
    forward = run(spec, src)
    for i, state in enumerate(forward):
        t = [0, 1, 2, 3, 3, 3, 4, 5][i]
        rows = [r for r in DATA if r[1] <= t]
        active = [j for j, r in enumerate(rows) if r[1] == t]
        assert state["tick"] == t
        assert layer(state)["rows"] == [[j, x, y] for j, (x, _, y) in enumerate(rows)]
        assert layer(state)["active"] == active
        assert [r[1:] for r in state["panels"]["now"][0]["rows"]] == [[rows[j][0], rows[j][2]] for j in active]
        assert state == seek(saved, dict(arc=src), expected_sha256=saved["sha256"], index=i)
    assert layer(forward[6])["segments"] == [[0, 1], [2]]
    assert layer(forward[-1])["segments"] == [[0, 1, 2], [3, 4]]
    assert forward[3] == forward[4] == forward[5]
    spec["playback"]["direction"] = "reverse"
    assert run(spec, src) == forward[::-1]


def test_no_future_in_extents_identity_pixels_or_counts():
    before = samples()
    changed = samples([(0, 0, 1), (1, 1, 2), (2.5, 5, 9), (3.5, 4, 8), (4.5, 6, 7), (5, 6, 9)])
    a, b = [run(view(source), source) for source in (before, changed)]
    assert a[:4] == b[:4] and a[4:] != b[4:]
    assert "sha256" not in json.dumps(a[3])
    for left, right in zip(a[:4], b[:4], strict=True):
        np.testing.assert_array_equal(frame_pixels(left)[0], frame_pixels(right)[0])


def snapshot(i, product="orbit_candidates", parent=None, value=None):
    rows = [dict(candidate_id="A", family="test", available_s=0, simulation_time=0, x_km=value or i, y_km=1, z_km=2)]
    if product == "forecast_comparison":
        rows = [
            dict(candidate_id="A", family="test", available_s=0, horizon_s=h, scored_at_s=h + 1, scored_error_km=h + 1)
            for h in range(4)
        ]
    return make_snapshot(
        product=product,
        frame=FRAME,
        constants={"distance_km": 384400},
        revision=f"r{i}",
        cutoff_s=i,
        receipt_s=i,
        attempts=2 * i,
        parent=parent,
        rows=rows,
    )


def entries(value=2):
    return [
        dict(
            snapshot=snapshot(i, parent=None if i == 1 else "r1", value=value if i == 2 else 1),
            failed=(i - 1) * 2,
            reused=i - 1,
            cost=3 * i,
            cost_unit="credits",
            wall_s=i / 2,
            disposition="changed" if i == 2 else "initial",
        )
        for i in (1, 2)
    ]


@pytest.mark.parametrize(
    ("field", "resource", "ticks"),
    [
        ("investigation_time", None, [0, 1, 1.5, 2]),
        ("hypothesis_revision", None, ["r1", "r2"]),
        ("computational_budget", "wall_s", [0, 0.5, 1]),
        ("computational_budget", "cost", [0, 3, 6]),
        ("computational_budget", "attempts", [0, 2, 4]),
    ],
)
def test_discrete_revision_receipts_and_failed_batch(field, resource, ticks):
    def series(value):
        packet = revision_history(entries(value))
        assert inspect_source(packet)["evidence"]["revisions"][1]["parent"] == "r1"
        spec = view(packet, field, ticks, "orbit_candidates", "simulation_time", "x_km")
        spec["playback"]["secondary"] = dict(field="candidate_id", value="A")
        if resource:
            spec["clock"]["resource"] = resource
        return run(spec, packet)

    items = series(2)
    assert series(9)[:-1] == items[:-1]
    if field != "hypothesis_revision":
        assert items[0]["vintage"] == {} and not layer(items[0])["rows"]
    assert layer(items[-2])["rows"] == [[0, 0, 1]]
    assert layer(items[-1])["rows"] == [[0, 0, 2]]
    totals = items[-1]["vintage"]["arc"]["resource"]
    assert (totals["attempts"], totals["failed"], totals["reused"]) == (4, 2, 1)
    frame_pixels(items[-1])


def test_pending_lead_does_not_advance_vintage():
    packet = snapshot(2, "forecast_comparison")
    spec = view(packet, "forecast_horizon", [0, 1, 2, 3], "forecast_comparison", "horizon_s", "scored_error_km")
    result = run(spec, packet)
    assert [layer(state)["pending"] for state in result] == [0, 0, 1, 2]
    assert all(state["vintage"]["arc"]["cutoff_s"] == 2 for state in result)
    assert layer(result[-1])["rows"] == [[0, 0, 1], [1, 1, 2], [2, 2, None], [3, 3, None]]
    spec["panels"][0]["sync"]["show"] = "current"
    last = layer(run(spec, packet)[-1])
    assert last["keys"][0]["status"] == "pending" and last["active"] == []


def test_tracked_pose_exact_epochs_trails_and_segment_boundary():
    packet = spatial_packet(
        frame=dict(axes="body_fixed", origin="Hub", epoch="start", time_scale="s", orientation="test axes"),
        role="geometry",
        provenance="test",
        rows=[dict(object_id="tip", time_s=i, position_km=[i, i, 0], segment="a" if i < 2 else "b") for i in range(4)],
    )
    spec = inspect_source(packet)["spatial_examples"][0]
    panel = spec["panels"][0]
    panel.pop("plane")
    panel.update(
        type="spatial_3d",
        camera=dict(
            projection="orthographic",
            azimuth_deg=0,
            elevation_deg=0,
            distance_km=20,
            track=dict(layer=0, object_id="tip"),
        ),
        sync=dict(show="trail", xlim=[-3, 3], ylim=[-3, 3], trail_s=2),
    )
    panel["layers"][0]["max_gap_s"] = 2
    spec.update(
        outputs=["mp4"],
        playback=dict(ticks=[0, 1, 2, 3], fps=3),
        clock=dict(field="simulation_time", mode="retrospective"),
    )
    for t, state in enumerate(run(spec, packet)):
        item = state["panels"]["scene"][0]
        assert item["times_s"] == list(range(max(0, t - 2), t + 1))
        assert item["projected"][-1][1] == [0, 0]
        assert state["cameras"]["scene"]["focus_km"] == [t, t, 0]
    assert item["drawn_paths"] == [[1, 2]]
    panel["camera"].pop("track")
    panel["camera"]["focus_km"] = [0, 0, 0]
    assert [s["panels"]["scene"][0]["projected"][-1][1] for s in run(spec, packet)] == [[t, 0] for t in range(4)]


@pytest.mark.parametrize(
    "bad",
    [
        "release",
        "earlier",
        "pause",
        "event",
        "rate",
        "window",
        "duplicate",
        "forged",
        "clock",
        "count",
        "filter",
        "stale",
    ],
)
def test_reject_invalid_playback(bad):
    packet = samples([(1, 0, 1)] if bad == "earlier" else DATA, release=bad != "release")
    spec = view(packet)
    timeline = spec["playback"]
    if bad == "pause":
        timeline.update(pauses=[dict(at=2, frames=60)])
    if bad == "event":
        timeline.update(events=[dict(at=2.5, label="absent")])
    if bad == "rate":
        timeline.update(fps=True)
    if bad == "window":
        spec["panels"][0]["sync"]["ylim"] = [0, 4]
    if bad == "duplicate":
        timeline.update(ticks=[1, 1, 2])
    if bad == "forged":
        packet["data"]["rows"][0]["height"] += 1
    if bad == "stale":
        spec["sources"]["arc"]["sha256"] = "0" * 64
    if bad == "clock":
        spec["clock"]["field"] = "simulation_time"
    if bad == "count":
        timeline.update(ticks=list(range(601)))
    if bad == "filter":
        timeline.update(secondary=dict(field="time_s", value=False))
    with pytest.raises(ValueError):
        run(spec, packet)


def test_branch_cannot_revisit_omitted_ancestor():
    branch = entries()
    branch[0]["snapshot"] = snapshot(1, parent="r0")
    revision_history(branch)
    branch[0]["snapshot"] = snapshot(1, parent="r2")
    with pytest.raises(ValueError, match="without repeats"):
        revision_history(branch)


def test_receipt_before_time_origin_distinguishes_pending_from_zero_score_time():
    def history(scored):
        row = dict(candidate_id="A", family="test", available_s=-1, horizon_s=1, scored_at_s=scored, scored_error_km=1)
        snap = make_snapshot(
            product="forecast_comparison",
            revision="r1",
            frame=FRAME,
            constants={"distance_km": 384400},
            issued_s=-2,
            receipt_s=-1,
            cutoff_s=0,
            attempts=2,
            rows=[row],
        )
        return revision_history([dict(entries()[0], snapshot=snap)])

    packet = history(None)
    spec = view(packet, "investigation_time", [-2, -1, 0], "forecast_comparison", "horizon_s", "scored_error_km")
    spec["playback"].update(direction="reverse", pauses=[dict(at=-1, frames=1)])
    frames = run(spec, packet)
    assert [layer(frame)["pending"] for frame in frames] == [1, 1, 1, 0]
    assert frames[1] == frames[2] and frames[3]["vintage"] == {}
    assert history(-1)
    with pytest.raises(ValueError, match="postdates"):
        history(0)


def test_branch_integrity():
    for change in (dict(failed=3), dict(wall_s=-1), dict(cost_unit="other"), dict(snapshot=snapshot(2, parent="r0"))):
        bad = entries()
        bad[1].update(change)
        with pytest.raises(ValueError):
            revision_history(bad)
    src = revision_history(entries())
    with pytest.raises(ValueError, match="parent order"):
        run(view(src, "hypothesis_revision", ["r2", "r1"], "orbit_candidates", "simulation_time", "x_km"), src)
    with pytest.raises(ValueError, match="every completed"):
        run(view(src, "investigation_time", [0, 2], "orbit_candidates", "simulation_time", "x_km"), src)


def test_export_receipt_and_decoded_pixels(tmp_path):
    pytest.importorskip("imageio_ffmpeg")
    imageio = pytest.importorskip("imageio.v2")
    from PIL import Image

    packet = samples()
    src = dict(arc=packet)
    spec = view(packet)
    spec["playback"].update(events=[dict(at=3, label="Missed pass")], pauses=[dict(at=3, frames=1)])
    saved = plan(spec, src)
    out = tmp_path / "movie"
    sha = saved["sha256"]
    result = render(saved, src, expected_sha256=sha, output=out)
    verify_bundle(out, src, expected_receipt_sha256=result["receipt_sha256"])
    assert result["quality"]["encoding"]["frame_count"] == 7
    assert 3 in result["quality"]["contact_indices"]
    timing = result["quality"]["timing"]
    num, den = timing["time_base"]
    assert [t * num / den for t in timing["pts"]] == [i / 2 for i in range(7)]
    frames = json.loads((out / "frames.json").read_text())
    spec["playback"]["direction"] = "reverse"
    reverse = run(spec, packet)[::-1]
    with imageio.get_reader(str(out / "movie.mp4")) as reader:
        for i, record in enumerate(frames):
            pixels = frame_pixels(reverse[i])[0]
            assert hashlib.sha256(pixels).hexdigest() == record["rgb_sha256"]
            assert np.abs(reader.get_data(i).astype(float) - pixels).mean() < 3
    (tmp_path / "arc.json").write_text(json.dumps(packet))
    still = tmp_path / "still"
    assert (
        main(
            [
                "seek",
                str(out / "plan.json"),
                "--source",
                f"arc={tmp_path / 'arc.json'}",
                "--sha256",
                sha,
                "--index",
                "4",
                "--output",
                str(still),
            ]
        )
        == 0
    )
    assert json.loads((still / "state.json").read_text())["state_id"] == frames[3]["state_id"]
    assert hashlib.sha256(Image.open(still / "frame.png").tobytes()).hexdigest() == frames[4]["rgb_sha256"]
    with pytest.raises(ValueError, match="index"):
        seek(saved, src, expected_sha256=sha, index=-1)
    with pytest.raises(ValueError, match="fresh"):
        export_frame(saved, src, expected_sha256=sha, index=1, output=still)
    (out / "movie.mp4").write_bytes(b"changed")
    with pytest.raises(ValueError, match="Changed artifact"):
        verify_bundle(out, src, expected_receipt_sha256=result["receipt_sha256"])


def test_seek_exact_clock_across_reverse_holds_and_cli(tmp_path, capsys):
    src = dict(arc=samples())
    spec = view(src["arc"])
    spec["playback"].update(direction="reverse", pauses=[dict(at=5, frames=2)])
    saved = plan(spec, src)
    sha = saved["sha256"]
    state = seek(saved, src, expected_sha256=sha, tick=3)
    assert state == seek(saved, src, expected_sha256=sha, index=4)
    assert state["observation"] == dict(
        acquisition_at_tick_visible=False, released_epoch_count=0, released_acquisition_s=[]
    )
    assert seek(saved, src, expected_sha256=sha, tick=5)["observation"]["released_acquisition_s"] == [2, 5]
    for opts in ({}, {"tick": False}, {"tick": 2.4}, {"index": 0, "tick": 1}):
        with pytest.raises(ValueError):
            seek(saved, src, expected_sha256=sha, **opts)
    (tmp_path / "plan.json").write_text(json.dumps(saved))
    (tmp_path / "arc.json").write_text(json.dumps(src["arc"]))
    assert (
        main(
            [
                "seek",
                str(tmp_path / "plan.json"),
                "--source",
                f"arc={tmp_path / 'arc.json'}",
                "--sha256",
                sha,
                "--tick",
                "3",
            ]
        )
        == 0
    )
    assert json.loads(capsys.readouterr().out) == state


def test_revision_seek_and_dark_pending():
    packet = revision_history(entries())
    spec = view(packet, "hypothesis_revision", ["r1", "r2"], "orbit_candidates", "simulation_time", "x_km")
    spec["style"] = dict(theme="dark")
    src = dict(arc=packet)
    saved = plan(spec, src)
    state = seek(saved, src, expected_sha256=saved["sha256"], tick="r2")
    assert state["vintage"]["arc"]["revision"] == "r2"
    frame_pixels(state)


def test_fractional_time_labels_keep_precision_without_negative_zero():
    packet = samples()
    spec = view(packet, ticks=[-0.0, 0.000125, 1, 5.5])
    assert [s["tick_text"] for s in run(spec, packet)] == ["0.000000", "0.000125", "1.000000", "5.500000"]


def test_fractional_tick_format_is_local_to_each_playback_and_tracks_edits(monkeypatch):
    from sim.review import visual_playback

    packets = dict(arc=samples())
    spec = view(packets["arc"], ticks=[-0.0, 0.125, 1, 5.5])
    spec["playback"].update(direction="reverse", pauses=[dict(at=1, frames=1)])
    calls = []
    original = visual_playback.fixed_time_text_width

    def width(ticks, *, decimal_places):
        calls.append(decimal_places)
        return original(ticks, decimal_places=decimal_places)

    monkeypatch.setattr(visual_playback, "fixed_time_text_width", width)
    saved = plan(spec, packets)
    assert calls == [3]
    assert [s["tick_text"] for s in states(saved, packets)] == ["5.500", "1.000", "1.000", "0.125", "0.000"]
    assert calls == [3, 3]
    sequence = states(saved, packets)
    next(sequence)
    saved["data"]["spec"]["playback"]["ticks"][1] = 0.0625
    with pytest.raises(ValueError, match="no longer reproduces"):
        next(sequence)
    assert calls == [3, 3, 3, 4]
