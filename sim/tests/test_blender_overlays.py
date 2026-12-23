"""Check causal overlays, file binding, and optional native Blender passes."""

import hashlib
import json
import os
import subprocess
from dataclasses import replace
from pathlib import Path

import pytest
from PIL import Image

from sim.rendering import blender
from sim.rendering.blender import overlay
from sim.review.scene import timeline
from sim.review.scene.records import Event
from sim.tests.test_blender_playback import pair as pair
from sim.tests.test_review_scene import run as run


def fixture(pair):
    # A short recorded interval with one measured acceleration. All velocities stay unchanged.
    samples = []
    for i, s in enumerate(pair.samples):
        a, b = s.states
        accel = (0.0, 0.0005, 0.0) if i == 1 else (0.0, 0.0, 0.0)
        samples.append(replace(s, states=(a, replace(b, thrust_km_s2=accel))))
    events = (
        Event("start", "burn_start", "b", 0, 0.0),
        Event("stop", "burn_end", "b", 1, 2.0),
        Event("late", "marker", "b", 1, 2.1),
    )
    data = replace(pair, samples=tuple(samples), events=events, include_thrust=True)._bind()
    clock = timeline.schedule(data, holds={1: 1})
    optics = dict(type="PERSP", width=960, height=640, cx=480, cy=320, fx=800, fy=800, near_m=1, far_m=20000)
    points = dict(
        a=dict(local_m=(0, 0, 0), pixel=(480, 320), status="in_frame"),
        b=dict(local_m=(0, 2000, 0), pixel=(480, 160), status="in_frame"),
    )
    frames = [
        dict(
            optics=optics,
            eye_m=(0, 0, 10000),
            points=points,
            world_to_camera=((1, 0, 0, 0), (0, 1, 0, 0), (0, 0, 1, -10000)),
            frame=f.number,
            sample_index=f.sample_index,
            time_s=f.time_s,
        )
        for f in clock.frames
    ]
    return clock, dict(
        manifest_sha256=clock.digest, camera="test", policy=dict(mode="inertial"), occlusion="first hit", frames=frames
    )


def test_sample_values_hold_and_no_early_arrows(pair):
    clock, report = fixture(pair)
    first, end, held, last = [overlay.frame_data(clock, report, i) for i in range(4)]
    assert first["burning_since_s"] == {"b": 0} and not end["burning_since_s"]
    assert first["objects"]["a"]["omitted"]["acceleration"] == "no recorded value"
    for row in (first, last):
        assert row["objects"]["b"]["omitted"]["acceleration"] == "recorded zero"
        assert "acceleration" not in row["objects"]["b"]["vectors"]
    assert end["objects"]["b"]["vectors"]["acceleration"] == dict(
        eci=(0.0, 0.5, 0.0), unit="m/s²", screen_direction=(0.0, -1.0)
    )
    assert end["metrics"]["range_m"] == 2000 and end["metrics"]["relative_speed_m_s"] == 0
    assert held["metrics"] == end["metrics"] and held["objects"] == end["objects"]
    assert held["frame"]["event_ids"] == [] and held["pts"] != end["pts"]
    assert [e["event_id"] for e in end["events"]] == ["stop"]
    assert [e["event_id"] for e in last["events"]] == ["late"]
    assert len(last["objects"]["b"]["path"]) == 1
    assert "body" in held["objects"]["a"]["omitted"]
    with pytest.raises(ValueError, match="verified"):
        overlay.frame_data(clock, dict(report, manifest_sha256="wrong"), 0)
    with pytest.raises(ValueError, match="verified"):
        overlay.frame_data(clock, dict(report, occlusion="unchecked"), 0)


def test_curvilinear_annotations_preserve_physical_metrics(pair, tmp_path):
    clock, report = fixture(pair)
    base = overlay.frame_data(clock, report, 1)
    policy = dict(mode="chase", offset_frame="target_ric", follow="b", look_at="a", ric_convention="curvilinear")
    data = overlay.frame_data(clock, dict(report, policy=policy), 1)
    assert data["metrics"] == base["metrics"]
    assert data["objects"]["b"]["path"] == base["objects"]["b"]["path"]
    position = data["objects"]["b"]["ric_position"]
    assert position["chief"] == "a" and position["convention"] == "curvilinear"
    assert position["position_m"][0] == pytest.approx(0.28571428)
    folder, pin = plate(tmp_path, data)
    result = blender.compose_plate(folder, tmp_path / "curved", expected_sha256=pin)
    assert "CHASE · Curvilinear" in result["labels"]


def test_causal_track_visibility_and_reference(pair):
    clock, report = fixture(pair)
    obs = dict(
        name="points",
        role="observation",
        source="fixture",
        available_from=0,
        positions_eci_km={0: (7000, 0, 0), 1: (7000, 1, 0), 2: (7000, 2, 0)},
    )
    fit = dict(obs, role="fit", name="orbit", available_from=2)
    row = overlay.frame_data(clock, report, 0, tracks=[obs, fit], path_reference="b")
    assert len(row["tracks"]) == 1
    assert row["tracks"][0]["points"] == [dict(sample_index=0, pixel=(480, 320))]
    assert len(overlay.frame_data(clock, report, 3, tracks=[obs, fit])["tracks"]) == 2
    with pytest.raises(ValueError, match="sourced"):
        overlay.frame_data(clock, report, 1, tracks=[dict(obs, role="truth")])
    with pytest.raises(ValueError, match="reference"):
        overlay.frame_data(clock, report, 1, path_reference="unknown")


def plate(tmp_path, data):
    folder = tmp_path / "plate"
    folder.mkdir()
    color = folder / "color.png"
    Image.new("RGBA", (960, 640), (0, 0, 0, 0)).save(color)
    record = dict(
        schema="oel.scene.plate.v1",
        passes=[],
        overlay=data,
        sha256={"color.png": hashlib.sha256(color.read_bytes()).hexdigest()},
    )
    raw = json.dumps(record).encode()
    (folder / "plate.json").write_bytes(raw)
    return folder, hashlib.sha256(raw).hexdigest()


def test_recompose_frozen_plate_and_reject_changes(pair, tmp_path):
    clock, report = fixture(pair)
    row = overlay.frame_data(clock, report, 1)
    folder, pin = plate(tmp_path, row)

    def compose(dest, **kw):
        return blender.compose_plate(folder, tmp_path / dest, expected_sha256=pin, **kw)

    a = compose("one", preset="captioned", caption="First")
    b = compose("two", preset="captioned", caption="Second", accent="#ABCDEF")
    assert a["plate_sha256"] == b["plate_sha256"] == pin
    assert a["sha256"]["frame.png"] != b["sha256"]["frame.png"]
    r = compose("tech")
    assert "2,000.00 m" in r["labels"] and "0.000 m/s" in r["labels"]
    compose("clean", preset="clean")
    assert (tmp_path / "clean/frame.png").read_bytes() == (folder / "color.png").read_bytes()
    with pytest.raises(ValueError, match="fresh"):
        compose("tech")
    with pytest.raises(ValueError, match="unavailable"):
        compose("body", layers=("body",), required=("body",))
    with pytest.raises(ValueError, match="caption"):
        compose("missing", preset="captioned")
    assert not (tmp_path / "body").exists()
    (folder / "color.png").write_bytes(b"other")
    with pytest.raises(ValueError, match="digest"):
        compose("bad")
    (folder / "plate.json").write_bytes(b"{}")
    with pytest.raises(ValueError, match="digest"):
        compose("invalid")


def test_guides_and_occlusion(pair, tmp_path):
    clock, report = fixture(pair)
    row = overlay.frame_data(clock, report, 1)
    row["objects"]["a"]["status"] = "obscured"
    row["objects"]["b"]["status"] = "outside"
    points = [dict(sample_index=i, pixel=(100 + i * 4, 300)) for i in range(15)]
    row["tracks"] = [dict(role=role, name="Sample", points=points) for role in ("fit", "observation")]
    folder, pin = plate(tmp_path, row)
    r = blender.compose_plate(folder, tmp_path / "a", expected_sha256=pin)
    assert "a" not in r["labels"] and "b" not in r["labels"]
    assert any("observations" in s for s in r["labels"]) and any("prediction" in s for s in r["labels"])
    s = blender.compose_plate(folder, tmp_path / "b", expected_sha256=pin, show_obscured=True)
    assert "a · obscured" in s["labels"] and "b" not in s["labels"]


def test_native_plate(pair, tmp_path):
    exe = os.environ.get("OEL_TEST_BLENDER")
    if not exe:
        pytest.skip("Set OEL_TEST_BLENDER to a trusted Blender executable")
    from sim.rendering.blender.process import _environment

    pin = pair.export(tmp_path / "bundle")
    blender.build_library(tmp_path / "oel_blender.zip")
    script = Path(__file__).with_name("blender_overlay_case.py").resolve()
    subprocess.run(
        [
            exe,
            "-b",
            "-t",
            "2",
            "--factory-startup",
            "--disable-autoexec",
            "--python-exit-code",
            "1",
            "--python",
            str(script),
            "--",
            str(tmp_path),
            pin,
        ],
        cwd=tmp_path,
        env=_environment(tmp_path),
        timeout=75,
        check=True,
    )
    src = tmp_path / "plate"
    record = json.loads((src / "plate.json").read_bytes())
    assert record["overlay"]["manifest_sha256"] == pin
    assert len(set(record["ids"].values())) == 2
    assert Image.open(src / "color.png").getextrema()[3] == (0, 255)
    channels = (src / "passes.exr").read_bytes()[:4096]
    assert b".Depth.Z" in channels and b".IndexOB.X" in channels
    digest = (tmp_path / "digest").read_text()
    data = blender.compose_plate(src, tmp_path / "display", expected_sha256=digest)
    assert "2,000.00 m" in data["labels"]
    (src / "passes.exr").write_bytes(b"other")
    with pytest.raises(ValueError, match="digest"):
        blender.compose_plate(src, tmp_path / "bad", expected_sha256=digest)
