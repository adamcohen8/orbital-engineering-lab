"""Check camera math without Blender, then verify the native ZIP when available."""

import math
import os
import subprocess
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from sim.rendering import blender
from sim.rendering.blender import camera_geometry as cg
from sim.review.scene import timeline
from sim.review.scene.codec import _encode
from sim.tests.test_blender_playback import impulse
from sim.tests.test_blender_playback import pair as pair
from sim.tests.test_review_scene import run as run
from sim.utils.frames import ric_curv_to_rect, ric_dcm_ir_from_rv, ric_rect_to_curv


def test_rectangular_ric(pair):
    state = replace(pair.samples[0].states[0], position_km=(2345.0, -435.0, 7000.0), velocity_km_s=(2.0, 4.0, -1.0))
    axes = cg.ric(state)
    reference = ric_dcm_ir_from_rv(state.position_km, state.velocity_km_s)
    np.testing.assert_allclose(np.array(axes).T, reference, atol=1e-14)
    np.testing.assert_allclose(cg.transform(axes, (4, 3, -7)), reference @ [4, 3, -7])
    for v in ((0, 0, 0), state.position_km, (7000, 1e-13, 0)):
        with pytest.raises(ValueError, match="RIC"):
            cg.ric(replace(state, position_km=(7000, 0, 0) if v[2] == 0 else state.position_km, velocity_km_s=v))


def test_ric_chief_and_chase(pair):
    clock = timeline.schedule(pair, origin="a", holds={1: 2})
    policy = dict(mode="ric", chief="a", offset_ric_m=(100, 200, 300), up_ric=(0, 0, 1))
    eye, basis = next(cg.poses(clock, policy))
    assert eye == pytest.approx((100, 200, 300))
    assert cg.dot(cg.cross(*basis[:2]), basis[2]) == pytest.approx(1)
    other = next(cg.poses(clock, dict(policy, chief="b")))
    assert math.dist(other[0], eye) > 2900
    chase = dict(
        mode="chase",
        follow="b",
        look_at="a",
        offset_m=(100, 0, 0),
        offset_frame="target_ric",
        up_eci=(0, 0, 1),
        smooth_radius=1,
    )
    poses = list(cg.poses(clock, chase))
    assert poses[1] == poses[2] == poses[3]
    # Every irregular sample starts a segment in this fixture.
    assert poses[0][0] == pytest.approx((100, 3000, 0))
    assert poses[-1][0] == pytest.approx((100, 1000, 0))
    smooth = list(cg.poses(timeline.schedule(pair, max_gap_s=7), chase))
    assert smooth[0][0] == pytest.approx((100, 3000, 0))
    with pytest.raises(ValueError, match="Coincident"):
        list(cg.poses(clock, dict(chase, follow="a")))
    with pytest.raises(ValueError, match="up"):
        list(cg.poses(clock, dict(policy, offset_ric_m=(0, 0, 100))))


def test_curvilinear_quarter_orbit_and_chase(pair):
    clock = timeline.schedule(pair, origin="a", holds={1: 2})
    radius = 7_000_000
    arc = radius * math.pi / 2
    policy = dict(mode="ric", chief="a", offset_ric_m=(0, arc, 0), up_ric=(0, 0, 1))
    assert next(cg.poses(clock, policy))[0] == pytest.approx((0, arc, 0))
    curved = dict(policy, ric_convention="curvilinear")
    poses = list(cg.poses(clock, curved))
    assert poses[1] == poses[2] == poses[3]
    assert poses[0][0] == pytest.approx((-radius, radius, 0))
    chase = dict(
        mode="chase",
        follow="b",
        look_at="a",
        offset_m=(0, arc, 0),
        offset_frame="target_ric",
        ric_convention="curvilinear",
        up_eci=(0, 0, 1),
    )
    # Adding a quarter revolution about a rotates b's initial (7000000, 3000) position.
    assert next(cg.poses(clock, chase))[0] == pytest.approx((-radius - 3000, radius, 0), abs=1e-7)
    follow = dict(chase, offset_frame="follow_ric", offset_m=(0, math.hypot(radius, 3000) * math.pi / 2, 0))
    assert next(cg.poses(clock, follow))[0] == pytest.approx((-radius - 3000, radius, 0), abs=1e-7)
    for offset, error in [
        ((-radius, 0, 0), "radius"),
        ((0, 0, arc), "poles"),
        ((0, 0, -arc), "poles"),
        ((0, 2 * arc + 1, 0), "revolution"),
    ]:
        with pytest.raises(ValueError, match=error):
            list(cg.poses(clock, dict(curved, offset_ric_m=offset)))
    with pytest.raises(ValueError, match="follow_ric"):
        list(cg.poses(clock, dict(chase, offset_frame="eci")))
    with pytest.raises(ValueError, match="rectangular"):
        list(cg.poses(clock, dict(policy, ric_convention="unknown")))


def test_curvilinear_parity_with_oel(pair):
    samples = []
    offset = np.array([31.0, -2500.0, 1350.0])
    expected = []
    for i, sample in enumerate(pair.samples):
        a, b = sample.states
        a = replace(a, position_km=(2100.0 + i * 200, -435.0, 7000.0), velocity_km_s=(2.0, 4.0, -1.0))
        axes = ric_dcm_ir_from_rv(a.position_km, a.velocity_km_s)
        radius = np.linalg.norm(a.position_km)
        rect = ric_curv_to_rect(np.r_[offset, 0.0, 0.0, 0.0], radius)[:3]
        delta = axes @ rect
        b = replace(b, position_km=tuple(map(float, a.position_km + delta)))
        samples.append(replace(sample, states=(a, b)))
        expected.append((delta * 1000, ric_rect_to_curv(np.r_[rect, 0.0, 0.0, 0.0], radius)[:3] * 1000))
    data = replace(pair, samples=tuple(samples), events=())._bind()
    clock = timeline.schedule(data, origin="a", max_gap_s=7)
    policy = dict(
        mode="ric",
        chief="a",
        offset_ric_m=tuple(map(float, offset * 1000)),
        up_ric=(0, 0, 1),
        ric_convention="curvilinear",
    )
    for i, (eye, _) in enumerate(cg.poses(clock, policy)):
        np.testing.assert_allclose(eye, expected[i][0], atol=1e-7, rtol=0)
        np.testing.assert_allclose(
            cg.ric_position(clock, i, "a", "b", "curvilinear"), expected[i][1], atol=1e-7, rtol=0
        )
    assert data.verified_digest() == clock.digest


def test_ric_history_cuts_and_longitude_wrap(pair):
    rows = []
    for row, angle in zip(pair.samples, (179, -179, -178), strict=True):
        a, b = row.states
        t = math.radians(angle)
        b = replace(b, position_km=(7000 * math.cos(t), 7000 * math.sin(t), 0.0))
        rows.append(replace(row, states=(a, b)))
    data = replace(pair, samples=tuple(rows), events=())._bind()
    clock = timeline.schedule(data, origin="b", holds={1: 1}, max_gap_s=7)
    assert cg.ric_position(clock, 0, "a", "b", "curvilinear") == pytest.approx(
        (0, 7e6 * math.radians(179), 0), abs=1e-8
    )
    assert [len(s) for s in cg.ric_trail(clock, 3, "a", "b", "curvilinear")] == [1, 2]
    assert [len(s) for s in cg.ric_trail(clock, 3, "a", "b", "rectangular")] == [3]
    clock = timeline.schedule(data, cuts=(2,), max_gap_s=7)
    assert [len(s) for s in cg.ric_trail(clock, 2, "a", "b", "curvilinear")] == [1, 1, 1]
    for p in [(0.0, 0.0, 0.0), (0.0, 0.0, 7000.0)]:
        row = replace(rows[0], states=(a, replace(b, position_km=p)))
        bad = replace(data, samples=(row, *rows[1:]))._bind()
        with pytest.raises(ValueError, match="longitude"):
            cg.ric_position(timeline.schedule(bad), 0, "a", "b", "curvilinear")


def test_smoothing_and_roll(pair):
    pair = replace(pair, events=())._bind()
    policy = dict(
        mode="chase", follow="b", look_at="a", offset_m=(5, 0, 0), offset_frame="eci", up_eci=(0, 0, 1), smooth_radius=1
    )
    clock = timeline.schedule(pair, max_gap_s=7, holds={0: 3})
    poses = list(cg.poses(clock, policy))
    assert poses[0][0] == pytest.approx((5, 2500, 0))
    assert poses[-1][0] == pytest.approx((5, 1500, 0))
    with pytest.raises(ValueError, match="roll flip"):
        cg._roll(((1, 0, 0), (0, 1, 0), (0, 0, 1)), ((-1, 0, 0), (0, -1, 0), (0, 0, 1)))


def test_native_cameras(pair, tmp_path):
    exe = os.environ.get("OEL_TEST_BLENDER")
    if not exe:
        pytest.skip("Set OEL_TEST_BLENDER to a trusted Blender executable")
    from sim.rendering.blender.process import _environment

    for name, data in (("pair", pair), ("pointed", impulse(pair))):
        (tmp_path / name).mkdir()
        for file, raw in _encode(data).items():
            (tmp_path / name / file).write_bytes(raw)
    blender.build_library(tmp_path / "oel_blender.zip")
    script = Path(__file__).with_name("blender_camera_case.py").resolve()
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
        ],
        cwd=tmp_path,
        env=_environment(tmp_path),
        timeout=60,
        check=True,
    )
    assert (tmp_path / "passed").read_text() == "ok"
