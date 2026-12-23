"""Independent source, clock and optional native Blender checks for recorded playback."""

import json
import math
import os
import subprocess
import sys
from dataclasses import replace
from fractions import Fraction
from pathlib import Path

import pytest

from sim.rendering import blender
from sim.review import scene
from sim.review.scene import geometry, timeline
from sim.review.scene.codec import _encode
from sim.review.scene.records import Event
from sim.tests.test_review_scene import run as run


@pytest.fixture
def pair(run):
    return scene.open_run(run).select(objects=("a", "b"))


def coordinates(pair, base, separation_m):
    # Synthetic precision stress only. No dynamics or absolute ephemeris claim.
    samples = []
    for i, row in enumerate(pair.samples):
        states = tuple(
            replace(state, position_km=(base + i + j * separation_m / 1000, 0.0, 0.0))
            for j, state in enumerate(row.states)
        )
        samples.append(replace(row, states=states))
    return replace(pair, samples=tuple(samples), events=())._bind()


def impulse(pair):
    rows = []
    for i, row in enumerate(pair.samples):
        sign = -1 if i == 1 else 1
        s = sign * math.sqrt(0.5)
        states = tuple(replace(state, q_bn=(s, 0, 0, s), velocity_km_s=(float(i == 2), 0, 0)) for state in row.states)
        rows.append(replace(row, states=states))
    return replace(
        pair,
        samples=tuple(rows),
        source=replace(pair.source, attitude_enabled=True),
        events=(Event("burn", "impulse", "b", 2, 7),),
    )._bind()


def test_irregular_clock_off_grid_event_and_holds(pair):
    clock = timeline.schedule(pair, fps=12, holds={1: 2})
    assert [f.sample_index for f in clock.frames] == [0, 1, 1, 1, 2]
    assert [f.time_s for f in clock.frames] == [0, 2, 2, 2, 7]
    assert [f.pts for f in clock.frames] == [Fraction(i, 12) for i in range(5)]
    assert clock.event("e") == clock.sample(1) == clock.at(1)
    assert clock.at(1).number == 2 and clock.at(1).cut == ("event",)
    assert clock.at(2).hold and not clock.at(2).event_ids and not clock.at(2).cut
    assert clock.at(4).cut == ("gap", "off_grid_event")
    assert [len(s) for s in clock.trail("b", 4)] == [1, 1, 1]
    packet = json.loads(clock.to_json())
    assert packet["events"][0]["time_s"] == 2.1
    assert packet["frames"][2]["sample_ids"] == [["a", 1], ["b", 1]]
    assert packet["frames"][2]["pts"] == [1, 6]
    assert packet["frames"][2]["physical_s_per_film_s"] == 0
    assert packet["frames"][4]["physical_s_per_film_s"] == 60
    assert packet["manifest_sha256"] == pair.verified_digest()
    for lookup, key in [(clock.at, -1), (clock.at, 5), (clock.at, True), (clock.sample, 4), (clock.event, "absent")]:
        with pytest.raises(KeyError):
            lookup(key)


def test_cut_does_not_advance_end_impulse(pair):
    data = impulse(pair)
    clock = timeline.schedule(data, holds={1: 1}, max_gap_s=5)
    assert [clock.state("b", i).velocity_km_s[0] for i in range(4)] == [0, 0, 0, 1]
    assert clock.at(3).cut == ("event",) and clock.event("burn").number == 4
    assert [len(s) for s in clock.trail("b", 3)] == [2, 1]
    assert timeline.schedule(data, cuts=(1,)).at(1).cut == ("explicit",)
    assert timeline.schedule(data, fps=60).at(2).time_s == 7
    assert data.verified_digest() == clock.digest


def test_whole_trail_uses_current_origin_and_translation_cancels(pair):
    def trails(base, origin):
        clock = timeline.schedule(coordinates(pair, base, 1), origin=origin, max_gap_s=5)
        return clock.trail("b", 2)[0]

    near = trails(7000, "a")
    far = trails(100_000_000, "a")
    assert [p[0] for p in near] == pytest.approx([-1999, -999, 1], abs=1e-6)
    assert [p[0] for p in far] == pytest.approx([p[0] for p in near], abs=2e-5)
    assert trails(7000, "b")[-1] == (0, 0, 0)
    assert trails(7000, (7000, 0, 0))[-1][0] == pytest.approx(2001)
    assert geometry.local_m((7000.001, 0, 0), (7000, 0, 0))[0] == pytest.approx(1, abs=1e-6)


def test_millimetre_scale_and_lost_source_precision(pair):
    data = coordinates(pair, 149_597_870.7, 0.001)
    clock = timeline.schedule(data, resolution_m=0.00005)
    assert 0 < clock.max_spacing_m < 0.00005
    assert clock.trail("b", 0)[0][0][0] == pytest.approx(0.001, abs=clock.max_spacing_m)
    lost = coordinates(pair, 1e12, 0.001)
    assert lost.at(0).range_m == 0
    with pytest.raises(ValueError, match="Source resolution"):
        timeline.schedule(lost)
    with pytest.raises(ValueError, match="Source resolution"):
        timeline.schedule(data, resolution_m=1e-6)


def test_sign_and_camera_axes(pair):
    data = impulse(pair)
    q = geometry.attitude(data.at(0).states[0].q_bn)
    assert geometry.attitude(data.at(1).states[0].q_bn, q) == q
    assert geometry.attitude(None) is None
    with pytest.raises(ValueError, match="Invalid recorded"):
        geometry.attitude((2, 0, 0, 0))
    assert geometry.camera_basis((0, -2, 0)) == ((1, 0, 0), (0, 0, 1), (0, -1, 0))
    with pytest.raises(ValueError, match="Degenerate"):
        geometry.camera_basis((0, 0, 1))


def test_attitude_gap_and_changed_or_missing_rows(pair):
    data = impulse(pair)
    with pytest.raises(ValueError, match="Missing attitude"):
        timeline.schedule(replace(data, samples=(data.at(0), pair.at(1), data.at(2)))._bind())
    with pytest.raises(ValueError, match="changed"):
        timeline.schedule(replace(data, events=()))
    with pytest.raises(ValueError, match="Missing recorded"):
        timeline.schedule(replace(data, samples=data.samples[::2])._bind())


@pytest.mark.parametrize(
    "options",
    [
        dict(fps=True),
        dict(fps=61),
        dict(sampling="smooth"),
        dict(holds={1: -1}),
        dict(holds={1: True}),
        dict(holds={1: 598}, fps=60),
        dict(holds={1: 28}, fps=1),
        dict(holds={3: 1}),
        dict(origin="absent"),
        dict(cuts=[False]),
        dict(origin=(1, 2, math.nan)),
        dict(resolution_m=0),
        dict(max_gap_s=-1),
    ],
)
def test_unsupported_schedule_fails(pair, options):
    with pytest.raises((ValueError, KeyError)):
        timeline.schedule(pair, **options)


def test_zip_clock_without_site_packages(pair, tmp_path):
    digest = pair.export(tmp_path / "source")
    archive = blender.build_library(tmp_path / "library.zip")
    code = """
import sys
sys.path.insert(0,sys.argv[1])
import oel_blender as oel
e=oel.load("source",expected_sha256=sys.argv[2])
print(oel.timeline.schedule(e,holds={1:2}).to_json())
assert not {"sim","bpy","numpy","jsonschema"} & sys.modules.keys()
"""
    content = subprocess.check_output(
        [sys.executable, "-I", "-S", "-c", code, str(archive), digest], cwd=tmp_path, text=True, timeout=15
    )
    assert content.strip() == timeline.schedule(pair, holds={1: 2}).to_json()


def test_native_playback(pair, tmp_path):
    exe = os.environ.get("OEL_TEST_BLENDER")
    if not exe:
        pytest.skip("Set OEL_TEST_BLENDER to the trusted standalone executable")
    from sim.rendering.blender.process import _environment

    blender.build_library(tmp_path / "oel_blender.zip")
    for name, data in {
        "axis": impulse(pair),
        "small": coordinates(pair, 149_597_870.7, 0.001),
        "near": coordinates(pair, 7000, 1),
        "far": coordinates(pair, 100_000_000, 1),
    }.items():
        path = tmp_path / name
        path.mkdir()
        for filename, raw in _encode(data).items():
            (path / filename).write_bytes(raw)
    check = Path(__file__).with_name("blender_playback_case.py").resolve()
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
            str(check),
            "--",
            str(tmp_path),
        ],
        cwd=tmp_path,
        env=_environment(tmp_path),
        check=True,
        timeout=60,
    )
    assert (tmp_path / "passed").read_text() == "ok"
