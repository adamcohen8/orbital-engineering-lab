"""Earth context qualification, read-only export and opt-in native checks."""

import hashlib
import json
import math
import os
import sqlite3
import subprocess
from contextlib import closing
from dataclasses import replace
from pathlib import Path

import pytest

from sim.rendering import blender
from sim.reporting.review_store import refresh_review_schema
from sim.review import scene
from sim.review.scene.timeline import schedule
from sim.tests.test_review_scene import canonical, edit
from sim.tests.test_review_scene import run as run


def configure(run, **fields):
    with closing(sqlite3.connect(run / "review/run.sqlite")) as db, db:
        cfg = json.loads(db.execute("SELECT config_json FROM run_metadata").fetchone()[0])
        cfg["simulator"].update(fields)
        raw = canonical(cfg)
        db.execute(
            "UPDATE run_metadata SET config_json=?, config_sha256=?", (raw.decode(), hashlib.sha256(raw).hexdigest())
        )


@pytest.fixture
def dated(run):
    configure(run, environment={"ephemeris_mode": "analytic_enhanced"})
    # At J2000, +X lies on the dayside. The last sample deliberately disagrees.
    edit(run, "CREATE TABLE spacecraft_resources(object_id TEXT, time_s REAL, sunlit_fraction REAL)")
    edit(run, "INSERT INTO spacecraft_resources VALUES('a',0,NULL),('a',2,1),('a',7,0)")
    refresh_review_schema(run / "review/run.sqlite")
    return scene.open_run(run).select(objects=("a",))


def test_registered_earth(run, dated, tmp_path):
    db = run / "review/run.sqlite"
    before = db.read_bytes()
    path = tmp_path / "earth.json"
    digest = scene.export_earth_context(dated, path, sunlight=True)
    assert digest == scene.export_earth_context(dated, tmp_path / "second.json", sunlight=True)
    assert before == db.read_bytes() and str(run).encode() not in path.read_bytes()
    with pytest.raises(ValueError, match="fresh"):
        scene.export_earth_context(dated, path)
    with pytest.raises(ValueError, match="outside"):
        scene.export_earth_context(dated, run / "context")
    manifest = dated.export(tmp_path / "bundle")
    offline = scene.load_bundle(tmp_path / "bundle", expected_sha256=manifest)
    ctx = scene.load_earth_context(offline, path, expected_sha256=digest)
    theta = math.radians(280.46061837)
    assert ctx.at(0).greenwich == pytest.approx((math.cos(theta), math.sin(theta), 0), abs=1e-8)
    assert ctx.at(1).greenwich[0] > ctx.at(0).greenwich[0]
    assert ctx.at(0).sun_eci_km[0] > 0 > ctx.at(0).sun_eci_km[1]
    assert [r.sunlit for r in ctx.rows] == [(None,), (1.0,), (0.0,)]
    with pytest.raises(KeyError):
        ctx.at(-1)
    with pytest.raises(ValueError, match="original"):
        scene.export_earth_context(offline, tmp_path / "unbound")
    with pytest.raises(ValueError, match="digest"):
        scene.load_earth_context(dated, path, expected_sha256="0" * 64)
    with pytest.raises(ValueError, match="selection"):
        replace(ctx, rows=ctx.rows[::-1]).verify(dated)
    other = scene.open_run(run).select(objects=("b",))
    with pytest.raises(ValueError, match="match"):
        scene.load_earth_context(other, path, expected_sha256=digest)
    edit(run, "UPDATE spacecraft_resources SET sunlit_fraction=1 WHERE time_s=7")
    with pytest.raises(ValueError):
        scene.export_earth_context(dated, tmp_path / "stale", sunlight=True)


@pytest.mark.parametrize(
    "field,value",
    [("time_s", 1), ("sample_index", 2), ("sunlit", [1.5]), ("greenwich", [0, 0, 1]), ("sun_eci_km", [1, 2, 3])],
)
def test_invalid_reference(dated, tmp_path, field, value):
    path = tmp_path / "earth.json"
    scene.export_earth_context(dated, path, sunlight=True)
    data = json.loads(path.read_bytes())
    data["rows"][0][field] = value
    raw = canonical(data)
    path.write_bytes(raw)
    with pytest.raises(ValueError, match="identity|Invalid"):
        scene.load_earth_context(dated, path, expected_sha256=hashlib.sha256(raw).hexdigest())


def test_registration_limits(run, tmp_path):
    path = tmp_path / "rotation.json"

    def select():
        return scene.open_run(run).select(objects=("a",))

    data = select()
    digest = scene.export_earth_context(data, path)
    assert scene.load_earth_context(data, path, expected_sha256=digest).at(0).sun_eci_km is None
    for env in ({}, {"ephemeris_mode": "de440"}, {"ephemeris_mode": "analytic_enhanced", "sun_dir_eci": [1, 0, 0]}):
        configure(run, environment=env)
        with pytest.raises(ValueError, match="ephemeris"):
            scene.export_earth_context(select(), tmp_path / "sun", sunlight=True)
    edit(run, "UPDATE frame_provenance SET model='other'")
    with pytest.raises(ValueError, match="simple_gmst"):
        scene.export_earth_context(select(), tmp_path / "unsupported")
    configure(run, initial_jd_utc=None)
    with pytest.raises(ValueError, match="absolute epoch"):
        scene.export_earth_context(select(), tmp_path / "undated")
    configure(run, central_body="sun")
    with pytest.raises(ValueError, match="Planetary"):
        select()


def test_global_precision_is_explicit(dated):
    assert schedule(dated, origin=(0, 0, 0)).resolution_m == 0.001
    assert schedule(dated, origin=(0, 0, 0), resolution_m=1.0).resolution_m == 1.0
    for origin in ("a", (1, 2, 3)):
        with pytest.raises(ValueError, match="resolution"):
            schedule(dated, origin=origin, resolution_m=1.0)


def test_native_earth(dated, tmp_path):
    exe = os.environ.get("OEL_TEST_BLENDER")
    if not exe:
        pytest.skip("Set OEL_TEST_BLENDER to a trusted Blender executable")
    from PIL import Image

    from sim.rendering.blender.process import _environment

    digests = [
        dated.export(tmp_path / "bundle"),
        scene.export_earth_context(dated, tmp_path / "earth.json", sunlight=True),
    ]
    Image.new("RGB", (16, 8), "blue").save(tmp_path / "map.png")
    blender.build_library(tmp_path / "oel_blender.zip")
    script = Path(__file__).with_name("blender_earth_case.py").resolve()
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
            *digests,
        ],
        cwd=tmp_path,
        env=_environment(tmp_path),
        timeout=75,
        check=True,
    )
    assert (tmp_path / "passed").read_text() == "ok"
