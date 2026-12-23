"""Synthetic, irregular, three-epoch review store for the scene evidence contract."""

import hashlib
import json
import sqlite3
from contextlib import closing
from dataclasses import replace

import pytest
from jsonschema import Draft202012Validator

from sim.reporting.review_store import REVIEW_SCHEMA_VERSION, _create_schema, refresh_review_schema
from sim.review import ReviewWorkspace, scene


def canonical(data):
    return json.dumps(data, sort_keys=True, separators=(",", ":")).encode()


def edit(root, sql):
    with closing(sqlite3.connect(root / "review/run.sqlite")) as db, db:
        db.execute(sql)


@pytest.fixture
def run(tmp_path):
    root = tmp_path.resolve() / "saved run"
    folder = root / "review"
    folder.mkdir(parents=True)
    cfg = canonical(
        {"simulator": {"initial_jd_utc": 2451545.0, "duration_s": 7, "dynamics": {"attitude": {"enabled": False}}}}
    )
    with closing(sqlite3.connect(folder / "run.sqlite")) as db, db:
        _create_schema(db)
        db.execute(
            """INSERT INTO run_metadata(run_id,oel_version,review_schema_version,config_json,config_sha256,samples)
                   VALUES('test','fixture',?,?,?,3)""",
            (REVIEW_SCHEMA_VERSION, cfg.decode(), hashlib.sha256(cfg).hexdigest()),
        )
        db.execute(
            "INSERT INTO frame_provenance(scope,model,time_scale_model) VALUES('scenario','simple_gmst','utc_only')"
        )
        for name in ("b", "a"):
            db.execute("INSERT INTO objects(object_id,enabled) VALUES(?,1)", (name,))
            db.execute("INSERT INTO object_state_frame VALUES(?,'eci')", (name,))
        for i, t in enumerate((0, 2, 7)):
            db.execute("INSERT INTO time_samples VALUES(?,?)", (i, t))
            for name in ("b", "a"):
                db.execute(
                    """INSERT INTO object_state(sample_index,time_s,object_id,pos_x_eci_km,pos_y_eci_km,pos_z_eci_km,
                            vel_x_eci_km_s,vel_y_eci_km_s,vel_z_eci_km_s,quat_w,quat_x,quat_y,quat_z)
                            VALUES(?,?,?,7000,?,0,0,7,0,1,0,0,0)""",
                    (i, t, name, 0 if name == "a" else 3 - i),
                )
            db.execute(
                """INSERT INTO relative_state(sample_index,time_s,chief_id,deputy_id,range_km,range_rate_km_s)
                         VALUES(?,?,'a','b',?,0)""",
                (i, t, 3 - i),
            )
        db.execute("""INSERT INTO events(event_id,event_type,sample_index,time_s,object_id)
                      VALUES('e','marker',1,2.1,'b')""")
    refresh_review_schema(folder / "run.sqlite")
    return root


def test_portable_repeatable(run, tmp_path):
    db = run / "review/run.sqlite"
    before = db.read_bytes()
    source = scene.open_run(run)
    assert source.objects == ("a", "b")
    pair = source.select(objects=source.objects, include_relative=True)
    near = pair.minimum_sampled_range()
    assert (near.time_s, near.range_m, near.sample_ids) == (7, 1000, (("a", 2), ("b", 2)))
    with pytest.raises(ValueError, match="clip"):
        pair.window_around(near, before_s=6, after_s=1)
    window = pair.window_around(near, before_s=6, after_s=1, bounds="clip")
    assert window.interval_s == (2, 7)
    assert window.samples[0].states[0].q_bn is None
    assert window.samples[0].range_rate_km_s == 0
    dest = tmp_path / "one"
    digest = window.export(dest)
    assert digest == window.export(tmp_path / "two")
    assert db.read_bytes() == before
    for name, spec in scene.schemas().items():
        Draft202012Validator.check_schema(spec)
        raw = (dest / name).read_bytes()
        assert raw == (tmp_path / "two" / name).read_bytes()
        assert str(run).encode() not in raw
    run.rename(tmp_path / "moved")
    replay = scene.load_bundle(dest, expected_sha256=digest)
    assert replay == window
    event = replay.event("e")
    assert event.time_s == 2.1 and replay.at(event.sample_index).time_s == 2
    with pytest.raises(KeyError):
        replay.at(0)
    with pytest.raises(KeyError):
        replay.event("absent")


def test_extent_and_scope(run, tmp_path):
    original = scene.open_run(run)
    for names in [(), ("a", "a"), ("missing",), "a"]:
        with pytest.raises(ValueError):
            original.select(objects=names)
    for bounds in [(3, 6), (-1, 2), (1, 8), (5, 2), (0, float("nan"))]:
        with pytest.raises(ValueError):
            original.select(objects=("a",), window_s=bounds)
    one = original.select(objects=("a",), window_s=(2, 2))
    assert one.events == () and one.interval_s == (2, 2)
    with pytest.raises(ValueError):
        one.minimum_sampled_range()
    with pytest.raises(ValueError, match="outside"):
        one.export(run / "scene")
    with pytest.raises(FileExistsError):
        one.export(tmp_path)


@pytest.mark.parametrize(
    ("sql", "error"),
    [
        ("UPDATE object_state_frame SET state_frame='teme'", "axes"),
        ("UPDATE object_state SET time_s=5 WHERE sample_index=1", "mismatched"),
        ("INSERT INTO object_state SELECT * FROM object_state WHERE sample_index=1", "Duplicate"),
        ("UPDATE object_state SET pos_x_eci_km=1e999", "nonfinite"),
        ("UPDATE time_samples SET time_s=0 WHERE sample_index=1", "clock"),
        ("UPDATE run_metadata SET review_schema_version='999'", "versions"),
        ("UPDATE run_metadata SET config_sha256='bad'", "identity"),
        ("UPDATE events SET sample_index=99", "Unbound"),
        ("UPDATE relative_state SET range_km=-3", "range"),
    ],
)
def test_reject_invalid_rows(run, sql, error):
    edit(run, sql)
    with pytest.raises(ValueError, match=error):
        scene.open_run(run).select(objects=("a", "b"), include_relative=True)


def test_opt_in_prefix_never_bridges_a_hole(run, tmp_path):
    edit(run, "DELETE FROM object_state WHERE object_id='b' AND sample_index=1")
    src = scene.open_run(run)
    assert len(src.select(objects=("a",)).samples) == 3
    with pytest.raises(ValueError, match="Last common epoch"):
        src.select(objects=src.objects)
    prefix = src.select(objects=src.objects, allow_prefix=True)
    assert prefix.interval_s == (0, 0) and prefix.events == ()
    prefix.export(tmp_path / "prefix")
    assert "sample 1" in scene.load_bundle(tmp_path / "prefix").prefix_reason


def test_termination_preserved_outside_window(run, tmp_path):
    edit(
        run, "INSERT INTO events(event_id,event_type,sample_index,time_s,message) VALUES('t','termination',2,7,'limit')"
    )
    selected = scene.open_run(run).select(objects=("a",), window_s=(0, 2))
    selected.export(tmp_path / "stop")
    status = scene.load_bundle(tmp_path / "stop").source
    assert (status.status, status.reason, status.last_time_s) == ("terminated", "limit", 7)


def test_short_clock_and_partial_slice(run):
    edit(run, "DELETE FROM time_samples WHERE sample_index=2")
    src = scene.open_run(run)
    assert src.source.status == "partial"
    with pytest.raises(ValueError, match="allow_prefix"):
        src.select(objects=("a",))
    assert src.select(objects=("a",), allow_prefix=True).interval_s == (0, 2)
    (run / "review/slice_manifest.json").write_text("{}")
    with pytest.raises(ValueError, match="query-only"):
        scene.open_run(run)


def test_changed_source_and_units(run, tmp_path):
    src = scene.open_run(run)
    selection = src.select(objects=("b",))
    path = run / "review/schema.json"
    doc = json.loads(path.read_bytes())
    for col in doc["tables"]["object_state"]["columns"]:
        if col["name"] == "pos_y_eci_km":
            col["unit"] = "m"
    path.write_bytes(canonical(doc))
    with pytest.raises(ValueError, match="changed"):
        selection.export(tmp_path / "changed")
    with pytest.raises(ValueError, match="unit"):
        scene.open_run(run).select(objects=("b",))
    assert not (tmp_path / "changed").exists()


def test_db_drift(run, tmp_path):
    src = scene.open_run(run)
    selected = src.select(objects=src.objects)
    edit(run, "UPDATE object_state SET pos_y_eci_km=12")
    with pytest.raises(ValueError, match="changed"):
        src.select(objects=src.objects)
    with pytest.raises(ValueError, match="changed"):
        selected.export(tmp_path / "stale")


def test_truncated_results(run, monkeypatch):
    original = ReviewWorkspace.query

    def truncated(self, sql, *args, **kwargs):
        return replace(original(self, sql, *args, **kwargs), truncated=True)

    monkeypatch.setattr(ReviewWorkspace, "query", truncated)
    with pytest.raises(ValueError, match="Incomplete retrieval"):
        scene.open_run(run)


@pytest.mark.parametrize("change", ["selection", "payload", "version", "features", "units", "unknown", "pin"])
def test_tampering(run, tmp_path, change):
    folder = tmp_path / "scene"
    scene.open_run(run).select(objects=("a", "b")).export(folder)
    path = folder / "manifest.json"
    header = json.loads(path.read_bytes())
    if change == "selection":
        header["selection"]["objects"].reverse()
    elif change == "payload":
        (folder / "samples.json").write_text("{}")
    elif change == "version":
        header["version"] = "oel.scene.evidence.v2"
    elif change == "features":
        header["required_features"].append("future")
    elif change == "units":
        header["basis"]["velocity"] = "m/s"
    elif change == "unknown":
        header["extra"] = 1
    path.write_bytes(canonical(header))
    with pytest.raises(ValueError):
        scene.load_bundle(folder, expected_sha256="0" * 64 if change == "pin" else None)


def test_selection_binding(run, tmp_path):
    pair = scene.open_run(run).select(objects=("a", "b"))
    changed = replace(pair, events=())
    with pytest.raises(ValueError, match="Selection changed"):
        changed.export(tmp_path / "forged")
    with pytest.raises(ValueError, match="Selection changed"):
        changed.window_around(pair.samples[0], before_s=0, after_s=1)


def test_valid_attitude_and_optional_thrust(run, tmp_path):
    cfg = canonical({"simulator": {"duration_s": 7, "dynamics": {"attitude": {"enabled": True}}}})
    with closing(sqlite3.connect(run / "review/run.sqlite")) as db, db:
        db.execute(
            "UPDATE run_metadata SET config_json=?, config_sha256=?", (cfg.decode(), hashlib.sha256(cfg).hexdigest())
        )
        db.execute("""INSERT INTO thrust(sample_index,time_s,object_id,accel_x_eci_km_s2,accel_y_eci_km_s2,accel_z_eci_km_s2)
                      VALUES(1,2,'b',0.01,0,0)""")
    src = scene.open_run(run)
    with pytest.raises(ValueError, match="Missing thrust"):
        src.select(objects=("b",), include_thrust=True)
    src.select(objects=("b",), include_thrust=True, window_s=(2, 2)).export(tmp_path / "single")
    state = scene.load_bundle(tmp_path / "single").at(1).states[0]
    assert state.q_bn == (1, 0, 0, 0) and state.thrust_km_s2 == (0.01, 0, 0)
    edit(run, "UPDATE object_state SET quat_w=0")
    with pytest.raises(ValueError, match="Invalid attitude"):
        scene.open_run(run).select(objects=("b",))


def test_mismatched_event_key(run):
    edit(run, "UPDATE events SET sample_index=0")
    with pytest.raises(ValueError, match="sample key"):
        scene.open_run(run).select(objects=("b",))
