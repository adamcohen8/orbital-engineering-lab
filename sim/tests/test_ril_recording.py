"""RIL recording integrity, authority, repeatability and completed review linkage."""

import json
import shutil
from pathlib import Path
from threading import Event

import pytest

from examples.ril import record
from sim import ril
from sim.ril import archive
from sim.ril.pilot import CONTROLS, PilotGrant, Rejected
from sim.ril.recording import DOCKING

FULL = ril.ViewGrant("recorder", ("target", "chaser"), DOCKING)
LIGHT = ril.ViewGrant("spectator", ("target",), ("pose",), 7)


@pytest.fixture
def work(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    return Path("outputs")


@pytest.fixture(scope="module")
def exercise(tmp_path_factory):
    root = tmp_path_factory.mktemp("docking")
    with pytest.MonkeyPatch.context() as patch:
        patch.chdir(root)
        pins = record.capture(Path("outputs/attempt"))
    return root / "outputs/attempt", pins


def test_seek_sparse_rows_and_recheck_predecessor(tmp_path):
    root = tmp_path / "tape"
    ticks = [3 * i for i in range(archive.BLOCK_ROWS + 2)] + [10**19 - 1]
    header = dict(schema=archive.SCHEMA, view_schema=archive.PROFILE, mode="presentation",
                  run_id="sparse", role="spectator", minimum_ticks=3,
                  catalog=[dict(id="target", kind="satellite")], channels=["pose"])
    blocks = archive.Blocks(root, archive.MAX_BYTES)
    try:
        last = -1
        for i, tick in enumerate(ticks):
            pose = dict(position_eci_km=[float(i), -0.0, 0.0], q_bn_wxyz=[1., 0., 0., 0.])
            blocks.append(dict(tick=str(tick), time_s=float(tick), skipped=tick - last - 1,
                               objects=[dict(id="target", pose=pose)], events=[], cursor="0",
                               last_event=None, status="completed" if tick == ticks[-1] else "running"))
            last = tick
        pin = blocks.seal(header, dict(status="completed", rows=len(ticks), tick=last,
                                       omitted_ticks=last + 1 - len(ticks), events=0))
    finally:
        blocks.close()

    recording = ril.Recording(root, pin)
    frames = list(recording.frames())
    for i, tick in reversed(list(enumerate(ticks))):
        for query in (tick, ticks[i + 1] - 1 if i + 1 < len(ticks) else tick):
            result = recording.seek("sparse", query)
            assert result["baseline"] == frames[i]
            assert result["previous"] == (frames[i - 1] if i else None)
            result["baseline"]["objects"].clear()
    # Same-size corruption outside both requested rows must still fail.
    path = root / "000000.jsonl"
    path.write_bytes(path.read_bytes().replace(b"target", b"other1", 1))
    with pytest.raises(ril.Error, match="block_digest"):
        recording.seek("sparse", ticks[archive.BLOCK_ROWS])


def test_seek_contact_without_runtime(exercise, monkeypatch, tmp_path):
    root, pins = exercise
    monkeypatch.setattr(ril.Runtime, "open", lambda *a, **k: pytest.fail("solver started"))
    recording = ril.Recording(root / "recording", pins["recording"])
    run = recording.manifest["run_id"]
    for tick, phase, cursor in [(110, "mated", "3"), (83, "approach", "0"), (84, "captured", "2"),
                                (96, "captured", "2"), (0, "approach", "0")]:
        seek = recording.seek(run, tick)
        row = seek["baseline"]
        assert (row["phase"], row["cursor"]) == (phase, cursor)
        assert seek["controls"] == [] and len(seek["catalog"]) == 2
        if tick:
            assert int(seek["previous"]["tick"]) == tick - 1
        if tick == 84:
            assert row["last_event"]["event"] == "soft_capture"
            assert row["events"][0]["time_s"] < row["time_s"]
            assert row["commands"][-1]["status"] == "released_to_stack"
        if tick == 83:
            assert row["last_event"] is None and row["flight"]["observation"]["first_contact"] is None
    with pytest.raises(ril.Error, match="recording_run"):
        recording.seek("wrong", 0)
    with pytest.raises(ril.Error, match="recording_tick"):
        recording.seek(run, 161)
    record.playback(recording, tmp_path / "offline.html")
    assert "/*SAMPLES*/" not in (tmp_path / "offline.html").read_text()


def test_role_filtering_and_sampling(exercise, work):
    root, pins = exercise
    light = ril.Recording(root / "spectator", pins["spectator"])
    meta = light.manifest
    assert meta["seed"] is None and meta["config_sha256"] is None
    assert meta["terminal"]["omitted_ticks"] == 140
    assert light.seek(meta["run_id"], 83)["baseline"]["tick"] == "80"
    for row in light.frames():
        assert len(row["objects"]) == 1 and set(row["objects"][0]) == {"id", "pose"}
        assert not set(row) & {"flight", "commands", "phase"} and not row["events"]
        assert "target" not in json.dumps(row)
    with pytest.raises(ril.Error, match="presentation_only"):
        ril.reexecute(light, record._config(20), work / "denied")
    with pytest.raises(ril.Error, match="presentation_only"):
        ril.export_review(light, root / "run", work / "denied")


def test_repeat_and_original_review_only(exercise, work):
    root, pins = exercise
    rec = ril.Recording(root / "recording", pins["recording"])
    result = ril.reexecute(rec, record._config(20), work / "repeat")
    assert result["phase"] == "mated" and result["released"] == 108 and result["rows"] == 161
    with pytest.raises(ril.Error, match="review_mismatch"):
        ril.export_review(rec, work / "repeat", work / "bad")
    with pytest.raises(ril.Error, match="recording_config"):
        ril.reexecute(rec, record._config(60), work / "wrong")
    assert not (work / "wrong").exists()


@pytest.mark.parametrize("mode,hz,phase", [("armed", 20, "separated"), ("corrected", 60, "mated")])
def test_docking_export_with_all_input_headers(work, mode, hz, phase):
    from sim.review import scene
    from sim.review.scene.portable import load

    root = work / "sample"
    pins = record.capture(root, mode, hz)
    rec = ril.Recording(root / "recording", pins["recording"])
    assert rec.manifest["terminal"]["phase"] == phase
    dest = work / "edit"
    exported = ril.export_review(rec, root / "run", dest)
    sel = load(dest / "scene", expected_sha256=exported["scene_sha256"])
    evidence = scene.load_replay(dest / "engineering.json", exported["replay_sha256"], selection=sel)
    assert len(sel.samples) == hz * 8 + 1
    assert evidence.require("contact")[0].data["event"] == "first_contact"
    events = evidence.require("fsw_input_events")
    if hz == 60:
        from collections import Counter

        from sim.review import ReviewWorkspace

        with ReviewWorkspace.open(root / "run") as review:
            rows = review.query("SELECT packet_source_id, COUNT(*) AS n FROM fsw_input_events GROUP BY packet_source_id")
        counts = Counter(e.data["packet_source_id"] for e in events)
        assert counts == {row["packet_source_id"]: row["n"] for row in rows.rows}
        assert counts["chaser/ideal_track/target"] == counts["target/ideal_own_state"] == 481
        assert "target/ideal_track/target" not in counts
        assert len(events) == 9119
        terminal = evidence.at("fsw_input_events", evidence.stop_s)
        assert len(terminal) == 9
        assert all(e.data["delivery_time_ns"] == 8000000160 for e in terminal)
    report = root / "run/docking.json"
    report.write_bytes(report.read_bytes() + b" ")
    with pytest.raises(ril.Error, match="review_mismatch"):
        ril.export_review(rec, root / "run", work / "wrong")


@pytest.mark.parametrize("damage,error", [
    ("digest", "recording_digest"), ("block", "block_digest"), ("missing", "missing_recording_file"),
    ("version", "recording_version"), ("input", "recording_input_gap"), ("cursor", "recording_event_gap"),
    ("engine", "recording_engine"), ("outcome", "recording_outcome"), ("end", "incomplete_recording"),
])
def test_fail_closed(exercise, work, damage, error):
    source, pins = exercise
    root = Path(shutil.copytree(source / "recording", work / "copy"))
    path = root / "manifest.json"
    meta = json.loads(path.read_bytes())
    block = root / "000002.jsonl"
    if damage == "missing":
        block.unlink()
    elif damage == "block":
        block.write_bytes(block.read_bytes() + b" ")
    elif damage == "version":
        meta["schema"] += ".future"
    elif damage == "engine":
        meta["source_sha256"] = "0" * 64
    elif damage == "outcome":
        meta["terminal"]["phase"] = "separated"
    elif damage == "end":
        meta["terminal"]["status"] = "truncated"
    elif damage in ("input", "cursor"):
        rows = [json.loads(raw) for raw in block.read_bytes().splitlines()]
        row = rows[84 - 64]
        if damage == "input":
            row["flight"]["input"] = row["flight"]["release"] = None
            row["commands"] = []
        else:
            row["events"].pop(0)
        data = b"".join(archive.pack(v) + b"\n" for v in rows)
        meta["blocks"][2].update(sha256=archive.digest(data), size=len(data))
        block.write_bytes(data)
    path.write_bytes(archive.pack(meta))
    pin = "0" * 64 if damage == "digest" else archive.digest(path.read_bytes())
    with pytest.raises(ril.Error, match=error):
        rec = ril.Recording(root, pin)
        if damage == "engine":
            ril.reexecute(rec, record._config(20), work / "bad")


def test_queue_dispositions_pause_transfer_and_hold(work):
    cfg = record._config(20)
    with ril.Runtime.open(cfg) as host:
        flight = host.enable_pilot(PilotGrant("chaser", ("x",), 160))
        with flight.local() as pilot, ril.Recorder(host, work / "full", FULL, reproduce=True) as rec:
            pilot.submit("1", {"x": .2}, for_tick=2)
            host.pause()
            host.pause(False)
            rec.speed(.5)
            with pytest.raises(Rejected):
                pilot.submit("2", {"x": 2}, for_tick=1)
            pilot.submit("3", {"x": .25}, for_tick=1, ttl_ticks=2)
            host.step()
            host.step()
            pilot.submit("4", {"x": .5}, for_tick=3)
            host.transfer_pilot(PilotGrant("chaser", ("y",), 20))
            with flight.local() as next_pilot:
                next_pilot.submit("1", {"y": -.1}, for_tick=3)
                while not host.done:
                    host.step()
            pin = rec.finish()
    r = ril.Recording(work / "full", pin)
    frames = iter(r.frames())
    next(frames)
    one = next(frames)
    assert [x["event"] for x in one["clock_changes"]] == ["pause", "resume", "speed"]
    assert [c["status"] for c in one["commands"]][:3] == ["accepted", "paused", "rejected"]
    assert '"lease"' not in json.dumps(one["commands"])
    next(frames)
    three = next(frames)
    transfers = [c for c in three["commands"] if c["status"] == "transferred"]
    assert len(transfers) == 2
    assert transfers[0]["id"] == "4" and transfers[1]["controls"] == ["y"]
    assert three["flight"]["input"]["controls"] == {"y": -.1}
    assert ril.reexecute(r, cfg, work / "repeat")["released"] == 3


def test_overflow_and_early_close_leave_no_commit(work):
    with ril.Runtime.open(record._config(20)) as host:
        with pytest.raises(ril.Error, match="recording_limit"):
            ril.Recorder(host, work / "small", LIGHT, max_bytes=1)
        with ril.Recorder(host, work / "stopped", LIGHT) as rec:
            host.step()
            host.reset()
            with pytest.raises(ril.Error, match="incomplete_recording"):
                rec.finish()
        assert host.step().step_index == 1
    assert not list(work.rglob("manifest.json"))


def test_failed_disk_detaches_without_failing_session(work, monkeypatch):
    failed = Event()

    def fail(*args):
        failed.set()
        raise OSError("test disk")

    monkeypatch.setattr(archive, "_write", fail)
    view = ril.ViewGrant("spectator", ("target",), ("pose",))
    with ril.Runtime.open(record._config(20)) as host, ril.Recorder(host, work / "failed", view) as rec:
        for _ in range(32):
            host.step()
        assert failed.wait(5)
        while not host.done:
            host.step()
        with pytest.raises(ril.Error, match="recording_io"):
            rec.finish()
        assert host.session.done
    assert not (work / "failed/manifest.json").exists()


def test_full_capture_needs_explicit_authority(work):
    with ril.Runtime.open(record._config(20)) as host:
        with pytest.raises(ril.Error, match="docking_recorder_required"):
            ril.Recorder(host, work / "no", LIGHT, reproduce=True)
        flight = host.enable_pilot(PilotGrant("chaser", CONTROLS, 160))
        with flight.local() as pilot:
            pilot.submit("1", {"x": .1}, for_tick=2)
            with pytest.raises(ril.Error, match="record_before_commands"):
                ril.Recorder(host, work / "late", FULL, reproduce=True)
        assert not work.joinpath("late").exists()


def test_recheck_blocks_and_bound_command_flood(exercise, work):
    root, pins = exercise
    dest = Path(shutil.copytree(root / "recording", work / "copy"))
    recording = ril.Recording(dest, pins["recording"])
    (dest / "000000.jsonl").write_bytes(b"{}\n")
    with pytest.raises(ril.Error, match="block_digest"):
        recording.seek(recording.manifest["run_id"], 1)
    with ril.Runtime.open(record._config(20)) as host:
        flight = host.enable_pilot(PilotGrant("chaser", CONTROLS, 160))
        with flight.local() as pilot, ril.Recorder(host, work / "full", FULL, reproduce=True) as rec:
            for i in range(257):
                with pytest.raises(Rejected):
                    pilot.submit(str(i), {"x": 2}, for_tick=1)
            host.step()
            assert rec.status == "command_history_lost"
            assert host.step().step_index == 2
        assert not (work / "full/manifest.json").exists()


@pytest.mark.parametrize("end", ["reset", "cancel", "close"])
def test_owner_retires_unfinished_recorders(work, end):
    with ril.Runtime.open(record._config(20)) as host:
        recorders = [ril.Recorder(host, work / str(i), LIGHT) for i in range(4)]
        try:
            host.step()
            getattr(host, end)()
            assert not host._recorders
            for rec in recorders:
                assert not rec._blocks.thread.is_alive()
                with pytest.raises(ril.Error, match="incomplete_recording"):
                    rec.finish()
            if end == "reset":
                with ril.Recorder(host, work / "new", LIGHT):
                    assert host.step().step_index == 1
        finally:
            for rec in recorders:
                rec.close()
    assert not list(work.rglob("manifest.json"))


def test_live_window_rejects_reproduction_before_capture(work):
    with ril.Runtime.open(record._config(20), history_samples=4) as host:
        host.enable_pilot(PilotGrant("chaser", CONTROLS, 160))
        with pytest.raises(ril.Error, match="full_history_required"):
            with ril.Recorder(host, work / "bad", FULL, reproduce=True):
                pass
        assert not (work / "bad").exists()
        with ril.Recorder(host, work / "display", LIGHT) as display:
            while not host.done:
                host.step()
            assert ril.Recording(work / "display", display.finish()).manifest["terminal"]["tick"] == 160


@pytest.mark.parametrize("extra_publisher", [False, True])
def test_pilot_reproduction_requires_only_the_recorded_input_source(work, extra_publisher):
    from sim.api import SimulationConfig

    raw = record._config(20).to_dict()
    raw["simulator"]["duration_s"] = 0.1
    with ril.Runtime.open(SimulationConfig.from_dict(raw)) as host:
        host.enable_pilot(PilotGrant("chaser", CONTROLS, 2))
        with ril.Recorder(host, work / "full", FULL, reproduce=True) as rec:
            if extra_publisher:
                # Even a silent second source gets the same deduplicated receipt reason.
                host.session.add_fsw_input_publisher("target", lambda now: ())
            while not host.done:
                host.step()
            if extra_publisher:
                with pytest.raises(ril.Error, match="review_mismatch"):
                    rec.finish()
                assert not (work / "full/manifest.json").exists()
            else:
                assert rec.finish()
            receipt = host.session.result.payload["receipt_verification"]
            assert receipt["status"] == "nonportable"
            assert receipt["limitations"] == ["Live flight software input"]
