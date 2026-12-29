"""Qualification mechanics, deliberately independent of GPU speed or wall deadlines."""

import gc
import hashlib
import json
import os
import subprocess
import threading
from pathlib import Path
from unittest.mock import Mock

import pytest
import yaml

from examples.ril.endurance import trial
from examples.ril.launcher import PROFILES
from examples.ril.qualification import MODES, callbacks, compare, reference
from sim.ril.worker import Worker


def test_cadence_counts_edges_and_reports_actual_elapsed():
    draws = [(1, 2), (3, 25_000_000), (5, 65_000_000), (6, 85_000_000)]
    data = callbacks(draws, start_ns=1, end_ns=130_000_001, last_tick=8, warmup=1)
    assert data["eligible"] == 7 and data["drawn"] == 3 and data["skipped"] == 4
    assert data["fresh_hz"] == pytest.approx(3 / .13)
    assert data["gap_ms"]["worst"] == 40 and data["stalls"] == 1
    assert data["consecutive_misses"] == 2 and not data["terminal_drawn"]
    assert not data["cadence_pass"]
    empty = callbacks([], start_ns=1, end_ns=10, last_tick=3)
    assert empty["consecutive_misses"] == 3 and empty["gap_ms"] == {"count": 0}
    assert not empty["cadence_pass"]


def test_cadence_rejects_duplicates_and_slow_finish():
    draws = [(i, i * 16_666_667) for i in range(1, 61)]
    args = dict(start_ns=0, end_ns=1_000_000_020, last_tick=60)
    assert callbacks(draws, **args)["cadence_pass"]
    with pytest.raises(ValueError):
        callbacks(draws + draws[-1:], **args)
    with pytest.raises(ValueError):
        callbacks([(1, 2), (2, 1)], **args)
    slow = callbacks(draws[:-1] + [(60, 2_000_000_000)], **args)
    assert slow["fresh_hz"] == 30 and not slow["cadence_pass"]
    assert not callbacks(draws[1:], **args)["cadence_pass"]


def test_cadence_rejects_interpolated_ticks_and_missing_timestamps():
    args = dict(start_ns=0, end_ns=1_000_000_020, last_tick=60)
    # Drawing halfway between samples must not produce 120 fresh poses in 60 ticks.
    interpolated = [(i / 2, i * 8_333_333) for i in range(1, 121)]
    with pytest.raises(ValueError, match="integer"):
        callbacks(interpolated, **args)
    draws = [(i, i * 16_666_667) for i in range(1, 61)]
    with pytest.raises(ValueError, match="integer"):
        callbacks([(1, float("nan")), *draws[1:]], **args)
    with pytest.raises(ValueError, match="integer"):
        callbacks([(True, draws[0][1]), *draws[1:]], **args)
    with pytest.raises(ValueError, match="integer"):
        callbacks(draws, **dict(args, last_tick=60.5))


@pytest.fixture
def short(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    data = yaml.safe_load(PROFILES[20].read_text())
    data["simulator"]["duration_s"] = .15
    data["outputs"]["output_dir"] = "outputs/qualification"
    path = tmp_path / "short.yaml"
    path.write_text(yaml.safe_dump(data))
    return path


@pytest.mark.skipif(os.name not in ("posix", "nt"), reason="local worker")
def test_endurance_boundaries_and_rejoin(short, tmp_path):
    report = trial(short, tmp_path / "one", reconnect=1, paced=False)
    assert report["reconnects"] == 2 and report["observer_polls"] == [1, 1]
    assert report["status"] == "completed"
    assert report["exit_code"] == 0 and not report["shutdown_forced"] and report["shutdown_s"] >= 0
    data = (tmp_path / "one/history.jsonl").read_bytes()
    assert report["history_sha256"] == hashlib.sha256(data).hexdigest()
    assert [json.loads(s)["tick"] for s in data.splitlines()] == ["0", "1", "2", "3"]
    with pytest.raises(RuntimeError, match="Trace budget"):
        trial(short, tmp_path / "tiny", max_bytes=20, paced=False)
    with pytest.raises(RuntimeError, match="RSS budget"):
        trial(short, tmp_path / "memory", max_rss=1, paced=False)
    with pytest.raises(ValueError):
        trial(short, tmp_path / "invalid", reconnect=0)


@pytest.mark.skipif(os.name not in ("posix", "nt"), reason="local worker")
def test_owner_digest_and_probe_cleanup(short):
    prior = list(gc.callbacks)
    results = [reference(short, mode) for mode in MODES]
    compare(results)
    assert gc.callbacks == prior
    assert next(r for r in results if r["mode"] == "stalled")["skipped"] == 2
    with pytest.raises(RuntimeError, match="history_sha256"):
        compare([*results[:-1], dict(results[-1], history_sha256="different")])
    with pytest.raises(RuntimeError, match="events"):
        compare([*results[:-1], dict(results[-1], events=["extra"])])
    with pytest.raises(RuntimeError, match="terminal"):
        compare([dict(results[-1], status=None)])


@pytest.mark.skipif(os.name not in ("posix", "nt"), reason="local worker")
def test_slow_cockpit_step_keeps_pumping_and_interlocks_after_focus_loss(short, monkeypatch):
    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    pg = pytest.importorskip("pygame")
    from examples.ril import cockpit
    from examples.ril.pilot import main

    monkeypatch.setitem(PROFILES, 20, short)
    original = Worker.step
    samples = []
    notices = []
    ready = threading.Event()
    keys = iter([{}, {"x": 1}])

    def step(worker):
        if not samples:
            assert ready.wait(5), "UI stopped pumping"
        tick = original(worker)
        samples.append(worker.frame["input"])
        return tick

    def waiting(display):
        notices.append(len(samples))
        ready.set()
        pg.event.post(pg.event.Event(pg.WINDOWFOCUSLOST))

    monkeypatch.setattr(Worker, "step", step)
    monkeypatch.setattr(cockpit.Display, "waiting", waiting)
    monkeypatch.setattr(cockpit, "_sample", lambda *_: (next(keys, {"x": 1}), False, False))
    main(["--worker", "--profile", "20", "--quit-on-complete", "--output", str(Path.cwd() / "saves")])
    assert notices[0] == 0
    assert len(samples) == 3 and samples[0]["controls"] == {"x": 1}
    assert samples[1:] == [None, None]


@pytest.mark.parametrize("completed,grace", [(False, 3), (True, 30)])
def test_close_bounds_completed_history_and_escalates_once(completed, grace):
    # No actual wait or child process. Model the supervisor deadline expiring.
    worker = Worker.__new__(Worker)
    worker._closed = worker.shutdown_forced = False
    worker._completed = completed
    worker._owner = worker._io = worker._directory = None
    worker.process = Mock(stdin=None, stdout=None)
    worker.process.wait.side_effect = [subprocess.TimeoutExpired("worker", grace), -9]
    worker.close()
    worker.close()
    assert [call.kwargs["timeout"] for call in worker.process.wait.call_args_list] == [grace, 3]
    assert worker.shutdown_forced
    worker.process.kill.assert_called_once_with()


@pytest.mark.skipif(os.name not in ("posix", "nt"), reason="local worker")
def test_failed_shutdown_preserves_terminal_record(short, tmp_path, monkeypatch):
    close = Worker.close

    def flagged(worker):
        close(worker)
        worker.shutdown_forced = True

    monkeypatch.setattr(Worker, "close", flagged)
    with pytest.raises(RuntimeError, match="forced=True"):
        trial(short, tmp_path / "failure", paced=False)
    result = json.loads((tmp_path / "failure/result.json").read_bytes())
    assert result["shutdown_forced"] and result["status"] == "completed"


def test_live_docking_across_windows_and_reset(tmp_path, monkeypatch):
    from examples.ril.endurance import command, profile
    from sim.ril import Runtime
    from sim.ril.pilot import CONTROLS, PilotGrant
    from sim.ril.profiling import StepProbe

    monkeypatch.chdir(tmp_path)
    cfg, steps, period = profile(PROFILES[20])
    prior = gc.isenabled(), gc.get_threshold(), list(gc.callbacks)

    def replay(owner):
        session = owner.session
        flight = owner.enable_pilot(PilotGrant("chaser", CONTROLS, steps))
        counts = []
        with flight.local() as pilot, StepProbe(owner) as probe:
            for tick in range(1, 141):
                values = command(tick, period)
                if values:
                    pilot.submit(str(tick), values, for_tick=tick)
                assert probe.step().step_index == tick
                progress = session.flight_software_progress("chaser")
                progress.pop("host_execution_ns")
                counts.append(progress)
        assert session.docking_phase == "mated"
        events = session.docking_events_since(0)
        assert events[0] == 3
        return probe.latest["history_sha256"], counts, events, session.docking_observation()

    with Runtime.open(cfg, seed=123) as full:
        expected = replay(full)
        assert full.session._engine.sample_offset == 0
        assert len(full.session._engine.docking_stepper.samples) > 140
    with Runtime.open(cfg, seed=123, history_samples=4) as live:
        assert replay(live) == expected
        engine = live.session._engine
        assert engine.sample_offset > 130 and engine.allocated_history_samples == 4
        assert len(engine.docking_stepper.samples) <= 2
        runtime = engine.agents["chaser"].flight_software_runtime
        # The input publisher may trigger a second release in an interval.
        previous, current = expected[1][-2:]
        assert len(runtime.evidence.invocations) == 1 + current["batches"] - previous["batches"]
        assert len(runtime.evidence.input_events) < 300 < runtime.evidence_count("input_events")
        assert len(runtime.command_bus.records) == current["receipts"] - previous["receipts"]
        with pytest.raises(IndexError, match="cursor"):
            runtime.realizations_since(0)
        with pytest.raises(RuntimeError, match="full flight software"):
            runtime.review_evidence()
        with pytest.raises(RuntimeError, match="step-driven"):
            live.session.run()
        live.reset(seed=123)
        assert replay(live) == expected
    assert prior == (gc.isenabled(), gc.get_threshold(), gc.callbacks)


@pytest.mark.parametrize("size", [0, 1, -2, 2.5, True, "4"])
def test_invalid_live_window_rejected_before_start(short, size):
    from examples.ril.endurance import VIEW, profile
    from sim.ril import Runtime

    with pytest.raises(ValueError, match="history_samples"):
        Runtime.open(profile(short)[0], history_samples=size)
    with pytest.raises(ValueError, match="history_samples"):
        Worker(short, VIEW, history_samples=size)


@pytest.mark.parametrize("window", [None, 2])
def test_discarded_session_releases_history_without_waiting_for_cyclic_gc(short, window):
    import weakref

    from examples.ril.endurance import profile
    from sim.ril import Runtime

    def refs(owner):
        engine = owner.session._engine
        return weakref.ref(engine), weakref.ref(engine.agents["chaser"].flight_software_runtime)

    enabled = gc.isenabled()
    gc.disable()
    try:
        with Runtime.open(profile(short)[0], history_samples=window) as owner:
            unfinished = refs(owner)
            owner.step()
            owner.reset()
            assert all(ref() is None for ref in unfinished)
            finished = refs(owner)
            while not owner.done:
                snapshot = owner.step()
            assert owner.session.current_snapshot().step_index == snapshot.step_index == 3
            assert all(ref() is not None for ref in finished)
        assert all(ref() is None for ref in finished)
        assert snapshot.truth["chaser"].size >= 6
    finally:
        if enabled:
            gc.enable()


def test_sparse_navigation_survives_a_busy_live_input_window(short):
    import numpy as np

    from examples.ril.endurance import profile
    from sim.ril import Runtime

    with Runtime.open(profile(short)[0], history_samples=2) as owner:
        snapshot = owner.step()
        runtime = owner.session._engine.agents["chaser"].flight_software_runtime
        before = runtime.onboard_measurement_vector()
        assert before is not None
        inputs = runtime.evidence.input_events
        other = next(item for item in inputs if not runtime._own_measurement(item))
        inputs.extend([other] * 300)
        runtime.retire_live_history(round(snapshot.time_s * 1e9))
        assert len(inputs) == 256 and all(item is other for item in inputs)
        np.testing.assert_array_equal(runtime.onboard_measurement_vector(), before)


@pytest.mark.parametrize("field", ["trace_sha256", "phase", "period_ns", "ticks"])
def test_comparison_refuses_incomplete_continuous_evidence(field):
    row = dict(mode="embedded", history_sha256="a" * 64, trace_sha256="b" * 64,
               events=[], phase="approach", status="completed", ticks=3, period_ns=50_000_000)
    with pytest.raises(RuntimeError, match="Missing"):
        compare([row, dict(row, mode="supervised", **{field: None})])
