"""Fixed-step, discontinuity, timing and lifecycle regressions for the R4 owner."""

from __future__ import annotations

import json
import math
import os
import subprocess
import sys
import time
from copy import deepcopy
from pathlib import Path

import pytest
import yaml

from examples.ril.launcher import PROFILES
from examples.ril.pilot import Attempt, replay
from examples.ril.playback import Recording
from sim.ril import VERSION, Error
from sim.ril.pacing import Clock
from sim.ril.presentation import Presentation
from sim.ril.timing import Timing, distribution


def test_application_accumulator_and_wall_deadlines():
    app = Clock(.01, policy="application", max_steps=3)
    wall = Clock(.01, display_hz=60, max_steps=3)
    now = 10**17
    assert not wall.advance(now).steps
    for elapsed in (9_999_999, 1, 500_000_000, 0, 0, 0, 12_345_678):
        now += elapsed
        budget = app.advance(elapsed)
        assert budget == wall.advance(now)
        assert budget.steps <= 3
        if elapsed == 500_000_000:
            assert budget.backlog == 47 and budget.missed_draws == 29
            assert budget.lag_ns == 460_000_000
    while app.advance(0).backlog:
        pass
    assert app.index == 52
    assert app.fraction == pytest.approx(.2345678)
    with pytest.raises(Error, match="regression"):
        wall.advance(now - 1)


def test_negotiated_rates_pause_step_and_warp():
    caps = dict(version=VERSION, channels=["pose"], dt_s=.05)
    clock = Clock.negotiate(caps, display_hz=144, renderer_limit=60)
    assert clock.rates() == dict(policy="wall", requested_hz=144, display_hz=60,
                                 step_hz=20., fresh_hz_ceiling=20., max_steps=4)
    clock.advance(0)
    assert clock.advance(25_000_000).steps == 0
    clock.pause()
    assert clock.single().steps == 1
    assert clock.advance(5_000_000_000).steps == 0
    clock.pause(False)
    clock.set_speed(.5)
    assert not clock.advance(8_000_000_000).steps
    assert clock.advance(8_050_000_000).steps == 1
    clock.set_speed(4)
    assert clock.advance(8_100_000_000).steps == 4
    assert clock.index == 6 and clock.fraction == 0
    with pytest.raises(Error, match="pause_required"):
        clock.single()
    with pytest.raises(Error, match="unsupported_speed"):
        clock.set_speed(True)
    with pytest.raises(Error, match="incompatible"):
        Clock.negotiate(dict(caps, channels=[]), display_hz=60)


@pytest.mark.parametrize("policy", ["external", "barrier"])
def test_explicit_owner_and_bounded_sensor_reply(policy):
    clock = Clock(.01, policy=policy)
    with pytest.raises(Error, match="external_owner"):
        clock.advance(0)
    with pytest.raises(Error, match="pause_unavailable"):
        clock.pause()
    with pytest.raises(Error, match="unsupported"):
        clock.set_speed(2)
    with pytest.raises(Error, match="invalid_external"):
        clock.grant(2)
    if policy == "external":
        assert clock.grant(1).steps == 1
        with pytest.raises(Error, match="invalid_external"):
            clock.grant(1)
        return
    for tick, response, received in ((1, "received", True), (2, "missing", False), (3, "timeout", True)):
        clock.grant(tick, now_ns=20 * tick, timeout_ns=10)
        with pytest.raises(Error, match="pending"):
            clock.grant(tick + 1, timeout_ns=10)
        with pytest.raises(Error, match="invalid_sensor"):
            clock.resolve(tick + 1, 1000, received=True)
        assert clock.resolve(tick, 20 * tick + (10 if tick == 3 else 9), received=received) == response


def _pose(i):
    return dict(tick=str(i), kind="pose" if i else "baseline", session="s", generation="1",
                phase="approach", time_s=i * .05, status="running", cursor="0", events=[], skipped=0,
                objects=[dict(id="a", position_eci_km=[7000 + i * .000001, 0., 0.],
                              velocity_eci_km_s=[0., 7.5 + i, 0.],
                              q_bn_wxyz=[1., 0., 0., 0.] if not i else [-.5, 0., 0., -(.75 ** .5)])])


def test_interpolation_never_mutates_authoritative_samples_or_returns_live_references():
    view = Presentation(interpolate=True)
    a, b = _pose(0), _pose(1)
    copies = deepcopy((a, b))
    view.push(a)
    view.push(b)
    result = view.draw(.5)
    assert result["ticks"] == ["0", "1"]
    assert result["time_s"] == result["delay_s"] == .025
    obj = result["objects"][0]
    assert abs(obj["position_eci_km"][0] - 7000.0000005) < 1e-11
    assert obj["velocity_eci_km_s"] == [0., 8., 0.]
    assert obj["q_bn_wxyz"] == pytest.approx([.75 ** .5, 0, 0, .5])
    view.draw()["objects"][0]["q_bn_wxyz"][0] = 2
    assert view.draw()["objects"] == b["objects"]
    assert (a, b) == copies
    view.cut()
    assert view.draw(.2)["delay_s"] == 0
    latest = Presentation()
    latest.push(a)
    latest.push(b)
    assert latest.draw(.1)["objects"] == b["objects"]


@pytest.mark.parametrize("change", [
    dict(events=[{}]), dict(cursor="1"), dict(phase="contact"), dict(kind="baseline"),
    dict(skipped=1), dict(tick="2"), dict(status="completed"), dict(generation="2"),
    dict(session="s2"), dict(time_s=.2), dict(objects=[]), dict(frame="RIC"), dict(discontinuity=True),
])
def test_buffer_cuts_on_discontinuity(change):
    view = Presentation(interpolate=True)
    view.push(_pose(0))
    data = dict(_pose(1), **change)
    view.push(data, frame=data.pop("frame", "ECI"), discontinuity=data.pop("discontinuity", False))
    assert view.draw(.1)["ticks"] == [data["tick"]] * 2


def test_timing_requires_continuous_visible_effect_and_has_bounded_history():
    timer = Timing(limit=3)

    def sample(i, x, paint):
        frame = dict(tick=str(i), applied=dict(accel_eci_km_s2=[x, 0., 0.], torque_body_n_m=[0.] * 3),
                     input=dict(id=str(i), tick=str(i), controls={"x": x}),
                     release=dict(onboard_ns=str(i), output={"x": x * 6}))
        timer.step(frame, dict(received_ns=i * 10 + 1, eligible_ns=i * 10 + 2, published_ns=i * 10 + 3,
                               observed_ns=i * 10 + 4), i * 10, i * 10 + 5)
        if paint:
            timer.drawn(frame, dict(ticks=[str(i)] * 2, time_s=i, delay_s=0), i * 10 + 6)

    sample(1, 1, False)
    sample(2, 1, True)
    assert timer.commands[0]["draw_tick"] == "2" and timer.commands[0]["draw_ns"] == 26
    sample(3, -1, False)
    sample(4, 1, True)
    assert timer.commands[-2]["draw_ns"] is None and timer.commands[-1]["draw_ns"] is None
    sample(5, -1, True)
    assert timer.report()["truncated"] and len(timer.commands) == 3
    assert timer.skipped == 2
    assert distribution(range(100)) == dict(count=100, worst=99, p50=49, p95=94, p99=98)


def test_timing_report_is_a_snapshot_before_and_after_draw():
    timer = Timing()
    frame = dict(tick="1", applied=dict(accel_eci_km_s2=[1., 0., 0.], torque_body_n_m=[0.] * 3),
                 input=dict(id="1", tick="1", controls={"x": 1}),
                 release=dict(onboard_ns="0", output={"x": 6}))
    timer.step(frame, dict(received_ns=1, eligible_ns=2, published_ns=3, observed_ns=4), 0, 5)
    before = timer.report()
    timer.drawn(frame, dict(ticks=["1", "1"], time_s=1., delay_s=0.), 1_000_000)
    assert before["commands"][0]["draw_ns"] is None
    assert before["changed_readout_ms"] == {"count": 0}
    after = timer.report()
    assert after["changed_readout_ms"]["p50"] == 1.
    after["commands"][0]["applied"]["accel_eci_km_s2"][0] = 9.
    after["draws"][0]["ticks"][1] = "9"
    assert frame["applied"]["accel_eci_km_s2"][0] == 1.
    assert timer.report()["draws"][0]["ticks"] == ["1", "1"]


def test_timing_rejects_regressing_draw_before_mutating_metrics():
    timer = Timing()
    frame = dict(tick="1", applied=None)
    view = dict(ticks=["1", "1"], time_s=1., delay_s=0.)
    timer.drawn(frame, view, 10_000_000)
    with pytest.raises(Error, match="clock_regression"):
        timer.drawn(dict(frame, tick="4"), view, 1_000_000)
    timer.drawn(frame, view, 20_000_000)
    assert timer.draw_count == 2 and timer.skipped == 0
    assert timer.report()["gap_ms"] == dict(count=1, worst=10., p50=10., p95=10., p99=10.)
    assert "100 fps" in timer.health(view, 1)["label"]


def _source(tmp_path):
    data = yaml.safe_load(PROFILES[60].read_text())
    data["outputs"]["output_dir"] = str(tmp_path / "sim")
    path = tmp_path / "pilot.yaml"
    path.write_text(yaml.safe_dump(data, sort_keys=False))
    return path


def test_60_hz_stalled_draw_and_recorded_playback_keep_every_step(tmp_path):
    source = _source(tmp_path)
    with Attempt(path=source, interpolate=True) as game:
        clock = Clock.negotiate(game.view.capabilities, display_hz=30, policy="application")
        stalled = False
        while not game.host.done:
            stall = not stalled and len(game.frames) >= 244
            budget = clock.advance(250_000_000 if stall else 16_666_667)
            stalled |= stall
            game.timing.budget(budget)
            for _ in range(budget.steps):
                if not game.host.done:
                    game.step(game.script("corrected"))
            if budget.draw:
                game.timing.drawn(game.frames[-1], game.presentation.draw(clock.fraction), time.monotonic_ns())
        assert game.timing.max_backlog == 10 and game.timing.skipped > 0
        assert len(game.frames) == 481
        assert [e["event"] for e in game.events] == ["first_contact", "soft_capture", "hard_mate"]
        assert game.frames[61]["release"]["onboard_ns"] == "1000000020"
        assert all(r["release"] is not None for r in game.frames if r["input"])
        path = game.save(tmp_path, timing=True)
        assert replay(path, game) == game.report()
        trace = json.loads(path.read_text())
        assert "received_ns" not in path.read_text()
        assert json.loads(path.with_suffix(".timing.json").read_text())["max_backlog"] == 10
    movie = Recording(path, source, 60, True)
    while not movie.done:
        movie.step()
    assert movie.frames[-1] == trace["frames"][-1] and movie.report()["summary"]["phase"] == "mated"
    assert movie.cursor == 3
    movie.seek(252)
    assert movie.cursor == 2 and movie.presentation.draw(0.)["ticks"] == ["252", "252"]
    movie.seek(0)
    assert movie.cursor == 0 and len(movie.frames) == 1


@pytest.mark.skipif(os.name != "posix", reason="Local worker requires Unix sockets")
def test_bundled_worker_exits_on_abrupt_owner_loss(tmp_path):
    source = _source(tmp_path)
    code = """
import json, os, sys
from pathlib import Path
from examples.ril.pilot import Attempt
game = Attempt(True, Path(sys.argv[1]))
game.step({"x": 1})
print(json.dumps([game.host.process.pid, game.host._directory.name]), flush=True)
os._exit(0)
"""
    result = subprocess.run([sys.executable, "-B", "-c", code, str(source)], check=True,
                            capture_output=True, text=True, timeout=30)
    pid, directory = json.loads(result.stdout.splitlines()[-1])
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline:
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            break
        time.sleep(.05)
    else:
        pytest.fail("Worker remained after owner loss")
    assert not Path(directory).exists()


def test_menu_pause_single_interval_and_resume(tmp_path, monkeypatch):
    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    pg = pytest.importorskip("pygame")
    from examples.ril import cockpit, launcher
    from examples.ril.pilot import main

    source = _source(tmp_path)
    monkeypatch.setitem(PROFILES, 60, source)
    draw = cockpit.Display.draw
    menu = launcher.menu
    checks = []

    def post(*keys):
        for key in keys:
            pg.event.post(pg.event.Event(pg.KEYDOWN, key=key))

    def select(pg, args):
        post(pg.K_f, pg.K_i, pg.K_d)
        return menu(pg, args)

    def capture(display, game, status, mode, **kwargs):
        draw(display, game, status, mode, **kwargs)
        if status == "READY":
            assert mode == "CORRECTED" and game.presentation.interpolate
            post(pg.K_p, pg.K_n)
        elif status == "PAUSED" and not checks:
            checks.append(game.frames[-1]["tick"])
            post(pg.K_RIGHTBRACKET, pg.K_RIGHTBRACKET, pg.K_p)
        elif status == "COMPLETE":
            checks.append(game.frames[-1]["tick"])

    monkeypatch.setattr(cockpit, "menu", select)
    monkeypatch.setattr(cockpit.Display, "draw", capture)
    main(["--menu", "--quit-on-complete", "--output", str(tmp_path / "saves")])
    assert checks == ["1", "480"]
    assert not pg.display.get_init()
    saved = next((tmp_path / "saves").glob("*.timing.json"))
    timing = json.loads(saved.read_text())
    assert timing["commands"][0]["interval_s"] == pytest.approx([1.00000002, 1.016666687])
    assert json.loads((saved.parent / timing["trace"]).read_text())["summary"]["phase"] == "mated"


@pytest.mark.skipif(os.name != "posix", reason="Bundle template targets POSIX")
def test_bundle_rejects_nonportable_link_before_copy(tmp_path):
    from examples.ril.bundle import build, inventory

    runtime = tmp_path / "runtime"
    runtime.mkdir()
    (runtime / "version").write_text("fixture")
    target = tmp_path / "output"
    with pytest.raises(ValueError, match="inventory"):
        build(runtime, {"runtime_sha256": "stale"}, target)
    assert not target.exists()
    if os.name == "posix":
        (runtime / "escape").symlink_to(tmp_path)
        with pytest.raises(ValueError, match="Nonportable"):
            inventory(runtime)


def test_short_final_interval_draws_once_and_only_playback_can_seek():
    clock = Clock(.05, policy="playback", max_steps=1, duration_s=.105)
    clock.advance(0)
    assert clock.advance(100_000_000).backlog == 1
    assert clock.advance(100_000_000).steps == 1
    assert clock.advance(104_999_999).steps == 0
    result = clock.advance(105_000_000)
    assert result.steps == 1 and result.draw and clock.finished
    result = clock.advance(106_000_000)
    assert result.steps == 0 and not result.draw
    clock.seek(1)
    assert clock.index == 1 and clock.advance(1_000_000_000).steps == 0
    with pytest.raises(Error, match="seek"):
        clock.seek(4)
    with pytest.raises(Error, match="seek"):
        Clock(.05, duration_s=1).seek(0)
    with pytest.raises(Error, match="invalid_duration"):
        Clock(.05, duration_s=float("nan"))


def test_interpolation_gap_at_10_hz_over_long_runs():
    view = Presentation(interpolate=True)
    for start in (2, 36002):
        a, b = _pose(start), _pose(start + 1)
        a["time_s"], b["time_s"] = start * .1, (start + 1) * .1
        view.push(a)
        view.push(b)
        assert view.draw(.5)["delay_s"] == pytest.approx(.05)
        b["time_s"] += 1.e-8
        view.push(a)
        view.push(b)
        assert view.draw(.5)["delay_s"] == 0


@pytest.mark.parametrize("dt,duration,ticks", [(1 / 60, 1., 60), (.1, 3 * .1, 3), (.1, .300000001, 4)])
def test_clock_caps_budget_and_playback_seek_at_last_owner_interval(dt, duration, ticks):
    clock = Clock(dt, policy="playback", max_steps=64, duration_s=duration)
    clock.advance(0)
    budget = clock.advance(1_000_000_000)
    assert budget.steps == ticks and budget.backlog == 0 and clock.finished
    clock.seek(ticks)
    assert clock.finished
    with pytest.raises(Error, match="seek_unavailable"):
        clock.seek(ticks + 1)


@pytest.mark.parametrize("ticks", [3, 7])
@pytest.mark.parametrize("ulps", [-1, 0, 1, 2])
def test_clock_matches_owner_on_both_sides_of_completion_cutoff(ticks, ulps):
    from types import SimpleNamespace

    import numpy as np

    from sim.execution.timeline import SimulationTimeline
    from sim.single_run import _SingleRunEngine

    dt = .02
    duration = ticks * dt + ulps * math.ulp(ticks * dt)
    timeline = SimulationTimeline(duration_s=duration, dt_s=dt)
    engine = SimpleNamespace(
        cfg=SimpleNamespace(simulator=SimpleNamespace(duration_s=duration)),
        terminated_early=False, current_index=0, t_s=np.zeros(1),
    )
    clock = Clock(dt, duration_s=duration, max_steps=16, policy="application")
    budget = clock.advance(1_000_000_000)
    for index in range(budget.steps):
        assert not _SingleRunEngine.done.fget(engine)
        step = timeline.plan_step(sample_index=index, start_s=engine.t_s[0], requested_dt_s=None)
        engine.t_s[0] = step.end_s
    assert clock.finished and _SingleRunEngine.done.fget(engine)
    assert budget.steps == ticks + (ulps == 2)


def test_pilot_grant_cannot_reserve_a_phantom_final_tick():
    from dataclasses import replace
    from types import SimpleNamespace

    from sim.api import SimulationConfig
    from sim.ril.flight import Flight
    from sim.ril.pilot import PilotGrant

    scenario = SimulationConfig.from_yaml(PROFILES[60]).scenario
    ticks = 1_966_086
    duration = ticks * 16_666_667 / 1e9
    cfg = replace(scenario, simulator=replace(scenario.simulator, duration_s=duration))
    session = SimpleNamespace(
        config=SimpleNamespace(scenario=cfg), generation=1, docking_observation=lambda: {},
        add_fsw_input_publisher=lambda *args: None,
    )
    stream = SimpleNamespace(latest=SimpleNamespace(tick=ticks - 1), identity=dict(session="s", generation="1"))
    flight = Flight(SimpleNamespace(session=session, _stream=stream), PilotGrant("chaser", ("x",), ticks + 1))
    with flight.local() as pilot:
        assert pilot.capabilities["through_tick"] == str(ticks)
