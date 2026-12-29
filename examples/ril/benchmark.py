"""Local pacing probe for the trusted 60 Hz trainer. Measures a software HUD callback."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from pathlib import Path
from time import monotonic_ns

from sim.ril.pacing import Clock
from sim.ril.timing import distribution
from sim.ril.worker import Worker
from sim.security.output_writes import write_output_text

from .controls import controls
from .launcher import PROFILES
from .pilot import Attempt


def _pulse(tick):
    # Two intervals per level, before contact. The ideal +X body axis starts along +X ECI.
    return controls({"d" if (tick - 1) // 2 % 2 == 0 else "a"}) if tick <= 240 else {}


def _responses(commands):
    """Only count a verified change in the released and realized X axis."""
    rows = []
    for row in commands:
        i = int(row["tick"])
        if i % 2 == 0:
            continue
        x = _pulse(i)["x"]
        if not (row["requested_tick"] == str(i) and row["release_onboard_ns"] == str((i - 1) * 16666667)
                and math.isclose(row["applied"]["accel_eci_km_s2"][0], x * .00006, abs_tol=1e-12)):
            raise RuntimeError(f"Actuation mismatch at tick {i}")
        rows.append(row)
    if len(rows) != 120:
        raise RuntimeError("Expected all 120 phase probes")
    return rows


def measure(game, display, pump, *, hz, speed, mode, stall, interpolate):
    worker = isinstance(game.host, Worker)
    with ThreadPoolExecutor(max_workers=1) if worker else nullcontext() as executor:
        return _run(game, display, pump, hz, speed, mode, stall, interpolate, executor)


def _run(game, display, pump, hz, speed, mode, stall, interpolate, executor):
    stages = []
    clock = Clock.negotiate(game.view.capabilities, display_hz=hz, speed=speed, max_steps=1 if executor else 4)
    display.draw(game, "READY", mode.upper())
    start = monotonic_ns()
    clock.advance(start)
    first = None
    injected = False
    period = round(game.dt * 1e9)
    while not game.host.done:
        pump()
        now = monotonic_ns()
        next_tick = len(game.frames)
        # Observe an input at different phases of an interval. Use the actual
        # observation time, never the intended deadline, to start the stopwatch.
        if mode == "pulse" and first is None and next_tick <= 240 and next_tick % 2:
            phase = ((next_tick // 2) % 5 + .5) / 5
            if now >= start + (next_tick - 1 + phase) * period / speed:
                first = now
        plan = clock.advance(now)
        game.timing.budget(plan)
        if not (plan.steps or plan.draw):
            time.sleep(.0005)
            continue
        for _ in range(plan.steps):
            if game.host.done:
                break
            tick = len(game.frames)
            values = _pulse(tick) if mode == "pulse" else game.script("corrected")
            if executor:
                future = executor.submit(game.step, values, arrival_ns=first)
                while not future.done():
                    pump()
                    time.sleep(.0005)
                future.result()
                if game.host.profile:
                    stages.append(dict(tick=tick, **game.host.profile))
            else:
                game.step(values, arrival_ns=first)
            first = None
            if mode == "pulse" and values and game.frames[-1]["release"]["output"]["x"] != 6 * values["x"]:
                raise RuntimeError(f"Flight stack output mismatch at tick {tick}")
        if plan.draw or game.host.done:
            if not injected and stall == "draw" and len(game.frames) >= 244:
                injected = True
                time.sleep(.25)
            view = game.presentation.draw(clock.fraction if interpolate else 1.)
            display.draw(game, "LIVE", mode.upper(), view=view, health=game.timing.health(view, speed))
            game.timing.drawn(game.frames[-1], view, monotonic_ns())
    elapsed = (monotonic_ns() - start) / 1e9
    data = game.timing.report()
    if stages:
        if len(stages) != len(game.frames) - 1:
            raise RuntimeError("Incomplete worker timing")
        data["owner_steps"] = stages
    if mode == "pulse":
        rows = _responses(data["commands"])
        measured = [r for r in rows if r["draw_ns"] is not None]
        if stages:
            for row in rows:
                owner = stages[int(row["tick"]) - 1]
                if not row["observed_ns"] <= owner["capture_ns"] <= owner["end_ns"] <= row["captured_ns"]:
                    raise RuntimeError("Pose and stack clocks disagree")
            data["arrival_to_pose_ms"] = distribution(
                (stages[int(r["tick"]) - 1]["capture_ns"] - r["arrival_ns"]) / 1e6 for r in rows)
        data.update(changes=len(rows), unseen=len(rows) - len(measured),
                    input_to_draw_ms=distribution([(r["draw_ns"] - r["arrival_ns"]) / 1e6 for r in measured]),
                    stages_ms={name: distribution([(r[name] - r["arrival_ns"]) / 1e6 for r in rows])
                               for name in ("received_ns", "eligible_ns", "published_ns", "observed_ns", "captured_ns")})
    signature = json.dumps(game.report(), allow_nan=False, separators=(",", ":"), sort_keys=True).encode()
    return dict(data, rates=clock.rates(), elapsed_s=elapsed, steps=len(game.frames) - 1,
                scenario_sha256=game.digest, engine=game.view.capabilities["engine"],
                evidence_sha256=hashlib.sha256(signature).hexdigest(), events=game.events,
                phase=game.report()["summary"]["phase"], mode=mode, stall=stall, interpolate=interpolate)


def main():
    import pygame as pg

    from .display import Display

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fps", type=int, choices=(15, 30, 60, 90, 120, 144), default=60)
    parser.add_argument("--speed", type=float, choices=(.25, .5, 1, 2, 4), default=1.)
    parser.add_argument("--worker", action="store_true")
    parser.add_argument("--profile-steps", action="store_true", help="Include owner diagnostics and rolling digest")
    parser.add_argument("--interpolate", action="store_true")
    parser.add_argument("--mode", choices=("pulse", "corrected"), default="pulse")
    parser.add_argument("--stall", choices=("none", "draw"), default="none")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.profile_steps and not args.worker:
        parser.error("--profile-steps requires --worker")

    def pump():
        if any(event.type == pg.QUIT for event in pg.event.get()):
            raise RuntimeError("Interrupted")

    pg.display.init()
    pg.font.init()
    try:
        display = Display(pg.display.set_mode((1920, 1080)))
        with Attempt(args.worker, PROFILES[60], interpolate=args.interpolate, profile_steps=args.profile_steps) as game:
            report = measure(game, display, pump, hz=args.fps, speed=args.speed, mode=args.mode,
                             stall=args.stall, interpolate=args.interpolate)
        report.update(driver=pg.display.get_driver(), worker=args.worker, window=list(display.window.get_size()))
        write_output_text(args.output, json.dumps(report, allow_nan=False))
        print(json.dumps({k: v for k, v in report.items() if k not in ("commands", "draws", "owner_steps")}, indent=2))
    finally:
        pg.quit()


if __name__ == "__main__":
    main()
