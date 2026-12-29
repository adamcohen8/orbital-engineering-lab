"""Manual docking trainer. The same owner loop runs in-process or via Worker."""

import argparse
import hashlib
import json
import math
import os
from contextlib import ExitStack
from pathlib import Path
from time import monotonic_ns
from uuid import uuid4

from sim import ril
from sim.api import SimulationConfig
from sim.ril.debrief import summarize
from sim.ril.pilot import CONTROLS, PilotClient, PilotGrant
from sim.ril.presentation import Presentation
from sim.ril.timing import Timing
from sim.ril.worker import Worker
from sim.security.output_writes import write_output_text

from .launcher import PROFILES, SAVES, info

CONFIG = PROFILES[20]
FORMAT = "oel.ril.docking-trace.v1"
VIEW = ril.Grant("instructor", ("target", "chaser"), docking=True, velocity=True)


def scripted(mode, tick):
    if mode == "coast":
        return {}
    # Same mechanism inputs with and without the two 700 ms lateral burns.
    sample = {}
    if 61 <= tick <= 84:
        sample["arm_capture"] = True
    if 85 <= tick <= 140:
        sample["hard_mate"] = True
    if mode == "corrected" and 21 <= tick <= 48:
        sample["x"] = -1 if tick <= 34 else 1
    return sample


class Attempt(ExitStack):
    """An instructor display and a separate, explicitly authorized pilot."""

    def __init__(self, worker=False, path=CONFIG, *, interpolate=False, profile_steps=False):
        super().__init__()
        self.cfg = SimulationConfig.from_yaml(path)
        self.digest = hashlib.sha256(path.read_bytes()).hexdigest()
        self.dt = self.cfg.scenario.simulator.dt_s
        self.intervals = math.ceil(self.cfg.scenario.simulator.duration_s / self.dt - 1e-10)
        if not 1 <= self.intervals <= 480:
            raise ValueError("Training attempts are limited to 480 intervals")
        grant = PilotGrant("chaser", CONTROLS, self.intervals)
        self.presentation = Presentation(interpolate=interpolate, max_gap_s=1.01 * self.dt)
        self.timing = Timing()
        try:
            if worker:
                self.host = self.flight = self.enter_context(Worker(path, VIEW, pilot=grant, seed=123, profile=profile_steps))
                self.pilot = self.enter_context(PilotClient.connect(self.host.pilot_invitation))
                self.view = self.enter_context(ril.Client.connect(self.host.invitation))
            else:
                self.host = self.enter_context(ril.Runtime.open(self.cfg, seed=123))
                self.flight = self.host.enable_pilot(grant)
                self.pilot = self.enter_context(self.flight.local())
                self.view = self.enter_context(self.host.local_client(VIEW))
            self.frames = []
            self.events = []
            self._capture(self.view.subscribe(objects=VIEW.objects, channels=("pose", "velocity", "docking")))
        except BaseException:
            self.close()
            raise

    def _capture(self, sample):
        frame = self.flight.frame
        if sample["tick"] != frame["tick"] or frame["tick"] != str(len(self.frames)):
            raise ril.Error("training_tick_mismatch")
        self.presentation.push(sample, discontinuity=bool(frame["observation"]["first_contact"]))
        self.frames.append(dict(frame, objects=sample["objects"]))
        self.events.extend(sample["events"])

    def script(self, mode):
        return scripted(mode, 1 + (len(self.frames) - 1) * 160 // self.intervals)

    def step(self, controls, *, arrival_ns=None):
        if arrival_ns is None:
            arrival_ns = monotonic_ns()
        tick = len(self.frames)
        if controls:
            self.pilot.submit(str(tick), controls, for_tick=tick)
        self.host.step()
        self._capture(self.view.poll())
        self.timing.step(self.frames[-1], self.flight.timing, arrival_ns, monotonic_ns(),
                         interval_start_s=self.frames[-2]["observation"]["current"]["time_s"])
        if controls and self.pilot.receipt(str(tick))["status"] != "released_to_stack":
            raise ril.Error("training_release_missing")

    def report(self):
        return dict(schema=FORMAT, scenario_sha256=self.digest, seed=123,
                    engine=self.view.capabilities["engine"], dt_s=self.dt,
                    summary=summarize(self.frames, self.events, self.cfg.scenario.simulator.docking),
                    frames=self.frames)

    def save(self, directory, *, timing=False):
        path = Path(directory) / f"docking-{uuid4().hex}.json"
        write_output_text(path, json.dumps(self.report(), allow_nan=False, indent=2))
        if timing:
            record = dict(self.timing.report(), scenario_sha256=self.digest, dt_s=self.dt,
                          engine=self.view.capabilities["engine"], trace=path.name)
            write_output_text(path.with_suffix(".timing.json"), json.dumps(record, allow_nan=False))
        print("Saved", path, flush=True)
        return path


def replay(path, attempt):
    if path.stat().st_size > 4_000_000:
        raise ValueError("Trace too large")
    data = json.loads(path.read_text())
    if (data["schema"] != FORMAT or data["scenario_sha256"] != attempt.digest
            or data["seed"] != 123 or data["dt_s"] != attempt.dt or len(data["frames"]) != attempt.intervals + 1):
        raise ValueError("Expected a completed trace for this training scenario")
    for i, frame in enumerate(data["frames"][1:], 1):
        cmd = frame["input"]
        if frame["tick"] != str(i) or (cmd and (cmd["tick"] != str(i) or cmd["ttl"] != 1)):
            raise ValueError("Trace tick mismatch")
    return data


def main(argv=None, *, working_dir=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--menu", action="store_true")
    parser.add_argument("--info", action="store_true")
    parser.add_argument("--profile", type=int, choices=(20, 60), default=20)
    parser.add_argument("--fps", type=int, choices=(15, 24, 30, 60, 90, 120, 144), default=60)
    parser.add_argument("--speed", type=float, choices=(.25, .5, 1., 2., 4.), default=1.)
    parser.add_argument("--interpolate", action="store_true")
    parser.add_argument("--quit-on-complete", action="store_true")
    parser.add_argument("--instructor", action="store_true", help="Open a read-only local browser alongside the 20 Hz cockpit")
    parser.add_argument("--worker", action="store_true")
    parser.add_argument("--blender", type=Path, help="Trusted local Blender executable, implies --worker")
    parser.add_argument("--output", type=Path, default=SAVES if working_dir else Path("outputs/ril"))
    parser.add_argument("--headless", action="store_true")
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--script", choices=("coast", "armed", "corrected"))
    source.add_argument("--replay", type=Path)
    source.add_argument("--playback", type=Path, help="Read a trusted attempt without opening a runtime")
    args = parser.parse_args(argv)
    if args.info:
        info()
        return
    args.output = args.output.resolve()
    for name in ("blender", "playback", "replay"):
        if getattr(args, name):
            setattr(args, name, getattr(args, name).resolve(strict=True))
    if working_dir:
        os.chdir(working_dir)
    if args.instructor and (args.profile != 20 or args.playback or args.headless or args.menu):
        parser.error("Use --instructor with a live graphical 20 Hz attempt")
    if args.menu and (args.script or args.replay or args.playback or args.blender or args.headless):
        parser.error("The menu selects a new graphical attempt")
    if args.playback and (args.blender or args.worker or args.headless):
        parser.error("Playback is an offline display only")
    if args.blender and args.speed != 1:
        parser.error("The Blender companion supports live operation at 1x")
    if args.headless and (args.blender or not (args.script or args.replay)
                          or args.fps != 60 or args.speed != 1 or args.interpolate):
        parser.error("Choose a script or replay and omit presentation options for headless operation")
    if not args.headless:
        from .cockpit import play

        play(args)
        return
    with Attempt(args.worker, PROFILES[args.profile]) as game:
        previous = replay(args.replay, game) if args.replay else None
        while not game.host.done:
            tick = len(game.frames)
            if previous:
                controls = (previous["frames"][tick]["input"] or {}).get("controls", {})
            else:
                controls = game.script(args.script)
            game.step(controls)
        game.save(args.output)
        result = game.report()
        print(json.dumps(result["summary"], indent=2))
        if previous and (previous["frames"] != result["frames"] or previous["summary"] != result["summary"]):
            raise RuntimeError("Replay diverged from the recorded engineering evidence")


if __name__ == "__main__":
    main()
