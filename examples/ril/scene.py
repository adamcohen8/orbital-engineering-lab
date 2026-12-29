"""Owner-configured, one-step-at-a-time game worker for trusted local scenarios."""

from __future__ import annotations

import argparse
import hashlib
import math
import os
import shlex
import sys
import tempfile
from contextlib import ExitStack
from pathlib import Path

from sim import ril
from sim.ril.contracts import MAX_BYTES, names
from sim.ril.pilot import PilotGrant
from sim.ril.transports.framing import decode, encode

VERSION = "oel.ril.scene.v1"


def request(frame, action=""):
    """Empty action means one interval with no submitted pilot input."""
    return dict(v=VERSION, session=frame["session"], generation=frame["generation"],
                tick=str(int(frame["tick"]) + 1), action=action)


class Scene(ExitStack):
    """One owned runtime. The caller supplies all grants before the first sample."""

    def __init__(self, config, grant, *, origin="", seed=123, pilot=None, actions=None):
        super().__init__()
        if (not isinstance(grant, ril.Grant) or not grant.objects
                or not isinstance(origin, str) or (origin and origin not in grant.objects)):
            raise ril.Error("invalid_scene_grant")
        self.origin = origin
        if actions is None:
            actions = {}
        if not isinstance(actions, dict) or any(not isinstance(v, dict) for v in actions.values()):
            raise ril.Error("invalid_scene_actions")
        self.actions = {k: dict(v) for k, v in actions.items()}
        names(list(self.actions))
        if bool(self.actions) != bool(pilot) or (pilot and pilot not in grant.objects):
            raise ril.Error("invalid_scene_pilot")
        self.vehicle = pilot or ""
        self.pilot = None
        try:
            self.host = self.enter_context(ril.Runtime.open(config, seed=seed))
            self.view = self.enter_context(self.host.local_client(grant))
            caps = self.view.capabilities
            if pilot:
                controls = sorted({key for values in self.actions.values() for key in values})
                steps = math.ceil(config.scenario.simulator.duration_s / caps["dt_s"] - 1e-10)
                authority = PilotGrant(pilot, tuple(controls), steps)
                for values in self.actions.values():
                    authority.validate_sample(values)
                flight = self.host.enable_pilot(authority)
                self.pilot = self.enter_context(flight.local())
            self.frame = self._frame(self.view.subscribe(objects=grant.objects, channels=caps["channels"]))
        except BaseException:
            self.close()
            raise

    def _frame(self, sample, receipt=None):
        caps = self.view.capabilities
        rows = {p["id"]: p for p in sample["objects"]}
        center = rows.get(self.origin, {})

        def relative(p, key):
            # Subtract the granted origin in binary64 before engine precision conversion.
            if key not in p:
                return []
            return [1000 * (x - y) for x, y in zip(p[key], center.get(key, (0., 0., 0.)), strict=True)]

        objects = [dict(id=k, m=relative(p, "position_eci_km"), bn=p["q_bn_wxyz"],
                        mps=relative(p, "velocity_eci_km_s")) for k, p in rows.items()]
        return dict(v=VERSION, session=sample["session"], generation=sample["generation"],
                    config_sha256=caps["config_sha256"], tick=sample["tick"], time_s=sample["time_s"],
                    dt_s=caps["dt_s"], origin=self.origin, vehicle=self.vehicle, actions=list(self.actions),
                    objects=objects, events=[e["id"] + "/" + e["event"] for e in sample["events"]],
                    phase=sample["phase"] or "", command=receipt["input"]["id"] if receipt else "",
                    receipt=receipt["status"] if receipt else "", status=sample["status"])

    def advance(self, packet):
        if self.host.done:
            raise ril.Error("run_ended")
        if not isinstance(packet, dict):
            raise ril.Error("invalid_scene_step")
        action = packet.get("action")
        if not isinstance(action, str) or packet != request(self.frame, action):
            raise ril.Error("invalid_scene_step")
        if action and action not in self.actions:
            raise ril.Error("control_denied")
        tick = packet["tick"]
        try:
            if action:
                self.pilot.submit(tick, self.actions[action], for_tick=int(tick))
            self.host.step()
            receipt = self.pilot.receipt(tick) if action else None
            if action and (not receipt or receipt["status"] != "released_to_stack"):
                raise ril.Error("missing_release")
            self.frame = self._frame(self.view.poll(), receipt)
            return self.frame
        except BaseException:
            self.close()
            raise


def serve(scene, reader, writer):
    """One response per request. EOF is clean shutdown. Never retry an uncertain step."""
    def send(value):
        writer.write(encode(value)[4:] + b"\n")
        writer.flush()

    send(scene.frame)
    while not scene.host.done:
        line = reader.readline(MAX_BYTES + 2)
        if not line:
            return
        try:
            if len(line) > MAX_BYTES + 1 or not line.endswith(b"\n"):
                raise ril.Error("invalid_length")
            send(scene.advance(decode(line[:-1])))
        except ril.Error:
            send(dict(v=VERSION, error="rejected"))
            return


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path, help="Absolute or relative trusted, validated YAML")
    parser.add_argument("--objects", nargs="+", required=True)
    parser.add_argument("--origin", default="", help="Granted object, otherwise Earth center")
    parser.add_argument("--velocity", action="store_true")
    parser.add_argument("--docking", action="store_true")
    parser.add_argument("--pilot", help="Optional compatible manual probe")
    parser.add_argument("--actions", default="{}", help="Owner-defined JSON mapping from action to pilot sample")
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--write-worker", type=Path, help="Create a local launcher (.py on Windows)")
    parser.add_argument("--expect-sha256", help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    config = args.config.resolve(strict=True)
    digest = hashlib.sha256(config.read_bytes()).hexdigest()
    if args.expect_sha256 and digest != args.expect_sha256:
        parser.error("Scenario changed. Revalidate and regenerate the worker.")
    grant = ril.Grant("instructor", tuple(args.objects), docking=args.docking, velocity=args.velocity)
    actions = decode(args.actions.encode())
    if args.write_worker:
        if os.name != "posix" and args.write_worker.suffix != ".py":
            parser.error("Use a .py worker on Windows")
        # Resolve the trusted installation rather than importing from a game's working directory.
        root = Path(__file__).resolve().parents[2]
        cmd = [sys.executable, "-I", "-B", "-c",
               "import sys;sys.path.insert(0,sys.argv.pop(1));from examples.ril.scene import main;main()",
               str(root), "--config", str(config), "--expect-sha256", digest, "--seed", str(args.seed),
               "--actions", args.actions, "--objects", *args.objects]
        if args.origin:
            cmd.extend(["--origin", args.origin])
        if args.pilot:
            cmd.extend(["--pilot", args.pilot])
        if grant.docking:
            cmd.append("--docking")
        if grant.velocity:
            cmd.append("--velocity")
        with args.write_worker.open("x", encoding="utf-8", newline="\n") as f:
            if os.name == "posix":
                os.fchmod(f.fileno(), 0o700)
            if args.write_worker.suffix == ".py":
                # Literal arguments keep quotes, Unicode and metacharacters out of the shell.
                f.write("import sys\nfrom pathlib import Path\n"
                        f"if Path(sys.executable) != Path({sys.executable!r}):\n"
                        "    raise SystemExit('Wrong OEL interpreter')\n"
                        f"sys.path.insert(0, {str(root)!r})\n"
                        "from examples.ril.scene import main\n"
                        f"main({cmd[6:]!r})\n")
            else:
                f.write("#!/bin/sh\nexec " + shlex.join(cmd) + "\n")
        return
    # Reserve stdout for protocol bytes, even if a trusted plugin prints.
    with os.fdopen(os.dup(1), "wb") as wire, tempfile.TemporaryDirectory(prefix="oel-scene-") as work:
        here = Path.cwd()
        sys.stdout.flush()
        os.dup2(2, 1)
        try:
            os.chdir(work)
            from sim.api import SimulationConfig

            with Scene(SimulationConfig.from_yaml(config), grant, origin=args.origin, seed=args.seed,
                       pilot=args.pilot, actions=actions) as scene:
                serve(scene, sys.stdin.buffer, wire)
        finally:
            sys.stdout.flush()
            os.dup2(wire.fileno(), 1)
            os.chdir(here)


if __name__ == "__main__":
    main()
