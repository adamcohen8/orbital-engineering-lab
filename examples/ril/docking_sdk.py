"""Offline cross-language docking profile over private parent/child pipes."""

from __future__ import annotations

import argparse
import json
import sys
import time
from contextlib import AbstractContextManager, ExitStack
from importlib.resources import files
from math import isclose
from threading import Lock

from sim import ril
from sim.ril.browser import _LocalDisplay
from sim.ril.transports.framing import decode, encode

from .pilot import Attempt, scripted

VERSION = "oel.ril.dock.v1"
LIMIT = 2048
ACTIONS = {"coast": {}, "left": {"x": -1}, "right": {"x": 1}, "arm": {"arm_capture": True}, "mate": {"hard_mate": True}}
ASSETS = files("examples.ril").joinpath("sdk")


def action(tick):
    controls = scripted("corrected", tick)
    return next(name for name, values in ACTIONS.items() if values == controls)


def request(tick, control):
    return dict(v=VERSION, tick=str(tick), action=control)


def _line(value):
    body = encode(value)[4:]
    if len(body) > LIMIT:
        raise ril.Error("profile_limit")
    return body + b"\n"


def project(attempt, start, receipt=None):
    """Latest 20 Hz pilot frame with the new events for this tick."""
    frame = attempt.frames[-1]
    poses = {p["id"]: p for p in frame["objects"]}
    chaser = poses["chaser"]
    delta = [
        1000 * (x - y) for x, y in zip(chaser["position_eci_km"], poses["target"]["position_eci_km"], strict=True)
    ]
    events = [e["id"] + "/" + e["event"] for e in attempt.events[start:]]
    current = frame["observation"]["current"]
    return dict(
        v=VERSION,
        tick=frame["tick"],
        time_ns=str(round(current["time_s"] * 1e9)),
        origin="target",
        id="chaser",
        m=delta,
        bn=chaser["q_bn_wxyz"],
        phase=current["phase"],
        events=events,
        command=receipt["input"]["id"] if receipt else "",
        receipt=receipt["status"] if receipt else "",
    )


class Docking(AbstractContextManager):
    """One local exercise. Only the owner can step. Reset creates a fresh session."""

    def __init__(self, worker=False):
        self.worker = worker
        self.attempt = None
        self.reset()

    def reset(self):
        self.close()
        self.attempt = Attempt(worker=self.worker)
        self.frame = project(self.attempt, 0)
        return self.frame

    @property
    def diagnostics(self):
        caps = self.attempt.view.capabilities
        return {
            k: caps[k]
            for k in ("session", "generation", "engine", "config_sha256", "role", "transport", "dt_s", "attitude")
        }

    def advance(self, data):
        if self.attempt is None or self.attempt.host.done:
            raise ril.Error("closed")
        tick = len(self.attempt.frames)
        control = data.get("action")
        if not isinstance(control, str) or control not in ACTIONS or data != request(tick, control):
            raise ril.Error("invalid_command")
        start = len(self.attempt.events)
        try:
            self.attempt.step(ACTIONS[control].copy())
            receipt = self.attempt.pilot.receipt(str(tick)) if ACTIONS[control] else None
            self.frame = project(self.attempt, start, receipt)
            return self.frame
        except BaseException:
            self.close()
            raise

    def close(self):
        if self.attempt is not None:
            self.attempt.close()
            self.attempt = None

    def __exit__(self, *exc):
        self.close()


class Instructor(_LocalDisplay):
    """Fixed latest projection. A browser cannot supply a subscription or command."""

    def __init__(self, frame):
        self.lock = Lock()
        self.publish(frame)
        super().__init__("sdk/web/index.html")
        self._page = self._page.replace(b"/*SDK*/", ASSETS.joinpath("web/client.mjs").read_bytes())

    def publish(self, frame):
        with self.lock:
            self.packet = _line({**frame, "command": "", "receipt": ""})

    def _read(self):
        with self.lock:
            self.ready.set()
            return self.packet


def serve(game, reader, writer):
    """One request, one response. No arbitrary configuration or owner operations."""

    def send(value):
        writer.write(_line(value))
        writer.flush()

    send(game.frame)
    while not game.attempt.host.done:
        raw = reader.readline(LIMIT + 2)
        if not raw:
            return
        try:
            if len(raw) > LIMIT + 1 or not raw.endswith(b"\n"):
                raise ril.Error("invalid_record")
            command = decode(raw[:-1])
            result = game.advance(command)
        except ril.Error:
            send(dict(v=VERSION, error="rejected"))
            return
        send(result)


def compare(got, ref):
    if got.keys() != ref.keys():
        raise ril.Error("profile_fields")
    for key, value in ref.items():
        if key in ("m", "bn"):
            if len(got[key]) == len(value) and all(
                isclose(a, b, abs_tol=1e-8, rel_tol=0.0) for a, b in zip(got[key], value)
            ):
                continue
        elif got[key] == value:
            continue
        raise ril.Error("profile_mismatch_" + key)


def conform(worker=False):
    expected = ASSETS.joinpath("golden.jsonl").read_text().splitlines()
    if len(expected) != 161:
        raise ril.Error("trace_size")
    with Docking(worker) as game:
        for tick, line in enumerate(expected):
            actual = game.advance(request(tick, action(tick))) if tick else game.frame
            compare(actual, json.loads(line))
        return dict(**game.diagnostics, frames=len(expected), phase=game.frame["phase"])


def pipe_main():
    """Use a disposable workspace even when launched from a read-only game."""
    import os
    import tempfile

    previous = os.getcwd()
    with tempfile.TemporaryDirectory(prefix="oel-dock-") as work:
        try:
            os.chdir(work)
            with Docking() as game:
                serve(game, sys.stdin.buffer, sys.stdout.buffer)
        finally:
            os.chdir(previous)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("pipe", "check", "instructor"))
    args = parser.parse_args()
    if args.mode == "check":
        print(json.dumps([conform(), conform(True)]))
        return
    if args.mode == "pipe":
        pipe_main()
        return
    with ExitStack() as stack:
        game = stack.enter_context(Docking())
        monitor = stack.enter_context(Instructor(game.frame))
        import webbrowser

        if not webbrowser.open(monitor.url) or not monitor.ready.wait(30):
            raise ril.Error("browser_unavailable")
        origin = time.monotonic()
        for tick in range(1, 161):
            time.sleep(max(0.0, origin + tick * 0.05 - time.monotonic()))
            monitor.publish(game.advance(request(tick, action(tick))))
        time.sleep(10)


if __name__ == "__main__":
    main()
