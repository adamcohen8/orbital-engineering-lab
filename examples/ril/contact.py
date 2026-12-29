"""An attitude maneuver, station pass and explicit display-link outage."""

from __future__ import annotations

import argparse
import json
import time
import webbrowser
from importlib.resources import files
from pathlib import Path

from sim import ril
from sim.api import SimulationConfig
from sim.ril.browser import Monitor
from sim.security.output_writes import write_output_text

from .launcher import ROOT

CONTACT = ROOT / "public_ril_contact.yaml"
CHANNELS = ("pose", "navigation", "sensor", "mission", "resources", "environment", "access", "actuation")
SOURCES = CHANNELS[1:]


def grant(role):
    return ril.ViewGrant(role, ("bus",), ("navigation",) if role == "pilot" else CHANNELS)


def advance(host, tick):
    # Drop only the display link. Flight software continues to sense and command.
    host.navigation_link("bus", available=not 20 <= tick < 30)
    host.step()


def record(host, role, path):
    """Record this short fixture using only the selected read grant."""
    frames = []
    view = grant(role)
    with host.local_client(view) as reader:
        sample = reader.subscribe(objects=view.objects, channels=view.channels)
        while True:
            frames.append(dict(role=role, sample=sample))
            if host.done:
                break
            if len(frames) > 90:
                raise RuntimeError("Expected the 90 second station example")
            advance(host, len(frames))
            sample = reader.poll()
    data = json.dumps(frames, allow_nan=False, separators=(",", ":")).replace("<", "\\u003c")
    template = files("examples.ril").joinpath("telemetry.html").read_text(encoding="utf-8")
    write_output_text(path, template.replace("const recording=null;", "const recording=" + data + ";"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--browser", choices=("pilot", "instructor"))
    mode.add_argument("--record", choices=("pilot", "instructor"))
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if bool(args.record) != bool(args.output):
        parser.error("Use --output with --record only")
    with ril.Runtime.open(SimulationConfig.from_yaml(CONTACT), seed=123, telemetry=SOURCES) as host:
        if args.record:
            return record(host, args.record, args.output)
        with host.local_client(grant(args.browser)) as view, Monitor(view) as server:
            if not webbrowser.open(server.url) or not server.ready.wait(30):
                raise RuntimeError("The local browser did not attach")
            start = time.monotonic()
            tick = 0
            while not host.done:
                tick += 1
                time.sleep(max(0., start + tick - time.monotonic()))
                advance(host, tick)
            time.sleep(2)


if __name__ == "__main__":
    main()
