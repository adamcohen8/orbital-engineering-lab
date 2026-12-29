"""A pilot handoff, delayed spectator and recorder watching one docking."""

from __future__ import annotations

import argparse
import json
from contextlib import ExitStack

from sim import ril
from sim.api import SimulationConfig
from sim.ril.pilot import CONTROLS, PilotClient, PilotGrant
from sim.ril.worker import Worker

from .pilot import CONFIG, scripted

PAIR = ("target", "chaser")
INSTRUCTOR = ril.ViewGrant("instructor", PAIR, ("pose", "mechanism", "docking"), minimum_ticks=4)
SPECTATOR = ril.ViewGrant("spectator", ("chaser",), ("pose",), minimum_ticks=10)
RECORDER = ril.ViewGrant("recorder", PAIR, ("pose", "velocity", "actuation", "docking"))
PILOT = PilotGrant("chaser", CONTROLS, 160)


def run(path=CONFIG, *, worker=False, record=None):
    """Call the optional local recorder synchronously for every completed tick."""
    sources = ("mechanism", "actuation")
    with ExitStack() as stack:
        if worker:
            host = stack.enter_context(Worker(path, INSTRUCTOR, pilot=PILOT, seed=123, telemetry=sources))
            teacher = stack.enter_context(ril.Client.connect(host.invitation))
            flight = host
        else:
            host = stack.enter_context(ril.Runtime.open(SimulationConfig.from_yaml(path), seed=123, telemetry=sources))
            teacher = stack.enter_context(host.local_client(INSTRUCTOR))
            flight = host.enable_pilot(PILOT)

        def claim():
            writer = PilotClient.connect(host.pilot_invitation) if worker else flight.local()
            return stack.enter_context(writer)

        writer = claim()
        spectator = stack.enter_context(ril.Client.connect(host.listen(SPECTATOR)))
        recorder = stack.enter_context(ril.Client.connect(host.listen(RECORDER)))
        teacher.subscribe(objects=PAIR, channels=INSTRUCTOR.channels)
        spectator.subscribe(objects=SPECTATOR.objects)
        current = recorder.subscribe(objects=PAIR, channels=RECORDER.channels)
        events, recorded, transfers = [], [], []
        tick = 0
        while True:
            if record:
                record(current, flight.frame)
            recorded.extend(current["events"])
            if host.done:
                break
            if tick == 40:
                transfers.append(host.transfer_pilot(PILOT))
                writer.close()
                writer = claim()
            tick += 1
            controls = scripted("corrected", tick)
            if controls:
                writer.submit(str(tick), controls, for_tick=tick)
            host.step()
            item = teacher.poll()
            if item:
                events.extend(item["events"])
            current = recorder.poll()
            if not current or int(current["tick"]) != tick or current["skipped"]:
                raise RuntimeError("Incomplete recording")
        late = spectator.poll()
        if not late or late["tick"] != str(tick) or recorded != events:
            raise RuntimeError("Observer disagreement")
        return dict(steps=tick, phase=current["phase"], events=events, handoffs=transfers,
                    spectator_skipped=late["skipped"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", action="store_true")
    print(json.dumps(run(worker=parser.parse_args().worker), indent=2))
