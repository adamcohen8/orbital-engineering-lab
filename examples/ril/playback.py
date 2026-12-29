"""Offline presentation of a trusted, completed trainer trace."""

from __future__ import annotations

import hashlib
import json
from collections import deque

from sim.ril.presentation import Presentation
from sim.ril.timing import Timing

from .pilot import FORMAT


class Recording:
    def __init__(self, path, scenario, hz, interpolate):
        if path.stat().st_size > 4_000_000:
            raise ValueError("Trace too large")
        self.data = json.loads(path.read_text())
        self.dt = self.data["dt_s"]
        self.source = self.data["frames"]
        if (self.data["schema"] != FORMAT
                or self.data["scenario_sha256"] != hashlib.sha256(scenario.read_bytes()).hexdigest()
                or self.dt != {20: .05, 60: .016666667}[hz] or len(self.source) != 8 * hz + 1
                or any(f["tick"] != str(i) for i, f in enumerate(self.source))):
            raise ValueError("Expected a complete recording matching the chosen profile")
        self.host = self
        self.frames = deque(maxlen=2)
        self.presentation = Presentation(interpolate=interpolate, max_gap_s=self.dt * 1.01)
        self.timing = Timing()
        self.events = self.data["summary"]["events"]
        self.seek(0)

    @property
    def done(self):
        return self.index == len(self.source) - 1

    def seek(self, tick):
        if type(tick) is not int or not 0 <= tick < len(self.source):
            raise ValueError("Recording tick out of range")
        self.index = tick - 1
        self.frames.clear()
        self.cursor = 0
        self.step()

    def step(self):
        if self.done:
            raise ValueError("End of recording")
        self.index += 1
        while self.cursor < len(self.events) and int(self.events[self.cursor]["tick"]) <= self.index:
            self.cursor += 1
        frame = self.source[self.index]
        self.frames.append(frame)
        current = frame["observation"]["current"]
        self.presentation.push(dict(
            session="playback", generation="0", kind="pose" if len(self.frames) == 2 else "baseline",
            tick=frame["tick"], time_s=current["time_s"], phase=current["phase"], cursor=str(self.cursor),
            events=[], skipped=0, status="completed" if self.done else "running", objects=frame["objects"],
        ), discontinuity=bool(frame["observation"]["first_contact"]))

    def report(self):
        return self.data
