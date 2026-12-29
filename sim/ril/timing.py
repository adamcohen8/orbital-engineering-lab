"""Bounded diagnostics for a local pilot and an instructor's applied-wrench display."""

from __future__ import annotations

import math
from collections import deque
from copy import deepcopy

from .contracts import Error


def distribution(values):
    """Nearest-rank quantiles. Preserve an empty population explicitly."""
    values = sorted(values)
    if not values:
        return {"count": 0}
    return dict(count=len(values), worst=values[-1], **{
        f"p{p}": values[math.ceil(len(values) * p / 100) - 1] for p in (50, 95, 99)
    })


def readout(applied):
    """Exact numeric text drawn by the trainer. Ignore changes invisible at HUD precision."""
    if not applied:
        return None
    return tuple(f"{v * scale:+.2f}" for field, scale in (("accel_eci_km_s2", 1e6), ("torque_body_n_m", 1))
                 for v in applied[field])


class Timing:
    """Separate monotonic timing from deterministic engineering evidence.

    Retain an undrawn level only while its input, stack output and displayed
    wrench stay identical. A superseded level has no draw attribution.
    """

    def __init__(self, limit=2048):
        if type(limit) is not int or not 1 <= limit <= 65536:
            raise Error("invalid_timing_limit")
        self.draws = deque(maxlen=limit)
        self.commands = deque(maxlen=limit)
        self.draw_count = self.command_count = self.skipped = self.missed = 0
        self.max_backlog = self.backlog = self.max_lag_ns = 0
        self._window = deque(maxlen=30)
        self._last_tick = 0
        self._last_readout = self._previous = self._candidate = None

    def budget(self, budget):
        self.missed += budget.missed_draws
        self.backlog = budget.backlog
        self.max_lag_ns = max(budget.lag_ns, self.max_lag_ns)
        self.max_backlog = max(self.backlog, self.max_backlog)

    def step(self, frame, stamps, arrival_ns, captured_ns, *, interval_start_s=None):
        visible = readout(frame["applied"])
        level = None
        if stamps:
            times = [arrival_ns, *(stamps[k] for k in ("received_ns", "eligible_ns", "published_ns",
                                                      "observed_ns")), captured_ns]
            if times != sorted(times):
                raise Error("clock_regression")
            release = frame["release"]
            row = dict(stamps, id=frame["input"]["id"], tick=frame["tick"], arrival_ns=arrival_ns,
                       requested_tick=frame["input"]["tick"], release_onboard_ns=release["onboard_ns"],
                       captured_ns=captured_ns, applied=frame["applied"], draw_ns=None, draw_tick=None)
            if interval_start_s is not None:
                row["interval_s"] = [interval_start_s, frame["observation"]["current"]["time_s"]]
            self.commands.append(row)
            self.command_count += 1
            level = (frame["input"]["controls"], release["output"], visible)
            if self._previous != visible:
                self._candidate = row, level
        if self._candidate and (self._candidate[1] != level or
                                int(frame["tick"]) - int(self._candidate[0]["tick"]) >= self.commands.maxlen):
            self._candidate = None
        self._previous = visible

    def drawn(self, frame, view, stamp_ns):
        """Stamp the first completed software draw of a changed, matching interval."""
        if self._window and stamp_ns < self._window[-1]:
            raise Error("clock_regression")
        tick = int(frame["tick"])
        visible = readout(frame["applied"])
        if self._candidate and visible != self._last_readout:
            row, level = self._candidate
            if (visible == level[2] and int(row["tick"]) <= tick and stamp_ns >= row["captured_ns"]):
                row.update(draw_ns=stamp_ns, draw_tick=frame["tick"])
        self._candidate = None
        self._last_readout = visible
        self.skipped += max(0, tick - self._last_tick - 1)
        self._last_tick = tick
        self.draw_count += 1
        self._window.append(stamp_ns)
        self.draws.append(dict(tick=tick, stamp_ns=stamp_ns, ticks=view["ticks"], backlog=self.backlog,
                               display_s=view["time_s"], delay_s=view["delay_s"]))

    def health(self, view, speed):
        a, b = view["ticks"]
        span = self._window[-1] - self._window[0] if self._window else 0
        hz = (len(self._window) - 1) * 1e9 / span if span else 0.
        return dict(samples=f"Samples {a}/{b}    View {view['time_s']:.3f} s    Delay {view['delay_s']*1000:.1f} ms",
                    label=f"{speed:g}x    {hz:.0f} fps    Behind {self.backlog}    Skipped {self.skipped}    Missed {self.missed}",
                    late=bool(self.backlog))

    def report(self):
        """Snapshot both histories, including pending commands that a later draw can update."""
        stamps = [r["stamp_ns"] for r in self.draws]
        gaps = [(b - a) / 1e6 for a, b in zip(stamps, stamps[1:])]
        response = [(r["draw_ns"] - r["arrival_ns"]) / 1e6 for r in self.commands if r["draw_ns"] is not None]
        return dict(schema="oel.ril.pilot-timing.v1", clock="local_monotonic_ns",
                    draw_count=self.draw_count, command_count=self.command_count, skipped=self.skipped,
                    missed_draws=self.missed, max_backlog=self.max_backlog, max_lag_ns=self.max_lag_ns,
                    truncated=self.draw_count > len(self.draws) or self.command_count > len(self.commands),
                    gap_ms=distribution(gaps), changed_readout_ms=distribution(response),
                    commands=deepcopy(list(self.commands)), draws=deepcopy(list(self.draws)))
