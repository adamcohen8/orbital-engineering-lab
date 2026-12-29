"""Owner-side fixed-step scheduling. All wall deltas are monotonic nanoseconds."""

from __future__ import annotations

import math
from dataclasses import dataclass
from fractions import Fraction

from .contracts import VERSION, Error

NS = 1_000_000_000
SPEEDS = (0.25, 0.5, 1, 2, 4)


def _integer(value, low=0):
    if type(value) is not int or value < low:
        raise Error("invalid_clock_value")
    return value


@dataclass(frozen=True)
class Budget:
    steps: int
    backlog: int
    draw: bool
    missed_draws: int
    lag_ns: int


class Clock:
    """One owner consumes each budget once. Failed steps are terminal, never retried.

    Wall and application clocks preserve debt. External and barrier clocks have
    no free-running steps. Playback advances an index into a recording only.
    """

    def __init__(self, dt_s, *, policy="wall", display_hz=60, max_steps=4, speed=1, duration_s=None):
        if policy not in ("wall", "application", "external", "barrier", "playback"):
            raise Error("unsupported_clock")
        if type(dt_s) not in (float, int) or not math.isfinite(dt_s) or dt_s < 1e-9:
            raise Error("invalid_step")
        if _integer(max_steps, 1) > 64 or _integer(display_hz, 1) > 240:
            raise Error("invalid_clock_value")
        self.policy = policy
        self.period = Fraction(str(dt_s)) * NS
        self._end = self._final_tick = None
        if duration_s is not None:
            if type(duration_s) not in (float, int) or not math.isfinite(duration_s) or duration_s < 0:
                raise Error("invalid_duration")
            from sim.resource_limits import _planned_step_count

            self._end = Fraction(str(duration_s)) * NS
            # Keep exact pacing credit, but match the owner's completion tolerance.
            # Decimalizing 1/60 otherwise adds a phantom 61st tick at one second.
            self._final_tick = _planned_step_count(duration_s, dt_s) if duration_s else 0
        self.max_steps = max_steps
        self.requested_hz = self.display_hz = display_hz
        self._last = None
        self._credit = Fraction(0)
        self._draw = 0
        self._paused = False
        self._index = 0
        self._pending = None
        self.set_speed(speed)

    @classmethod
    def negotiate(cls, capabilities, *, display_hz, renderer_limit=240, **options):
        """Use the actual owner step and a bounded paint rate. No solver changes."""
        if (capabilities.get("version") != VERSION or "pose" not in capabilities.get("channels", ())
                or "dt_s" not in capabilities):
            raise Error("incompatible_presentation")
        rate = min(_integer(display_hz, 1), _integer(renderer_limit, 1), 240)
        clock = cls(capabilities["dt_s"], display_hz=rate, **options)
        clock.requested_hz = display_hz
        return clock

    def set_speed(self, speed):
        if (type(speed) not in (float, int) or speed not in SPEEDS
                or (self.policy in ("external", "barrier") and speed != 1)):
            raise Error("unsupported_speed")
        self.speed = speed

    def rates(self):
        """Return actual configured rates. Repeated paints do not create new samples."""
        hz = float(NS * Fraction(self.speed) / self.period)
        return dict(policy=self.policy, requested_hz=self.requested_hz, display_hz=self.display_hz, step_hz=hz,
                    fresh_hz_ceiling=min(hz, self.display_hz), max_steps=self.max_steps)

    def pause(self, paused=True):
        if self.policy in ("external", "barrier") or type(paused) is not bool:
            raise Error("pause_unavailable")
        if paused != self._paused:
            self._paused = paused
            self._last = None

    @property
    def finished(self):
        return self._index == self._final_tick

    def seek(self, tick):
        """Re-anchor a recording only. The caller selects its matching baseline."""
        if self.policy != "playback" or self._final_tick is None or _integer(tick) > self._final_tick:
            raise Error("seek_unavailable")
        self._index = tick
        self._last = None
        self._draw = 0
        self._credit = Fraction(0)

    def single(self):
        if self.finished:
            raise Error("run_ended")
        if not self._paused:
            raise Error("pause_required")
        self._index += 1
        return Budget(1, 0, True, 0, 0)

    def advance(self, stamp_ns):
        """Supply absolute time for wall/playback or elapsed time for application."""
        if self.policy not in ("wall", "application", "playback"):
            raise Error("external_owner_required")
        delta = _integer(stamp_ns)
        if self.finished:
            return Budget(0, 0, False, 0, 0)
        if self.policy != "application":
            if self._last is not None and stamp_ns < self._last:
                raise Error("clock_regression")
            delta = 0 if self._last is None else stamp_ns - self._last
            self._last = stamp_ns
        self._draw += delta * self.display_hz
        draws, self._draw = divmod(self._draw, NS)
        if not self._paused:
            self._credit += delta * Fraction(self.speed)
        due = 0 if self._paused else self._credit // self.period
        if not self._paused and self._end is not None and self._index * self.period + self._credit >= self._end:
            due = self._final_tick - self._index
        steps = min(self.max_steps, due)
        self._credit -= steps * self.period
        self._index += steps
        if self.finished:
            self._credit = Fraction(0)
        lag = max(0, self._credit - self._next_interval()) if due > steps else 0
        return Budget(steps, due - steps, bool(draws) or self.finished, max(0, draws - 1),
                      int(lag / Fraction(self.speed)))

    def _next_interval(self):
        if self._end is None:
            return self.period
        return min(self.period, self._end - self._index * self.period)

    @property
    def fraction(self):
        return 1. if self.finished else min(1., float(self._credit / self._next_interval()))

    @property
    def index(self):
        return self._index

    def grant(self, tick, *, now_ns=0, timeout_ns=None):
        """The harness explicitly authorizes a step. A sensor barrier blocks the next grant."""
        if self.policy not in ("external", "barrier") or _integer(tick, 1) != self._index + 1:
            raise Error("invalid_external_tick")
        if self.finished:
            raise Error("run_ended")
        if self._pending is not None:
            raise Error("sensor_pending")
        if self.policy == "barrier":
            if self._last is not None and _integer(now_ns) < self._last:
                raise Error("clock_regression")
            self._pending = _integer(now_ns), _integer(timeout_ns, 1)
        elif timeout_ns is not None:
            raise Error("unexpected_barrier")
        self._index = tick
        return Budget(1, 0, True, 0, 0)

    def resolve(self, tick, now_ns, *, received):
        """Report a barrier disposition. The experiment owns missing-measurement policy."""
        if (not self._pending or _integer(tick, 1) != self._index or type(received) is not bool
                or _integer(now_ns) < self._pending[0]):
            raise Error("invalid_sensor_reply")
        start, timeout = self._pending
        self._last = now_ns
        self._pending = None
        if now_ns - start >= timeout:
            return "timeout"
        return "received" if received else "missing"
