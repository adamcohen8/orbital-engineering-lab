"""Sample isolated apsides on a deterministic, primary-relative OEL trajectory."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from math import isfinite, ulp
from typing import Literal

import numpy as np

from sim.core.models import StateTruth


@dataclass(frozen=True)
class ApsisSample:
    kind: Literal["periapse", "apoapse"]
    state: StateTruth
    nominal_time_s: float | None
    timing_residual_s: float | None
    root_bracket_s: tuple[float, float]

    @property
    def event_time_s(self) -> float:
        return self.state.t_s


def sample_apsis(
    state_at_time: Callable[[float], StateTruth],
    bracket_s: tuple[float, float],
    *,
    kind: Literal["periapse", "apoapse"],
    nominal_time_s: float | None = None,
    time_tolerance_s: float = 1e-6,
    radial_noise_floor_km_s: float = 1e-12,
) -> ApsisSample | None:
    """Refine one radial-speed sign crossing in (start, end] on a fixed trajectory.

    The evaluator must return synchronized native states in one primary-centered
    inertial frame and use the same checkpoint for every trial. Times are seconds
    on the evaluator's clock. Supply a bracket isolating at most one extremum.
    No bracketed crossing or two unresolved radial speeds returns None.
    """
    start, end = map(float, bracket_s)
    if kind not in {"periapse", "apoapse"}:
        raise ValueError("kind must be periapse or apoapse")
    if not (isfinite(start) and isfinite(end) and start < end and isfinite(end - start)):
        raise ValueError("bracket_s must contain increasing finite times")
    if not (isfinite(time_tolerance_s) and time_tolerance_s > 0.0):
        raise ValueError("time_tolerance_s must be positive and finite")
    if not (isfinite(radial_noise_floor_km_s) and radial_noise_floor_km_s >= 0.0):
        raise ValueError("radial_noise_floor_km_s must be nonnegative and finite")
    if nominal_time_s is not None and not isfinite(nominal_time_s):
        raise ValueError("nominal_time_s must be finite")

    def evaluate(t):
        state = state_at_time(t)
        if not isfinite(state.t_s) or abs(state.t_s - t) > ulp(t):
            raise ValueError("State timestamp differs from the requested apsis evaluation time")
        r, v = np.asarray(state.position_eci_km), np.asarray(state.velocity_eci_km_s)
        if r.shape != (3,) or v.shape != (3,):
            raise ValueError("Apsis sampling requires Cartesian three-vectors")
        radius = float(np.linalg.norm(r))
        if not (isfinite(radius) and radius > 0):
            raise ValueError("Apsis sampling requires a finite, positive primary-relative radius")
        radial_speed = float(np.dot(r / radius, v))
        if not isfinite(radial_speed):
            raise ValueError("Apsis sampling requires a finite radial speed")
        return (radial_speed if kind == "periapse" else -radial_speed), state

    # Reconstructing checkpoint + elapsed time can shift a trial by one
    # clock tick. Bound the crossing with the actual state timestamps.
    before, state = evaluate(start)
    lo = float(state.t_s)
    after, state = evaluate(end)
    hi = float(state.t_s)
    if not before < 0 <= after or max(abs(before), abs(after)) <= radial_noise_floor_km_s:
        return None
    if lo >= hi:
        raise ValueError("Apsis evaluation timestamps must increase across the bracket")
    if after == 0.0:
        lo = hi
    else:
        hi_request = end
        while hi - lo > time_tolerance_s:
            mid = lo + (hi - lo) / 2
            if mid == lo or mid == hi:
                raise ValueError("time_tolerance_s is below the clock resolution at the event")
            speed, state = evaluate(mid)
            actual = float(state.t_s)
            if not lo < actual < hi:
                raise ValueError("time_tolerance_s is below the clock resolution at the event")
            if speed == 0.0:
                lo = hi = actual
            elif speed < 0:
                lo = actual
            else:
                hi, hi_request = actual, mid
        if lo != hi:
            mid = lo + (hi - lo) / 2
            # With adjacent ticks the midpoint can round to the excluded
            # left endpoint. Replay the known right trial in that case.
            _, state = evaluate(mid if lo < mid < hi else hi_request)
            if state.t_s <= lo:
                _, state = evaluate(hi_request)
    if not (start <= lo <= state.t_s <= hi <= end and state.t_s > start):
        raise ValueError("Apsis evaluation timestamp outside the requested bracket")
    residual = None if nominal_time_s is None else state.t_s - nominal_time_s
    return ApsisSample(kind, state.copy(), nominal_time_s, residual, (lo, hi))
