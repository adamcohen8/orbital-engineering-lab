from __future__ import annotations

import math
import sys
from dataclasses import dataclass
from fractions import Fraction

import numpy as np


@dataclass(frozen=True)
class PropagationWindow:
    start_offset_s: float
    end_offset_s: float
    start_jd_utc: float
    end_jd_utc: float
    step_s: float
    sample_count: int

    @property
    def last_sample_s(self) -> float:
        # An inclusive decimal grid can round one step past its own bound
        # in binary arithmetic (e.g. 3 * 0.1). Never record an overrun.
        return min(self.end_offset_s, self.start_offset_s + (self.sample_count - 1) * self.step_s)


def campaign_time_grid(*, duration_s: float, step_s: float) -> np.ndarray:
    """Campaign fits and trial summaries include a partial final endpoint."""
    duration = float(duration_s)
    step = float(step_s)
    if not math.isfinite(duration) or duration < 0.0:
        raise ValueError("duration_s must be nonnegative and finite.")
    if not math.isfinite(step) or step <= 0.0:
        raise ValueError("step_s must be positive and finite.")
    times = np.arange(math.floor(duration / step) + 1, dtype=float) * step
    if times[-1] < duration - 1.0e-9:
        times = np.append(times, duration)
    return times


def _elapsed_divmod(duration: float, step: float) -> tuple[int, float]:
    # Accept grids formed by floating multiplication (e.g. 11 * (1 / 11)).
    # Otherwise use the exact round-trip decimal values, so 0.3 / 0.1
    # has three intervals without rounding a shorter horizon up to cadence.
    ratio = duration / step
    if not math.isfinite(ratio) or ratio >= sys.maxsize:
        raise ValueError("Elapsed grid is too large for the specified step.")
    nearest = round(ratio)
    if nearest * step == duration:
        return nearest, 0.0
    whole, remainder = divmod(Fraction(str(duration)), Fraction(str(step)))
    return whole, float(remainder)


def build_propagation_windows(
    *,
    start_jd_utc: float,
    duration_s: float,
    step_s: float,
    chunk_duration_s: float,
) -> tuple[PropagationWindow, ...]:
    duration = float(duration_s)
    chunk = float(chunk_duration_s)
    if not math.isfinite(duration) or duration < 0.0:
        raise ValueError("duration_s must be nonnegative and finite.")
    if not math.isfinite(chunk) or chunk <= 0.0:
        raise ValueError("chunk_duration_s must be positive and finite.")
    if chunk < math.ulp(duration):
        raise ValueError("chunk_duration_s is too small to advance the elapsed grid.")
    # Bound the loop up front and count each full chunk at its nominal
    # width. Subtracting successive fractional offsets loses precision.
    full, tail = _elapsed_divmod(duration, chunk)
    count = full + int(tail > 0.0)
    windows: list[PropagationWindow] = []
    start_offset = 0.0
    for index in range(count):
        end_offset = duration if index + 1 == count else (index + 1) * chunk
        start_jd = float(start_jd_utc) + start_offset / 86400.0
        end_jd = float(start_jd_utc) + end_offset / 86400.0
        # Screening and incremental propagation address chunks by their
        # Julian endpoints. Distinct elapsed windows must not alias a key.
        if windows and (start_jd, end_jd) == (windows[-1].start_jd_utc, windows[-1].end_jd_utc):
            raise ValueError("Distinct propagation windows share rounded Julian dates. Increase chunk_duration_s.")
        samples = sample_count_for_duration(duration_s=chunk if index < full else tail, step_s=step_s)
        if index == full:
            # A computed chunk such as 3 * 0.1 can leave a decimal remainder
            # shorter than one step, even though the absolute sample lands
            # exactly on the horizon. Match the propagation expression.
            step = float(step_s)
            if start_offset + (samples - 1) * step < duration == start_offset + samples * step:
                samples += 1
        windows.append(
            PropagationWindow(
                start_offset_s=float(start_offset),
                end_offset_s=float(end_offset),
                start_jd_utc=start_jd,
                end_jd_utc=end_jd,
                step_s=float(step_s),
                sample_count=samples,
            )
        )
        start_offset = end_offset
    return tuple(windows)


def sample_count_for_duration(*, duration_s: float, step_s: float) -> int:
    step = float(step_s)
    if not math.isfinite(step) or step <= 0.0:
        raise ValueError("step_s must be positive and finite.")
    duration = float(duration_s)
    if not math.isfinite(duration) or duration < 0.0:
        raise ValueError("duration_s must be nonnegative and finite.")
    intervals, _ = _elapsed_divmod(duration, step)
    return intervals + 1


def sample_count_for_window(*, start_jd_utc: float, end_jd_utc: float, step_s: float) -> int:
    chunk_duration = max(0.0, round((float(end_jd_utc) - float(start_jd_utc)) * 86400.0, 9))
    count = sample_count_for_duration(duration_s=chunk_duration, step_s=step_s)
    step = float(step_s)
    nearest_step_count = round(chunk_duration / step)
    # Julian-date subtraction loses a few microseconds at OEL's supported
    # epoch magnitudes.  Recover an intended integer cadence without rounding
    # genuinely partial windows up to an extra sample.
    nearest_duration = float(nearest_step_count) * step
    if abs(chunk_duration - nearest_duration) <= 5.0e-5:
        return nearest_step_count + 1
    return count
