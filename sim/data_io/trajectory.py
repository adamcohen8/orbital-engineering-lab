"""Trajectory sampling and named frame transformations; no orbit propagation."""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from sim.frame_time import (
    Epoch,
    FrameTransformContext,
    state_transform_matrix,
    transform_cartesian_state,
    transform_covariance,
)
from sim.trajectory import hermite_state

from .contracts import DataIOError, Trajectory
from .time import at


class TrajectorySampler:
    """Piecewise cubic Hermite PV interpolation with no extrapolation.

    A segment is one continuous arc. Maneuver discontinuities must be separate
    segments; no implicit bridge across a user-declared break is permitted.
    """

    def __init__(self, trajectory: Trajectory, *, max_gap_s: float):
        if len(trajectory.times_s) < 2:
            raise DataIOError("Interpolation requires at least two PV samples.")
        if not np.isfinite(max_gap_s) or max_gap_s <= 0:
            raise DataIOError("Explicit finite positive max_gap_s is required.")
        self.trajectory = trajectory
        self.max_gap_s = max_gap_s
        self._discontinuity_sample_indices = frozenset(trajectory.metadata.get("discontinuity_sample_indices", ()))

    def state_at(self, time_s: float) -> np.ndarray:
        t = float(time_s)
        times = self.trajectory.times_s
        if not np.isfinite(t) or t < times[0] or t > times[-1]:
            raise DataIOError("Requested epoch lies outside trajectory coverage; extrapolation is forbidden.")
        upper = int(np.searchsorted(times, t))
        if upper < len(times) and times[upper] == t:
            return self.trajectory.states[upper].copy()
        if times[upper] - times[upper - 1] > self.max_gap_s:
            raise DataIOError("Interpolation interval exceeds max_gap_s.")
        if upper in self._discontinuity_sample_indices:
            raise DataIOError("Interpolation across a declared trajectory discontinuity is forbidden.")
        right_velocity = self.trajectory.states[upper, 3:]
        fraction = (t - float(times[upper - 1])) / float(times[upper] - times[upper - 1])
        position, velocity = hermite_state(
            self.trajectory.states[upper - 1, :3], self.trajectory.states[upper - 1, 3:],
            self.trajectory.states[upper, :3], right_velocity,
            float(times[upper] - times[upper - 1]), fraction,
        )
        return np.concatenate((position, velocity))


_SCALAR_STATE_TRANSFORM = transform_cartesian_state


def _static_bias_states(trajectory: Trajectory, target_frame: str) -> np.ndarray | None:
    """Apply the epoch-independent GCRF/EME2000 frame bias to a validated PV history."""
    if (
        transform_cartesian_state is not _SCALAR_STATE_TRANSFORM
        or type(trajectory) is not Trajectory
        or type(target_frame) is not str
        or type(trajectory.frame) is not str
        or (trajectory.frame, target_frame) not in (("GCRF", "EME2000"), ("EME2000", "GCRF"))
        or type(trajectory.epoch) is not Epoch
        or type(trajectory.epoch.tai_seconds) is not float
    ):
        return None
    times, states = trajectory.times_s, trajectory.states
    if times.ndim != 1 or len(times) < 2 or states.shape != (len(times), 6):
        return None
    try:
        with np.errstate(all="raise"):
            # Check every shifted epoch and PV before using one canonical matrix.
            if not np.isfinite(trajectory.epoch.tai_seconds + times).all() or not np.isfinite(states).all():
                return None
            context = FrameTransformContext(at(trajectory.epoch, times[0]))
            matrix = state_transform_matrix(trajectory.frame, target_frame, context=context)
            # Keep each matmul a 6x6 by contiguous 6-vector. A single dense
            # states @ matrix.T can use a different floating-point reduction.
            return (matrix @ np.ascontiguousarray(states)[..., None])[..., 0]
    except FloatingPointError:
        # Replay in order under the caller's own warning/exception policy.
        return None


def transform_trajectory(trajectory: Trajectory, target_frame: str, *, eop_series=None) -> Trajectory:
    if trajectory.center.upper() != "EARTH":
        raise DataIOError(
            "Earth frame transforms require Earth-centered data; use explicit SPICE center/frame conversion."
        )
    states = _static_bias_states(trajectory, target_frame) if eop_series is None else None
    if states is None:
        states = []
        for time, state in zip(trajectory.times_s, trajectory.states):
            epoch = at(trajectory.epoch, time)
            context = FrameTransformContext(
                epoch, earth_orientation=None if eop_series is None else eop_series.sample(epoch)
            )
            r, v = transform_cartesian_state(state[:3], state[3:], trajectory.frame, target_frame, context=context)
            states.append(np.concatenate((r, v)))
    matrices = []
    if trajectory.covariances is not None:
        for time, matrix in zip(trajectory.covariance_times_s, trajectory.covariances):
            epoch = at(trajectory.epoch, time)
            context = FrameTransformContext(
                epoch, earth_orientation=None if eop_series is None else eop_series.sample(epoch)
            )
            matrices.append(transform_covariance(matrix, trajectory.frame, target_frame, context=context))
    return replace(
        trajectory,
        frame=target_frame,
        states=states,
        covariances=matrices or None,
        metadata={**trajectory.metadata, "frame_conversion": {"source": trajectory.frame, "target": target_frame}},
    )
