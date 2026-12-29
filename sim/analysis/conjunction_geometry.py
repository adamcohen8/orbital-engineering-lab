"""Deterministic two-object closest-approach and encounter geometry.

The implementation refines closest approach inside each supplied trajectory
interval with cubic Hermite interpolation.  It therefore uses the position and
velocity states already produced by OEL instead of substituting a second force
model during refinement.
"""

from __future__ import annotations

import math
import weakref
from bisect import bisect_left
from dataclasses import dataclass
from itertools import pairwise
from typing import Any, Sequence

import numpy as np

from sim.trajectory import hermite_state as _shared_hermite_state


class ConjunctionGeometryError(ValueError):
    """Raised when closest-approach inputs cannot define valid geometry."""


def _stable_norm3(vector: Sequence[float]) -> float:
    """Return a finite three-vector norm without squaring in ``float64``."""

    values = tuple(float(value) for value in vector)
    if len(values) != 3 or not all(math.isfinite(value) for value in values):
        raise ConjunctionGeometryError("Geometry vectors must contain finite three-vectors.")
    norm = math.hypot(*values)
    if not math.isfinite(norm):
        raise ConjunctionGeometryError("Geometry vector norm is not representable as a finite value.")
    return norm


def _stable_dot3(left: Sequence[float], right: Sequence[float]) -> float:
    """Return a finite three-vector dot product without ``inf - inf`` cancellation."""

    left_values = tuple(float(value) for value in left)
    right_values = tuple(float(value) for value in right)
    if (
        len(left_values) != 3
        or len(right_values) != 3
        or not all(math.isfinite(value) for value in (*left_values, *right_values))
    ):
        raise ConjunctionGeometryError("Geometry vectors must contain finite three-vectors.")
    products = [left_value * right_value for left_value, right_value in zip(left_values, right_values, strict=True)]
    if all(math.isfinite(value) for value in products):
        try:
            result = math.fsum(products)
        except OverflowError:
            # ``fsum`` can overflow while combining finite products even if
            # cancellation would leave a representable result.  Recompute
            # from independently scaled vectors below instead of leaking a
            # low-level exception to the geometry API.
            result = None
        else:
            if math.isfinite(result):
                return result
            raise ConjunctionGeometryError("Geometry dot product is not representable as a finite value.")
    left_scale = max(abs(value) for value in left_values)
    right_scale = max(abs(value) for value in right_values)
    if left_scale == 0.0 or right_scale == 0.0:
        return 0.0
    normalized = math.fsum(
        (left_value / left_scale) * (right_value / right_scale)
        for left_value, right_value in zip(left_values, right_values, strict=True)
    )
    if normalized == 0.0:
        return 0.0
    log_abs = math.log(abs(normalized)) + math.log(left_scale) + math.log(right_scale)
    if log_abs > math.log(np.finfo(float).max):
        raise ConjunctionGeometryError("Geometry dot product is not representable as a finite value.")
    try:
        magnitude = math.exp(log_abs)
    except OverflowError as exc:
        raise ConjunctionGeometryError("Geometry dot product is not representable as a finite value.") from exc
    return math.copysign(magnitude, normalized)


@dataclass(frozen=True)
class StateHistory:
    """One ECI Cartesian state history in km and km/s."""

    times_s: tuple[float, ...]
    states_eci_km_km_s: tuple[tuple[float, float, float, float, float, float], ...]
    incoming_velocities_eci_km_s: tuple[tuple[float, float, float], ...]

    @classmethod
    def from_arrays(
        cls,
        times_s: Sequence[float],
        states: Sequence[Sequence[float]],
        *,
        incoming_velocities_eci_km_s: Sequence[Sequence[float]] | None = None,
    ) -> StateHistory:
        times = np.asarray(times_s, dtype=float)
        values = np.asarray(states, dtype=float)
        if times.ndim != 1 or times.size < 2:
            raise ConjunctionGeometryError("A state history requires at least two time samples.")
        if values.shape != (times.size, 6):
            raise ConjunctionGeometryError("State history values must have shape (sample_count, 6).")
        if not np.all(np.isfinite(times)) or not np.all(np.isfinite(values)):
            raise ConjunctionGeometryError("State histories must contain only finite values.")
        if np.any(np.diff(times) <= 0.0):
            raise ConjunctionGeometryError("State-history times must be strictly increasing.")
        incoming = (
            values[:, 3:]
            if incoming_velocities_eci_km_s is None
            else np.asarray(incoming_velocities_eci_km_s, dtype=float)
        )
        if incoming.shape != (times.size, 3) or not np.all(np.isfinite(incoming)):
            raise ConjunctionGeometryError(
                "Incoming state-history velocities must have shape (sample_count, 3) and contain only finite values."
            )
        history = cls(
            times_s=tuple(float(value) for value in times),
            states_eci_km_km_s=tuple(tuple(float(value) for value in row) for row in values),
            incoming_velocities_eci_km_s=tuple(tuple(float(value) for value in row) for row in incoming),
        )
        if cls is StateHistory and len(history.times_s) > 2:
            _register_factory_history(history)
        return history

    def arrays(self) -> tuple[np.ndarray, np.ndarray]:
        return np.asarray(self.times_s, dtype=float), np.asarray(self.states_eci_km_km_s, dtype=float)


# Only from_arrays guarantees sorted epochs and rectangular data. Avoid
# hashing whole histories or transferring trust via equality, copy or pickle.
# The three tuples contain only tuples and floats, so holding their identities
# cannot retain the history. Drop the entry with its weakly referenced owner.
_FACTORY_HISTORIES: dict[int, tuple[weakref.ReferenceType[StateHistory], tuple, tuple, tuple]] = {}


def _register_factory_history(history: StateHistory) -> None:
    # np.asarray can alias a caller's array during conversion of the other
    # inputs. Verify the bracket assumptions on the final immutable rows.
    times = history.times_s
    if not (
        len(times) == len(history.states_eci_km_km_s) == len(history.incoming_velocities_eci_km_s)
        and math.isfinite(times[0]) and math.isfinite(times[-1])
        and all(a < b for a, b in pairwise(times))
        and all(len(row) == 6 for row in history.states_eci_km_km_s)
        and all(len(row) == 3 for row in history.incoming_velocities_eci_km_s)
    ):
        return
    key = id(history)

    def discard(reference: weakref.ReferenceType[StateHistory]) -> None:
        current = _FACTORY_HISTORIES.get(key)
        if current is not None and current[0] is reference:
            _FACTORY_HISTORIES.pop(key, None)

    _FACTORY_HISTORIES[key] = (
        weakref.ref(history, discard),
        times,
        history.states_eci_km_km_s,
        history.incoming_velocities_eci_km_s,
    )


def _hermite_state(left: np.ndarray, right: np.ndarray, dt_s: float, fraction: float) -> np.ndarray:
    position, velocity = _shared_hermite_state(left[:3], left[3:], right[:3], right[3:], dt_s, fraction)
    return np.hstack((position, velocity))


def _interpolate_interval(history: StateHistory, states: np.ndarray, index: int, fraction: float) -> np.ndarray:
    left = states[index].copy()
    right = states[index + 1].copy()
    right[3:] = np.asarray(history.incoming_velocities_eci_km_s[index + 1], dtype=float)
    dt = float(history.times_s[index + 1] - history.times_s[index])
    return _hermite_state(left, right, dt, fraction)


def interpolate_history(history: StateHistory, time_s: float, *, side: str = "right") -> np.ndarray:
    """Interpolate one continuous history interval.

    At an impulsive discontinuity, ``side='left'`` returns the incoming state
    and the default ``side='right'`` returns the post-impulse state.
    """

    entry = _FACTORY_HISTORIES.get(id(history))
    if (
        entry is not None
        and entry[0]() is history
        and type(history) is StateHistory
        # Custom coercion, hashing or comparisons may change history fields
        # after the full path takes its snapshots. Preserve that call order.
        and (type(time_s) is float or type(time_s) is int or type(time_s) is np.float64)
        and type(side) is str
        and entry[1] is history.times_s
        and entry[2] is history.states_eci_km_km_s
        and entry[3] is history.incoming_velocities_eci_km_s
    ):
        # Keep the bracketing rows on the same local indices, including
        # incoming velocities. Out-of-range queries retain the nearest end
        # so the prepared implementation still handles all query errors.
        time_s = float(time_s)
        upper = bisect_left(history.times_s, time_s)
        start = max(0, min(upper - 1, len(history.times_s) - 2))
        history = StateHistory(
            history.times_s[start:start + 2],
            history.states_eci_km_km_s[start:start + 2],
            history.incoming_velocities_eci_km_s[start:start + 2],
        )
    times, states = history.arrays()
    return _interpolate_prepared(history, times, states, time_s, side=side)


def _interpolate_prepared(history: StateHistory, times: np.ndarray, states: np.ndarray,
                          time_s: float, *, side: str = "right") -> np.ndarray:
    """Use operation-local snapshots without changing public arrays() copy semantics."""
    query = float(time_s)
    if not math.isfinite(query) or query < times[0] or query > times[-1]:
        raise ConjunctionGeometryError("Interpolation time lies outside the supplied history.")
    if side not in {"left", "right"}:
        raise ConjunctionGeometryError("Interpolation side must be 'left' or 'right'.")
    exact_index = int(np.searchsorted(times, query, side="left"))
    exact = exact_index < times.size and times[exact_index] == query
    if exact:
        state = states[exact_index].copy()
        if side == "left":
            state[3:] = history.incoming_velocities_eci_km_s[exact_index]
        return state
    index = exact_index - 1
    dt = float(times[index + 1] - times[index])
    fraction = (query - float(times[index])) / dt
    return _interpolate_interval(history, states, index, fraction)


def _stationary_fractions_and_trends(
    left_relative: np.ndarray, right_relative: np.ndarray, dt_s: float
) -> tuple[list[float], list[int]]:
    """Return distinct candidates and the sign of the range change between each pair."""

    # A companion matrix can split a multiple root into a spurious interior
    # minimum and complex roots. Isolate roots by the signs of the degree-five
    # Bernstein coefficients instead. Binary64 inputs share a power-of-two
    # denominator, so a common integer scale preserves exact zero coefficients
    # (including repeated roots at impulses) and avoids squaring large floats.
    values = (*left_relative, *right_relative)
    if not all(math.isfinite(value) for value in values) or not all(
        math.isfinite(dt_s * float(v)) for v in (*left_relative[3:], *right_relative[3:])
    ):
        raise ConjunctionGeometryError("Relative history scale overflowed during TCA refinement.")
    ratios = [float(value).as_integer_ratio() for value in values]
    scale = max(denominator for _, denominator in ratios)
    scaled = [numerator * (scale // denominator) for numerator, denominator in ratios]
    dt_num, dt_den = dt_s.as_integer_ratio()
    weighted = [0] * 6
    for axis in range(3):
        p0, p1 = scaled[axis] * dt_den, scaled[axis + 6] * dt_den
        w0, w1 = scaled[axis + 3] * dt_num, scaled[axis + 9] * dt_num
        # Hermite position and its fraction derivative, with the Bernstein
        # binomial weights included. Their dot product is half d|r|²/du.
        position = (p0, 3 * p0 + w0, 3 * p1 - w1, p1)
        middle = 6 * (p1 - p0) - 2 * (w0 + w1)
        for i, p in enumerate(position):
            weighted[i] += p * w0
            weighted[i + 1] += p * middle
            weighted[i + 2] += p * w1
    # Positive rescaling preserves signs. Every Bernstein basis function
    # is positive in the open interval, so the first subdivision test also
    # determines the trend here, including the identically zero polynomial.
    if min(weighted) >= 0:
        return [0.0, 1.0], [int(any(weighted))]
    if max(weighted) <= 0:
        return [0.0, 1.0], [-1]
    # Remove the quintic weights, multiplying everything by ten to stay integral.
    controls = [c * weight for c, weight in zip(weighted, (10, 2, 1, 1, 2, 10), strict=True)]
    fractions = {0.0, 1.0}
    pending = [(0.0, 1.0, controls)]
    while pending:
        lo, hi, row = pending.pop()
        if min(row) >= 0 or max(row) <= 0:
            # Strictly one sign in the open interval, or constant separation.
            continue
        mid = (lo + hi) / 2
        if mid in (lo, hi) or round(lo, 15) == round(hi, 15):
            fractions.add(round(mid, 15))
            continue
        # Midpoint de Casteljau subdivision. Each row of pairwise sums omits
        # a division by two; shifts put both children on the same integer scale.
        # The polynomial is always degree at most five. Keep the triangle
        # in locals rather than allocating and slicing a list at each level.
        a, b, c, d, e, f = row
        a1, b1, c1, d1, e1 = a + b, b + c, c + d, d + e, e + f
        a2, b2, c2, d2 = a1 + b1, b1 + c1, c1 + d1, d1 + e1
        a3, b3, c3 = a2 + b2, b2 + c2, c2 + d2
        a4, b4 = a3 + b3, b3 + c3
        center = a4 + b4
        if center == 0:
            fractions.add(round(mid, 15))
        pending.append((lo, mid, [a << 5, a1 << 4, a2 << 3, a3 << 2, a4 << 1, center]))
        pending.append((mid, hi, [center, b4 << 1, c3 << 2, d2 << 3, e1 << 4, f << 5]))
    # Between adjacent roots the derivative has constant sign. Evaluate it
    # at the midpoint using the original weighted coefficients, retaining
    # the sign even if both endpoint norms round to exactly the same value.
    ordered = sorted(fractions)
    trends = []
    for lo, hi in zip(ordered[:-1], ordered[1:], strict=True):
        n, d = ((lo + hi) / 2).as_integer_ratio()
        slope = sum(c * n**i * (d - n)**(5 - i) for i, c in enumerate(weighted))
        trends.append((slope > 0) - (slope < 0))
    return ordered, trends


def refine_time_of_closest_approach(primary: StateHistory, secondary: StateHistory, *,
                                    numeric_backend: str = "rust") -> dict[str, Any]:
    """Return the global minimum separation over the histories' common span."""

    backend = str(numeric_backend).strip().lower()
    if backend not in {"python", "rust"}:
        raise ConjunctionGeometryError("numeric_backend must be 'python' or 'rust'.")
    if backend == "rust":
        from sim.rust_conjunction_backend import _kernels

        _kernels()
    primary_times, primary_states = primary.arrays()
    secondary_times, secondary_states = secondary.arrays()
    start = max(float(primary_times[0]), float(secondary_times[0]))
    stop = min(float(primary_times[-1]), float(secondary_times[-1]))
    if not stop > start:
        raise ConjunctionGeometryError("The two histories do not overlap in time.")
    breakpoints = np.unique(
        np.concatenate(
            (
                primary_times[(primary_times >= start) & (primary_times <= stop)],
                secondary_times[(secondary_times >= start) & (secondary_times <= stop)],
                np.array([start, stop]),
            )
        )
    )
    if backend == "rust":
        from sim.rust_conjunction_backend import hermite_batch, history_context, interpolate

        primary_context = history_context(primary_times, primary_states, primary.incoming_velocities_eci_km_s)
        secondary_context = history_context(secondary_times, secondary_states, secondary.incoming_velocities_eci_km_s)
        relative_lefts = (interpolate(primary_context, breakpoints[:-1], side="right")
                          - interpolate(secondary_context, breakpoints[:-1], side="right"))
        relative_rights = (interpolate(primary_context, breakpoints[1:], side="left")
                           - interpolate(secondary_context, breakpoints[1:], side="left"))
    pending = []
    cases = []
    candidates: list[tuple[float, float, bool, int, int, str]] = []
    evaluations = 0
    nonminima: set[float] = set()
    for index, (left, right) in enumerate(zip(breakpoints[:-1], breakpoints[1:], strict=True)):
        duration = float(right - left)
        if backend == "rust":
            relative_left, relative_right = relative_lefts[index], relative_rights[index]
        else:
            primary_left = _interpolate_prepared(primary, primary_times, primary_states, float(left), side="right")
            primary_right = _interpolate_prepared(primary, primary_times, primary_states, float(right), side="left")
            secondary_left = _interpolate_prepared(secondary, secondary_times, secondary_states, float(left), side="right")
            secondary_right = _interpolate_prepared(secondary, secondary_times, secondary_states, float(right), side="left")
            relative_left = primary_left - secondary_left
            relative_right = primary_right - secondary_right
        fractions, trends = _stationary_fractions_and_trends(relative_left, relative_right, duration)
        previous_time = float(left)
        for k, fraction in enumerate(fractions):
            # Reconstructing the right endpoint as left + (right - left)
            # can move it inside or outside the search window by one ulp.
            # Preserve exact knots, including the side and state for a
            # stationary root that rounds onto an endpoint.
            time_s = float(right) if fraction == 1.0 else float(left) + fraction * duration
            if time_s <= left:
                time_s, fraction = float(left), 0.0
            elif time_s >= right:
                time_s, fraction = float(right), 1.0
            # Mark both copies of a shared knot by epoch. If consecutive
            # candidates collapse to one representable time, keep that time.
            if previous_time < time_s:
                if trends[k - 1] < 0:
                    nonminima.add(previous_time)
                elif trends[k - 1] > 0:
                    nonminima.add(time_s)
            previous_time = time_s
            evaluations += 1
            # A breakpoint has two physically meaningful velocity states.  The
            # left endpoint is post-impulse (the right side of the preceding
            # interval), while the right endpoint is pre-impulse (the left
            # side of this interval).  Keep that side with the candidate so
            # the selected metrics and returned states describe one state.
            candidate_side = "left" if fraction == 1.0 else "right"
            descriptor = (time_s, fraction in {0.0, 1.0}, index, len(fractions) - 2, candidate_side)
            if backend == "rust":
                pending.append(descriptor)
                cases.append(np.concatenate((relative_left, relative_right, [duration, fraction])))
            else:
                relative = _hermite_state(relative_left, relative_right, duration, fraction)
                distance = _stable_norm3(relative[:3])
                candidates.append((distance, *descriptor))
    if backend == "rust":
        for relative, descriptor in zip(hermite_batch(cases), pending, strict=True):
            candidates.append((_stable_norm3(relative[:3]), *descriptor))
    distance, time_s, boundary, interval_index, stationary_roots, winner_side = min(
        # A signed descent toward a neighbor rules out a minimum even if
        # Hermite evaluation rounds its range below the true minimum.
        candidates, key=lambda item: (item[1] in nonminima, item[0])
    )
    primary_state = _interpolate_prepared(
        primary, primary_times, primary_states, time_s, side=winner_side
    )
    secondary_state = _interpolate_prepared(
        secondary, secondary_times, secondary_states, time_s, side=winner_side
    )
    relative = primary_state - secondary_state
    # Recompute the metric from the same one-sided state returned to callers.
    # This keeps range-rate and miss-distance evidence internally consistent
    # even when an impulse lies at the winning interval boundary.
    distance = _stable_norm3(relative[:3])
    r_dot_v = _stable_dot3(relative[:3], relative[3:])
    result = {
        "time_s": time_s,
        "miss_distance_km": distance,
        "relative_speed_km_s": _stable_norm3(relative[3:]),
        "relative_position_eci_km": relative[:3].tolist(),
        "relative_velocity_eci_km_s": relative[3:].tolist(),
        "relative_position_dot_velocity_km2_s": r_dot_v,
        "relative_range_rate_km_s": None if distance <= 0.0 else r_dot_v / distance,
        "primary_state_eci_km_km_s": primary_state.tolist(),
        "secondary_state_eci_km_km_s": secondary_state.tolist(),
        "interval_start_s": float(breakpoints[interval_index]),
        "interval_end_s": float(breakpoints[interval_index + 1]),
        "at_search_boundary": bool(boundary and (time_s == start or time_s == stop)),
        "method": "piecewise_cubic_hermite_stationary_roots",
        "resources": {
            "intervals": int(breakpoints.size - 1),
            "distance_evaluations": evaluations,
            "winning_interval_stationary_roots": stationary_roots,
        },
    }
    if backend == "rust":
        result["numeric_backend"] = "rust"
    return result


def encounter_frame(
    relative_position_eci_km: Sequence[float], relative_velocity_eci_km_s: Sequence[float]
) -> dict[str, Any]:
    """Construct an orthonormal encounter frame with z along relative velocity."""

    position = np.asarray(relative_position_eci_km, dtype=float)
    velocity = np.asarray(relative_velocity_eci_km_s, dtype=float)
    if position.shape != (3,) or velocity.shape != (3,) or not np.all(np.isfinite(np.hstack((position, velocity)))):
        raise ConjunctionGeometryError("Encounter position and velocity must be finite three-vectors.")
    speed = _stable_norm3(velocity)
    if speed <= 1.0e-12:
        raise ConjunctionGeometryError("Encounter geometry requires nonzero relative velocity.")
    z_hat = velocity / speed
    # A small residual from subtracting nearly parallel vectors can point
    # along z. Construct the normal first so x stays in the encounter plane.
    normal = np.cross(z_hat, position)
    normal_norm = _stable_norm3(normal)
    if normal_norm <= max(1.0e-12, 8.0 * np.finfo(float).eps * _stable_norm3(position)):
        seed = np.array([1.0, 0.0, 0.0])
        if abs(float(seed @ z_hat)) > 0.9:
            seed = np.array([0.0, 1.0, 0.0])
        normal = np.cross(z_hat, seed)
    x_hat = np.cross(normal, z_hat)
    x_hat /= _stable_norm3(x_hat)
    y_hat = np.cross(z_hat, x_hat)
    basis = np.vstack((x_hat, y_hat, z_hat))
    coordinates = np.asarray([_stable_dot3(row, position) for row in basis], dtype=float)
    return {
        "basis_rows_eci": basis.tolist(),
        "relative_position_encounter_km": coordinates.tolist(),
        "plane_miss_km": coordinates[:2].tolist(),
        "along_relative_velocity_km": float(coordinates[2]),
        "orthonormality_max_abs_error": float(np.max(np.abs(basis @ basis.T - np.eye(3)))),
        "convention": "x=projected_miss,y=z_cross_x,z=relative_velocity",
    }


__all__ = [
    "ConjunctionGeometryError",
    "StateHistory",
    "encounter_frame",
    "interpolate_history",
    "refine_time_of_closest_approach",
]
