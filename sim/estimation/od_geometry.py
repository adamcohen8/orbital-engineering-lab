"""Ideal, uncorrected geometric signal events in a common inertial frame.

Endpoints return Cartesian states and optional position partials at fixed time
in a common parameter order. No caching across estimate revisions.
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
from decimal import Decimal, localcontext
from typing import Callable

import numpy as np

from .od_dynamics import _seconds, _vector

C = 299792.458  # km/s, exact


@dataclass(frozen=True)
class SignalEndpoint:
    name: str
    frame: str
    coverage_s: tuple[float, float]
    state_at: Callable
    corrections: str
    partials_at: Callable | None = None

    def __post_init__(self):
        if self.frame not in ("SSB/J2000/TDB", "ideal-EM/inertial/model-s"):
            raise ValueError("Use a common barycentric inertial frame and time scale")
        if self.corrections != "NONE" or not self.name.strip():
            raise ValueError("Named geometric endpoints with corrections NONE required")
        if _seconds(self.coverage_s[0]) >= _seconds(self.coverage_s[1]):
            raise ValueError("Invalid signal coverage")

    def at(self, t):
        if not self.coverage_s[0] <= _seconds(t) <= self.coverage_s[1]:
            raise ValueError(f"Missing signal coverage for {self.name}")
        state = _vector(self.state_at(t))
        if np.linalg.norm(state[3:]) >= C:
            raise ValueError("Invalid signal endpoint speed")
        return state

    def partials(self, t, n):
        value = np.zeros((3, n)) if n == 0 or self.partials_at is None else np.asarray(self.partials_at(t), dtype=float)
        if value.shape != (3, n) or not np.isfinite(value).all():
            raise ValueError("Invalid endpoint position partials")
        return value


@dataclass(frozen=True)
class SignalLeg:
    transmitter: str
    receiver: str
    transmit_s: float
    receive_s: float
    distance_km: float
    sightline: np.ndarray  # receiver toward transmitter


@dataclass(frozen=True)
class SignalPath:
    legs: tuple[SignalLeg, ...]
    available_s: float
    geometric_km: float
    partials_km: dict[str, float]
    turnaround_s: float


def solve_retarded_leg(receiver_km, emitter_at, receive_s, *, delay_s=0.0, tolerance_s=1e-10, max_iterations=20):
    """Common geometric iteration for an ideal leg or a fixed additional path delay.

    Keep the duration separate from absolute elapsed seconds. The emitter
    may supply either an inertial position or its full Cartesian state.
    """
    if _seconds(delay_s) < 0 or _seconds(tolerance_s) <= 0 or type(max_iterations) is not int or max_iterations <= 0:
        raise ValueError("Invalid signal leg delay or iteration limits")
    tau = delay_s
    for _ in range(max_iterations):
        tt = receive_s - tau
        transmitter = np.asarray(emitter_at(tt), dtype=float)
        if transmitter.shape not in ((3,), (6,)) or np.shape(receiver_km) != (3,):
            raise ValueError("Expected Cartesian signal endpoints")
        delta = receiver_km - transmitter[:3]
        distance = np.linalg.norm(delta)
        if distance == 0 or not np.isfinite(distance):
            raise ValueError("Undefined signal direction")
        updated = distance / C + delay_s
        if abs(updated - tau) <= tolerance_s:
            return tt, transmitter, delta, float(distance)
        tau = updated
    raise ValueError("Light time did not converge")


def compensated_leg_delay_s(
    transmitter_state, receiver_state, *, transmit_offset_s=0.0, receive_offset_s=0.0
) -> Decimal:
    """Recompute one solved geometric light time for carrier-phase differencing.

    Supply geometric Cartesian states in a common inertial frame (km, km/s)
    at the actual ephemeris sample times. Offsets are solved event time minus
    sample time, in seconds, computed against a nearby epoch. They compensate
    only the rounding of ephemeris times via first-order position increments.
    This does not solve events or add clock, hardware or media delays.

    Keep the returned Decimal through the subtraction of the start and stop
    delays. Converting either absolute delay to float first loses precision.
    """

    def position(state, offset):
        x = _vector(state)
        dt = _seconds(offset)
        if abs(dt) > 1e-6 or np.linalg.norm(x[3:]) >= C:
            raise ValueError("Expected sub-microsecond rounding and subluminal endpoint speeds")
        return [Decimal(float(r)) + Decimal(dt) * Decimal(float(v)) for r, v in zip(x[:3], x[3:])]

    with localcontext() as ctx:
        ctx.prec = 45
        tx = position(transmitter_state, transmit_offset_s)
        rx = position(receiver_state, receive_offset_s)
        squared = sum((a - b) ** 2 for a, b in zip(tx, rx))
        if not squared:
            raise ValueError("Undefined signal direction")
        return squared.sqrt() / Decimal("299792.458")


def predict_signal(
    endpoints,
    receive_s,
    *,
    available_s=None,
    turnaround_s=0.0,
    parameters=(),
    tolerance_s=1e-10,
    max_iterations=20,
    occultors=(),
):
    """One leg or two with fixed relay delay. Return total geometric path length.

    Elapsed seconds use one shared time origin (J2000 for SSB). Occultors are
    (endpoint, radius_km) pairs with linear center motion over each leg.
    """
    tr = _seconds(receive_s)
    available = tr if available_s is None else _seconds(available_s)
    delay = _seconds(turnaround_s)
    if available < tr or delay < 0 or len(endpoints) not in (2, 3) or (len(endpoints) == 2 and delay):
        raise ValueError("Invalid signal events")
    if _seconds(tolerance_s) <= 0 or type(max_iterations) is not int or max_iterations <= 0:
        raise ValueError("Invalid iteration limits")
    if len(set(parameters)) != len(parameters) or any(not name.strip() for name in parameters):
        raise ValueError("Expected unique signal parameters")
    if len({p.frame for p in endpoints}) != 1:
        raise ValueError("Signal frames differ")
    legs = []
    n = len(parameters)
    dtr = np.zeros(n)
    for i in reversed(range(len(endpoints) - 1)):
        tx, rx = endpoints[i : i + 2]
        receiver = rx.at(tr)
        tt, transmitter, delta, distance = solve_retarded_leg(
            receiver[:3], tx.at, tr, tolerance_s=tolerance_s, max_iterations=max_iterations
        )
        for center, radius in occultors:
            if center.frame != tx.frame or _seconds(radius) <= 0:
                raise ValueError("Invalid occultor")
            start = transmitter[:3] - center.at(tt)[:3]
            segment = receiver[:3] - center.at(tr)[:3] - start
            length2 = segment @ segment
            u = 0 if length2 == 0 else np.clip(-start @ segment / length2, 0.0, 1.0)
            if np.linalg.norm(start + u * segment) < radius:
                raise ValueError("Occulted signal")
        unit = delta / distance
        # Differentiate c(tr-tt) = |r_rx(tr)-r_tx(tt)|, then carry the
        # resulting transmit derivative back through a constant relay delay.
        dr = rx.partials(tr, n) - tx.partials(tt, n)
        dtr = ((C - unit @ receiver[3:]) * dtr - unit @ dr) / (C - unit @ transmitter[3:])
        legs.append(SignalLeg(tx.name, rx.name, tt, tr, float(distance), -unit))
        tr = tt - delay
    if not np.isfinite(dtr).all():
        raise ValueError("Nonfinite light-time partial")
    return SignalPath(
        tuple(reversed(legs)),
        available,
        sum(x.distance_km for x in legs),
        dict(zip(parameters, -C * dtr, strict=True)),
        delay,
    )


def integrated_doppler(endpoints, start_s, stop_s, *, frequency_segments, ratio=1.0, **kwargs):
    """Mean received minus nominal Hz, phase-continuous piecewise constant uplink.

    The same reference oscillator is integrated on transmit and receive
    intervals. Segments are contiguous (start, stop, Hz). No phase resets.
    """
    a, b = _seconds(start_s), _seconds(stop_s)
    if b <= a or _seconds(ratio) <= 0:
        raise ValueError("Invalid count interval or frequency ratio")
    first, last = (predict_signal(endpoints, t, **kwargs) for t in (a, b))
    segments = tuple(tuple(map(_seconds, row)) for row in frequency_segments)
    previous = None
    for left, right, hz in segments:
        if left >= right or hz <= 0 or (previous is not None and previous != left):
            raise ValueError("Invalid frequency history")
        previous = right
    t0, t1 = first.legs[0].transmit_s, last.legs[0].transmit_s
    if not segments or segments[0][0] > t0 or segments[-1][1] < b or t1 <= t0:
        raise ValueError("Missing count coverage")
    # Cancel the common carrier analytically, retaining small range changes.
    base = segments[0][2]
    cycles = base * (first.geometric_km - last.geometric_km) / C
    for left, right, hz in segments:

        def overlap(lo, hi, left=left, right=right):
            return max(0.0, min(right, hi) - max(left, lo))

        cycles += (hz - base) * (overlap(t0, t1) - overlap(a, b))
    return ratio * cycles / (b - a), first, last


def circular_endpoint(name, model, initial):
    """A fresh inertial endpoint for one revision of an ideal Earth-Moon arc.

    The six optional columns are partials in native initial Cartesian order.
    No interpolation or reuse across revisions or discontinuities.
    """
    from .od_dynamics import CircularEarthMoon

    if not isinstance(model, CircularEarthMoon):
        raise ValueError("Ideal circular dynamics required")
    prior = model.native(initial)

    def state_and_partials(t):
        native = model.transition(prior.state, prior.frame.elapsed_s, t)
        return model.transform_transition(native, prior.frame, model.frame(t, axes="inertial"))

    return SignalEndpoint(
        name,
        "ideal-EM/inertial/model-s",
        (prior.frame.elapsed_s, model.duration_s),
        lambda t: state_and_partials(t).state,
        "NONE",
        lambda t: state_and_partials(t).stm[:3],
    )


def doppler_partials(first, last, start_hz, end_hz, *, ratio=1.0):
    """Frequency derivatives for a fixed receiver count and fixed turnaround.

    Supply uplink frequencies at the two transmit events. A derivative is
    undefined at a phase-rate jump, so use only within smooth segments.
    """
    duration = last.legs[-1].receive_s - first.legs[-1].receive_s
    if duration <= 0 or min(_seconds(start_hz), _seconds(end_hz), _seconds(ratio)) <= 0:
        raise ValueError("Invalid count or uplink frequency")
    if (
        first.partials_km.keys() != last.partials_km.keys()
        or first.turnaround_s != last.turnaround_s
        or [(x.transmitter, x.receiver) for x in first.legs] != [(x.transmitter, x.receiver) for x in last.legs]
    ):
        raise ValueError("Incompatible signal paths")
    return {
        k: ratio * (start_hz * v - end_hz * last.partials_km[k]) / (C * duration) for k, v in first.partials_km.items()
    }


def planetary_endpoint(name, model, initial, center, *, clock=None):
    """Translate a physical-center arc to SSB using a geometric center endpoint.

    The supplied center must be named with the model's NAIF identity. Both
    endpoints use TDB seconds past J2000. The default is the planetary plan's
    TT/TDB approximation. Supply a bound signal clock for a separate mapping.
    """
    from .od_dynamics import PlanetaryONP

    if not isinstance(model, PlanetaryONP) or center.name != model.origin or center.frame != "SSB/J2000/TDB":
        raise ValueError("Expected physical planetary center in SSB/J2000/TDB")
    if center.partials_at is not None:
        raise ValueError("Planetary endpoint requires a fixed origin ephemeris")
    prior = model.native(initial)
    start = prior.frame.elapsed_s
    frame = model.engine.plan.environment.gravity_frame
    if clock is None:
        tdb = frame.elapsed_tdb_s
    else:

        def tdb(t):
            return _seconds(clock(frame.initial_tt_s + t))

    lower, upper = tdb(start), tdb(model.duration_s)

    def elapsed(et):
        t = start + (et - lower)
        for _ in range(4):
            t = min(model.duration_s, max(start, t))
            correction = et - tdb(t)
            if abs(correction) <= max(1.0e-9, abs(np.spacing(et))):
                return t
            t += correction
        raise ValueError("Planetary epoch inversion failed")

    return SignalEndpoint(
        name,
        center.frame,
        (max(lower, center.coverage_s[0]), min(upper, center.coverage_s[1])),
        lambda et: center.at(et) + model.propagate(prior.state, start, elapsed(et)),
        "NONE",
        lambda et: model.transition(prior.state, start, elapsed(et)).stm[:3],
    )


@contextmanager
def spice_signal_clock(kernels):
    """Bind signal TDT to TDB conversion to a verified, explicit NAIF session.

    Both arguments and results use seconds past J2000 in their own scale.
    Construct and consume endpoints inside this context.
    """
    from sim.data_io.spice import kernel_session

    with kernel_session(kernels) as (spice, receipts):
        active = True

        def convert(tt):
            if not active:
                raise ValueError("Signal clock session closed")
            return _seconds(spice.unitim(_seconds(tt), "TDT", "TDB"))

        try:
            yield convert, receipts
        finally:
            active = False
