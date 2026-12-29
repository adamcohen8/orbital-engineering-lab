"""Compare the same manual docking trace across delivery modes and score fresh callbacks."""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from contextlib import ExitStack
from numbers import Integral
from pathlib import Path

from sim import ril
from sim.ril.pilot import CONTROLS, PilotClient, PilotGrant
from sim.ril.profiling import StepProbe
from sim.ril.timing import distribution
from sim.ril.worker import Worker

from .endurance import CHANNELS, VIEW, _line, _sample, command, profile

MODES = ("unobserved", "embedded", "attached", "disconnected", "stalled", "supervised")
CONTINUOUS = ("embedded", "attached", "supervised")


def reference(path, mode):
    """Unpaced. An unobserved owner still publishes internally but has no read grants."""
    if mode not in MODES:
        raise ValueError("Unknown delivery mode")
    cfg, steps, period = profile(path)
    grant = PilotGrant("chaser", CONTROLS, steps)
    events = []
    skipped = 0
    trace = hashlib.sha256()
    with ExitStack() as stack:
        if mode == "supervised":
            owner = flight = stack.enter_context(Worker(path, VIEW, seed=123, pilot=grant, profile=True))
            pilot = stack.enter_context(PilotClient.connect(owner.pilot_invitation))
            invitation = owner.invitation
            probe = None
        else:
            owner = stack.enter_context(ril.Runtime.open(cfg, seed=123))
            flight = owner.enable_pilot(grant)
            pilot = stack.enter_context(flight.local())
            probe = stack.enter_context(StepProbe(owner))
            if mode not in ("unobserved", "embedded"):
                invitation = owner.listen(VIEW)
        row = None
        if mode != "unobserved":
            view = stack.enter_context(owner.local_client(VIEW) if mode == "embedded"
                                       else ril.Client.connect(invitation))
            row = view.subscribe(objects=VIEW.objects, channels=CHANNELS)
            trace.update(_line(_sample(flight.frame, row)))
            if mode == "disconnected":
                cursor = view.bookmark()
                view.close()
                owner.stop_listening(invitation)
        start = time.monotonic()
        for i in range(1, steps + 1):
            values = command(i, period)
            if values:
                pilot.submit(str(i), values, for_tick=i)
            tick = probe.step().step_index if probe else owner.step()
            if tick != i or owner.done != (i == steps):
                raise RuntimeError("Unexpected physics interval or terminal state")
            if mode == "unobserved" or (mode in ("disconnected", "stalled") and i != steps):
                continue
            if mode == "disconnected":
                view = stack.enter_context(ril.Client.connect(owner.listen(VIEW)))
                row = view.resume(cursor)
            else:
                row = view.poll()
            if not row or int(row["tick"]) != i:
                raise RuntimeError("Missing observation")
            events.extend(row["events"])
            skipped += row["skipped"]
            trace.update(_line(_sample(flight.frame, row)))
        elapsed = time.monotonic() - start
        if row and (row["status"] != "completed" or view.poll() is not None):
            raise RuntimeError("Incorrect terminal delivery")
        stats = probe.latest if probe else owner.profile
    return dict(mode=mode, ticks=steps, elapsed_s=elapsed, period_ns=period, history_sha256=stats["history_sha256"],
                trace_sha256=trace.hexdigest() if mode in CONTINUOUS else None,
                events=events if row else None, skipped=skipped, status=row["status"] if row else None,
                phase=row["phase"] if row else None)


def compare(results):
    """Compare deterministic fields shared by the requested delivery modes."""
    if not results or len({r["mode"] for r in results}) != len(results):
        raise ValueError("Supply one result per delivery mode")
    for result in results:
        mode = result["mode"]
        if mode not in MODES:
            raise ValueError("Unknown delivery mode")
        if (not result.get("history_sha256")
                or any(type(result.get(k)) is not int or result[k] <= 0 for k in ("ticks", "period_ns"))
                or (mode in CONTINUOUS and not result.get("trace_sha256"))
                or (mode != "unobserved" and (not isinstance(result.get("events"), list)
                                             or not result.get("phase") or result.get("status") != "completed"))):
            raise RuntimeError("Missing terminal evidence")
    for field in ("history_sha256", "trace_sha256", "events", "status", "phase", "ticks", "period_ns"):
        values = [r[field] for r in results if r[field] is not None]
        if any(v != values[0] for v in values):
            raise RuntimeError(f"Delivery modes disagree on {field}")


def _clock_count(value):
    # Only distinct source ticks can count as fresh poses. Keep interpolated
    # display times and missing timestamps out of the qualification window.
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise ValueError("Expected integer source ticks and monotonic nanoseconds")
    return int(value)


def callbacks(draws, *, start_ns, end_ns, last_tick, warmup=0):
    """Score distinct (tick, monotonic_ns) draws against the full eligible window.

    Include missed ticks on both edges. Rates use the later of the intended end,
    actual owner completion and last draw. Supply the first two via end_ns.
    """
    start_ns, end_ns = _clock_count(start_ns), _clock_count(end_ns)
    last_tick, warmup = _clock_count(last_tick), _clock_count(warmup)
    if start_ns >= end_ns or not 0 <= warmup < last_tick:
        raise ValueError("Invalid observation window")
    previous = warmup
    stamps = []
    longest = 0
    for tick, stamp in draws:
        tick, stamp = _clock_count(tick), _clock_count(stamp)
        if tick <= warmup:
            continue
        if not previous < tick <= last_tick or stamp < start_ns or (stamps and stamp <= stamps[-1]):
            raise ValueError("Expected ordered, distinct fresh draws")
        longest = max(longest, tick - previous - 1)
        stamps.append(stamp)
        previous = tick
    eligible = last_tick - warmup
    duration = (max(end_ns, stamps[-1] if stamps else end_ns) - start_ns) / 1e9
    gaps = [(b - a) / 1e6 for a, b in zip(stamps, stamps[1:])]
    gap = distribution(gaps)
    rate = len(stamps) / duration
    coverage = len(stamps) / eligible
    return dict(eligible=eligible, drawn=len(stamps), elapsed_s=duration, fresh_hz=rate, coverage=coverage,
                skipped=eligible - len(stamps), consecutive_misses=max(longest, last_tick - previous),
                stalls=sum(g > 33.4 for g in gaps), gap_ms=gap, terminal_drawn=previous == last_tick,
                cadence_pass=bool(gaps and rate >= 59 and coverage >= .99 and gap["p95"] <= 25 and gap["p99"] <= 33.4))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--mode", choices=MODES, action="append")
    args = parser.parse_args()
    results = []
    for mode in args.mode or MODES:
        result = reference(args.config, mode)
        print(json.dumps(result, allow_nan=False), flush=True)
        results.append(result)
    compare(results)


if __name__ == "__main__":
    main()
