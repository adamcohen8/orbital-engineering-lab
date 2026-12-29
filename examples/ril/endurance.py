"""Supervise a trusted manual docking run with two displays and a streaming recorder."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import threading
import time
from contextlib import ExitStack
from pathlib import Path

from sim import ril
from sim.api import SimulationConfig
from sim.ril.pilot import CONTROLS, PilotClient, PilotGrant
from sim.ril.worker import Worker

from .pilot import VIEW, scripted

CHANNELS = ("pose", "velocity", "docking")


def _line(value):
    return json.dumps(value, allow_nan=False, separators=(",", ":"), sort_keys=True).encode() + b"\n"


def _sample(frame, update):
    return dict(tick=update["tick"], time_s=update["time_s"], objects=update["objects"],
                phase=update["phase"], events=update["events"], status=update["status"],
                command=frame["input"], release=frame["release"], applied=frame["applied"])


def _counts():
    try:
        import psutil
    except ImportError:
        return dict(threads=threading.active_count(), descriptors=None, rss_bytes=None)
    proc = psutil.Process()
    handles = proc.num_handles() if os.name == "nt" else proc.num_fds()
    return dict(threads=threading.active_count(), descriptors=handles, rss_bytes=proc.memory_info().rss)


def profile(path):
    config = SimulationConfig.from_yaml(path)
    sim = config.scenario.simulator
    dt = sim.dt_s
    count = round(sim.duration_s / dt)
    if dt not in (.05, .016666667) or not 1 <= count <= 216000 or not math.isclose(
            sim.duration_s, count * dt, abs_tol=1e-9, rel_tol=0):
        raise ValueError("Use a whole number of 20 or nominal 60 Hz manual docking intervals")
    return config, count, round(dt * 1e9)


def command(tick, period):
    return scripted("corrected", tick if period == 50000000 else (tick + 2) // 3)


def trial(path, output, *, paced=True, reconnect=600, max_bytes=512 << 20, max_rss=8 << 30):
    """One continuous session. Never accumulate the physical history in the client."""
    if any(type(x) is not int or x <= 0 for x in (reconnect, max_bytes, max_rss)):
        raise ValueError("Expected positive reconnect interval and budgets")
    path = path.resolve(strict=True)
    _, steps, period = profile(path)
    grant = PilotGrant("chaser", CONTROLS, steps)
    output.mkdir(exist_ok=False, parents=True)
    digest = hashlib.sha256()
    before = _counts()
    counts = [0, 0]
    cursors = [0, 0]
    events = []
    rejoins = released = misses = worst_lag = 0
    with ExitStack() as stack:
        log = stack.enter_context((output / "history.jsonl").open("xb"))
        resources = stack.enter_context((output / "usage.jsonl").open("xb"))
        worker = stack.enter_context(Worker(path, VIEW, seed=123, pilot=grant))
        pilot = stack.enter_context(PilotClient.connect(worker.pilot_invitation))

        def join():
            client = ril.Client.connect(worker.invitation)
            row = client.subscribe(objects=VIEW.objects, channels=CHANNELS)
            return client, row

        views = []
        for _ in counts:
            reader, _ = join()
            views.append(stack.enter_context(reader))
        recorder, row = join()
        stack.callback(lambda: recorder.close())
        identity = {k: recorder.capabilities[k] for k in ("engine", "config_sha256", "session", "transport")}
        start = time.monotonic_ns()
        for i in range(steps + 1):
            due = start + i * period
            if i:
                if paced:
                    time.sleep(max(0, due - time.monotonic_ns()) / 1e9)
                values = command(i, period)
                if values:
                    pilot.submit(str(i), values, for_tick=i)
                if worker.step() != i:
                    raise RuntimeError("Missing solver step")
                if values:
                    if pilot.receipt(str(i))["status"] != "released_to_stack":
                        raise RuntimeError("Missing pilot release")
                    released += 1
                row = recorder.poll()
            if not row or row["tick"] != str(i) or row["skipped"] or worker.frame["tick"] != str(i):
                raise RuntimeError("Recorder discontinuity")
            if worker.done != (i == steps):
                raise RuntimeError("Unexpected run duration")
            events.extend(row["events"])
            data = _line(_sample(worker.frame, row))
            if log.tell() + resources.tell() + len(data) > max_bytes:
                raise RuntimeError("Trace budget exceeded")
            log.write(data)
            digest.update(data)
            for j, stride in enumerate((4, 12)):
                if i and (i % stride == 0 or worker.done):
                    sample = views[j].poll()
                    offset = cursors[j]
                    if (not sample or sample["tick"] != str(i) or sample["status"] != row["status"]
                            or sample["objects"] != row["objects"] or sample["events"] != events[offset:]):
                        raise RuntimeError("Observer divergence")
                    cursors[j] += len(sample["events"])
                    counts[j] += 1
            if i and i % reconnect == 0 and not worker.done:
                resume = recorder.bookmark()
                recorder.close()
                recorder = ril.Client.connect(worker.invitation)
                baseline = recorder.resume(resume)
                if baseline["tick"] != str(i) or baseline["events"] or baseline["objects"] != row["objects"]:
                    raise RuntimeError("Bad reconnect baseline")
                rejoins += 1
            lag = time.monotonic_ns() - due
            misses += int(paced and lag > period)
            worst_lag = max(worst_lag, lag)
            if i % 200 == 0 or worker.done:
                usage = worker.usage()
                if usage["peak_rss_bytes"] > max_rss:
                    raise RuntimeError("Worker peak RSS budget exceeded")
                entry = _line(dict(tick=i, usage=usage, parent=_counts(), lag_ns=lag, trace_bytes=log.tell()))
                if log.tell() + resources.tell() + len(entry) > max_bytes:
                    raise RuntimeError("Trace budget exceeded")
                resources.write(entry)
                resources.flush()
                log.flush()
        elapsed = (time.monotonic_ns() - start) / 1e9
        if row["status"] != "completed" or recorder.poll() is not None or cursors != [len(events)] * 2:
            raise RuntimeError("Missing terminal delivery")
        size = log.tell() + resources.tell()
        shutdown = time.monotonic()
    result = dict(schema="oel.ril.endurance.v1", platform=platform.platform(), python=platform.python_version(),
                  identity=identity, bridge=worker.identity, source_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                  shutdown_s=time.monotonic() - shutdown, exit_code=worker.process.returncode,
                  shutdown_forced=worker.shutdown_forced, elapsed_s=elapsed, history_sha256=digest.hexdigest(),
                  ticks=steps, period_ns=period,
                  paced=paced, trace_bytes=size, max_bytes=max_bytes, rss_limit=max_rss, worker=usage,
                  observer_polls=counts, reconnects=rejoins, releases=released, events=events,
                  status=row["status"], phase=row["phase"], before=before, after=_counts(),
                  late_steps=misses, worst_lag_ns=worst_lag)
    (output / "result.json").write_bytes(_line(result))
    if result["exit_code"] != 0 or result["shutdown_forced"]:
        raise RuntimeError(f"Worker shutdown failed (exit {result['exit_code']}, forced={result['shutdown_forced']})")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--unpaced", action="store_true")
    parser.add_argument("--reconnect", type=int, default=600)
    parser.add_argument("--repeat", type=int, default=1)
    parser.add_argument("--trace-mib", type=int, default=512)
    parser.add_argument("--worker-mib", type=int, default=8192)
    args = parser.parse_args()
    if not 1 <= args.repeat <= 100:
        parser.error("Use 1 to 100 separate sessions")
    if args.repeat > 1:
        args.output.mkdir(parents=True, exist_ok=False)
    digest = None
    for index in range(args.repeat):
        output = args.output if args.repeat == 1 else args.output / str(index)
        result = trial(args.config, output, paced=not args.unpaced, reconnect=args.reconnect,
                       max_bytes=args.trace_mib << 20, max_rss=args.worker_mib << 20)
        print(json.dumps(result), flush=True)
        if index and result["history_sha256"] != digest:
            raise RuntimeError("Deterministic history changed on restart")
        digest = result["history_sha256"]


if __name__ == "__main__":
    main()
