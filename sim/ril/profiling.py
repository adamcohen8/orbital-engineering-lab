"""Opt-in owner diagnostics. Never include timestamps in the trajectory digest."""

from __future__ import annotations

import gc
import hashlib
import json
import time
from contextlib import AbstractContextManager


class StepProbe(AbstractContextManager):
    """One per qualification run. Retain only the latest timing and a running hash."""

    def __init__(self, runtime):
        self.runtime = runtime
        self.digest = hashlib.sha256()
        self.latest = None
        self._started = None
        self._capture(runtime.session.current_snapshot())

    def _capture(self, snapshot):
        host = self.runtime
        sample = host._stream.latest
        flight = host._flight
        frame = flight.frame if flight else {}
        row = [snapshot.step_index, snapshot.time_s,
               {name: list(map(float, state)) for name, state in snapshot.truth.items()},
               frame.get("input"), frame.get("release"), frame.get("applied"),
               sample.phase, sample.status, sample.cursor,
               [event for event in sample.events if event[-1] == sample.tick]]
        self.digest.update(json.dumps(row, sort_keys=True, allow_nan=False, separators=(",", ":")).encode())
        self.digest.update(b"\n")

    def _collection(self, phase, info):
        if phase == "start":
            self._started = time.monotonic_ns()
        elif self._started is not None:
            self._gc_ns += time.monotonic_ns() - self._started
            self._generation = max(self._generation, info["generation"])
            self._started = None

    def __enter__(self):
        self._gc_ns = 0
        self._generation = -1
        gc.callbacks.append(self._collection)
        return self

    def __exit__(self, *exc):
        gc.callbacks.remove(self._collection)

    def step(self):
        """Include the session, pilot and stream swap. Exclude hashing and owner IPC."""
        self._gc_ns = 0
        self._generation = -1
        start = time.monotonic_ns()
        cpu = time.thread_time_ns()
        snapshot = self.runtime.step()
        elapsed = time.thread_time_ns() - cpu
        end = time.monotonic_ns()
        timings = dict(start_ns=start, capture_ns=round(self.runtime._stream.latest.captured * 1e9),
                       end_ns=end, cpu_ns=elapsed, gc_ns=self._gc_ns, generation=self._generation)
        self._capture(snapshot)
        self.latest = dict(timings, history_sha256=self.digest.hexdigest())
        return snapshot
