"""Bounded RIL storage and indexed, read-only playback. No simulation imports."""

from __future__ import annotations

import hashlib
import json
import math
import queue
import threading
from array import array
from bisect import bisect_right
from copy import deepcopy
from pathlib import Path

from .contracts import Error, index
from .views import PROFILE, ViewGrant

SCHEMA = "oel.ril.recording.v1"
BLOCK_ROWS = 32
MAX_ROW = 65536
MAX_BLOCK = BLOCK_ROWS * MAX_ROW
MAX_BLOCKS = 2048
MAX_BYTES = 256 << 20
MAX_INDEX = 1 << 20


def pack(data):
    return json.dumps(data, allow_nan=False, sort_keys=True, separators=(",", ":")).encode()


def digest(data):
    return hashlib.sha256(data).hexdigest()


def _read(path, limit):
    if path.is_symlink() or not path.is_file():
        raise Error("missing_recording_file")
    with path.open("rb") as stream:
        data = stream.read(limit + 1)
    if len(data) > limit:
        raise Error("recording_limit")
    return data


def _json(data):
    value = json.loads(data)
    if not isinstance(value, dict) or pack(value) != data:
        raise Error("invalid_recording")
    return value


def _write(path, data):
    with path.open("xb") as stream:
        stream.write(data)


class Blocks:
    """Single producer. A slow disk stops recording without delaying a step."""

    def __init__(self, root, limit):
        if type(limit) is not int or not 1 <= limit <= MAX_BYTES:
            raise Error("invalid_recording_budget")
        self.root = Path(root)
        self.root.mkdir(mode=0o700, parents=True, exist_ok=False)
        self.remaining = limit
        self.entries = []
        self.rows = []
        self.pending = queue.Queue(maxsize=64)
        self._queued_bytes = 0
        self._lock = threading.Lock()
        self.failed = False
        self.thread = threading.Thread(target=self._write_blocks, daemon=True)
        self.thread.start()

    def _write_blocks(self):
        while True:
            item = self.pending.get()
            if item is None:
                return
            if not self.failed:
                try:
                    _write(*item)
                except Exception:
                    self.failed = True
            with self._lock:
                self._queued_bytes -= len(item[1])

    def append(self, row):
        raw = pack(row) + b"\n"
        if self.failed:
            raise Error("recording_io")
        if len(raw) > min(self.remaining, MAX_ROW) or len(self.entries) >= MAX_BLOCKS:
            raise Error("recording_limit")
        self.remaining -= len(raw)
        self.rows.append((index(row["tick"]), raw))
        if len(self.rows) == BLOCK_ROWS:
            self._flush()

    def _flush(self):
        if not self.rows:
            return
        data = b"".join(raw for _, raw in self.rows)
        name = f"{len(self.entries):06d}.jsonl"
        with self._lock:
            if self._queued_bytes + len(data) > 8 << 20:
                raise Error("recording_backpressure")
            self._queued_bytes += len(data)
        try:
            self.pending.put_nowait((self.root / name, data))
        except queue.Full:
            raise Error("recording_backpressure") from None
        self.entries.append(dict(first=self.rows[0][0], last=self.rows[-1][0],
                                 count=len(self.rows), size=len(data), sha256=digest(data)))
        self.rows.clear()

    def close(self):
        if self.thread.is_alive():
            self.pending.put(None)
            self.thread.join()

    def seal(self, header, terminal):
        self._flush()
        self.close()
        if self.failed:
            raise Error("recording_io")
        data = pack(dict(header, blocks=self.entries, terminal=terminal))
        if len(data) > min(self.remaining, MAX_INDEX):
            raise Error("recording_limit")
        # The manifest is the commit point. Missing or torn manifests never open.
        _write(self.root / "manifest.json", data)
        return digest(data)


class Recording:
    """Verify all blocks before use. A seek returns detached data, never a writer."""

    def __init__(self, directory, expected_sha256):
        self._root = Path(directory)
        try:
            data = _read(self._root / "manifest.json", MAX_INDEX)
            if digest(data) != expected_sha256:
                raise Error("recording_digest")
            self._meta = _json(data)
            if self._meta["schema"] != SCHEMA or self._meta["view_schema"] != PROFILE:
                raise Error("recording_version")
            self._verify(len(data))
        except Error:
            raise
        except (KeyError, TypeError, ValueError, IndexError, OverflowError, RecursionError) as exc:
            raise Error("invalid_recording") from exc

    @property
    def manifest(self):
        return deepcopy(self._meta)

    def _block(self, number, start=0, stop=None):
        entry = self._meta["blocks"][number]
        data = _read(self._root / f"{number:06d}.jsonl", MAX_BLOCK)
        if digest(data) != entry["sha256"] or len(data) != entry["size"]:
            raise Error("block_digest")
        if not data.endswith(b"\n") or data.count(b"\n") != entry["count"]:
            raise Error("block_count")
        rows = data.split(b"\n")
        rows.pop()  # Trailing newline checked above.
        for raw in rows[start:stop]:
            if len(raw) >= MAX_ROW:
                raise Error("recording_limit")
            yield _json(raw)

    def _verify(self, size):
        meta = self._meta
        terminal = meta["terminal"]
        full = meta["mode"] == "reproducible"
        if meta["mode"] not in ("presentation", "reproducible") or not 1 <= len(meta["blocks"]) <= MAX_BLOCKS:
            raise Error("invalid_recording")
        ids = tuple(o["id"] for o in meta["catalog"])
        view = ViewGrant(meta["role"], ids, tuple(meta["channels"]), meta["minimum_ticks"])
        if full and (view.role != "recorder" or view.minimum_ticks != 1 or not terminal.get("review")):
            raise Error("invalid_recording")
        self._starts = []
        self._ticks = []
        inputs = hashlib.sha256()
        pilot_ticks = []
        last_event = None
        last_tick, last_time, cursor, count, losses = -1, -1., 0, 0, 0
        for n, block in enumerate(meta["blocks"]):
            if not 1 <= block["count"] <= BLOCK_ROWS or not 1 <= block["size"] <= MAX_BLOCK:
                raise Error("recording_limit")
            size += block["size"]
            if size > MAX_BYTES:
                raise Error("recording_limit")
            self._starts.append(block["first"])
            # The 19-digit wire ticks fit in unsigned 64 bits. Keep only
            # these validated positions, never the decoded mutable samples.
            ticks = array("Q")
            self._ticks.append(ticks)
            for i, row in enumerate(self._block(n)):
                tick, t = index(row["tick"]), row["time_s"]
                if (i == 0 and tick != block["first"] or tick <= last_tick or not math.isfinite(t)
                        or t <= last_time or not count and (tick or t) or row["skipped"] != tick - last_tick - 1):
                    raise Error("recording_gap")
                if tuple(o["id"] for o in row["objects"]) != ids:
                    raise Error("recording_catalog")
                if any(set(o) != {"id", *view.channels} - {"docking"} for o in row["objects"]):
                    raise Error("recording_channels")
                for event in row["events"]:
                    cursor += 1
                    last_event = event
                    if index(event["id"]) != cursor or not last_tick < index(event["tick"]) <= tick:
                        raise Error("recording_event_gap")
                if row["last_event"] != last_event or index(row["cursor"]) != cursor:
                    raise Error("recording_event_gap")
                if full:
                    flight = row["flight"]
                    if (row["skipped"] or flight["tick"] != row["tick"] or
                            (flight["input"] is None) != (flight["release"] is None)):
                        raise Error("recording_input_gap")
                    released = [c["id"] for c in row["commands"] if c["status"] == "released_to_stack"]
                    dispatched = [c["id"] for c in row["commands"] if c["status"] == "dispatched"]
                    expected = [flight["input"]["id"]] if flight["input"] is not None else []
                    if released != expected or dispatched != expected:
                        raise Error("recording_input_gap")
                    if flight["input"] is not None:
                        pilot_ticks.append(tick)
                        inputs.update(pack([tick, flight["input"]]))
                elif "flight" in row or "commands" in row:
                    raise Error("recording_channels")
                if row["status"] != ("completed" if tick == terminal["tick"] else "running"):
                    raise Error("incomplete_recording")
                ticks.append(tick)
                count += 1
                last_tick, last_time = tick, t
                losses += row["skipped"]
            if last_tick != block["last"]:
                raise Error("block_index")
        if full and terminal["phase"] != row["phase"]:
            raise Error("recording_outcome")
        if full and (inputs.hexdigest() != terminal["input_sha256"] or pilot_ticks != terminal["pilot_ticks"]):
            raise Error("recording_input_gap")
        if (terminal["status"] != "completed" or row["status"] != "completed" or terminal["tick"] != last_tick
                or terminal["rows"] != count or terminal["omitted_ticks"] != losses or terminal["events"] != cursor):
            raise Error("incomplete_recording")

    def frames(self):
        """Iterate from baseline in bounded memory, rechecking every disk read."""
        for number in range(len(self._starts)):
            yield from self._block(number)

    def seek(self, run_id, tick):
        """Restore the last recorded baseline at or before tick, plus its predecessor."""
        if run_id != self._meta["run_id"]:
            raise Error("recording_run")
        if type(tick) is not int or not 0 <= tick <= self._meta["terminal"]["tick"]:
            raise Error("recording_tick")
        number = bisect_right(self._starts, tick) - 1
        # Recheck the entire block digest on every read. Only the two
        # requested rows need decoding, including across block boundaries.
        position = bisect_right(self._ticks[number], tick) - 1
        if position:
            previous, current = self._block(number, position - 1, position + 1)
        else:
            current, = self._block(number, 0, 1)
            previous = next(self._block(number - 1, -1)) if number else None
        return dict(run_id=run_id, requested_tick=tick, catalog=deepcopy(self._meta["catalog"]),
                    previous=previous, baseline=current, controls=[])
