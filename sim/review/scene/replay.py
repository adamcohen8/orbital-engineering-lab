"""Pinned, optional engineering timelines. Also shipped in standalone Blender Python."""

from __future__ import annotations

import json
import math
from bisect import bisect_left, bisect_right
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType

from .codec import _bytes, _digest

VERSION = "oel.scene.replay.v1"
MAX_BYTES = 32_000_000
MAX_RECORDS = 60_000
_COMMAND_KEYS = ("object_id", "command_source_id", "command_boot_id", "command_sequence")


def _time(t):
    if type(t) not in (float, int) or not math.isfinite(t):
        raise ValueError("Expected finite elapsed seconds")
    return t


def _hash(s):
    return isinstance(s, str) and len(s) == 64 and all(c in "0123456789abcdef" for c in s)


@dataclass(frozen=True)
class Record:
    layer: str
    key: str
    epoch_s: float
    available_s: float
    end_s: float | None
    _data: bytes

    @property
    def data(self):
        """A detached copy so later edits cannot alter an earlier presentation."""
        return json.loads(self._data)

    def age_s(self, t):
        if _time(t) < self.available_s:
            raise ValueError("Record unavailable at this time")
        return t - self.epoch_s


class Replay:
    """Read exact samples, half-open windows and newly available evidence independently."""

    def __init__(self, raw, digest, selection):
        if len(raw) > MAX_BYTES or _digest(raw) != digest:
            raise ValueError("Replay size or SHA-256 mismatch")
        doc = json.loads(raw)
        if not isinstance(doc, dict) or set(doc) != {
            "schema",
            "source_sha256",
            "manifest_sha256",
            "interval_s",
            "context",
            "missing",
            "records",
        }:
            raise ValueError("Unexpected replay fields")
        if (
            not isinstance(doc["records"], list)
            or not isinstance(doc["context"], dict)
            or not isinstance(doc["missing"], dict)
        ):
            raise ValueError("Invalid replay collections")
        if _bytes(doc) != raw or doc.get("schema") != VERSION or not _hash(doc["source_sha256"]):
            raise ValueError("Invalid replay header or noncanonical data")
        bound = selection.verified_digest() if selection is not None else None
        if bound != doc["manifest_sha256"] or (bound and doc["source_sha256"] != selection.source.database_sha256):
            raise ValueError("Replay selection or source mismatch")
        self.digest = digest
        self.manifest_sha256 = bound
        self.source_sha256 = doc["source_sha256"]
        self.start_s, self.stop_s = map(_time, doc["interval_s"])
        if self.start_s > self.stop_s or (bound and tuple(selection.interval_s) != (self.start_s, self.stop_s)):
            raise ValueError("Invalid replay interval")
        self._meta = _bytes(doc["context"])
        self.missing = MappingProxyType(doc["missing"])
        series = {}
        ids = set()
        if len(doc["records"]) > MAX_RECORDS:
            raise ValueError("Replay record budget exceeded")
        for name, key, epoch, available, end, data in doc["records"]:
            if (
                not all(isinstance(v, str) and v for v in (name, key))
                or (name, key) in ids
                or not isinstance(data, dict)
            ):
                raise ValueError("Ambiguous replay identity or invalid fields")
            ids.add((name, key))
            if (
                not self.start_s <= _time(available) <= self.stop_s
                or _time(epoch) > available
                or (end is not None and _time(end) <= available)
            ):
                raise ValueError("Invalid replay clock order")
            series.setdefault(name, []).append(Record(name, key, epoch, available, end, _bytes(data)))
        self.layers = MappingProxyType(
            {n: tuple(sorted(rows, key=lambda r: r.available_s)) for n, rows in series.items()}
        )
        self._recorded_layers = self.layers
        self._command_lookup = None
        self._times = {n: tuple(r.available_s for r in rows) for n, rows in self.layers.items()}
        self._span = {
            n: max((r.end_s or r.available_s) - r.available_s for r in rows) for n, rows in self.layers.items()
        }

    @property
    def context(self):
        return json.loads(self._meta)

    def require(self, name):
        if name not in self.layers:
            raise ValueError(f"{name} unavailable. {self.missing.get(name, 'Layer absent or outside selection')}")
        return self.layers[name]

    def _check(self, t):
        if not self.start_s <= _time(t) <= self.stop_s:
            raise ValueError("Time outside replay")

    def between(self, name, previous_s, t):
        """(previous, t]. A cut with no prior clock selects only the exact instant."""
        self._check(t)
        times = self._times.get(name, ())
        if previous_s is None:
            left = bisect_left(times, t)
        else:
            self._check(previous_s)
            if previous_s > t:
                raise ValueError("Start a new segment for reverse time")
            left = bisect_right(times, previous_s)
        return self.layers.get(name, ())[left : bisect_right(times, t)]

    def at(self, name, t):
        self._check(t)
        times = self._times.get(name, ())
        left = bisect_left(times, math.nextafter(t - self._span.get(name, 0), -math.inf))
        return tuple(
            r
            for r in self.layers.get(name, ())[left : bisect_right(times, t)]
            if (r.end_s is None and r.available_s == t) or (r.end_s is not None and t < r.end_s)
        )

    def history(self, name, t):
        self._check(t)
        return self.layers.get(name, ())[: bisect_right(self._times.get(name, ()), t)]

    def frames(self, playback):
        """Account for every record between recorded poses. Never redispatch a hold."""
        if not self.manifest_sha256 or playback.evidence.verified_digest() != self.manifest_sha256:
            raise ValueError("Playback selection mismatch")
        last = None
        for frame in playback.frames:
            prev = None if last is None or "gap" in frame.cut else last.time_s
            if frame.hold:
                prev = frame.time_s
            yield frame, {n: self.between(n, prev, frame.time_s) for n in self.layers}
            last = frame

    def devices(self, t, object_id):
        """Preserve individual wrench and wheel telemetry, never allocate a net force."""
        result = {}
        for record in self.at("actuator_realization", t):
            row = record.data
            if row["object_id"] != object_id or not row.get("device"):
                continue
            aid = row["actuator_id"]
            if aid in result:
                raise ValueError("Overlapping device histories")
            result[aid] = row
        return result

    def _command_indexes(self):
        if self._command_lookup is not None:
            return self._command_lookup
        # Index the immutable, availability-ordered layers once per replay.
        indexes = {}
        for layer in ("actuator_commands", "actuator_command_receipts"):
            index = {}
            for item in self._recorded_layers.get(layer, ()):
                row = item.data
                try:
                    key = tuple(row[k] for k in _COMMAND_KEYS)
                    index.setdefault(key, []).append(item)
                except (KeyError, TypeError):
                    # Nonstandard payloads require the original short-circuit
                    # comparisons, including errors only for visible records.
                    index = None
                    break
            indexes[layer] = index
        self._command_lookup = indexes
        return indexes

    def command_chain(self, record):
        """Join a realization to its own issued command and receipt, when retained."""
        r = record.data
        if record.layer != "actuator_realization" or any(r.get(k) is None for k in _COMMAND_KEYS):
            return None, None
        # Replacements and custom history readers may filter or reorder the visible rows.
        use_index = (
            type(self) is Replay
            and type(record) is Record
            and self.layers is self._recorded_layers
            and Replay.history is _DEFAULT_HISTORY
            and "history" not in vars(self)
            and not any(isinstance(r[k], (list, dict)) for k in _COMMAND_KEYS)
        )
        if use_index:
            self._check(record.available_s)
            key = tuple(r[k] for k in _COMMAND_KEYS)

        def match(layer):
            index = self._command_indexes()[layer] if use_index else None
            if index is None:
                hits = [
                    j for j in self.history(layer, record.available_s) if all(j.data[k] == r[k] for k in _COMMAND_KEYS)
                ]
            else:
                # The second visible row already makes this identity ambiguous.
                hits = [j for j in index.get(key, ())[:2] if j.available_s <= record.available_s]
            if len(hits) > 1:
                raise ValueError("Ambiguous command chain")
            return hits[0] if hits else None

        return match("actuator_commands"), match("actuator_command_receipts")

    def as_of(self, t, *, max_age_s):
        """Latest estimate per object, with both epoch and age. Leave stale beliefs absent."""
        if _time(max_age_s) < 0:
            raise ValueError("Negative age threshold")
        current = {}
        for record in self.history("navigation", t):
            row = record.data
            current[row["object_id"]] = (record, record.age_s(t))
        return {k: v for k, v in current.items() if v[1] <= max_age_s}

    def forecast_comparison(self, t, *, model=None):
        """Group only common observables. An empty tuple means no overlapping predictions."""
        matches = {}
        for r in self.history("prediction", t):
            d = r.data
            if model is None or model == d["model"]:
                key = tuple(d[k] for k in ("epoch_s", "component", "frame", "units", "time_system", "source_id"))
                matches.setdefault(key, []).append(d)
        return tuple(v for v in matches.values() if len({r["issue_sha256"] for r in v}) > 1)

    def coast_slice(self, t, *, fixed=False):
        """Signed grid for an exact epoch. None marks a singularity."""
        field = self.require("slice")[0].data
        samples = self.at("three_body", t)
        if not samples:
            raise ValueError("A recorded three-body epoch is required")
        c = self.context["fixed_jacobi"] if fixed else samples[0].data["jacobi"]
        return dict(
            u_km=field["u_km"],
            v_km=field["v_km"],
            jacobi=c,
            signed=[[None if v is None else v - c for v in row] for row in field["twice_potential"]],
        )

    def anchor(self, layer, field, value):
        matches = [r.available_s for r in self.require(layer) if r.data.get(field) == value]
        if len(matches) != 1:
            raise ValueError("Expected a unique alignment event")
        return matches[0]

    def aligned(self, other, *, event=None):
        """Return clock offsets relative to a named event or the first UTC origin."""
        if event is not None:
            return self.anchor(*event), other.anchor(*event)
        a, b = self.context, other.context
        if a.get("clock") != b.get("clock") or a.get("clock") != "UTC elapsed":
            raise ValueError("Use event alignment for different clock conventions")
        return 0.0, (_time(a["initial_jd_utc"]) - _time(b["initial_jd_utc"])) * 86400.0


_DEFAULT_HISTORY = Replay.history


def load_replay(path, sha256, *, selection=None):
    path = Path(path)
    if path.is_symlink() or not path.is_file() or path.stat().st_size > MAX_BYTES:
        raise ValueError("Expected a bounded regular replay file")
    with path.open("rb") as stream:
        return Replay(stream.read(MAX_BYTES + 1), sha256, selection)
