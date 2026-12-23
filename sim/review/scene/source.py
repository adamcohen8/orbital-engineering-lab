"""Read-only selection from a frozen OEL single-run review store."""

from __future__ import annotations

import hashlib
import json
import math
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path

from sim.review.workspace import ReviewWorkspace

from .records import MAX_OBJECTS, MAX_ROWS, REVIEW_VERSION, Event, Sample, Selection, Source, State, finite

_POS = tuple(f"pos_{c}_eci_km" for c in "xyz")
_VEL = tuple(f"vel_{c}_eci_km_s" for c in "xyz")
_QUAT = tuple("quat_" + c for c in "wxyz")
_ACCEL = tuple(f"accel_{c}_eci_km_s2" for c in "xyz")


def _rows(w, sql, params=()):
    result = w.query(sql, params, max_rows=MAX_ROWS, max_vm_steps=2_000_000)
    if result.truncated:
        raise ValueError(f"Incomplete retrieval. Limit is {MAX_ROWS} rows per query")
    return result.rows


def _one(w, sql, params=()):
    rows = _rows(w, sql, params)
    if len(rows) != 1:
        raise ValueError("Missing or ambiguous review provenance")
    return rows[0]


def _units(schema, table, **expected):
    columns = schema.get("tables", {}).get(table, {}).get("columns", [])
    for name, unit in expected.items():
        matches = [c for c in columns if c["name"] == name]
        if (
            len(matches) != 1
            or any(matches[0].get(k, unit) != unit for k in ("stored_unit", "effective_unit"))
            or matches[0].get("unit") != unit
        ):
            raise ValueError(f"Incompatible or missing unit for {table}.{name}, expected {unit}")


@contextmanager
def snapshot(path, expected=None):
    for extra in ("slice_manifest.json", "review/slice_manifest.json", "review/workflow_manifest.json"):
        if (path / extra).exists():
            raise ValueError("Choose the original single-run output directory. Slices are query-only")
    with ReviewWorkspace.open(path) as w, w.frozen_query_batch():
        if w.has_live_wal():
            raise ValueError("Finish and checkpoint the review before export")
        schema = w.source_schema_record()
        if not schema:
            raise ValueError("Missing review schema")
        identity = (w.evidence_identity()["sha256"], schema["sha256"])
        if expected and identity != (expected.database_sha256, expected.schema_sha256):
            raise ValueError("Review source changed. Reopen and inspect the run")
        yield w, identity
        w.assert_source_unchanged()


@dataclass(frozen=True)
class Run:
    path: Path
    source: Source
    objects: tuple[str, ...]
    _times: tuple[float, ...] = field(repr=False)

    def select(
        self,
        *,
        objects: tuple[str, ...],
        window_s: tuple[float, float] | None = None,
        include_thrust: bool = False,
        include_relative: bool = False,
        allow_prefix: bool = False,
    ) -> Selection:
        """Select common recorded epochs. For relative evidence order objects as chief, deputy."""
        if (
            not isinstance(objects, (tuple, list))
            or not 1 <= len(objects) <= MAX_OBJECTS
            or any(name not in self.objects for name in objects)
            or len(set(objects)) != len(objects)
        ):
            raise ValueError(f"Select 1 to {MAX_OBJECTS} distinct enabled object IDs")
        if any(type(x) is not bool for x in (include_thrust, include_relative, allow_prefix)):
            raise ValueError("Selection flags must be boolean")
        if include_relative and len(objects) != 2:
            raise ValueError("Relative evidence needs one ordered chief and deputy")
        if self.source.status == "partial" and not allow_prefix:
            raise ValueError(f"{self.source.reason}. Request allow_prefix=True for the recorded prefix")
        with snapshot(self.path, self.source) as (w, _):
            return _select(w, self, tuple(objects), window_s, include_thrust, include_relative, allow_prefix)


def open_run(path: str | Path) -> Run:
    """Inspect provenance and enabled IDs without creating files or retaining a DB connection."""
    path = Path(path).absolute()
    if not path.is_dir() or path.name == "review":
        raise ValueError("Expected a single-run output root")
    with snapshot(path) as (w, identity):
        meta = _one(
            w, "SELECT run_id,oel_version,review_schema_version,config_json,config_sha256,samples FROM run_metadata"
        )
        raw = meta["config_json"]
        if not isinstance(raw, str) or hashlib.sha256(raw.encode()).hexdigest() != meta["config_sha256"]:
            raise ValueError("Configuration identity mismatch")
        try:
            config = json.loads(raw)["simulator"]
            duration = config["duration_s"]
            enabled = config["dynamics"]["attitude"]["enabled"]
            jd = config.get("initial_jd_utc")
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError("Missing or invalid normalized simulation metadata") from exc
        schema = w.schema()
        if meta["review_schema_version"] != REVIEW_VERSION or schema.get("schema_version") != REVIEW_VERSION:
            raise ValueError("Unsupported or mixed review schema versions")
        if config.get("central_body", "earth") != "earth" or "planetary_state" in schema["tables"]:
            raise ValueError("Planetary scenes need a body-specific adapter")
        _units(schema, "time_samples", time_s="s", sample_index="count")
        clock = _rows(w, "SELECT sample_index,time_s FROM time_samples ORDER BY sample_index")
        if not clock or any(
            row["sample_index"] != i or not finite(row["time_s"]) or (i and row["time_s"] <= clock[i - 1]["time_s"])
            for i, row in enumerate(clock)
        ):
            raise ValueError("Missing, duplicate or unordered sample clock")
        if type(meta["samples"]) is not int or meta["samples"] < len(clock) or clock[0]["time_s"] != 0:
            raise ValueError("Inconsistent sample count or initial epoch")
        ids = tuple(
            r["object_id"] for r in _rows(w, "SELECT object_id FROM objects WHERE enabled=1 ORDER BY object_id")
        )
        if not ids or len(set(ids)) != len(ids) or any(not isinstance(x, str) or not x for x in ids):
            raise ValueError("Missing or ambiguous enabled objects")
        frame = _one(w, "SELECT model,time_scale_model FROM frame_provenance WHERE scope='scenario'")
        if not all(isinstance(value, str) and value.strip() for value in (frame["model"], frame["time_scale_model"])):
            raise ValueError("Missing frame model or time scale")
        stop = _rows(w, "SELECT message FROM events WHERE event_type='termination'")
        last = clock[-1]["time_s"]
        if (
            not finite(duration)
            or duration < 0
            or type(enabled) is not bool
            or (jd is not None and (not finite(jd) or jd <= 0))
        ):
            raise ValueError("Invalid timeline or attitude metadata")
        if len(stop) > 1:
            raise ValueError("Ambiguous termination")
        status, reason = "recorded", None
        if stop:
            status, reason = "terminated", stop[0]["message"] or "recorded termination"
        if len(clock) < meta["samples"] or (
            not stop and last < duration and not math.isclose(last, duration, abs_tol=1e-8)
        ):
            status, reason = "partial", f"Short review history through {last} s" + (f" ({reason})" if reason else "")
        src = Source(
            meta["run_id"],
            meta["oel_version"],
            REVIEW_VERSION,
            *identity,
            meta["config_sha256"],
            jd,
            frame["model"],
            frame["time_scale_model"],
            enabled,
            duration,
            meta["samples"],
            last,
            status,
            reason,
        )
        return Run(path, src, ids, tuple(row["time_s"] for row in clock))


def _indexed(w, table, columns, where, params, clock):
    # All SQL identifiers are fixed internally. Only IDs and sample boundaries are parameters.
    sql = f"SELECT sample_index,time_s,{','.join(columns)} FROM {table} WHERE {where} AND sample_index BETWEEN ? AND ? ORDER BY sample_index"
    records = {}
    for row in _rows(w, sql, (*params, min(clock), max(clock))):
        i = row["sample_index"]
        if i in records or i not in clock or clock[i] != row["time_s"]:
            raise ValueError(f"Duplicate or mismatched {table} epoch at sample {i}")
        records[i] = row
    return records


def _vector(row, fields, optional=False):
    values = tuple(row[c] for c in fields)
    if optional and all(x is None for x in values):
        return None
    if not all(finite(x) for x in values):
        raise ValueError(f"Invalid or nonfinite {fields[0]} at sample {row['sample_index']}")
    return values


def _history(w, schema, oid, clock, attitude, thrust):
    frame = _one(w, "SELECT state_frame FROM object_state_frame WHERE object_id=?", (oid,))
    other = _rows(w, "SELECT state_history_frame FROM object_propagation WHERE object_id=?", (oid,))
    if (
        frame["state_frame"] != "eci"
        or len(other) > 1
        or any(r["state_history_frame"] not in (None, "eci") for r in other)
    ):
        raise ValueError(f"Unsupported or inconsistent axes for {oid}. Expected Earth ECI")
    fields = _POS + _VEL + (_QUAT if attitude else ())
    _units(
        schema, "object_state", time_s="s", **{c: ("km" if c in _POS else "km/s" if c in _VEL else "1") for c in fields}
    )
    states = _indexed(w, "object_state", fields, "object_id=?", (oid,), clock)
    accels = {}
    if thrust:
        _units(schema, "thrust", time_s="s", **dict.fromkeys(_ACCEL, "km/s^2"))
        accels = _indexed(w, "thrust", _ACCEL, "object_id=?", (oid,), clock)
        if not states.keys() <= accels.keys():
            raise ValueError(f"Missing thrust history for {oid}. Omit include_thrust or select a retained interval")
    history = {}
    for i, row in states.items():
        q = _vector(row, _QUAT, True) if attitude else None
        if q is not None and abs(math.hypot(*q) - 1) > 1e-5:
            raise ValueError(f"Invalid attitude for {oid} at {i}")
        acc = _vector(accels[i], _ACCEL, True) if i in accels else None
        history[i] = State(oid, _vector(row, _POS), _vector(row, _VEL), q, acc)
    return history


def _select(w, run, ids, window, thrust, relative, allow_prefix):
    schema = w.schema()
    if window is None:
        window = (0, run.source.last_time_s)
    if (
        not isinstance(window, (tuple, list))
        or len(window) != 2
        or not all(finite(v) for v in window)
        or not (0 <= window[0] <= window[1] <= run.source.last_time_s)
    ):
        raise ValueError("Choose an inclusive window inside the recorded history")
    clock = {i: t for i, t in enumerate(run._times) if window[0] <= t <= window[1]}
    if not clock or len(clock) * len(ids) > MAX_ROWS:
        raise ValueError("Select a nonempty window with at most 10000 object states")
    histories = [_history(w, schema, name, clock, run.source.attitude_enabled, thrust) for name in ids]
    pairs = {}
    if relative:
        _units(schema, "relative_state", time_s="s", range_km="km", range_rate_km_s="km/s")
        pairs = _indexed(w, "relative_state", ("range_km", "range_rate_km_s"), "chief_id=? AND deputy_id=?", ids, clock)
    samples = []
    reason = None
    for i, t in clock.items():
        missing = [name for name, h in zip(ids, histories) if i not in h]
        if missing:
            last = f"{samples[-1].time_s} s" if samples else "none"
            reason = f"Missing state for {missing} at sample {i}. Last common epoch {last}"
            if not allow_prefix or not samples:
                raise ValueError(reason)
            break
        states = tuple(h[i] for h in histories)
        rate = None
        if relative:
            if i not in pairs:
                raise ValueError(f"Missing relative evidence at sample {i}")
            distance, rate = _vector(pairs[i], ("range_km", "range_rate_km_s"))
            if not math.isclose(distance, math.dist(*(s.position_km for s in states)), abs_tol=1e-9):
                raise ValueError(f"Relative range disagrees at sample {i}")
        samples.append(Sample(i, t, states, rate))
    _units(schema, "events", time_s="s")
    rows = _rows(
        w, "SELECT event_id,event_type,object_id,sample_index,time_s FROM events ORDER BY sample_index,event_id"
    )
    events = []
    for row in rows:
        if row["object_id"] not in (None, *ids) and row["event_type"] != "termination":
            continue
        key = row["sample_index"]
        if type(key) is not int or not finite(row["time_s"]) or not 0 <= key < run.source.samples:
            raise ValueError(f"Unbound event {row['event_id']}")
        # The review writer associates off-grid events with their nearest retained sample.
        if key < len(run._times):
            delta = abs(run._times[key] - row["time_s"])
            if any(abs(run._times[j] - row["time_s"]) < delta for j in (key - 1, key + 1) if 0 <= j < len(run._times)):
                raise ValueError(f"Event {row['event_id']} disagrees with its sample key")
        if samples[0].sample_index <= key <= samples[-1].sample_index:
            events.append(Event(**row))
    return Selection(run.source, ids, tuple(samples), tuple(events), thrust, relative, reason, run.path)._bind()
