"""Read-only, single-object coverage, availability and source-dependence audit."""

from __future__ import annotations

import re
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path

from sim.data_io.common import digest, read_bytes
from sim.data_io.time import at, format_time, parse_time
from sim.dynamics.orbit.epoch import julian_date_to_datetime
from sim.estimation.augmented_dynamics import canonical_digest

from .delivery import _seal, read_document
from .history import history
from .intake import coverage, seconds
from .sources import CATALOG, decode

_REQUIRED = {
    "id",
    "format",
    "file",
    "sha256",
    "frame",
    "instrument",
    "parents",
    "group",
    "role",
    "available_s",
    "errors",
    "corrections",
}
_OPTIONAL = {"identity_basis", "native_id", "radio_units", "index", "solution"}


def _name(value):
    return isinstance(value, str) and bool(value.strip())


def _manifest(doc, *, visible_at=None):
    if (
        not isinstance(doc, dict)
        or set(doc) != {"schema", "object_id", "gap_s", "epoch_utc", "sources"}
        or (doc["schema"] != "oel.orbint.sources.v1" or not _name(doc["object_id"]))
    ):
        raise ValueError("Expected a single-object source manifest")
    seconds(doc["gap_s"], positive=True)
    anchor = parse_time(doc["epoch_utc"])
    items = doc["sources"]
    if not isinstance(items, list) or not 1 <= len(items) <= 128:
        raise ValueError("Expected 1 to 128 sources")
    if visible_at is not None:
        # A blind view must not validate hidden filenames, processing metadata
        # or checksums. Suppress descendants before validating the visible graph.
        hidden = set()
        for item in items:
            if not isinstance(item, dict) or "available_s" not in item or not _name(item.get("id")):
                raise ValueError("Expected identified deliveries and availability")
            if item["available_s"] is None or seconds(item["available_s"]) > visible_at:
                hidden.add(item["id"])
        items = [s for s in items if s["available_s"] is not None and s["available_s"] <= visible_at]
        hidden.difference_update(s["id"] for s in items)
        while True:
            more = {
                s["id"] for s in items if s["id"] not in hidden and any(k in hidden for k in (s.get("parents") or []))
            }
            if not more:
                break
            hidden.update(more)
        items = [s for s in items if s["id"] not in hidden]
    sources = {}
    for item in items:
        if not isinstance(item, dict) or not _REQUIRED <= set(item) <= _REQUIRED | _OPTIONAL:
            raise ValueError("Missing or unknown source fields")
        s = dict(item)
        s.setdefault("native_id", doc["object_id"])
        if not all(
            _name(s[k]) for k in ("id", "format", "file", "instrument", "native_id", "frame", "errors", "corrections")
        ):
            raise ValueError("Missing source identity or processing declarations")
        if s["native_id"] != doc["object_id"] and not _name(s.get("identity_basis")):
            raise ValueError("An object alias requires an identity basis")
        key = s["id"]
        if key in sources or s["role"] not in ("fit", "check", "reference", "context"):
            raise ValueError("Duplicate source or invalid role")
        if s["group"] is not None and not _name(s["group"]):
            raise ValueError("Declare a correlation group or null")
        if s["available_s"] is not None:
            seconds(s["available_s"])
        if s["format"] == "od":
            if (
                type(s.get("index")) is not int
                or s["index"] < 0
                or s.get("solution") not in ("filtered", "smoothed", "forecast")
            ):
                raise ValueError("Pin a continuous revision and solution")
            if s["available_s"] is not None:
                raise ValueError("Use a verified tracking snapshot for cutoff OD")
        elif "solution" in s or "index" in s:
            raise ValueError("Unexpected solution selector")
        if "radio_units" in s and (s["format"] != "tdm" or not isinstance(s["radio_units"], dict)):
            raise ValueError("Expected TDM radio units")
        if (
            not re.fullmatch("[a-f0-9]{64}", s["sha256"])
            or Path(s["file"]).name != s["file"]
            or s["file"] in (".", "..")
            or "\\" in s["file"]
        ):
            raise ValueError("Expected a pinned sibling path")
        sources[key] = s
    for s in sources.values():
        parents = s["parents"]
        if parents is not None:
            if (
                not isinstance(parents, list)
                or not all(p in sources for p in parents)
                or len(set(parents)) != len(parents)
            ):
                raise ValueError("Invalid source parents")
            s["parents"] = sorted(parents)
    return sources, anchor


def _visible(sources, cutoff):
    ancestors = {}

    def visit(key, stack):
        if key in stack:
            raise ValueError("Cyclic source ancestry")
        if key not in ancestors:
            parents = sources[key]["parents"] or []
            ancestors[key] = set(parents).union(*(visit(p, stack | {key}) for p in parents))
        return ancestors[key]

    for key in sources:
        visit(key, set())
    for key in sorted(sources):
        lineage = ancestors[key] | {key}
        if cutoff is not None and any(
            sources[p]["available_s"] is None or sources[p]["available_s"] > cutoff for p in lineage
        ):
            continue
        yield key, dict(sources[key], ancestors=sorted(ancestors[key]))


def _od(spec, path, gap, anchor):
    if not path.is_dir():
        raise ValueError("Expected a continuous ledger directory")
    result = history(
        path, gap_s=gap, index=spec["index"], solution=spec["solution"], expected_sha256=spec["sha256"], detail=True
    )
    if result["object_id"] != spec["native_id"] or result["frame"]["axes"] != spec["frame"]:
        raise ValueError("OD object or frame mismatch")
    epoch = julian_date_to_datetime(float(result["frame"]["epoch"]))
    start = parse_time(epoch.isoformat().replace("+00:00", "Z"))
    samples = result.pop("samples")
    result["offset_from_manifest_s"] = start.tai_seconds - anchor.tai_seconds
    rows = [
        dict(
            epoch=format_time(at(start, r["time_s"])),
            time_system="UTC",
            stream=spec["solution"],
            value=r["state"],
            units=result["state_contract"]["units"],
            estimate=r,
            time_s=result["offset_from_manifest_s"] + r["time_s"],
            boundary=i > 0 and r["segment"] != samples[i - 1]["segment"],
        )
        for i, r in enumerate(samples)
    ]
    return "od", result, rows


def _load(folder, spec, gap, anchor):
    path = folder / spec["file"]
    if path.is_symlink():
        raise ValueError("Source symlinks are not accepted")
    if spec["format"] == "od":
        return _od(spec, path, gap, anchor)
    if not path.is_file():
        raise ValueError("Missing source file")
    raw = read_bytes(path)
    if digest(raw) != spec["sha256"]:
        raise ValueError("Source digest changed")
    result = decode(spec, path, raw)
    if spec["format"] in ("crd", "sp3") and digest(read_bytes(path)) != spec["sha256"]:
        raise ValueError("Source changed while reading")
    return result


def _elapsed(epoch, scale, anchor, fmt):
    if fmt == "rinex":
        # Preserve 100 ns steps relative to the nearest whole second.
        scale = "GPS" if scale == "GAL" else scale
        return parse_time(epoch[:-8], scale).tai_seconds - anchor.tai_seconds + int(epoch[-7:]) / 1e7
    elapsed_s = parse_time(epoch, scale).tai_seconds - anchor.tai_seconds
    # Use the catalog history's microsecond resolution at inclusive delivery boundaries.
    return round(elapsed_s, 6) if fmt in CATALOG else elapsed_s


def _reconcile(sources, rows):
    """Bind logical repeats even across file digests. Never select a conflicting value."""
    links = defaultdict(set)
    owners = {}
    seen = {}
    conflicts = set()

    def bind(token, key):
        other = owners.setdefault(token, key)
        if key != other:
            links[key].add(other)
            links[other].add(key)

    for key, s in sources.items():
        bind(("file", s["sha256"]), key)
        if s["group"] is not None:
            bind(("group", s["group"]), key)
        for p in s["ancestors"]:
            links[key].add(p)
            links[p].add(key)
        if s["kind"] == "od":
            for src in s["metadata"]["sources"]:
                bind(("file", src["sha256"]), key)
            for measurement in s["metadata"]["measurements"]:
                row = measurement["raw"]
                if row.get("source_sha256"):
                    bind(("file", row["source_sha256"]), key)
                for rec in row.get("source_record") or []:
                    if isinstance(rec, dict) and "keyword" in rec and "epoch_utc" in rec:
                        t = measurement["audit"]["time_s"] + s["metadata"]["offset_from_manifest_s"]
                        bind((row.get("station_id"), rec["keyword"], t), key)

    for r in rows:
        key = r["source"]
        s = sources[key]
        if s["kind"] != "observation":
            r["status"] = "separate" if r.get("usable", True) else "outside_validity"
            continue
        token = (s.get("receiver", s["instrument"]), r["stream"], r["time_s"])
        bind(token, key)
        signature = canonical_digest(
            [r["value"], r["units"], s["frame"], r.get("receiver_clock_offset_s"), r.get("flag")]
        )
        prior = seen.setdefault(token, (signature, r))
        if prior[0] != signature:
            conflicts.add(token)
        r["status"] = "unique" if prior[1] is r else "duplicate"
        if prior[1] is not r:
            r["first"] = [prior[1]["source"], prior[1]["row"]]
    if conflicts:
        for r in rows:
            s = sources[r["source"]]
            if (
                s["kind"] == "observation"
                and (s.get("receiver", s["instrument"]), r["stream"], r["time_s"]) in conflicts
            ):
                r["status"] = "conflict"

    unvisited = set(sources)
    while unvisited:
        group = set()
        todo = [min(unvisited)]
        while todo:
            key = todo.pop()
            if key not in group:
                group.add(key)
                todo.extend(links[key] - group)
        unvisited -= group
        for key in group:
            sources[key]["related"] = sorted(group - {key})


def _summarize(sources, rows, gap):
    indexed = defaultdict(list)
    for r in rows:
        indexed[r["source"]].append(r)
    for key, s in sources.items():
        own = indexed[key]
        s["counts"] = dict(Counter(r["status"] for r in own))
        s["rows"] = len(own)
        s["coverage"] = coverage([r["time_s"] for r in own], gap)
        s["segments"] = []
        s["usable_coverage"] = {}
        excluded = defaultdict(set)
        streams = defaultdict(list)
        for r in own:
            if r["status"] in ("unique", "separate"):
                streams[r["stream"]].append(r)
            elif r["status"] in ("conflict", "outside_validity"):
                excluded[r["stream"]].add(r["time_s"])
        for stream, series in sorted(streams.items()):
            s["usable_coverage"][stream] = coverage([r["time_s"] for r in series], gap)
            breaks = iter(sorted(excluded[stream]))
            boundary = next(breaks, None)
            previous = None
            for r in series:
                t = r["time_s"]
                crossed = False
                while boundary is not None and boundary <= t:
                    crossed = True
                    boundary = next(breaks, None)
                if (
                    previous is None
                    or crossed
                    or t - previous["time_s"] > gap
                    or r.get("boundary")
                    or (s["format"] in ("tdm", "crd", "oem-xml", "oem-kvn") and r["block"] != previous["block"])
                    or ("valid_until_s" in previous and previous["valid_until_s"] < t)
                ):
                    segment = dict(id=len(s["segments"]), stream=stream, first_s=t, count=0)
                    s["segments"].append(segment)
                segment.update(last_s=t, count=segment["count"] + 1)
                r["segment"] = segment["id"]
                previous = r
        s["known_lineage"] = all(
            sources[p]["parents"] is not None
            and sources[p]["group"] is not None
            and (sources[p]["kind"] not in ("od", "ephemeris", "catalog") or bool(sources[p]["parents"]))
            for p in [key, *s["ancestors"]]
        )
    fits = {k for k, s in sources.items() if s["role"] == "fit"}
    selected = []
    for key, s in sources.items():
        if s["role"] != "check":
            continue
        if s["kind"] != "observation":
            reason = "not_native"
        elif not fits:
            reason = "no_fit"
        elif not any(sources[p]["counts"].get("unique") or sources[p]["kind"] == "od" for p in fits):
            reason = "no_fit_observations"
        elif fits.intersection(s["related"]):
            reason = "shared_input"
        elif not s["known_lineage"] or not all(sources[p]["known_lineage"] for p in fits):
            reason = "unknown_lineage"
        elif not s["counts"].get("unique"):
            reason = "no_unique_rows"
        elif set(selected).intersection(s["related"]):
            reason = "related_check"
        else:
            reason = "candidate"
            selected.append(key)
        s["comparison"] = reason
    return selected


def reconstruct(source, *, cutoff_s=None, expected_sha256=None, summary=False):
    """Audit a manifest at a pinned vintage. No reduction, interpolation, fit or scoring."""
    path = Path(source)
    doc = read_document(path)
    specs, anchor = _manifest(doc)
    if cutoff_s is not None:
        cutoff_s = float(seconds(cutoff_s))
    sources = dict(_visible(specs, cutoff_s))
    rows = []
    elapsed = lru_cache(maxsize=256)(_elapsed)
    budget = 128 * 1024 * 1024
    for key, s in sources.items():
        if s["format"] != "od":
            budget -= (path.parent / s["file"]).lstat().st_size
            if budget < 0:
                raise ValueError("Source set exceeds 128 MiB")
        kind, meta, records = _load(path.parent, s, doc["gap_s"], anchor)
        if not records or len(records) + len(rows) > 250000:
            raise ValueError("Expected nonempty sources and at most 250000 records")
        if (
            s["available_s"] is not None
            and meta.get("created_utc")
            and elapsed(meta["created_utc"], "UTC", anchor, s["format"] if kind == "catalog" else None) > s["available_s"]
        ):
            raise ValueError("Declared delivery precedes product creation")
        s.update(kind=kind, metadata=meta)
        if kind == "observation" and s["format"] == "rinex":
            # Receiver hardware, when available, is intrinsic to the source.
            s["receiver"] = next(
                (line[:60].strip() for line in meta["header"] if line[60:].strip() == "REC # / TYPE / VERS"), None
            )
        for i, r in enumerate(records):
            r.update(source=key, row=i)
            if "time_s" not in r:
                r["time_s"] = elapsed(r["epoch"], r["time_system"], anchor, s["format"])
            if "valid_until" in r:
                r["valid_until_s"] = elapsed(r["valid_until"], r["time_system"], anchor, s["format"])
            if s["available_s"] is not None and r["time_s"] > s["available_s"]:
                raise ValueError("Historical sample postdates its declared delivery")
            rows.append(r)
    rows.sort(key=lambda r: (r["time_s"], sources[r["source"]]["role"] != "fit", r["source"], r["row"]))
    _reconcile(sources, rows)
    selected = _summarize(sources, rows, doc["gap_s"])
    data = dict(
        schema="oel.orbint.reconstruction.v1",
        object_id=doc["object_id"],
        epoch_utc=doc["epoch_utc"],
        time_basis="elapsed SI seconds",
        gap_s=doc["gap_s"],
        interpolation="none",
        mode="retrospective" if cutoff_s is None else "declared_delivery_cutoff",
        cutoff_s=cutoff_s,
        limit="Candidates require independent review. No fit, intent, accuracy or historical forecast established.",
        sources=sources,
        rows=rows,
        counts=dict(Counter(r["status"] for r in rows)),
        candidate_checks=selected,
    )
    packet = _seal(data)
    if expected_sha256 is not None and packet["sha256"] != expected_sha256:
        raise ValueError("Reconstruction digest changed")
    if summary:
        return dict(
            {k: v for k, v in data.items() if k not in ("sources", "rows")},
            sha256=packet["sha256"],
            rows=len(rows),
            sources={
                k: {
                    **{f: v for f, v in s.items() if f not in ("metadata", "segments", "usable_coverage")},
                    "segment_count": len(s["segments"]),
                }
                for k, s in sources.items()
            },
        )
    return packet
