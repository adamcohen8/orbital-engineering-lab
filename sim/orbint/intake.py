"""Read-only evidence discovery. Never follow references or construct a scenario."""

from __future__ import annotations

import math
import re
from collections import Counter, defaultdict
from dataclasses import asdict
from pathlib import Path

from sim.data_io.attitude import parse_adm
from sim.data_io.catalog import parse_catalog
from sim.data_io.common import decode_text, digest, read_bytes, strict_json
from sim.data_io.navigation import parse_navigation
from sim.data_io.tabular import trajectory_from_document
from sim.data_io.time import format_time, parse_time
from sim.data_io.tracking import parse_tracking
from sim.pro_tracking_od.continuous import SCHEMA, normalize_rows
from sim.review import od


def seconds(value, *, positive=False):
    if type(value) not in (int, float) or not math.isfinite(value) or (positive and value <= 0):
        raise ValueError("Expected finite seconds and a positive gap threshold")
    return value


def coverage(times, gap_s):
    ordered = sorted(set(times))
    return dict(
        epochs=len(ordered),
        first_s=ordered[0],
        last_s=ordered[-1],
        gaps_s=[[a, b] for a, b in zip(ordered, ordered[1:]) if b - a > gap_s],
    )


def tracking_metadata(problem):
    """Validate shared clock, object, frame and input size without loading a scenario."""
    obj = problem["object_id"]
    epoch = seconds(problem["epoch_jd_utc"])
    if not isinstance(obj, str) or not obj.strip() or obj not in problem["scenario"]["objects"]:
        raise ValueError("Missing or inconsistent object identity")
    if epoch != problem["scenario"]["simulator"]["initial_jd_utc"] or problem["inertial_frame"] not in (
        "EME2000",
        "GCRF",
    ):
        raise ValueError("Inconsistent UTC anchor or unsupported inertial frame")
    if str(problem["scenario"]["simulator"].get("central_body", "earth")).lower() != "earth":
        raise ValueError("Continuous tracking requires Earth dynamics")
    rows = problem["measurements"]
    if not isinstance(rows, list) or not 1 <= len(rows) <= 20000:
        raise ValueError("Expected 1 to 20000 measurements")
    return obj, epoch, rows


def tracking_index(problem, gap_s):
    """Audit identities before deduplication by the tracking owner."""
    obj, epoch, rows = tracking_metadata(problem)
    index = []
    variants = defaultdict(set)
    for i, raw in enumerate(rows):
        (row,), _ = normalize_rows([raw])
        key = row["measurement_id"]
        if (
            row.get("object_id", obj) != obj
            or row.get("inertial_frame", problem["inertial_frame"]) != problem["inertial_frame"]
        ):
            raise ValueError("Row identity or frame changed")
        h = od._digest(row)
        variants[key].add(h)
        index.append(
            dict(
                row=i,
                measurement_id=key,
                time_s=row["time_s"],
                kind=row["kind"],
                station=row.get("station_id"),
                sha256=h,
            )
        )
    seen = set()
    streams = defaultdict(list)
    for entry in index:
        key = entry["measurement_id"]
        entry["status"] = "conflict" if len(variants[key]) > 1 else "duplicate" if key in seen else "unique"
        seen.add(key)
        if entry["status"] == "unique":
            streams[entry["kind"], entry["station"]].append(entry["time_s"])
    index.sort(key=lambda r: (r["time_s"], r["measurement_id"], r["row"]))
    return dict(
        kind="tracking",
        object_id=obj,
        frame=problem["inertial_frame"],
        epoch_jd_utc=epoch,
        clock="scenario seconds",
        rows=index,
        counts=dict(Counter(r["status"] for r in index)),
        coverage=coverage([r["time_s"] for r in index], gap_s),
        streams=[dict(kind=k, station=s, coverage=coverage(t, gap_s)) for (k, s), t in streams.items()],
        parents=[r["sha256"] for r in problem.get("sources", [])],
        route="resolve conflicting IDs"
        if any(len(v) > 1 for v in variants.values())
        else "validate-continuous after trust review",
    )


def _json(value, gap_s):
    if not isinstance(value, dict):
        raise ValueError("Expected a document")
    if value.get("schema") == SCHEMA:
        return tracking_index(value, gap_s)
    if value.get("schema") == "oel.trajectory.v1":
        arc = trajectory_from_document(value)
        return dict(
            kind="trajectory",
            object_id=arc.object_id,
            frame=arc.frame,
            origin=arc.center,
            epoch=value["epoch"],
            time_system=value["time_system"],
            clock=value["time_basis"],
            coverage=coverage(arc.times_s.tolist(), gap_s),
            covariance_count=0 if arc.covariances is None else len(arc.covariances),
            route="compare derived samples separately",
        )
    if "data" in value and "sha256" in value:
        from .delivery import ARCHIVE, SNAPSHOT, screen_limit, verify_archive, verify_snapshot

        schema = value["data"].get("schema")
        if schema in (ARCHIVE, SNAPSHOT):
            snapshot = schema == SNAPSHOT
            data = verify_snapshot(value) if snapshot else verify_archive(value)
            entry = tracking_index(data["problem"], gap_s)
            for row in entry["rows"]:
                row["available_s"] = data["available_s"][row["measurement_id"]]
            limit = screen_limit(data) if snapshot else "Select a snapshot before analysis"
            route = "evaluator only, select a snapshot before analysis"
            if snapshot:
                route = "validate-continuous after trust review" if limit else "screen or fit after trust review"
            entry.update(
                kind="tracking_snapshot" if snapshot else "delivery_archive",
                packet_sha256=value["sha256"],
                model_available_s=data["model_available_s"],
                cutoff_s=data.get("cutoff_s"),
                independent_epochs=data["independent_epochs"],
                route=route,
                screen_limit=limit,
            )
            return entry
        data = od.verify(value)
        return dict(
            kind="od_review",
            object_id=data["object_id"],
            solution=data["solution"],
            frame=od._frame(data["samples"][0]["estimate"]),
            coverage=coverage([s["estimate"]["frame"]["elapsed_s"] for s in data["samples"]], gap_s),
            parents=[data["source_sha256"]],
            packet_sha256=value["sha256"],
            route="inspect marginal estimates",
        )
    raise ValueError("Unrecognized JSON schema")


def _describe(name, raw, gap_s):
    text = decode_text(raw)
    if text.lstrip().startswith("{") and not name.endswith(".gp.json"):
        return _json(strict_json(text), gap_s)
    if text.lstrip().startswith("CCSDS_TDM_VERS"):
        segments = []
        for segment in parse_tracking(text).segments:
            obs = segment["observations"]
            segments.append(
                dict(
                    metadata=segment["metadata"],
                    first=obs[0]["epoch"],
                    last=obs[-1]["epoch"],
                    observables=dict(Counter(r["keyword"] for r in obs)),
                    coverage=coverage([r["tai_seconds"] - obs[0]["tai_seconds"] for r in obs], gap_s),
                )
            )
        return dict(kind="tdm", segments=segments, route="native observables require an explicit reduction or adapter")
    if text.lstrip().startswith("CCSDS_AEM_VERS"):
        a = parse_adm(text, kind="aem")
        return dict(
            kind="attitude",
            object_id=a.object_id,
            frame=a.reference_frame,
            body_frame=a.body_frame,
            epoch_utc=format_time(a.epoch),
            coverage=coverage(a.times_s.tolist(), gap_s),
            route="context only",
        )
    if text.lstrip().startswith("CCSDS_OEM_VERS") or name.endswith(".oem.xml"):
        doc = parse_navigation(text, format="oem-xml" if text.lstrip().startswith("<") else "oem-kvn")
        segments = []
        for arc in doc.segments:
            times = [parse_time(s.epoch, arc.metadata.time_system).tai_seconds for s in arc.states]
            segments.append(
                dict(
                    metadata=asdict(arc.metadata),
                    first=arc.states[0].epoch,
                    last=arc.states[-1].epoch,
                    coverage=coverage([t - times[0] for t in times], gap_s),
                    covariance_count=len(arc.covariances),
                )
            )
        return dict(kind="oem", segments=segments, route="compare segments separately within usable windows")
    formats = {".tle": "tle", ".omm.xml": "omm-xml", ".gp.json": "gp-json", ".gp.csv": "gp-csv"}
    fmt = next((f for ext, f in formats.items() if name.endswith(ext)), None)
    if text.lstrip().startswith("CCSDS_OMM_VERS"):
        fmt = "omm-kvn"
    if fmt:
        entries = [
            dict(
                object_id=r.object_id,
                epoch=r.fields["EPOCH"],
                frame=r.fields["REF_FRAME"],
                theory=r.fields["MEAN_ELEMENT_THEORY"],
                clock=r.fields["TIME_SYSTEM"],
            )
            for r in parse_catalog(text, format=fmt, provider_profile="celestrak-gp" if fmt.startswith("gp-") else None)
        ]
        return dict(kind="catalog", format=fmt, entries=entries, route="OGP catalog trends only")
    raise ValueError("Unrecognized format or missing explicit mapping")


def inventory(folder, *, gap_s):
    """Inspect immediate files only. Group identical bytes and retain declared dependencies."""
    seconds(gap_s, positive=True)
    root = Path(folder)
    if root.is_symlink() or not root.is_dir():
        raise ValueError("Expected an evidence directory")
    sources = []
    seen = {}
    files = {}
    for path in sorted(root.iterdir()):
        entry = dict(name=path.name, available_at=None)
        sources.append(entry)
        if path.is_symlink() or not path.is_file():
            entry.update(status="skipped", reason="Only regular files are inspected")
            continue
        try:
            raw = read_bytes(path)
            h = digest(raw)
            entry.update(sha256=h, bytes=len(raw))
            files.setdefault(h, path.name)
            if h in seen:
                entry.update(status="duplicate", duplicate_of=seen[h])
                continue
            desc = _describe(path.name.lower(), raw, gap_s)
            if not all(isinstance(p, str) and re.fullmatch("[0-9a-f]{64}", p) for p in desc.get("parents", [])):
                raise ValueError("Invalid source digest")
            seen[h] = path.name
            entry.update(desc, status="blocked" if desc.get("counts", {}).get("conflict") else "indexed")
        except (
            OSError,
            ValueError,
            KeyError,
            TypeError,
            IndexError,
            AttributeError,
            OverflowError,
            RecursionError,
        ) as exc:
            entry.update(status="unavailable", reason=str(exc))
    for entry in sources:
        entry["declared_inputs"] = [files[p] for p in entry.get("parents", []) if p in files]
    return dict(
        schema="oel.orbint.inventory.v1",
        mode="retrospective",
        gap_s=gap_s,
        independence="unverified, keep sources separate",
        sources=sources,
    )
