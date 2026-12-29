"""Bounded ensemble inspection, summary reuse and portable exports."""

from __future__ import annotations

import json
import shutil
import sqlite3
import time
from pathlib import Path
from tempfile import TemporaryDirectory

from sim.review.ensemble_analysis import BIN_ALGORITHM, VERSION, WEIGHT_ALGORITHM, aggregate, drill, estimate, validate
from sim.review.ensemble_store import (
    BASE,
    KEY,
    STATUSES,
    _page,
    build,
    check,
    file_digest,
    inventory,
    predicate,
    source,
)
from sim.review.od import _digest, _unique
from sim.review.visual_science import sample_packet
from sim.review.visual_transforms import shape

CAPABILITIES = dict(
    schema=VERSION,
    fields=list(BASE),
    statuses=list(STATUSES),
    actions=["inspect", "inventory", "rows", "estimate", "overview", "drill"],
    guide="Use ensemble INDEX --sha256 DIGEST --request REQUEST.json. Index authorized JSONL with ensemble-index.",
)


def _rows(path):
    with Path(path).open("rb") as f:
        while line := f.readline(65537):
            if len(line) > 65536:
                raise ValueError("Limit each JSONL row to 64 KiB")
            yield json.loads(line.decode("utf8"), object_pairs_hook=_unique)


def _packet(result, info):
    fields = {k: dict(unit=None, role="identity", definition=k) for k in KEY}
    for k in ("event", "status"):
        fields[k] = dict(unit=None, role="category" if k == "event" else k, definition=k)
    for k, unit in dict(time_s="s", available_s="s", weight="1", **info["meta"]["units"]).items():
        role = (
            "coordinate"
            if k in ("time_s", "available_s", "simulation_time", "horizon_s")
            else "weight"
            if k == "weight"
            else "measurement"
        )
        fields[k] = dict(unit=unit, role=role, definition=k)
    return sample_packet(fields, result["rows"], provenance=f"Exact page {result['offset']} from {_digest(result)}")


def _budget(info, spec, limits, output):
    estimate_values = estimate(info, spec)
    shape(limits, "", "memory_mib disk_mib seconds frames panels")
    for k, v in limits.items():
        if type(v) not in (int, float) or not v >= estimate_values[k]:
            raise ValueError(
                f"Estimated {k} exceeds budget. Reduce bins, resolution or representatives, or narrow the input"
            )
    if output:
        if output.exists() or output.is_symlink():
            raise ValueError("Use a new directory for each ensemble export")
        output.parent.mkdir(parents=True, exist_ok=True)
        if shutil.disk_usage(output.parent).free < estimate_values["disk_mib"] * 1048576:
            raise ValueError("Insufficient space for overview")
    return estimate_values


def _export(output, overview, digest, estimates, timings, cancel):
    from sim.plotting.ensemble_view import draw, viewer
    from sim.review.visual_rendering import _write

    with TemporaryDirectory(dir=output.parent, prefix=".overview-") as staging:
        root = Path(staging) / "bundle"
        root.mkdir()
        start = time.perf_counter()
        _write(root / "summary.json", overview)
        rects = draw(root, overview, digest)
        timings["encoding_s"] = time.perf_counter() - start
        check(cancel)
        start = time.perf_counter()
        viewer(root, overview, digest, rects)
        files = {p.name: file_digest(p, cancel) for p in root.iterdir()}
        timings["export_s"] = time.perf_counter() - start
        receipt = dict(
            schema="oel.ensemble.render.v1",
            overview_sha256=digest,
            source_sha256=overview["source_sha256"],
            estimates=estimates,
            timings=timings,
            files=files,
            visual_review_required=True,
        )
        _write(root / "receipt.json", receipt)
        check(cancel)
        root.rename(output)
    return _digest(receipt)


def _summary(db, info, sha, spec, reuse, worker_times, cancel):
    if reuse is not None:
        from sim.review.visualization import _load

        path, pin = reuse
        cached = _load(path)
        if (
            _digest(cached) != pin
            or cached["schema"] != VERSION
            or cached.get("bin_algorithm") != BIN_ALGORITHM
            or (spec["weighted"] and cached["quantiles"].get("weight_algorithm") != WEIGHT_ALGORITHM)
            or cached["source_sha256"] != sha
            or _digest(cached["spec"]) != _digest(spec)
        ):
            raise ValueError("Stale or inconsistent summary. Recompute from the pinned index")
        worker_times["cached"] = True
        return cached
    worker_times["cached"] = False
    return aggregate(db, info, sha, spec, timings=worker_times, cancel=cancel)


def inspect_ensemble(path, expected_sha256, request, *, output=None, reuse=None, workers=1, cancel=None):
    """Run a bounded read. Reuse accepts a summary path and its independently retained digest."""
    start = time.perf_counter()
    action = request.get("action") if isinstance(request, dict) else None
    if action not in CAPABILITIES["actions"]:
        raise ValueError(f"Use an action in {CAPABILITIES['actions']}")
    if output is not None and action != "overview" or reuse is not None and action not in ("overview", "drill"):
        raise ValueError("Only overview writes an output. Reuse is for overview and drill")
    dest = None if output is None else Path(output)
    with source(path, expected_sha256, workers=workers, cancel=cancel) as (db, info):
        timings = dict(binding_s=time.perf_counter() - start)
        opts = {k: v for k, v in request.items() if k != "action"}
        if action == "inspect":
            shape(opts, "")
            return dict(CAPABILITIES, meta=info["meta"], rows=info["rows"], source_sha256=expected_sha256)
        if action == "inventory":
            shape(opts, "", "level offset limit through where")
            return inventory(db, **opts)
        if action == "rows":
            shape(opts, "", "offset limit through where")
            scope, params = predicate(opts.get("where"), opts.get("through"))
            return dict(
                source_sha256=expected_sha256,
                **_page(db, scope, params, offset=opts.get("offset", 0), limit=opts.get("limit", 50)),
            )
        if action == "drill":
            shape(opts, "view", "cell identity offset limit packet selection")
        else:
            shape(opts, "view", "budget")
        spec = validate(opts.pop("view"), info)
        estimates = _budget(info, spec, opts.pop("budget", {}), dest)
        if action == "estimate":
            return estimates
        summary = _summary(db, info, expected_sha256, spec, reuse, timings, cancel)
        digest = _digest(summary)
        if action == "drill":
            if "selection" in opts:
                sel = opts.pop("selection")
                shape(sel, "cell count overview_sha256")
                if (
                    "cell" in opts
                    or sel["overview_sha256"] != digest
                    or not any(c[:2] == sel["cell"] and c[2] == sel["count"] for c in summary["cells"])
                ):
                    raise ValueError("Selection does not match the current overview")
                opts["cell"] = sel["cell"]
            packet = opts.pop("packet", False)
            if type(packet) is not bool:
                raise ValueError("packet must be true or false")
            result = drill(db, summary, **opts)
            if packet:
                result["packet"] = _packet(result, info)
            return result
    result = dict(overview_sha256=digest, estimates=estimates, timings=timings)
    if dest is None:
        result["overview"] = summary
    else:
        result["receipt_sha256"] = _export(dest, summary, digest, estimates, timings, cancel)
        result.update(
            {
                k: summary[k]
                for k in ("source_sha256", "population", "complete", "missing", "extremes", "mass", "sampling")
            }
        )
        result["quantiles"] = summary["quantiles"]["overall"]
        result["median_by_x_bin"] = [row[1] if row else None for row in summary["quantiles"]["by_x"]]
        intervals = [q for q in summary["quantiles"]["by_x"] if q]
        if intervals:
            widths = [q[2] - q[0] for q in intervals]
            medians = [q[1] for q in intervals]
            result["occupied_bin_checks"] = dict(
                p05_p95_width_range=[min(widths), max(widths)],
                median_decreases=sum(a > b for a, b in zip(medians, medians[1:])),
                median_increases=sum(a < b for a, b in zip(medians, medians[1:])),
            )
        result["bounds"] = summary["bounds"]
    return result


def register(commands):
    cmd = commands.add_parser("ensemble-index", help="Stream authorized scalar rows into a fresh local index")
    cmd.add_argument("rows", help="JSONL file")
    cmd.add_argument("--metadata", required=True, help="JSON object with units and provenance")
    cmd.add_argument("--output", required=True)
    cmd = commands.add_parser("ensemble", help="Inspect, estimate, summarize or drill into large indexed evidence")
    cmd.add_argument("index")
    cmd.add_argument("--sha256", required=True, help="Digest returned at index creation")
    cmd.add_argument("--request", help="JSON or YAML action. Defaults to inspect")
    cmd.add_argument("--output", help="New directory for an overview bundle")
    cmd.add_argument("--reuse", nargs=2, metavar=("SUMMARY", "DIGEST"))
    cmd.add_argument("--selection", help="Offline cell JSON for drill")


def run(args):
    from sim.review.visualization import _document, _load

    try:
        if args.action == "ensemble-index":
            return build(args.output, _load(args.metadata), _rows(args.rows))
        request = _document(args.request) if args.request else dict(action="inspect")
        if args.selection:
            if "selection" in request:
                raise ValueError("Use only one selection")
            request["selection"] = _load(args.selection)
        return inspect_ensemble(args.index, args.sha256, request, output=args.output, reuse=args.reuse)
    except sqlite3.Error as exc:
        raise ValueError("Cannot read or write the local ensemble index") from exc
