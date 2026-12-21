"""Sample-only retrospective history projected from an immutable OD vintage."""

from __future__ import annotations

from bisect import bisect_right
from collections import Counter, defaultdict
from pathlib import Path

from sim.data_io.common import decode_text, digest, read_bytes, strict_json
from sim.estimation.augmented_dynamics import canonical_digest
from sim.pro_tracking_od.continuous import normalize_rows
from sim.pro_tracking_od.revisions import issued_solution
from sim.review import od

from .delivery import bind_snapshot, read_document
from .intake import coverage, seconds


def _events(problem, result):
    events = []
    for cmd in problem.get("maneuver_control", {}).get("commands", []):
        kind = "inferred_event" if cmd.get("origin") == "inferred" else "reported_command"
        start = end = cmd["time_s"]
        for seg in cmd.get("segments", []):
            end += seg["duration_s"]
        events.append(dict(kind=kind, start_s=start, end_s=end, command=cmd))
    for change in problem.get("events", []):
        events.append(dict(kind="model_change", start_s=change["time_s"], end_s=change["time_s"], change=change))
    previous = None
    for record in result["records"]:
        t = record["time_s"]
        if record.get("smoothing_boundary") or record.get("reinitialized"):
            events.append(dict(kind="estimator_boundary", start_s=t, end_s=t))
        if record["maneuver_warning"] or record["maneuver_confirmed"]:
            events.append(
                dict(
                    kind="residual_warning",
                    warning_time_s=t,
                    previous_sample_s=previous,
                    nis=record["nis"],
                    alternatives=["dynamics", "station bias", "timing", "environment", "observation error"],
                )
            )
        previous = t
    return sorted(events, key=lambda e: (e.get("warning_time_s", e.get("end_s")), e["kind"]))


def _measurements(problem, result):
    audit = {r["measurement_id"]: r for r in result["tracking_audit"]["rows"]}
    records = {
        r["measurement_id"]: r
        for block in result["measurement_evidence"].values()
        for group in block
        for r in group["records"]
    }
    rows = []
    for i, raw in enumerate(problem["measurements"]):
        key = raw["measurement_id"]
        decision = audit.pop(key)
        if raw["time_s"] != decision["time_s"] or raw["kind"] != decision["kind"]:
            raise ValueError("Inconsistent observation identity")
        rows.append(dict(row=i, raw=raw, audit=decision, model=records.get(key)))
    if audit or len(rows) != result["tracking_audit"]["distinct_input_count"]:
        raise ValueError("Incomplete measurement reconciliation")
    return rows


def _bind_original(path, manifest, rows):
    """Recover original row indices only for a matching complete input snapshot."""
    payload = read_bytes(path)
    source = strict_json(decode_text(payload))
    positions = defaultdict(list)
    normalized, duplicates = normalize_rows(source["measurements"])
    if canonical_digest(dict(source, measurements=normalized)) != manifest["problem_sha256"]:
        raise ValueError("Original input does not match this revision")
    for i, row in enumerate(source["measurements"]):
        positions[row["measurement_id"]].append(i)
    for entry in rows:
        entry["original_rows"] = positions[entry["raw"]["measurement_id"]]
    return dict(sha256=digest(payload), duplicates=duplicates)


def _continuous(path, index, solution, original, snapshot, snapshot_sha256):
    bundle = issued_solution(path, index)
    problem, result = bundle["problem"], bundle["result"]
    if result["object_id"] != problem["object_id"] or problem["inertial_frame"] not in ("EME2000", "GCRF"):
        raise ValueError("Inconsistent object or unsupported frame")
    if solution not in ("filtered", "smoothed", "forecast"):
        raise ValueError("Select filtered, smoothed or forecast")
    forecast = solution == "forecast"
    prefix = "" if forecast else solution + "_"
    samples = []
    horizons = {}
    if solution == "smoothed":
        # Ordinary fixed-interval RTS records predate the per-row lag receipt.
        # Recover each segment's last update without crossing a reset.
        end = None
        for record in reversed(result["records"]):
            t = record["time_s"]
            if end is None:
                end = t
            horizons[t] = record.get("smoothed_through_s", end)
            if record["smoothing_boundary"]:
                end = None
    for record in result["holdout" if forecast else "records"]:
        t = record["time_s"]
        through = result["records"][-1]["time_s"] if forecast else t
        if solution == "smoothed":
            through = horizons[t]
        samples.append(
            dict(
                time_s=t,
                state=record[prefix + "state"],
                covariance=record[prefix + "covariance"],
                conditioned_through_s=through,
                decision="withheld" if forecast else "accepted" if record["measurement_accepted"] else "rejected",
                nis=record["nis"],
            )
        )
    meta = dict(
        source_sha256=bundle["manifest_sha256"],
        revision=bundle["manifest"]["index"],
        problem_sha256=bundle["manifest"]["problem_sha256"],
        parent=bundle["manifest"]["parent"],
        object_id=problem["object_id"],
        solution=solution,
        frame=dict(
            axes=problem["inertial_frame"],
            origin="NAIF:399",
            epoch=str(problem["epoch_jd_utc"]),
            time_scale="UTC JD anchor + scenario seconds",
        ),
        state_contract=result["state_contract"],
        quality=result["quality_gates"],
        qualification=result["qualification"],
        fit_through_s=problem["fit_through_s"],
        closed_through_s=problem["closed_through_s"],
        duplicates_ignored=result["duplicate_rows_ignored"],
        sources=[{k: v for k, v in src.items() if k != "path"} for src in problem.get("sources", [])],
        independent_measurements=problem["independent_measurements"],
        model_sha256=od._digest(result["dynamics"]),
    )
    rows = _measurements(problem, result)
    if snapshot is not None:
        meta["delivery"] = bind_snapshot(
            read_document(snapshot), meta["problem_sha256"], rows, samples, snapshot_sha256
        )
    if original is not None:
        meta["original"] = _bind_original(original, bundle["manifest"], rows)
    rows = [r for r in rows if (r["audit"]["partition"] == "holdout") == forecast]
    return meta, samples, rows, _events(problem, result)


def _portable(path, solution):
    packet = od.read_packet(path)
    data = packet["data"]
    if solution is not None and data["solution"] != solution:
        raise ValueError("Requested solution differs from packet")
    estimates = [s["estimate"] for s in data["samples"]]
    meta = dict(
        source_sha256=packet["sha256"],
        parent=data["source_sha256"],
        object_id=data["object_id"],
        solution=data["solution"],
        frame=od._frame(estimates[0]),
        state_contract=dict(names=estimates[0]["components"], units=estimates[0]["units"]),
        assumptions=data["assumptions"],
        quality="marginal packet only, input ancestry and processing cutoff unknown",
    )
    samples = [
        dict(
            time_s=e["frame"]["elapsed_s"],
            state=e["state"],
            covariance=e["covariance"],
            conditioned_through_s=None,
            decision=None,
        )
        for e in estimates
    ]
    rows = []
    for i, r in enumerate(data["observations"]):
        audit = dict(
            r,
            station_id=r["station"],
            components=[r["component"]],
            units=[r["unit"]],
            residual=[r["residual"]],
            normalized=[r["normalized"]],
        )
        rows.append(dict(row=i, raw=None, model=None, audit=audit))
    return meta, samples, rows, []


def _segment(samples, events, gap_s):
    # A jump at a sample belongs to the post-event arc. Without both sides
    # of a TrajectoryEvent we cannot form an interpolable state history.
    cuts = sorted(
        {
            t
            for e in events
            for t in ([e["warning_time_s"]] if e["kind"] == "residual_warning" else [e["start_s"], e["end_s"]])
        }
    )
    segment = -1
    previous = None
    for row in samples:
        t = row["time_s"]
        if previous is None or t - previous > gap_s or bisect_right(cuts, t) != bisect_right(cuts, previous):
            segment += 1
        row["segment"] = segment
        previous = t


def _in_window(event, low, high):
    if event["kind"] == "residual_warning":
        # The onset bracket becomes evidence only at the warning epoch.
        return low <= event["warning_time_s"] <= high
    return event["end_s"] >= low and event["start_s"] <= high


def _summary(rows, gap_s):
    groups = defaultdict(list)
    for row in rows:
        r = row["audit"]
        groups[r.get("kind"), r["station_id"]].append(r)
    result = []
    for (kind, station), items in groups.items():
        scores = [
            (abs(z), r["time_s"], r["measurement_id"], component)
            for r in items
            if "normalized" in r
            for component, z in zip(r["components"], r["normalized"], strict=True)
        ]
        peak = None
        if scores:
            z, t, key, c = max(scores, key=lambda x: x[0])
            peak = dict(abs_normalized=z, time_s=t, measurement_id=key, component=c)
        result.append(
            dict(
                kind=kind,
                station=station,
                coverage=coverage([r["time_s"] for r in items], gap_s),
                decisions=dict(Counter(r["decision"] for r in items)),
                peak=peak,
            )
        )
    return result


def history(
    source,
    *,
    gap_s,
    solution=None,
    index=None,
    original=None,
    snapshot=None,
    snapshot_sha256=None,
    expected_sha256=None,
    start_s=None,
    end_s=None,
    station=None,
    detail=False,
):
    """Inspect a verified OD ledger or review packet. Windows select evidence, never refit."""
    seconds(gap_s, positive=True)
    low = seconds(start_s) if start_s is not None else -float("inf")
    high = seconds(end_s) if end_s is not None else float("inf")
    if high < low:
        raise ValueError("Reversed history interval")
    if snapshot_sha256 is not None and snapshot is None:
        raise ValueError("Supply a snapshot for this digest")
    path = Path(source)
    if path.is_dir():
        meta, samples, rows, events = _continuous(
            path, index, "filtered" if solution is None else solution, original, snapshot, snapshot_sha256
        )
    else:
        if index is not None or original is not None or snapshot is not None:
            raise ValueError("Revision, snapshot and original input selection require a ledger")
        meta, samples, rows, events = _portable(path, solution)
    if expected_sha256 is not None and meta["source_sha256"] != expected_sha256:
        raise ValueError("History source digest changed")
    if not samples:
        raise ValueError("No estimates for this solution")
    _segment(samples, events, gap_s)
    selected = [s for s in samples if low <= s["time_s"] <= high]
    rows = [
        r
        for r in rows
        if low <= r["audit"]["time_s"] <= high and (station is None or r["audit"]["station_id"] == station)
    ]
    if station is not None and not rows:
        raise ValueError("No matching station observations in this window")
    # Keep IDs stable when the query clips a segment.
    segments = {}
    for sample in selected:
        i = sample["segment"]
        arc = segments.setdefault(i, dict(id=i, first_s=sample["time_s"], count=0))
        arc.update(last_s=sample["time_s"], count=arc["count"] + 1)
    visible = [e for e in events if _in_window(e, low, high)]
    result = dict(
        schema="oel.orbint.history.v1",
        mode="retrospective",
        available_at=None,
        interpolation="none",
        gap_s=gap_s,
        **meta,
        window=dict(start_s=start_s, end_s=end_s, station=station),
        coverage=coverage([s["time_s"] for s in selected], gap_s) if selected else None,
        segments=list(segments.values()),
        streams=_summary(rows, gap_s),
        first_warning_s=next((e["warning_time_s"] for e in visible if e["kind"] == "residual_warning"), None),
        events=visible,
    )
    if detail:
        result.update(samples=selected, measurements=rows)
    return result
