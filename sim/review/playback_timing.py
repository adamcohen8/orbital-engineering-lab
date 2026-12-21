"""Bounded discrete playback clocks. Wall time is never inferred from sample spacing."""

from __future__ import annotations

from sim.plotting.animation_quality import STRICT_AGENT_ANIMATION_QUALITY as POLICY
from sim.review.od import _digest, _number
from sim.review.visual_presentation import caption
from sim.review.visual_snapshot import CLOCKS, read_snapshot
from sim.review.visual_transforms import shape

HISTORY = "oel.visualization.history.v1"


def revision_history(entries):
    """Seal an explicitly chosen branch of completed snapshots and cumulative resource receipts."""
    data = dict(schema=HISTORY, entries=entries)
    packet = dict(data=data, sha256=_digest(data))
    read_history(packet)
    return packet


def read_history(packet):
    shape(packet, "data sha256")
    data = packet["data"]
    shape(data, "schema entries")
    records = data["entries"]
    if data["schema"] != HISTORY or _digest(data) != packet["sha256"]:
        raise ValueError("History digest mismatch")
    if not isinstance(records, list) or not 1 <= len(records) <= POLICY.max_frames:
        raise ValueError("Supply a bounded branch of completed snapshots")
    previous = None
    seen = set()
    out = []
    for entry in records:
        shape(entry, "snapshot failed reused wall_s cost cost_unit disposition")
        meta, tables = read_snapshot(entry["snapshot"])
        caption(meta["revision"])
        caption(entry["cost_unit"])
        caption(entry["disposition"])
        if meta["attempts"] is None or meta["receipt_s"] is None:
            raise ValueError("Each revision needs attempts and a completion receipt")
        if meta["revision"] in seen or previous and meta["parent"] != previous["revision"]:
            raise ValueError("Follow one explicit parent-linked branch without repeats")
        seen.add(meta["revision"])
        resource = {k: v for k, v in entry.items() if k != "snapshot"}
        resource["attempts"] = meta["attempts"]
        _number(entry["wall_s"], entry["cost"])
        if any(type(entry[k]) is not int for k in ("failed", "reused")):
            raise ValueError("Failed and reused totals must be integer counts")
        prior = previous["resource"] if previous else {}
        for key in ("attempts", "failed", "reused", "wall_s", "cost"):
            if resource[key] < prior.get(key, 0):
                raise ValueError("Resource totals must be cumulative")
        if entry["failed"] - prior.get("failed", 0) > meta["attempts"] - prior.get("attempts", 0):
            raise ValueError("Attempts must include failed trials. Reused results are counted separately")
        if previous and (
            any(meta[k] != previous[k] for k in ("frame", "mode", "constants", "product"))
            or meta["receipt_s"] <= previous["receipt_s"]
            or meta["cutoff_s"] < previous["cutoff_s"]
            or resource["cost_unit"] != prior["cost_unit"]
        ):
            raise ValueError("Require consistent branch metadata and increasing receipt times")
        # An experiment cannot use evidence newer than its completion receipt.
        for r in tables[meta["product"]].rows:
            if r["available_s"] > meta["receipt_s"] or (r.get("scored_at_s") or 0) > meta["receipt_s"]:
                raise ValueError("Record postdates the experiment receipt")
        previous = dict(meta, resource=resource)
        out.append((previous, tables[meta["product"]]))
    return out


def schedule(clock, playback):
    shape(clock, "field mode", "resource")
    shape(playback, "ticks fps", "events pauses direction secondary")
    field = clock["field"]
    if field not in CLOCKS or clock["mode"] not in ("as_issued", "retrospective"):
        raise ValueError("Choose a supported dimension and as_issued or retrospective mode")
    if field == "computational_budget":
        if clock.get("resource") not in ("attempts", "wall_s", "cost"):
            raise ValueError("Name the budget resource attempts, wall_s or cost")
    elif "resource" in clock:
        raise ValueError("Use resource only for computational_budget")
    ticks = playback["ticks"]
    fps = playback["fps"]
    if (
        type(fps) is not int
        or not 1 <= fps <= 60
        or not isinstance(ticks, list)
        or not 2 <= len(ticks) <= POLICY.max_frames
    ):
        raise ValueError("Use integer fps from 1 to 60 and 2 to 600 distinct ticks")
    discrete = field == "hypothesis_revision"
    if discrete:
        for key in ticks:
            caption(key)
    else:
        _number(*ticks)
        if any(a >= b for a, b in zip(ticks, ticks[1:])):
            raise ValueError("List ticks in increasing clock order, even for reverse playback")
        if field in ("computational_budget", "forecast_horizon") and ticks[0] < 0:
            raise ValueError("Use nonnegative budget or lead time")
        if clock.get("resource") == "attempts" and any(type(t) is not int for t in ticks):
            raise ValueError("Attempts must be integer counts")
    if len(set(ticks)) != len(ticks) or playback.get("direction", "forward") not in ("forward", "reverse"):
        raise ValueError("Use unique ticks and forward or reverse direction")
    events = {}
    pauses = {}
    for key, mapping, value in (("events", events, "label"), ("pauses", pauses, "frames")):
        entries = playback.get(key, [])
        if not isinstance(entries, list) or len(entries) > len(ticks):
            raise ValueError("Use one event or pause per selected tick")
        for entry in entries:
            shape(entry, "at " + value)
            t = entry["at"]
            if isinstance(t, bool) or t not in ticks or t in mapping:
                raise ValueError("Give each event and pause one exact tick")
            if key == "events":
                caption(entry[value])
            elif type(entry[value]) is not int or not 1 <= entry[value] <= POLICY.max_frames:
                raise ValueError("Pause frames must be positive integers")
            mapping[t] = entry[value]
    ordered = ticks[::-1] if playback.get("direction") == "reverse" else ticks
    count = len(ticks) + sum(pauses.values())
    if count > POLICY.max_frames or count / fps > POLICY.max_duration_s:
        raise ValueError("Limit playback including pauses to 600 frames and 30 seconds")
    frames = []
    for tick in ordered:
        for hold in range(1 + pauses.get(tick, 0)):
            frames.append(
                dict(
                    tick=tick,
                    index=len(frames),
                    pts_s=len(frames) / fps,
                    hold=bool(hold),
                    event=events.get(tick) if not hold else None,
                )
            )
    return frames


def select_revision(history, clock, ticks, tick):
    field = clock["field"]
    if field == "hypothesis_revision":
        if ticks != [meta["revision"] for meta, _ in history]:
            raise ValueError("List the supplied revisions in exact parent order")
        return history[ticks.index(tick)]
    if field == "investigation_time":
        milestones = [m["receipt_s"] for m, _ in history]
    elif field == "computational_budget":
        milestones = [m["resource"][clock["resource"]] for m, _ in history]
    else:
        raise ValueError("A revision branch uses investigation_time, hypothesis_revision or computational_budget")
    if any(a == b for a, b in zip(milestones, milestones[1:])):
        raise ValueError("Ambiguous equal resource totals. Use hypothesis_revision for these records")
    if any(ticks[0] < m < ticks[-1] and m not in ticks for m in milestones):
        raise ValueError("Include every completed revision event in the playback window")
    matches = [entry for entry, at in zip(history, milestones, strict=True) if at <= tick]
    return matches[-1] if matches else None
