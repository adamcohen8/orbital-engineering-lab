"""Causal catalog trend diagnostics, separate from sensor residual detection."""

from __future__ import annotations

from bisect import bisect_left
from statistics import median

from sim.estimation.augmented_dynamics import canonical_digest

from .catalog_history import HISTORY, usable_rows
from .change_timeline import score_changes
from .delivery import _open, _seal
from .evidence_claims import evidence_series
from .intake import seconds

TRENDS = "oel.orbint.catalog_trends.v1"


def _baseline(prior, item, window, policy):
    # Only compare previous changes of similar duration. No arbitrary epsilon
    # substitutes for the caller's declared resolution.
    rows = []
    for r in reversed(prior):
        if item["start_s"] - r["start_s"] > window:
            break
        if (
            r["available_s"] <= item["available_s"]
            and abs(r["gap_s"] - item["gap_s"]) <= policy["gap_fraction"] * item["gap_s"]
        ):
            rows.append(r)
    result = dict(window_s=window, n=len(rows), score=None)
    if len(rows) < policy["minimum"]:
        return dict(result, reason="insufficient_history")
    rates = [r["change_m"] / r["gap_s"] for r in rows]
    center = median(rates)
    background = center * item["gap_s"]
    mad = median(abs(x - center) for x in rates) * item["gap_s"]
    width = max(policy["floor_m"], 1.4826 * mad)
    result.update(
        expected_m=background, mad_m=mad, scale_m=width, oldest_s=rows[-1]["start_s"], latest_s=rows[0]["end_s"]
    )
    if not width:
        return dict(result, reason="zero_dispersion")
    return dict(result, score=abs(item["change_m"] - background) / width)


def _phases(segment, policy):
    """Describe changes relative to a trailing linear drift and later support."""
    anchor = None
    last_sign = 0
    for i, row in enumerate(segment):
        base = row["baselines"][-1]
        row.update(phase="insufficient_history", supported=False, contrary_ids=[], followup_ids=[])
        if base["score"] is None:
            continue
        row["phase"] = "drift"
        if row["local_score"] < policy["threshold"]:
            continue
        rate = base["expected_m"] / row["gap_s"]
        departure = row["change_m"] - base["expected_m"]
        sign = 1 if departure > 0 else -1
        later = segment[i + 1 : i + 1 + policy["followup"]]
        while i + 1 + len(later) < len(segment) and later[-1]["end_s"] - row["end_s"] < policy["followup_s"]:
            later.append(segment[i + 1 + len(later)])
        row["followup_ids"] = [r["id"] for r in later]
        if len(later) < policy["followup"] or later[-1]["end_s"] - row["end_s"] < policy["followup_s"]:
            row.update(phase="open", needed="More uninterrupted follow-up")
            continue
        row["first_alert_available_s"] = max(r["available_s"] for r in [row, *later])
        row["residual_m"] = departure
        row["drift_alternative_m_per_day"] = rate * 86400
        row["contrary_ids"] = [
            r["id"]
            for r in later
            if sign * (r["height_m"] - row["prior_height_m"] - rate * (r["end_s"] - row["start_s"]))
            < 0.5 * abs(departure)
        ]
        if row["contrary_ids"]:
            row["phase"] = "transient"
            continue
        if (
            i
            and segment[i - 1]["phase"] == "transient"
            and abs(
                row["height_m"] - segment[i - 1]["prior_height_m"] - rate * (row["end_s"] - segment[i - 1]["start_s"])
            )
            <= base["scale_m"] * policy["threshold"]
        ):
            row["phase"] = "return_from_transient"
            continue
        if anchor is None:
            anchor = (row["prior_height_m"], row["start_s"], rate, sign)
            row["phase"] = "onset"
        elif sign == anchor[3]:
            row["phase"] = "continuation" if last_sign == sign and segment[i - 1]["supported"] else "renewed_change"
        else:
            offset = (row["height_m"] - anchor[0] - anchor[2] * (row["end_s"] - anchor[1])) * anchor[3]
            row["phase"] = "partial_recovery"
            if offset <= base["scale_m"] * policy["threshold"]:
                row["phase"] = "recovery" if offset >= -base["scale_m"] * policy["threshold"] else "overshoot"
                anchor = None
        row["supported"] = True
        last_sign = sign


def catalog_trends(
    history,
    *,
    expected_sha256,
    gap_s,
    windows_s,
    floor_m,
    threshold,
    minimum=4,
    gap_fraction=0.5,
    followup=2,
    followup_s=0,
    cluster_s=0,
    context=None,
):
    """Compute the entire visible ranking, including unsupported rows and gaps."""
    if not expected_sha256:
        raise ValueError("Pin the history")
    data = _open(history, HISTORY, expected_sha256)
    seconds(gap_s, positive=True)
    seconds(threshold, positive=True)
    if (
        not isinstance(windows_s, list)
        or not 2 <= len(windows_s) <= 8
        or sorted(set(seconds(t, positive=True) for t in windows_s)) != windows_s
        or type(minimum) is not int
        or minimum < 2
        or type(followup) is not int
        or followup < 1
        or min(seconds(floor_m), seconds(followup_s), seconds(cluster_s)) < 0
        or not 0 <= seconds(gap_fraction) <= 1
    ):
        raise ValueError("Declare increasing windows, coverage, thresholds and resolution")
    policy = dict(
        gap_s=gap_s,
        windows_s=list(windows_s),
        floor_m=floor_m,
        threshold=threshold,
        minimum=minimum,
        gap_fraction=gap_fraction,
        followup=followup,
        followup_s=followup_s,
        cluster_s=cluster_s,
    )
    rows = usable_rows(data)
    order = {e["id"]: i for i, e in enumerate(data["epochs"])}

    def feeds(r):
        result = {}
        for v in r["references"]:
            source = data["deliveries"][v["source"]]
            result.setdefault(source["instrument"], source["support_s"])
        return result

    labels = {}
    for label in context or []:
        if label["available_s"] is None or seconds(label["available_s"]) > data["cutoff_s"]:
            continue
        if not isinstance(label["label"], str) or not label["label"].strip() or label["id"] not in order:
            raise ValueError("Expected an environmental label for a visible epoch")
        labels[label["id"]] = dict(label=label["label"], available_s=label["available_s"])
    changes = []
    segments = [[]]
    for a, b in zip(rows, rows[1:]):
        dt = b["time_s"] - a["time_s"]
        h0, h1 = [r["metrics"]["mean_height_m"] for r in (a, b)]
        left, right = feeds(a), feeds(b)
        common = left.keys() & right.keys()
        seen = max(a["support_s"], b["support_s"])
        if common:
            seen = min(max(left[k], right[k]) for k in common)
        reason = None
        if order[b["id"]] != order[a["id"]] + 1:
            reason = "conflict"
        elif dt > gap_s:
            reason = "gap"
        elif not common:
            reason = "source_switch"
        item = dict(
            id=b["id"],
            context=labels.get(b["id"]),
            prior_id=a["id"],
            start_s=a["time_s"],
            end_s=b["time_s"],
            gap_s=dt,
            available_s=seen,
            prior_height_m=h0,
            height_m=h1,
            change_m=h1 - h0,
            exclusion=reason,
            local_score=None,
            supported=False,
            phase="unknown",
        )
        changes.append(item)
        if reason:
            segments.append([])
            continue
        prior = segments[-1]
        item["baselines"] = [_baseline(prior, item, w, policy) for w in windows_s]
        scores = [v["score"] for v in item["baselines"] if v["score"] is not None]
        item["local_score"] = max(scores, default=None)
        prior.append(item)
    events = []
    intervals = []
    for segment in segments:
        if not segment:
            continue
        _phases(segment, policy)
        intervals.append(dict(start_s=segment[0]["start_s"], end_s=segment[-1]["end_s"]))
        for r in segment:
            if r["supported"]:
                events.append(
                    dict(
                        event_id=r["id"],
                        start_s=r["start_s"],
                        end_s=r["end_s"],
                        first_alert_available_s=r["first_alert_available_s"],
                        phase=r["phase"],
                        supported=True,
                    )
                )
    eligible = [r for r in changes if not r["exclusion"]]
    local = [r for r in eligible if r["local_score"] is not None]
    for kind, items, metric in [
        ("global", eligible, lambda r: abs(r["change_m"])),
        ("local", local, lambda r: r["local_score"]),
    ]:
        for rank, r in enumerate(sorted(items, key=lambda v: (-metric(v), v["end_s"])), 1):
            r[kind + "_rank"] = rank
    return _seal(
        dict(
            schema=TRENDS,
            history_sha256=expected_sha256,
            object_id=data["object_id"],
            epoch_utc=data["epoch_utc"],
            cutoff_s=data["cutoff_s"],
            policy=policy,
            policy_sha256=canonical_digest(policy),
            rows=changes,
            events=events,
            observed_intervals=intervals,
            conflict_ids=[e["id"] for e in data["epochs"] if e["status"] == "conflict"],
            counts=dict(pairs=len(changes), eligible=len(eligible), local=len(local), supported=len(events)),
            unknown_s=sum(r["gap_s"] for r in changes if r["exclusion"]),
            limitations=[
                "Related catalog fits. Scores are descriptive, not probabilities or maneuver labels.",
                "Phase support uses later catalog updates within this issue. No independent confirmation.",
            ],
        )
    )


def _block_neighbors(times, selected, width, blocked):
    # Selected epochs are separated by at least width, so a candidate can
    # be inside at most two such neighborhoods. Subtract in the original
    # order rather than rounding cutoffs via selected +/- width.
    i = bisect_left(times, selected)
    for indices in (range(i - 1, -1, -1), range(i, len(times))):
        for j in indices:
            if abs(selected - times[j]) >= width:
                break
            blocked.add(times[j])


def catalog_selection(trends, *, expected_sha256, order="global", limit=12, start_s=None, end_s=None, mode="targeted"):
    """Trace a presentation back to the entire eligible population."""
    data = _open(trends, TRENDS, expected_sha256)
    if mode not in ("targeted", "brute_force"):
        raise ValueError("Unknown review mode")
    if not expected_sha256 or order not in ("global", "local", "chronological") or type(limit) is not int or limit < 1:
        raise ValueError("Pin the trends and specify a positive display limit and order")
    if start_s is not None and end_s is not None and seconds(start_s) > seconds(end_s):
        raise ValueError("Reversed selection")
    pool = []
    omitted = []
    for r in data["rows"]:
        reason = r["exclusion"]
        if (start_s is not None and r["end_s"] < seconds(start_s)) or (
            end_s is not None and r["end_s"] > seconds(end_s)
        ):
            reason = "outside_window"
        elif order == "local" and not reason and r["local_score"] is None:
            reason = "insufficient_baseline"
        if reason:
            omitted.append(dict(id=r["id"], reason=reason))
        else:
            pool.append(r)
    # Canonical catalog epochs are finite floats. Keep the original comparison
    # path for noncanonical documents, including their existing error behavior.
    policy = data.get("policy")
    width = policy.get("cluster_s") if type(policy) is dict else None
    indexed = type(width) in (int, float) and all(type(r) is dict and type(r.get("end_s")) is float for r in pool)
    times = sorted(r["end_s"] for r in pool) if indexed and order != "chronological" and width > 0 else []
    if order != "chronological":
        pool.sort(key=lambda r: r[order + "_rank"])
    blocked = set()
    shown = []
    for r in pool:
        if len(shown) >= limit:
            omitted.append(dict(id=r["id"], reason="limit"))
            continue
        if indexed:
            clustered = r["end_s"] in blocked
        else:
            clustered = (
                any(abs(u["end_s"] - r["end_s"]) < data["policy"]["cluster_s"] for u in shown)
                and order != "chronological"
            )
        if clustered:
            omitted.append(dict(id=r["id"], reason="cluster"))
        else:
            shown.append(r)
            if times:
                _block_neighbors(times, r["end_s"], width, blocked)
    return _seal(
        dict(
            schema="oel.orbint.catalog_selection.v1",
            trends_sha256=expected_sha256,
            order=order,
            mode=mode,
            policy=data["policy"],
            start_s=start_s,
            end_s=end_s,
            limit=limit,
            rows=shown,
            omitted=omitted,
            counts=dict(total=len(data["rows"]), displayed=len(shown), omitted=len(omitted)),
        )
    )


def catalog_changes_series(trends, *, expected_sha256):
    """Bind claims to the complete usable change list, never to a shortlist."""
    data = _open(trends, TRENDS, expected_sha256)
    if not expected_sha256:
        raise ValueError("Pin the trends")
    series = evidence_series(
        [
            dict(id=r["id"], time_s=r["end_s"], value=r["change_m"], available_s=r["available_s"], group="catalog")
            for r in data["rows"]
            if not r["exclusion"]
        ],
        quantity="eligible orbit mean change",
        unit="m",
        frame="TEME",
        epoch_utc=data["epoch_utc"],
        cutoff_s=data["cutoff_s"],
        revision=expected_sha256,
    )

    return _seal(
        dict(
            series["data"],
            exclusions=[
                dict(id=r["id"], reason=r["exclusion"], time_s=r["end_s"]) for r in data["rows"] if r["exclusion"]
            ],
        )
    )


def catalog_samples(trends, *, expected_sha256, offset=0, limit=10000):
    """Produce a bound review table with row identities for drill-down."""
    from sim.review.visual_science import sample_packet

    data = _open(trends, TRENDS, expected_sha256)
    if not data["rows"] or not expected_sha256:
        raise ValueError("Pin nonempty trends")
    if (
        type(offset) is not int
        or type(limit) is not int
        or not 0 <= offset < len(data["rows"])
        or not 1 <= limit <= 10000
    ):
        raise ValueError("Invalid sample page")
    fields = {
        k: dict(unit=unit, role=role, definition=desc)
        for k, unit, role, desc in (
            ("time_s", "s", "coordinate", "Later epoch from issue anchor"),
            ("available_s", "s", "coordinate", "Both estimates available"),
            ("gap_s", "s", "estimate", "Time between epochs"),
            ("change_m", "m", "estimate", "Eligible change in orbit mean"),
            ("phase", None, "category", "Catalog trend disposition at cutoff"),
            ("id", None, "identity", "History epoch identifier"),
        )
    }
    rows = [
        dict(
            time_s=r["end_s"],
            available_s=r["available_s"],
            gap_s=r["gap_s"],
            change_m=None if r["exclusion"] else r["change_m"],
            phase=r["phase"],
            id=r["id"],
        )
        for r in data["rows"][offset : offset + limit]
    ]
    return sample_packet(
        fields,
        rows,
        provenance=f"Catalog trends {expected_sha256} from {data['epoch_utc']}, offset {offset} of {len(data['rows'])}",
    )


def score_catalog_phases(trends, truth_windows, *, expected_sha256, limit=3):
    """Separate one-to-one evaluation. Truth is never an input to ranking."""
    data = _open(trends, TRENDS, expected_sha256)
    if not expected_sha256:
        raise ValueError("Pin the assessed trends")

    def score(events):
        result = score_changes(
            dict(detected=events, observed_intervals=data["observed_intervals"], truth_windows=truth_windows)
        )
        widths = {r["event_id"]: r["end_s"] - r["start_s"] for r in events}
        result["bracket_width_s"] = widths
        return result

    reviews = {}
    for order in ("global", "local", "chronological"):
        selection = catalog_selection(trends, expected_sha256=expected_sha256, order=order, limit=limit)
        candidates = [
            dict(
                event_id=r["id"],
                supported=True,
                start_s=r["start_s"],
                end_s=r["end_s"],
                first_alert_available_s=r["available_s"],
            )
            for r in selection["data"]["rows"]
        ]
        reviews[order] = dict(selection_sha256=selection["sha256"], reviewed=len(candidates), score=score(candidates))
    return _seal(
        dict(
            schema="oel.orbint.catalog_scores.v1",
            trends_sha256=expected_sha256,
            truth_sha256=canonical_digest(truth_windows),
            unknown_s=data["unknown_s"],
            phases=score(data["events"]),
            limit=limit,
            reviews=reviews,
        )
    )
