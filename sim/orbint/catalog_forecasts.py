"""Common-epoch OGP comparison and matched-history freshness controls."""

from __future__ import annotations

from bisect import bisect_left, bisect_right
from statistics import median

import numpy as np

from sim.dynamics.orbit.ogp import ogp_propagate_teme_batch_reference

from .catalog_history import HISTORY, elements, usable_rows
from .delivery import _open, _seal
from .evidence_claims import evidence_series
from .intake import seconds

FORECASTS = "oel.orbint.catalog_forecasts.v1"


def _positions(row, times):
    result = ogp_propagate_teme_batch_reference([elements(row)], [(t - row["time_s"]) / 60 for t in times])
    if not result.success.all():
        raise ValueError("Forecast outside OGP domain")
    return result.position_teme_km[0]


def _references(rows, data, external):
    if external is None:
        return [
            dict(
                id=r["id"],
                time_s=r["time_s"],
                available_s=r["support_s"],
                position_teme_km=_positions(r, [r["time_s"]])[0].tolist(),
                group="related_catalog",
            )
            for r in rows
        ]
    seen = set()
    result = []
    for r in external:
        if r["available_s"] is None or seconds(r["available_s"]) > data["cutoff_s"]:
            continue
        if (
            set(r) != {"id", "time_s", "available_s", "position_teme_km", "group"}
            or not all(isinstance(r[k], str) and r[k].strip() for k in ("id", "group"))
            or seconds(r["time_s"]) > r["available_s"]
            or len(r["position_teme_km"]) != 3
            or seen.intersection([r["id"], r["time_s"]])
        ):
            raise ValueError("Expected distinct timed TEME positions with provenance")
        seen.update([r["id"], r["time_s"]])
        result.append(dict(r, position_teme_km=[seconds(v) for v in r["position_teme_km"]]))
    return sorted(result, key=lambda r: r["time_s"])


def _loss(sample, minimum):
    if len(sample) < minimum:
        return dict(n=len(sample), reason="insufficient_references", gain_km=None)
    a, b = [median(r[k] for r in sample) for k in ("older_km", "newer_km")]
    return dict(
        n=len(sample),
        older_km=a,
        newer_km=b,
        gain_km=a - b,
        median_paired_gain_km=median(r["older_km"] - r["newer_km"] for r in sample),
    )


def _summary(rows):
    gains = [r["strict"]["gain_km"] for r in rows if r["strict"]["gain_km"] is not None]
    return dict(
        pairs=len(rows),
        scored=len(gains),
        wins=sum(g > 0 for g in gains),
        ties=gains.count(0),
        median_gain_km=median(gains) if gains else None,
    )


def catalog_forecasts(
    history, *, expected_sha256, gap_s=86400, start_s=86400, end_s=259200, minimum=3, references=None, independent=False
):
    """Backtest successive usable fits. Optional external positions share the history anchor."""
    if (
        not expected_sha256
        or seconds(start_s, positive=True) > seconds(end_s)
        or type(minimum) is not int
        or minimum < 3
        or type(independent) is not bool
        or (references is None and independent)
    ):
        raise ValueError("Pin history and declare a positive horizon, coverage and reference basis")
    seconds(gap_s, positive=True)
    data = _open(history, HISTORY, expected_sha256)
    rows = usable_rows(data)
    refs = _references(rows, data, references)
    times = [r["time_s"] for r in refs]
    groups = {s["group"] for s in data["deliveries"].values()}
    independent = (
        independent
        and bool(refs)
        and None not in groups
        and all(s["parents"] is not None for s in data["deliveries"].values())
        and groups.isdisjoint(r["group"] for r in refs)
    )
    pairs = []
    excluded = []
    index = {r["id"]: i for i, r in enumerate(data["epochs"])}
    work = 0
    for a, b in zip(rows, rows[1:]):
        t = b["time_s"]
        dt = t - a["time_s"]
        if dt > gap_s:
            excluded.append(dict(id=b["id"], prior_id=a["id"], reason="gap", gap_s=dt))
            continue
        lo, hi = bisect_left(times, t + start_s), bisect_right(times, t + end_s)
        work += hi - lo
        if work > 250000:
            raise ValueError("Reduce the comparison horizon or history")
        losses = []
        if hi > lo:
            earlier, later = [_positions(v, times[lo:hi]) for v in (a, b)]
            for ref, x, y in zip(refs[lo:hi], earlier, later):
                u = ref["time_s"]
                losses.append(
                    dict(
                        reference_id=ref["id"],
                        older_age_s=u - a["time_s"],
                        newer_age_s=u - t,
                        strict=max(a["support_s"], b["support_s"]) < u,
                        older_km=float(np.linalg.norm(x - ref["position_teme_km"])),
                        newer_km=float(np.linalg.norm(y - ref["position_teme_km"])),
                    )
                )
        strict = [r for r in losses if r["strict"]]
        pairs.append(
            dict(
                id=b["id"],
                prior_id=a["id"],
                time_s=t,
                gap_s=dt,
                crosses_conflict=index[b["id"]] - index[a["id"]] > 1,
                change_m=b["metrics"]["mean_height_m"] - a["metrics"]["mean_height_m"],
                lag_s=[r["support_s"] - r["time_s"] for r in (a, b)],
                available_s=max([a["support_s"], b["support_s"], *(r["available_s"] for r in refs[lo:hi])]),
                losses=losses,
                strict=_loss(strict, minimum),
                retrospective=_loss(losses, minimum),
            )
        )
    bound = median(abs(p["change_m"]) for p in pairs) if pairs else None
    return _seal(
        dict(
            schema=FORECASTS,
            history_sha256=expected_sha256,
            object_id=data["object_id"],
            epoch_utc=data["epoch_utc"],
            clock=data["clock"],
            cutoff_s=data["cutoff_s"],
            policy=dict(gap_s=gap_s, start_s=start_s, end_s=end_s, minimum=minimum),
            metric="OGP TEME position Euclidean km, older minus newer median loss",
            references=refs,
            tracking_groups=sorted(groups, key=str),
            independent=independent,
            pairs=pairs,
            excluded=excluded,
            overall=_summary(pairs),
            median_absolute_change_m=bound,
            small=_summary([p for p in pairs if abs(p["change_m"]) <= bound]),
            limitations=[
                "Adjacent usable epochs, including bridges over quarantined versions.",
                "Overlapping windows are dependent. Independence requires external evidence.",
                "Agreement does not establish cause or intent.",
            ],
        )
    )


def forecast_series(forecasts, *, expected_sha256, field="newer_km"):
    if not expected_sha256 or field not in ("newer_km", "older_km", "gain_km", "median_paired_gain_km"):
        raise ValueError("Pin forecasts and choose a strict metric")
    data = _open(forecasts, FORECASTS, expected_sha256)
    return evidence_series(
        [
            dict(
                id=r["id"],
                time_s=r["time_s"],
                value=r["strict"].get(field),
                available_s=r["available_s"],
                group=data["object_id"],
            )
            for r in data["pairs"]
        ],
        quantity="strict " + field,
        unit="km",
        frame="TEME",
        epoch_utc=data["epoch_utc"],
        cutoff_s=data["cutoff_s"],
        revision=expected_sha256,
    )


def _sample(item):
    if not item["expected_sha256"]:
        raise ValueError("Pin every forecast")
    data = _open(item["forecasts"], FORECASTS, item["expected_sha256"])
    pair = next((p for p in data["pairs"] if p["id"] == item["pair_id"]), None)
    if pair is None:
        raise ValueError("Unknown comparison")
    labels = [item[k] for k in ("history_id", "regime", "activity", "quality")]
    if not all(isinstance(s, str) and s.strip() for s in labels):
        raise ValueError("Provide independent history and matching labels")
    strict = [r for r in pair["losses"] if r["strict"]]
    return dict(
        history_id=labels[0],
        object_id=data["object_id"],
        pair_id=pair["id"],
        sha256=item["expected_sha256"],
        context=[*labels[1:], data["policy"], data["clock"]],
        groups=sorted(set(data["tracking_groups"]) | {r["group"] for r in data["references"]}, key=str),
        independent=data["independent"],
        gain_km=pair["strict"]["gain_km"],
        timing_s=[
            pair["gap_s"],
            *pair["lag_s"],
            seconds(item["cadence_s"], positive=True),
            *[v for r in strict for v in (r["older_age_s"], r["newer_age_s"])],
        ],
    )


def calibrate_freshness(case, controls, *, tolerance_s, min_histories=3):
    """One prespecified pair per independent history, no resampling of overlapping epochs."""
    if seconds(tolerance_s) < 0 or type(min_histories) is not int or min_histories < 2:
        raise ValueError("Declare matching tolerance and independent history minimum")
    focus = _sample(case)
    pool = [_sample(r) for r in controls]
    histories = [focus, *pool]
    conflicts = set()
    for field in ("history_id", "object_id", "groups"):
        owners = {}
        for i, s in enumerate(histories):
            for key in s[field] if field == "groups" else [s[field]]:
                if key in owners:
                    conflicts.update((i, owners[key]))
                owners[key] = i
    for i, r in enumerate(histories):
        reason = None
        if not r["independent"] or i in conflicts:
            reason = "shared_or_unverified_ancestry"
        elif r["gain_km"] is None:
            reason = "insufficient_references"
        elif i and controls[i - 1].get("quiet") is not True:
            reason = "quiet_label_required"
        elif focus["context"] != r["context"] or len(r["timing_s"]) != len(focus["timing_s"]):
            reason = "unmatched_context_or_coverage"
        else:
            r["distance_s"] = max(abs(a - b) for a, b in zip(r["timing_s"], focus["timing_s"]))
            if r["distance_s"] > tolerance_s:
                reason = "unmatched_age_gap_lag_or_cadence"
        r["exclusion"] = reason

    def estimate(tol):
        gains = [r["gain_km"] for r in pool if not r["exclusion"] and r["distance_s"] <= tol]
        result = dict(tolerance_s=tol, matched=len(gains), background_km=None, excess_km=None)
        if not focus["exclusion"] and len(gains) >= min_histories:
            background = median(gains)
            rng = np.random.default_rng(170)
            samples = [median(rng.choice(gains, size=len(gains)).tolist()) for _ in range(1000)]
            low, high = np.quantile(samples, [0.025, 0.975])
            result.update(
                background_km=background,
                excess_km=focus["gain_km"] - background,
                background_bootstrap_km=[float(low), float(high)],
                conditional_excess_bootstrap_km=[float(focus["gain_km"] - high), float(focus["gain_km"] - low)],
                control_range_km=[min(gains), max(gains)],
            )
        return result

    main = estimate(tolerance_s)
    return _seal(
        dict(
            schema="oel.orbint.freshness.v1",
            case=focus,
            controls=pool,
            min_histories=min_histories,
            primary=main,
            tighter=estimate(tolerance_s / 2),
            exact=estimate(0),
            status="withheld" if main["excess_km"] is None else "descriptive",
            limitations=[
                "Independence and quiet labels require external verification.",
                "95% percentile bootstrap over quiet histories only (1000 draws, seed 170). Case fixed. No attribution or calibrated rate.",
            ],
        )
    )
