"""Retrospective common-epoch catalog comparison. No maneuver or intent labels."""

from __future__ import annotations

from bisect import bisect_left
from decimal import Context, Decimal, localcontext
from math import ceil
from operator import itemgetter
from statistics import median

import numpy as np

from sim.data_io.time import at, format_time, parse_time
from sim.dynamics.orbit.ogp import ogp_propagate_teme_batch_rust
from sim.utils.frames import eci_relative_to_ric_rect

from .catalog_history import _check_revision, catalog_history, elements, usable_rows
from .delivery import _seal
from .intake import seconds

MODES = ("nearest", "prior", "following")
HOUR = 3600
DAY = 24 * HOUR


def _duration(start, end):
    # Decimal literals can subtract to slightly above or below 3600 in
    # binary. Also accept endpoints computed as start + an integer offset.
    with localcontext(Context(prec=34)):
        duration = Decimal(str(end)) - Decimal(str(start))
    nearest = round(duration)
    if 0 <= nearest <= 10 * DAY and start + nearest == end:
        return nearest
    return duration


def _grid(start, end, step):
    """Use integer offsets and the same half-open interval for all pair products."""
    offsets = range(0, ceil(_duration(start, end)), step)
    if int(start) == start:
        return [start + offset for offset in offsets if start + offset < end]
    with localcontext(Context(prec=34)):
        origin = Decimal(str(start))
        return [epoch for offset in offsets if (epoch := float(origin + offset)) < end]


def select(rows, t, mode):
    if mode not in MODES:
        raise ValueError("Unknown fit selection")
    if mode == "nearest":
        # Subtract in decimal seconds so equal offsets tie even for fractional epochs.
        with localcontext(Context(prec=34)):
            sample = Decimal(str(t))
            # Far from the archive origin, a half-microsecond midpoint may
            # have a different shortest decimal spelling. Recover the grid
            # value only if it maps back to the original request.
            midpoint = (sample * 2_000_000).to_integral_value() / 2_000_000
            if float(midpoint) == t:
                sample = midpoint
            return min(rows, key=lambda r: (abs(Decimal(str(r["time_s"])) - sample), r["time_s"]))
    choices = (r for r in rows if (r["time_s"] <= t if mode == "prior" else r["time_s"] >= t))
    return min(choices, key=lambda r: (abs(r["time_s"] - t), r["time_s"]))


def states(row, times):
    result = ogp_propagate_teme_batch_rust([elements(row)], (np.asarray(times) - row["time_s"]) / 60)
    if not result.success.all():
        raise ValueError("OGP propagation failed")
    return np.column_stack((result.position_teme_km[0], result.velocity_teme_km_s[0]))


def relative(x, y):
    return eci_relative_to_ric_rect(x, y, numeric_backend="rust")


def _native_key(value):
    # Numeric NORAD IDs can be zero-padded in TLE or text GP records.
    # Compare their values while preserving each issued packet's original ID.
    return int(value) if value.isdecimal() else value


def _issued(paths, cutoff, clock):
    packets = [catalog_history([p], cutoff_s=cutoff, clock=clock) for p in paths]
    a, b = [p["data"] for p in packets]
    native = [{_native_key(r["native_id"]) for r in d["deliveries"].values()} for d in (a, b)]
    if a["epoch_utc"] != b["epoch_utc"] or a["object_id"] == b["object_id"] or native[0] & native[1]:
        raise ValueError("Expected distinct catalog identities and a common UTC origin")
    return packets


def _age_for_limit(t, age):
    # Catalog epochs and their exact midpoints lie on a half-microsecond
    # grid. Correct subtraction roundoff only for requests on that grid.
    if np.isscalar(t):
        return round(2 * age, 6) / 2 if round(2 * t, 6) == 2 * t else age
    return np.where(np.round(2 * t, 6) == 2 * t, np.round(2 * age, 6) / 2, age)


def _choice(rows, t, mode, bound):
    # usable_rows returns one fit per epoch, in increasing epoch order.
    # Only the two fits bracketing the sample can win any of the three modes.
    i = bisect_left(rows, t, key=itemgetter("time_s"))
    try:
        row = select(rows[max(0, i - 1) : i + 1], t, mode)
    except ValueError:
        return None
    return row if _age_for_limit(t, abs(t - row["time_s"])) <= bound else None


def _hourly_state(row, t, cache):
    # Only final-issue rows enter this cache. They stay live for the entire
    # request, so row identity and the exact grid instant identify one call.
    if cache is None:
        return states(row, [t])[0]
    key = (id(row), t)
    if key not in cache:
        cache[key] = states(row, [t])[0]
    return cache[key]


def _sample(rows, t, mode, bound, *, cache=None):
    fits = [_choice(r, t, mode, bound) for r in rows]
    if None in fits:
        return None
    x, y = [_hourly_state(r, t, cache) for r in fits]
    return dict(
        time_s=t,
        ids=[r["id"] for r in fits],
        age_s=[t - r["time_s"] for r in fits],
        support_s=[r["support_s"] for r in fits],
        range_km=float(np.linalg.norm(x[:3] - y[:3])),
        ric_km=relative(x, y)[:3].tolist(),
    )


def _forecast(issued, rows, start, end, bound, *, cache=None):
    # Freeze before consulting later solutions. Compare only epochs new for BOTH objects.
    initial = [_choice(usable_rows(p["data"]), start, "prior", bound) for p in issued]
    result = dict(pins=[p["sha256"] for p in issued], samples=[])
    if None in initial:
        return dict(result, status="missing_recent_initial_fit")
    result["initial_age_s"] = [start - r["time_s"] for r in initial]
    result["initial_ids"] = [r["id"] for r in initial]
    for when in _grid(start, end, HOUR)[1:]:
        fresh = [_choice(r, when, "prior", bound) for r in rows]
        if any(r is None or r["time_s"] <= start or r["support_s"] <= start for r in fresh):
            continue
        a, b = [states(r, [when])[0][:3] for r in initial]
        x, y = [_hourly_state(r, when, cache)[:3] for r in fresh]
        reference = x - y
        errors = [float(np.linalg.norm(v - reference)) for v in (a - b, x - b, a - y)]
        result["samples"].append(dict(time_s=when, ids=[r["id"] for r in fresh], error_km=errors))
    return dict(result, status="compared" if result["samples"] else "no_common_later_support")


def _persistence(samples, grid, anchor, limit):
    """Describe agreement at grid points, without interpolating through gaps."""
    supported = total = run = longest = 0
    first = last = None
    minima = dict.fromkeys(MODES)
    for t, group in zip(grid, zip(*(samples[m] for m in MODES), strict=True), strict=True):
        for mode, row in zip(MODES, group, strict=True):
            if row is not None and (minima[mode] is None or row["range_km"] < minima[mode]["range_km"]):
                minima[mode] = dict(range_km=row["range_km"], utc=format_time(at(anchor, t)))
        complete = all(group)
        supported += int(complete)
        if not complete or any(r["range_km"] > limit for r in group):
            run = 0
            continue
        total += 1
        run += 1
        if run > longest:
            longest = run
            first = t - (run - 1) * HOUR
            last = t
    return dict(
        within_km=limit,
        hourly_sample_minima=minima,
        all_modes_supported=supported,
        all_modes_within=total,
        longest_consecutive_samples=longest,
        first_utc=format_time(at(anchor, first)) if longest else None,
        last_utc=format_time(at(anchor, last)) if longest else None,
        sampled_span_h=longest - 1 if longest else None,
        limits="Block medians are not minima. Minima use all supported hourly samples for each mode. Runs require agreement at each hour. No continuity or safety claim between samples.",
    )


def catalog_pair(
    first, second, *, start_s, end_s, cutoff_s, max_age_s=DAY, clock="collection", screen_age_s=None, within_km=None
):
    """Compare two pinned manifests retrospectively on [start_s,end_s)."""
    duration = _duration(seconds(start_s), seconds(end_s))
    if not HOUR <= duration <= 10 * DAY or seconds(cutoff_s) < end_s or seconds(max_age_s, positive=True) > DAY:
        raise ValueError("Choose 1–240 hours, archive through end and a fit age bound up to 24 h")
    if screen_age_s is not None and seconds(screen_age_s, positive=True) > 4 * DAY:
        raise ValueError("Choose an explicit screening age limit of at most 96 hours")
    if within_km is not None and (
        type(within_km) not in (int, float) or not np.isfinite(float(within_km)) or within_km <= 0
    ):
        raise ValueError("Choose a finite positive distance in km")
    paths = [first, second]
    initial = _issued(paths, start_s, clock)
    final = _issued(paths, cutoff_s, clock)
    for earlier, later in zip(initial, final, strict=True):
        _check_revision(earlier["data"], later["data"])
    data = [p["data"] for p in final]
    anchor = parse_time(data[0]["epoch_utc"])
    rows = [usable_rows(d) for d in data]
    cache = {}
    forecast = _forecast(initial, rows, start_s, end_s, max_age_s, cache=cache)
    grid = _grid(start_s, end_s, HOUR)
    samples = {m: [_sample(rows, t, m, max_age_s, cache=cache) for t in grid] for m in MODES}
    del cache
    blocks = []
    for i in range(0, len(grid), 24):
        group = [samples[m][i : i + 24] for m in MODES]
        # Do not let partially sampled blocks masquerade as complete days.
        medians = [median(r["range_km"] for r in g) if all(g) else None for g in group]
        blocks.append(
            dict(
                start_utc=format_time(at(anchor, grid[i])),
                hours=len(group[0]),
                supported_hours=[sum(bool(r) for r in g) for g in group],
                median_km=medians,
            )
        )
    held = forecast["samples"]
    errors = {
        k: median(r["error_km"][i] for r in held) if held else None
        for i, k in enumerate(("freeze_both", "refresh_first", "refresh_second"))
    }
    summary = dict(
        objects=[d["object_id"] for d in data],
        epoch_utc=data[0]["epoch_utc"],
        start_s=start_s,
        end_s=end_s,
        cutoff_s=cutoff_s,
        clock=clock,
        usable_epochs=[d["counts"]["usable"] for d in data],
        conflicts=[d["counts"]["conflicts"] for d in data],
        max_age_s=max_age_s,
        order=list(MODES),
        hourly_range_by_block=blocks,
        later_comparison=dict(
            status=forecast["status"],
            initial_age_s=forecast.get("initial_age_s"),
            hours=len(held),
            distinct_fit_pairs=len({tuple(r["ids"]) for r in held}),
            median_relative_vector_error_km=errors,
        ),
        limits="Retrospective hourly OGP estimates in TEME, not raw observations or exact closest approach. Null medians lack coverage. Later errors compare to refreshing both with later prior-epoch fits. Fits can share tracking and repeat. Initial fit age, model error or a maneuver can affect discrepancies. Updating a fit is not evidence of a specific burn, control law, risk or intent.",
    )
    if within_km is not None:
        summary["persistence"] = _persistence(samples, grid, anchor, within_km)
    if screen_age_s is not None:
        from .catalog_screen import screen

        summary["screen"] = screen(rows, start_s, end_s, screen_age_s, anchor, max_age_s)
        if within_km is None:
            summary["persistence"] = dict(
                status="not_requested",
                reason="No distance threshold supplied. A short-pass screen does not test persistence.",
                next_step="Include --within-km DISTANCE alongside --screen-age-s to compute both.",
            )
    return _seal(
        dict(
            schema="oel.orbint.catalog_pair.v1",
            summary=summary,
            history_sha256=[p["sha256"] for p in final],
            grid_s=grid,
            samples=samples,
            forecast=forecast,
        )
    )
