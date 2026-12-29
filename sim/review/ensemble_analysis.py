"""Full-population reductions and exact drill-down over an indexed ensemble."""

from __future__ import annotations

import math
import time
from collections import Counter
from fractions import Fraction

from sim.review.ensemble_store import KEY, ORDER, _page, check, inventory, predicate
from sim.review.od import _digest
from sim.review.visual_transforms import shape

VERSION = "oel.ensemble.overview.v1"
_PERCENTILES = (5, 50, 95)
QUANTILES = tuple(p / 100 for p in _PERCENTILES)
BIN_ALGORITHM = "binary64-exact-edges-v1"
WEIGHT_ALGORITHM = "binary64-exact-sum-v1"
_WEIGHT_SCALE = 1 << 1074


def _weight_units(weight):
    """Count units of the smallest binary64 subnormal, even for mixed magnitudes."""
    numerator, denominator = weight.as_integer_ratio()
    return numerator << (1074 - (denominator.bit_length() - 1))


def validate(spec, info):
    shape(spec, "x y", "where through bins representatives weighted gap_s resolution")
    axes = {"time_s": "s", **info["meta"]["units"]}
    if spec["x"] not in axes or spec["y"] not in axes:
        raise ValueError(f"Choose numeric x and y from {list(axes)}")
    if not isinstance(spec.get("where", {}), dict):
        raise ValueError("where must be a mapping")
    predicate(spec.get("where"), spec.get("through"))
    if type(spec.get("weighted", False)) is not bool:
        raise ValueError("Use true or false for weighted")
    for k, lo, hi in (("bins", 2, 80), ("representatives", 0, 32), ("resolution", 1, 256)):
        if k in spec and (type(spec[k]) is not int or not lo <= spec[k] <= hi):
            raise ValueError(f"Choose {k} from {lo} to {hi}")
    gap = spec.get("gap_s")
    if "gap_s" in spec and (type(gap) not in (float, int) or not math.isfinite(gap) or gap <= 0):
        raise ValueError("Use a positive gap_s to connect adjacent times")
    return dict(bins=40, representatives=8, resolution=32, weighted=False, where={}, through=None) | spec


def estimate(info, spec):
    spec = validate(spec, info)
    n = info["rows"]
    cells = spec["bins"] ** 2
    points = min(n, 4096)
    return dict(
        memory_mib=192 + math.ceil((cells * 2048 + points * 4096) / 1048576),
        disk_mib=32 + math.ceil(n * 512 / 1048576),
        seconds=round(2 + n / 40000 + cells / 1500, 2),
        frames=1,
        panels=2 + int(bool(spec["representatives"])),
        mode="planning estimate for a cold still and offline viewer with temporary sort space",
    )


def _bin(field, limits, bins):
    """Compare against exact equal-width edges with a bounded SQL binary search."""
    a, b = map(Fraction, limits)
    if a == b:
        return str(bins // 2), []
    width = (b - a) / bins
    params = []

    def branch(lo, hi):
        if lo == hi:
            return str(lo)
        mid = (lo + hi + 1) // 2
        edge = a + mid * width
        # Bind the first representable value in the upper interval. Rounding
        # down would move a value just below the boundary to the next bin.
        bound = float(edge)
        params.append(math.nextafter(bound, math.inf) if bound < edge else bound)
        return f'CASE WHEN "{field}" < ? THEN {branch(lo, mid - 1)} ELSE {branch(mid, hi)} END'

    return branch(0, bins - 1), params


def _scope(spec):
    terms, params = predicate(spec["where"], spec["through"])
    x, y = spec["x"], spec["y"]
    return f"""({terms}) AND status='ok' AND "{x}" IS NOT NULL AND "{y}" IS NOT NULL""", params


def _quantiles(rows, totals, *, weighted):
    """Weighted empirical inverse CDF. Both passes use the same stable order."""
    accum = Counter()
    result = {k: [] for k, v in totals.items() if v > 0}
    # Round ranks up in exact integer units. A rounded float total can move
    # a percentile across a sample even when all weights are identical.
    ranks = {k: [(totals[k] * p + 99) // 100 for p in _PERCENTILES] for k in result}
    for i, y, w in rows:
        if w <= 0:
            continue
        if weighted:
            w = _weight_units(w)
        for key in (i, -1):
            accum[key] += w
            values = result[key]
            while len(values) < len(QUANTILES) and accum[key] >= ranks[key][len(values)]:
                values.append(y)
    return result


def _histories(db, spec, ids):
    # Preserve both neighbors of events and gap edges even outside the pixel envelope.
    traces = []
    budget = 4096
    condition, args = predicate(spec["where"], spec["through"])
    for identity in ids:
        params = (*args, *identity)
        where = f"({condition}) AND family=? AND variant=? AND run=?"
        start, end = db.execute(f"SELECT MIN(time_s),MAX(time_s) FROM evidence WHERE {where}", params).fetchone()
        sql = f"""SELECT time_s,"{spec["y"]}",sample,event,status FROM evidence WHERE {where} ORDER BY time_s,sample"""
        selected = {}
        buckets = {}
        last = None
        gap = spec.get("gap_s")
        count = 0
        for idx, (t, y, sample, event, status) in enumerate(db.execute(sql, params)):
            count += 1
            valid = y is not None and status == "ok"
            split = (
                not last or not last["valid"] or not valid or t == last["time_s"] or (gap and t - last["time_s"] > gap)
            )
            point = dict(sample=sample, time_s=t, y=y if valid else None, event=event, valid=valid, split=bool(split))
            if split or event or last["event"]:
                if last and (last["valid"] or last["event"]):
                    selected[idx - 1] = last
                if valid or event:
                    selected[idx] = point
            if valid:
                slot = (
                    min(spec["resolution"] - 1, int((t - start) / (end - start) * spec["resolution"]))
                    if end != start
                    else 0
                )
                choices = buckets.setdefault(slot, [(idx, point)] * 4)
                choices[1] = (idx, point)
                if y < choices[2][1]["y"]:
                    choices[2] = (idx, point)
                if y > choices[3][1]["y"]:
                    choices[3] = (idx, point)
            last = point
            if len(selected) > budget:
                raise ValueError("Too many event or gap boundaries. Narrow selection or request fewer representatives")
        for group in buckets.values():
            selected.update(group)
        budget -= len(selected)
        if budget < 0:
            raise ValueError("Reduce resolution or representatives to fit 4096 history points")
        traces.append(dict(id=list(identity), rows=count, points=[selected[i] for i in sorted(selected)]))
    return traces


def aggregate(db, info, digest, spec, *, timings, cancel=None):
    x, y = spec["x"], spec["y"]
    n = spec["bins"]
    start = time.perf_counter()
    scope, params = _scope(spec)
    pop = inventory(db, where=spec["where"], through=spec["through"])["groups"][0]
    limits = db.execute(
        f'SELECT MIN("{x}"),MAX("{x}"),MIN("{y}"),MAX("{y}") FROM evidence WHERE {scope}', params
    ).fetchone()
    if limits[0] is None:
        raise ValueError(f"No complete ok pairs. Inspect inventory for statuses {pop}")
    bx, x_edges = _bin(x, limits[:2], n)
    by, y_edges = _bin(y, limits[2:], n)
    weighted = spec["weighted"]
    weight = "weight" if weighted else "1"
    # Stable ordering makes ties, representatives and floating point accumulation reproducible.
    sql = f"""SELECT {bx},{by},"{x}","{y}",{weight},{ORDER} FROM evidence
              WHERE {scope} ORDER BY "{y}",{ORDER}"""
    rows = db.execute(sql, (*x_edges, *y_edges, *params))
    timings["query_s"] = time.perf_counter() - start
    start = time.perf_counter()
    cells = {}
    totals = Counter()
    rare = {}
    candidates = []
    extremes = {}
    family_count = 0
    cap = spec["representatives"]
    # Bound the number of families held in memory with a source-side grouped query.
    if cap:
        groups = db.execute(
            f"SELECT family,COUNT(*) FROM evidence WHERE {scope} GROUP BY family ORDER BY COUNT(*), family LIMIT ?",
            (*params, cap),
        )
        rare = dict(groups)
        family_count = db.execute(f"SELECT COUNT(DISTINCT family) FROM evidence WHERE {scope}", params).fetchone()[0]
    first = {}
    for index, (i, j, a, b, w, *key) in enumerate(rows):
        if index % 4096 == 0:
            check(cancel)
        if weighted:
            w = _weight_units(w)
        cell = cells.setdefault((i, j), [i, j, 0, 0])
        cell[2] += 1
        cell[3] += w
        totals[i] += w
        totals[-1] += w
        if key[0] in rare:
            first.setdefault(key[0], key[:3])
        if len(candidates) < cap and key[:3] not in candidates:
            candidates.append(key[:3])
        for label, value in (("x_min", a), ("x_max", a), ("y_min", b), ("y_max", b)):
            if label not in extremes or (
                value < extremes[label]["value"] if label.endswith("min") else value > extremes[label]["value"]
            ):
                extremes[label] = dict(value=value, id=key, cell=[i, j], tied_rows=1)
            elif value == extremes[label]["value"]:
                extremes[label]["tied_rows"] += 1
    ids = []
    ends = [extremes[k]["id"][:3] for k in ("y_max", "y_min", "x_min", "x_max")]
    for item in [ends[0]] + [first[f] for f in rare if f != ends[0][0]] + ends + candidates:
        if len(ids) < cap and item not in ids:
            ids.append(item)
    quant = _quantiles(
        db.execute(
            f'SELECT {bx},"{y}",{weight} FROM evidence WHERE {scope} ORDER BY "{y}",{ORDER}', (*x_edges, *params)
        ),
        totals,
        weighted=weighted,
    )
    traces = _histories(db, spec, ids)
    timings["aggregation_s"] = time.perf_counter() - start
    units = {"time_s": "s", **info["meta"]["units"]}
    count = sum(c[2] for c in cells.values())
    for cell in cells.values():
        cell[3] /= _WEIGHT_SCALE if weighted else 1
    return dict(
        schema=VERSION,
        source_sha256=digest,
        provenance=info["meta"]["provenance"],
        spec=spec,
        units={k: units[k] for k in (x, y)},
        population=pop,
        complete=count,
        missing=pop["ok"] - count,
        mass=totals[-1] / _WEIGHT_SCALE if weighted else totals[-1],
        bounds=list(limits),
        bin_algorithm=BIN_ALGORITHM,
        cells=sorted(cells.values()),
        extremes=extremes,
        quantiles=dict(
            levels=list(QUANTILES),
            **({"weight_algorithm": WEIGHT_ALGORITHM} if weighted else {}),
            overall=quant.get(-1),
            by_x=[quant.get(i) for i in range(n)],
            method="exact empirical inverse CDF of eligible rows, null for zero mass",
            rank_error=0,
            uncertainty="Descriptive only. Repeated and correlated rows do not imply independent trials.",
        ),
        sampling=dict(
            method="Display only. Maximum y, then smallest families, other extrema and low y. Deliberately oversamples unusual runs.",
            families=family_count if cap else None,
            represented_families=len({k[0] for k in ids}),
            max_points=4096,
            history="First, last, minimum, maximum per time bin plus events, gaps and boundaries",
        ),
        histories=traces,
        local_required="Reopen the pinned local index for exact rows, other resolutions, filters and full histories.",
    )


def drill(db, overview, *, cell=None, identity=None, offset=0, limit=50):
    """Exact eligible rows. Match the original SQL bin expression, including rightmost edge."""
    spec = overview["spec"]
    scope, args = _scope(spec)
    bounds = overview["bounds"]
    n = spec["bins"]
    if cell is not None:
        if not isinstance(cell, list) or len(cell) != 2 or any(type(v) is not int or not 0 <= v < n for v in cell):
            raise ValueError("Supply [x_bin,y_bin] in range")
        for axis, limits, index in zip(("x", "y"), (bounds[:2], bounds[2:]), cell):
            expression, edges = _bin(spec[axis], limits, n)
            scope += f" AND {expression}=?"
            args.extend(edges)
            args.append(index)
    if identity is not None:
        if not isinstance(identity, list) or not 1 <= len(identity) <= 4:
            raise ValueError("Supply an ordered ID prefix from family through sample")
        extra, values = predicate(dict(zip(KEY, identity)))
        scope += " AND " + extra
        args.extend(values)
    return dict(
        source_sha256=overview["source_sha256"],
        overview_sha256=_digest(overview),
        cell=cell,
        identity=identity,
        **_page(db, scope, args, limit=limit, offset=offset),
    )
