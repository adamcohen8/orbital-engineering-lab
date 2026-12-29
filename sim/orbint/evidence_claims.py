"""Deterministic checks on explicit numerical claims, independent of language models."""

from __future__ import annotations

from bisect import bisect_left, bisect_right
from fractions import Fraction

from .delivery import _open, _seal
from .intake import seconds

SERIES = "oel.orbint.evidence_series.v1"
UNITS = {
    "1": ("dimensionless", 1),
    "count": ("count", 1),
    "sign": ("sign", 1),
    "km": ("length", 1000),
    "m": ("length", 1),
    "mm": ("length", Fraction(1, 1000)),
    "km/s": ("speed", 1000),
    "m/s": ("speed", 1),
    "m/day": ("speed", Fraction(1, 86400)),
    "km/day": ("speed", Fraction(1000, 86400)),
    "m/week": ("speed", Fraction(1, 604800)),
    "s": ("time", 1),
    "h": ("time", 3600),
    "day": ("time", 86400),
    "deg": ("angle", 1),
    "W": ("power", 1),
    "kW": ("power", 1000),
}
OPS = {
    "lt": lambda a, b: a < b,
    "le": lambda a, b: a <= b,
    "eq": lambda a, b: a == b,
    "ge": lambda a, b: a >= b,
    "gt": lambda a, b: a > b,
}
STATS = {"all", "all_abs", "min", "max", "max_abs", "count", "difference", "rate", "sign"}


def _name(x):
    if not isinstance(x, str) or not x.strip():
        raise ValueError("Expected nonempty evidence identity")
    return x


def evidence_series(rows, *, quantity, unit, frame, cutoff_s, epoch_utc, revision, group_independence=False):
    """Seal a complete visible selection. Null values explicitly mark missing samples."""
    from sim.data_io.time import parse_time

    parse_time(epoch_utc)
    seconds(cutoff_s)
    if unit not in UNITS or type(group_independence) is not bool:
        raise ValueError("Declare supported native units and group independence")
    visible = []
    seen = set()
    for row in rows:
        if row["available_s"] is None or seconds(row["available_s"]) > cutoff_s:
            continue
        if set(row) != {"id", "group", "time_s", "value", "available_s"}:
            raise ValueError("Expected id, group, time_s, available_s and value")
        ident = _name(row["id"])
        if ident in seen or seconds(row["time_s"]) > row["available_s"]:
            raise ValueError("Duplicate ID or sample after availability")
        seen.add(ident)
        _name(row["group"])
        if row["value"] is not None:
            seconds(row["value"])
        visible.append(dict(row))
    visible.sort(key=lambda r: (r["time_s"], r["id"]))
    return _seal(
        dict(
            schema=SERIES,
            quantity=_name(quantity),
            unit=unit,
            frame=_name(frame),
            epoch_utc=epoch_utc,
            cutoff_s=cutoff_s,
            revision=_name(revision),
            group_independence=group_independence,
            rows=visible,
        )
    )


def _ordered_times(data):
    # A seal verifies content, not row order. Keep the full scan for other
    # packets, including malformed fields that could affect selection errors.
    if type(data) is not dict:
        return None
    rows = data.get("rows")
    if type(rows) is not list:
        return None
    times = []
    for row in rows:
        if type(row) is not dict or type(row.get("id")) is not str:
            return None
        t = row.get("time_s")
        if type(t) not in (int, float) or (times and t < times[-1]):
            return None
        times.append(t)
    return times


def _evaluate(data, claim, *, times=None):
    required = {"id", "stat", "op", "value", "unit", "start_s", "end_s"}
    if not required <= claim.keys() or claim.keys() - required - {
        "left_closed",
        "right_closed",
        "decimals",
        "scope",
        "ids",
        "expected_count",
    }:
        raise ValueError("Incomplete or unknown claim fields")
    lower, upper = seconds(claim["start_s"]), seconds(claim["end_s"])
    stat, op = claim["stat"], claim["op"]
    target = seconds(claim["value"])
    left, right = claim.get("left_closed", True), claim.get("right_closed", True)
    expected = claim.get("expected_count")
    if expected is not None and (type(expected) is not int or expected < 1):
        raise ValueError("Expected a positive selection count")
    places = claim.get("decimals")
    if (
        lower > upper
        or stat not in STATS
        or op not in OPS
        or type(left) is not bool
        or type(right) is not bool
        or (places is not None and (type(places) is not int or not 0 <= places <= 12 or op != "eq"))
    ):
        raise ValueError("Invalid interval, comparison or rounding rule")
    native = data["unit"]
    if stat == "rate":
        if UNITS[native][0] != "length":
            raise ValueError("Rate requires a length history")
        native = "m/s"
    if stat in ("count", "sign"):
        native = stat
    unit = claim["unit"]
    if unit not in UNITS or UNITS[unit][0] != UNITS[native][0]:
        raise ValueError("Incompatible claim units")
    scale = Fraction(UNITS[native][1], UNITS[unit][1])
    ids = claim.get("ids")
    if ids is not None and (not isinstance(ids, list) or not ids or len(set(ids)) != len(ids)):
        raise ValueError("Expected a nonempty list of distinct row IDs")
    requested = None if ids is None else {_name(x) for x in ids}
    candidates = data["rows"]
    if times is not None:
        # Keep ties at both ends. The original predicates below decide
        # open/closed boundaries and ID membership in evidence order.
        lo = bisect_left(times, lower)
        hi = bisect_right(times, upper)
        if lo or hi < len(times):
            candidates = candidates[lo:hi]
    selected = [
        r
        for r in candidates
        if (requested is None or r["id"] in requested)
        and (lower <= r["time_s"] if left else lower < r["time_s"])
        and (r["time_s"] <= upper if right else r["time_s"] < upper)
    ]
    rows = [r for r in selected if r["value"] is not None]
    groups = sorted({r["group"] for r in rows})
    result = dict(
        claim=claim,
        status="unverifiable",
        selected_ids=[r["id"] for r in selected],
        denominator=len(rows),
        selected_count=len(selected),
        rounding="half_even" if places is not None else "none",
        missing_ids=[r["id"] for r in selected if r["value"] is None],
        groups=groups,
        independent_groups=len(groups) if data["group_independence"] else None,
        violating_ids=[],
        values=[],
        witness_ids=[],
    )
    if claim.get("scope", "observed") != "observed":
        return dict(result, status="out_of_scope", reason="Only the selected observed samples can be checked")
    if expected is not None and expected != len(selected):
        return dict(result, reason="Selection size differs from expected count")
    if upper > data["cutoff_s"] or not rows or (requested is not None and len(selected) != len(requested)):
        return dict(result, reason="Outside the issue, missing references or empty selection")
    y = [r["value"] for r in rows]
    witnesses = rows
    if stat == "count":
        values = [len(rows)]
    elif stat in ("difference", "rate"):
        elapsed = rows[-1]["time_s"] - rows[0]["time_s"]
        if elapsed <= 0 or (
            len(rows) > 1 and (rows[1]["time_s"] == rows[0]["time_s"] or rows[-2]["time_s"] == rows[-1]["time_s"])
        ):
            return dict(result, reason="Need unique ordered endpoints")
        values = [Fraction(str(y[-1])) - Fraction(str(y[0]))]
        if stat == "rate":
            values[0] *= UNITS[data["unit"]][1] / (Fraction(str(rows[-1]["time_s"])) - Fraction(str(rows[0]["time_s"])))
        witnesses = [rows[0], rows[-1]]
    elif stat in ("all", "all_abs", "sign"):
        values = [abs(v) if stat == "all_abs" else (int(v > 0) - int(v < 0) if stat == "sign" else v) for v in y]
    else:
        test = [abs(v) for v in y] if stat == "max_abs" else y
        extreme = (min if stat == "min" else max)(test)
        witnesses = [r for r, v in zip(rows, test) if v == extreme]
        values = [extreme]

    def convert(x):
        # Preserve decimal inputs through unit conversion and boundary rounding.
        raw = Fraction(str(x)) * scale
        if places is not None:
            raw = round(raw, places)
        return seconds(float(raw))

    result["values"] = [convert(v) for v in values]
    result["witness_ids"] = [r["id"] for r in witnesses]
    passed = [OPS[op](v, target) for v in result["values"]]
    universal = stat in ("all", "all_abs", "sign")
    if not all(passed) and (universal or not result["missing_ids"]):
        result["status"] = "contradicted"
        result["violating_ids"] = (
            [r["id"] for r, ok in zip(rows, passed) if not ok] if universal else result["witness_ids"]
        )
    elif not result["missing_ids"]:
        result["status"] = "supported"
    else:
        result["reason"] = "Missing observations in the selected interval"
    return result


def check_claims(series, claims, *, expected_sha256):
    """Check structured claims only. Do not imply complete extraction from prose."""
    if not expected_sha256 or not isinstance(claims, list) or not claims:
        raise ValueError("Pin the series and supply at least one numerical claim")
    data = _open(series, SERIES, expected_sha256)
    if len({_name(c["id"]) for c in claims}) != len(claims):
        raise ValueError("Duplicate claim ID")
    times = _ordered_times(data) if len(claims) > 1 else None
    results = [_evaluate(data, c, times=times) for c in claims]
    return _seal(
        dict(
            schema="oel.orbint.claim_review.v1",
            series_sha256=expected_sha256,
            context={k: v for k, v in data.items() if k != "rows"},
            results=results,
            disposition="supported" if all(r["status"] == "supported" for r in results) else "review",
            limitations=["Declared numerical claims only. No continuous coverage or physical attribution."],
        )
    )
