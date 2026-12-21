"""Bounded table operations for scientific views. No orbital transformations."""

from __future__ import annotations

import math
import re
from bisect import bisect_left, bisect_right
from collections import defaultdict

from sim.review.od import _number

# scale, offset for display values only. Never apply temperature offsets to margins.
UNITS = {
    ("m", "km"): (0.001, 0),
    ("km", "m"): (1000, 0),
    ("m/s", "km/s"): (0.001, 0),
    ("km/s", "m/s"): (1000, 0),
    ("s", "min"): (1 / 60, 0),
    ("s", "h"): (1 / 3600, 0),
    ("K", "degC"): (1, -273.15),
    ("W", "kW"): (0.001, 0),
    ("kg", "g"): (1000, 0),
}


def shape(obj, required, optional=""):
    keys = set(required.split())
    if not isinstance(obj, dict) or not keys <= obj.keys() <= keys.union(optional.split()):
        raise ValueError(f"Expected fields {required}" + (f" with optional {optional}" if optional else ""))


def identifier(name):
    if not isinstance(name, str) or not re.fullmatch("[a-zA-Z][a-zA-Z0-9_]{0,47}", name):
        raise ValueError("Use a simple identifier beginning with a letter")
    return name


def _column(table, key, kind=None):
    if not isinstance(key, str) or key not in table.fields or (kind and table.fields[key]["type"] != kind):
        raise ValueError(f"Choose compatible fields from {list(table.fields)}")
    return table.fields[key]


def join(spec, bound, tables):
    shape(spec, "left right key cardinality tolerance_s missing")
    a, b = identifier(spec["left"]), identifier(spec["right"])
    if a == b or {a, b} != set(tables):
        raise ValueError("A join requires exactly two distinct sources")
    key, tol = spec["key"], spec["tolerance_s"]
    if (
        spec["cardinality"] != "one_to_one"
        or type(tol) not in (int, float)
        or not math.isfinite(tol)
        or tol < 0
        or spec["missing"] not in ("reject", "retain")
    ):
        raise ValueError("Declare one_to_one, nonnegative tolerance_s and missing reject or retain")
    for field in (
        "schema",
        "object_id",
        "frame",
        "reference",
        "direction",
        "constants",
        "revision",
        "cutoff_s",
        "mode",
        "config_sha256",
    ):
        if bound[a].get(field) != bound[b].get(field):
            raise ValueError(f"Incompatible {field}. Use compatible evidence or separate panels without a join")
    if bound[a]["sha256"] == bound[b]["sha256"]:
        raise ValueError("Duplicate evidence. Use two layers on one source")
    if key not in ("time_s", "measurement_id", "candidate_id", "case_sha256", "object_id", "node_id"):
        raise ValueError("Choose an epoch or identity key")
    if key != "time_s" and tol:
        raise ValueError("Only time_s accepts a positive tolerance")
    indices = []
    for source in (a, b):
        table = tables[source]
        _column(table, key, "number" if key == "time_s" else "string")
        index = {r.get(key): i for i, r in enumerate(table.rows)}
        if None in index or len(index) != len(table.rows):
            raise ValueError("Duplicate or missing join key. Require one observation per key")
        indices.append(index)
    left, right = indices
    keys = sorted(right)
    used = set()
    rows = []
    for value, i in left.items():
        if tol:
            lo, hi = bisect_left(keys, value - tol), bisect_right(keys, value + tol)
            if hi - lo > 1:
                raise ValueError("Ambiguous tolerance. Reduce tolerance_s")
            j = right[keys[lo]] if hi > lo else None
        else:
            j = right.get(value)
        if j is not None:
            if j in used:
                raise ValueError("Duplicate partner violates one_to_one")
            used.add(j)
        rows.append([value, i, j])
    rows.extend([v, None, j] for v, j in right.items() if j not in used)
    matched = len(used)
    if not matched or (spec["missing"] == "reject" and matched != len(rows)):
        raise ValueError("Unmatched epochs or identities. Check sampling and missing policy")
    return dict(matched=matched, left_only=len(left) - matched, right_only=len(right) - matched, rows=sorted(rows))


def _filters(layer, table):
    criteria = layer.get("where", {})
    if not isinstance(criteria, dict) or len(criteria) > 8:
        raise ValueError("Supply up to eight equality filters")
    for k, v in criteria.items():
        if _column(table, k)["type"] == "number":
            _number(v)
        elif not isinstance(v, str):
            raise ValueError("Use a string for a categorical filter")
    selected = [(i, r) for i, r in enumerate(table.rows) if all(r.get(k) == v for k, v in criteria.items())]
    if "window_s" in layer:
        window = layer["window_s"]
        if (
            layer.get("x") not in ("time_s", "simulation_time")
            or not isinstance(window, list)
            or len(window) != 2
            or not all(type(v) in (float, int) and math.isfinite(v) for v in window)
            or window[0] > window[1]
        ):
            raise ValueError("Use ordered finite window_s bounds on a time_s layer")
        selected = [(i, r) for i, r in selected if window[0] <= r[layer["x"]] <= window[1]]
    return selected


def _display(value, field, unit):
    if unit == field["unit"]:
        return value
    pair = (field["unit"], unit)
    if not isinstance(unit, str) or pair not in UNITS:
        raise ValueError("Unsupported display unit. Use a declared compatible conversion")
    scale, offset = UNITS[pair]
    if offset and field["role"] == "requirement_margin":
        raise ValueError("Use the original unit for temperature margins")
    if value is None:
        return None
    result = value * scale + offset
    _number(result)
    return result


def _summaries(layer, selected, group, x, y):
    operation = layer.get("summary")
    if operation not in ("mean", "min", "max", "sum", "count"):
        raise ValueError("Choose mean, min, max, sum or count for summaries")
    bins = layer.get("bin")
    if "bin" in layer:
        shape(bins, "origin width")
        _number(bins["origin"], bins["width"])
        if bins["width"] <= 0:
            raise ValueError("Use a positive bin width")
    buckets = defaultdict(list)
    for i, row in selected:
        label = row[x]
        if bins:
            start, width = bins["origin"], bins["width"]
            label = start + math.floor((label - start) / width) * width
            _number(label)
        buckets[row.get(group), label].append((i, row.get(y)))
    output = []
    for (g, label), items in buckets.items():
        values = [v for _, v in items if v is not None]
        n = len(values)
        value = None
        if operation == "count":
            value = n
        elif n:
            value = {"min": min, "max": max, "mean": lambda v: math.fsum(v) / len(v), "sum": math.fsum}[operation](
                values
            )
            _number(value)
        output.append(
            dict(indices=[i for i, _ in items], coordinates=[label, value], group=g, valid=n, total=len(items))
        )
    return output


def layer_values(layer, tables, spatial=False):
    base = "source mark "
    shape(
        layer,
        base + ("xyz" if spatial else "x y"),
        "group color highlight where style max_gap_s"
        + (" window_s" if spatial else " window_s order summary bin units"),
    )
    name = identifier(layer["source"])
    if name not in tables or layer["mark"] not in (("trajectory", "point") if spatial else ("line", "point")):
        raise ValueError("Choose a declared source and a compatible mark")
    table = tables[name]
    group = layer.get("group")
    for k in ("group", "color", "highlight"):
        if k in layer:
            _column(table, layer[k])
    if spatial:
        axes = layer["xyz"]
        if axes not in (
            ["x_km", "y_km", "z_km"],
            ["pos_x_eci_km", "pos_y_eci_km", "pos_z_eci_km"],
            ["r_radial_km", "i_intrack_km", "c_crosstrack_km"],
        ):
            raise ValueError("Supply ordered, same-frame Cartesian xyz fields in km")
        for key in axes:
            _column(table, key, "number")
    else:
        x, y = layer["x"], layer["y"]
        if x == y:
            raise ValueError("Choose distinct compatible fields")
        _column(table, x, "number" if "bin" in layer else None)
        _column(table, y, "number")
        axes = [x, y]
    selected = _filters(
        dict(layer, x="simulation_time" if "simulation_time" in table.fields else "time_s") if spatial else layer, table
    )
    if not selected or not spatial and any(r.get(axes[0]) is None for _, r in selected):
        raise ValueError("No available samples or missing independent coordinate in this selection")
    if group is not None and any(r.get(group) is None for _, r in selected):
        raise ValueError("Missing group key")
    order = layer.get("order", "source")
    if order not in ("source", "ascending", "descending"):
        raise ValueError("Choose source, ascending or descending order")
    display = layer.get("units", {})
    shape(display, "", "x y")
    if any(not isinstance(v, str) or not v for v in display.values()):
        raise ValueError("Use named display units")
    units = [display.get(axis, table.fields[k]["unit"]) for axis, k in zip("xyz", axes)]
    if "summary" in layer or "bin" in layer:
        if layer["mark"] != "point" or "highlight" in layer or "color" in layer:
            raise ValueError("Use grouped point summaries to preserve membership")
        if layer.get("summary") == "count":
            if "y" in display:
                raise ValueError("Counts have no display conversion")
            units[1] = "count"
        entries = _summaries(layer, selected, group, x, y)
    else:
        entries = [dict(indices=[i], coordinates=[r.get(k) for k in axes], group=r.get(group)) for i, r in selected]
    if order != "source":
        entries.sort(key=lambda item: item["coordinates"][0], reverse=order == "descending")
    rows = []
    for entry in entries:
        coords = entry["coordinates"]
        for j, key in enumerate(axes):
            if j != 1 or layer.get("summary") != "count":
                coords[j] = _display(coords[j], table.fields[key], units[j])
        rows.append([entry["indices"][0], *coords])
    visible = sum(None not in row for row in rows)
    if not visible and not all(r.get("status") == "pending" for _, r in selected):
        raise ValueError("No available samples for this measurement")
    result = dict(
        rows=rows,
        visible=visible,
        missing=len(rows) - visible,
        excluded=len(table.rows) - len(selected),
        units=units,
        indices=[i for i, _ in selected],
    )
    if "summary" in layer:
        result["membership"] = [{k: e[k] for k in ("indices", "valid", "total")} for e in entries]
    if group:
        result["groups"] = [e["group"] for e in entries]
    for channel in ("color", "highlight"):
        if channel in layer:
            result[channel] = [table.rows[r[0]][layer[channel]] for r in rows]
    if "status" in table.fields:
        result["status"] = (
            [r["status"] for _, r in selected] if "summary" in layer else [table.rows[r[0]]["status"] for r in rows]
        )
    if layer["mark"] != "point":
        result["segments"] = _segments(layer, table, rows, group, spatial)
    elif "max_gap_s" in layer:
        raise ValueError("Use max_gap_s only for connected marks")
    return result


def _segments(layer, table, rows, group, spatial):
    clock = ("simulation_time" if "simulation_time" in table.fields else "time_s") if spatial else layer["x"]
    if clock not in ("time_s", "simulation_time", "horizon_s"):
        raise ValueError("Connected samples require a time coordinate")
    gap = layer.get("max_gap_s")
    if "max_gap_s" in layer:
        _number(gap)
        if gap <= 0:
            raise ValueError("Expected positive max_gap_s")
    # Require an explicit continuity declaration. Without one, preserve isolated samples.
    segments = []
    previous = {}
    for row in rows:
        i = row[0]
        source = table.rows[i]
        identity = tuple(
            source.get(k)
            for k in (group, "candidate_id", "object_id", "node_id", "chief_id", "deputy_id", "segment", "phase_basis")
        )
        t = source[clock]
        last = previous.get(identity)
        if None in row:
            previous.pop(identity, None)
            continue
        if last and gap and 0 < abs(t - last[0]) <= gap and abs(last[1] - i) == 1:
            line = last[2]
        else:
            line = []
            segments.append(line)
        line.append(i)
        previous[identity] = (t, i, line)
    return segments
