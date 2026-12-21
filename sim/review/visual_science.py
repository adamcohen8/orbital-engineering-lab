"""Typed sample evidence and bounded scientific mark compilation. No rendering."""

from __future__ import annotations

import math
import re
from collections import Counter, defaultdict

import numpy as np

from sim.review.od import _digest, _label, _number
from sim.review.visual_evidence import MAX_ROWS, Table, field
from sim.review.visual_transforms import _column, _display, _filters, identifier, layer_values, shape

SCHEMA = "oel.visualization.samples.v1"
MARKS = ("point", "line", "band", "errorbar", "distribution", "density", "contour", "vector", "ellipse")
ROLES = (
    "coordinate",
    "measurement",
    "estimate",
    "simulation",
    "weight",
    "relative_support",
    "probability",
    "bound",
    "variance",
    "covariance",
    "component",
    "category",
    "status",
    "identity",
)
INTERVALS = (
    "empirical_quantiles",
    "prediction_interval",
    "bounded_envelope",
    "confidence_interval",
    "covariance_region",
)


def sample_packet(fields, rows, *, provenance):
    """Seal authorized, paired scalar observations in their original order."""
    data = dict(schema=SCHEMA, fields=fields, rows=rows, provenance=provenance)
    packet = dict(data=data, sha256=_digest(data))
    samples(packet)
    return packet


def samples(packet):
    shape(packet, "data sha256")
    data = packet["data"]
    shape(data, "schema fields rows provenance")
    if data["schema"] != SCHEMA or _digest(data) != packet["sha256"]:
        raise ValueError("Changed sample packet")
    _label(data["provenance"])
    fields, rows = data["fields"], data["rows"]
    if (
        not isinstance(fields, dict)
        or not 2 <= len(fields) <= 48
        or not isinstance(rows, list)
        or not 1 <= len(rows) <= MAX_ROWS
    ):
        raise ValueError("Supply 2 to 48 fields and 1 to 10000 paired samples")
    parsed = {}
    for key, desc in fields.items():
        identifier(key)
        shape(desc, "unit role definition")
        role, unit = desc["role"], desc["unit"]
        if role not in ROLES or (key == "status" and role != "status"):
            raise ValueError("Unknown sample role")
        _label(desc["definition"])
        text = role in ("identity", "category", "status")
        if text and unit is not None:
            raise ValueError("Categorical fields have no physical unit")
        if not text:
            _label(unit)
            if len(unit) > 32 or any(c in unit for c in "$<>\\"):
                raise ValueError("Use short plain physical units")
        if role == "status" and key != "status":
            raise ValueError("Use the field name status for population accounting")
        if key in ("time_s", "simulation_time", "horizon_s") and (unit != "s" or role != "coordinate"):
            raise ValueError("A time axis requires a coordinate in seconds")
        if role in ("weight", "relative_support", "probability") and unit != "1":
            raise ValueError("Weights and support must be dimensionless")
        parsed[key] = field("string" if text else "number", unit, role, desc["definition"])
    for row in rows:
        if not isinstance(row, dict) or row.keys() != fields.keys():
            raise ValueError("Use one value per declared field, with null for missing data")
        for k, v in row.items():
            if v is None:
                continue
            if parsed[k]["type"] == "number":
                _number(v)
                role = parsed[k]["role"]
                if role in ("weight", "relative_support", "probability") and v < 0 or role == "probability" and v > 1:
                    raise ValueError("Invalid probability or weight")
            else:
                _label(v)
    return dict(
        schema=SCHEMA,
        role="paired_samples",
        sha256=packet["sha256"],
        provenance=data["provenance"],
        availability="retained samples only",
    ), {"samples": Table(parsed, rows, paired=True)}


def _edges(values, minimum=2):
    if not isinstance(values, list) or not minimum <= len(values) <= 128:
        raise ValueError("Supply bounded explicit edges or levels")
    _number(*values)
    if any(b <= a for a, b in zip(values, values[1:])):
        raise ValueError("Edges or levels must increase strictly")
    return values


def _weights(layer, table, rows):
    if "weight" not in layer:
        return None
    key = layer["weight"]
    role = _column(table, key, "number")["role"]
    if role not in ("weight", "relative_support", "probability"):
        raise ValueError("Use explicit weight, relative_support or probability evidence")
    weights = [table.rows[row[0]][key] for row in rows]
    _number(*weights)
    if min(weights) < 0 or math.fsum(weights) <= 0:
        raise ValueError("Require nonnegative weights with positive total")
    return weights


def _distribution(layer, table):
    shape(layer, "source mark x edges", "weight where")
    key = layer["x"]
    meta = _column(table, key, "number")
    edges = _edges(layer["edges"])
    selected = _filters(layer, table)
    rows = [[i, row[key]] for i, row in selected if row[key] is not None]
    if not rows or any(not edges[0] <= v <= edges[-1] for _, v in rows):
        raise ValueError("Histogram edges must cover every available sample")
    weights = _weights(layer, table, rows)
    counts = np.histogram([v for _, v in rows], bins=edges, weights=weights)[0].tolist()
    mass = table.fields[layer["weight"]]["role"] if weights else "count"
    return dict(
        rows=rows,
        edges=edges,
        counts=counts,
        weights=weights,
        units=[meta["unit"], mass],
        indices=[i for i, _ in selected],
        visible=len(rows),
        missing=len(selected) - len(rows),
        excluded=len(table.rows) - len(selected),
    )


def _interval(layer, values, table):
    desc = layer["interval"]
    shape(desc, "kind definition", "level")
    _label(desc["definition"])
    kind = desc["kind"]
    if kind not in INTERVALS or (kind == "covariance_region") != (layer["mark"] == "ellipse"):
        raise ValueError("Specify a valid uncertainty interpretation for this mark")
    if kind in ("confidence_interval", "prediction_interval"):
        _number(desc.get("level"))
        if not 0 < desc["level"] < 1:
            raise ValueError("An interval needs a defined fractional level")
    elif "level" in desc:
        raise ValueError("Do not imply probabilistic coverage for this interval")
    if "quantiles" in layer:
        if kind != "empirical_quantiles" or "lower" in layer or "upper" in layer:
            raise ValueError("Empirical quantiles require paired samples")
        q = layer["quantiles"]
        if not isinstance(q, list) or len(q) != 2:
            raise ValueError("Specify two quantile fractions")
        _number(*q)
        if not 0 <= q[0] < q[1] <= 1 or layer["mark"] == "errorbar" and not q[0] <= 0.5 <= q[1]:
            raise ValueError("Invalid quantile bounds")
        buckets = defaultdict(list)
        for row in values["rows"]:
            buckets[row[1]].append(row)
        rows, limits, membership = [], [], []
        for x, group in sorted(buckets.items()):
            items = [r for r in group if r[2] is not None]
            if not items:
                rows.append([group[0][0], x, None])
                limits.append(None)
                membership.append(dict(indices=[], weights=[], total_weight=0))
                continue
            items.sort(key=lambda r: r[2])
            weights = _weights(layer, table, items) or [1] * len(items)
            total = math.fsum(weights)
            cdf = np.cumsum(np.asarray(weights, dtype=float))

            def quantile(fraction, weights=weights, cdf=cdf, total=total, items=items):
                positive = [j for j, w in enumerate(weights) if w > 0]
                index = next((j for j in positive if cdf[j] >= fraction * total), positive[-1])
                return items[index][2]

            rows.append([items[0][0], x, quantile(0.5)])
            limits.append([quantile(q[0]), quantile(q[1])])
            membership.append(dict(indices=[r[0] for r in items], weights=weights, total_weight=total))
        values.update(rows=rows, limits=limits, membership=membership)
    elif layer["mark"] != "ellipse":
        fields = [layer["lower"], layer["upper"]]
        if any(_column(table, k, "number")["unit"] != table.fields[layer["y"]]["unit"] for k in fields):
            raise ValueError("Incompatible uncertainty units")
        limits = []
        for i, _, y in values["rows"]:
            lo, hi = (_display(table.rows[i][k], table.fields[k], values["units"][1]) for k in fields)
            if None in (lo, hi, y):
                limits.append(None)
            elif not lo <= y <= hi:
                raise ValueError("Bounds must bracket the recorded center")
            else:
                limits.append([lo, hi])
        values["limits"] = limits
        values["missing"] = limits.count(None)
        values["visible"] = len(limits) - values["missing"]


def _extras(layer, values, table):
    mark = layer["mark"]
    rows = values["rows"]
    if mark in ("band", "errorbar", "ellipse"):
        _interval(layer, values, table)
        if mark != "ellipse":
            return
    if any(None in row for row in rows):
        raise ValueError("Require complete paired coordinates")
    if mark == "density":
        x, y = _edges(layer["x_edges"]), _edges(layer["y_edges"])
        if any(not x[0] <= a <= x[-1] or not y[0] <= b <= y[-1] for _, a, b in rows):
            raise ValueError("Density grid must contain every point")
        weights = _weights(layer, table, rows)
        values.update(
            grid=np.histogram2d([r[1] for r in rows], [r[2] for r in rows], bins=[x, y], weights=weights)[0].T.tolist(),
            weights=weights,
        )
        return
    if mark == "contour":
        z = layer["z"]
        unit = _column(table, z, "number")["unit"]
        xs, ys = sorted({r[1] for r in rows}), sorted({r[2] for r in rows})
        pairs = {(x, y): table.rows[i][z] for i, x, y in rows}
        if min(len(xs), len(ys)) < 2 or len(xs) * len(ys) != len(rows) or len(pairs) != len(rows):
            raise ValueError("Supply a complete rectangular grid without duplicate cells")
        _number(*pairs.values())
        levels = _edges(layer["levels"], 1)
        if not min(pairs.values()) < levels[0] <= levels[-1] < max(pairs.values()):
            raise ValueError("Choose contour levels inside the data range")
        values.update(xs=xs, ys=ys, z_unit=unit, grid=[[pairs[x, y] for x in xs] for y in ys])
        return
    units = values["units"]
    keys = ("u", "v") if mark == "vector" else ("xx", "xy", "yy")
    expected = units if mark == "vector" else [f"{units[0]}^2", f"{units[0]}*{units[1]}", f"{units[1]}^2"]
    for k, unit in zip(keys, expected, strict=True):
        if _column(table, layer[k], "number")["unit"] != unit:
            raise ValueError("Incompatible vector or covariance units")
    if mark == "ellipse":
        _number(layer["radius"])
        if layer["radius"] <= 0:
            raise ValueError("Use a positive covariance radius")
    components = []
    for i, _, _ in rows:
        parts = [table.rows[i][layer[k]] for k in keys]
        _number(*parts)
        if mark == "ellipse":
            a, c, b = parts
            if a < 0 or b < 0 or abs(c) > math.sqrt(a) * math.sqrt(b):
                raise ValueError("Require positive semidefinite covariance")
        components.append(parts)
    values["components"] = components


def check_claims(layer, table, captions):
    keys = [layer[k] for k in ("x", "y", "weight", "z") if k in layer]
    roles = [_column(table, k)["role"] for k in keys]
    caption = " ".join(str(value) for value in captions)
    level = layer.get("interval", {}).get("level")
    if type(level) in (float, int):
        for token in re.findall(r"(?:[0-9]+(?:[.][0-9]*)?|[.][0-9]+)\s*%", caption):
            if not math.isclose(float(token[:-1]), level * 100):
                raise ValueError("Percentage does not match the defined interval level")
            caption = caption.replace(token, "")
    if re.search(r"probab|likelihood|percentage|%", caption, re.I) and (
        "probability" not in roles or "relative_support" in roles
    ):
        raise ValueError("A probability claim requires defined probability evidence")
    if re.search(r"confidence", caption, re.I) and layer.get("interval", {}).get("kind") != "confidence_interval":
        raise ValueError("Define the confidence interval and level")
    if "relative_support" in roles and layer.get("interval", {}).get("kind") in (
        "prediction_interval",
        "confidence_interval",
    ):
        raise ValueError("Relative support is not coverage")


def compile_layer(layer, tables):
    """Preserve original coordinate indices through scientific summaries."""
    shape(
        layer,
        "source mark x",
        "y label axis style max_gap lower upper interval quantiles weight where units order window_s "
        "max_gap_s group color highlight wrap bin summary edges x_edges y_edges z levels u v xx xy yy radius",
    )
    mark = layer["mark"]
    source = identifier(layer["source"])
    if source not in tables or mark not in MARKS:
        raise ValueError("Choose an available source and compatible mark")
    table = tables[source]
    if "interval" in layer and not isinstance(layer["interval"], dict):
        raise ValueError("Declare an interval kind and definition")
    check_claims(
        layer,
        table,
        [
            layer.get("label", ""),
            layer.get("interval", {}).get("definition", ""),
            *[layer[k] for k in ("x", "y", "z", "weight") if k in layer and table.paired],
        ],
    )
    data = {k: v for k, v in layer.items() if k not in ("style", "axis", "label", "wrap")}
    if mark == "distribution":
        result = _distribution(data, table)
    elif mark in ("point", "line"):
        if mark == "line" and layer.get("x") not in ("time_s", "simulation_time", "horizon_s"):
            raise ValueError(
                "Connected samples require a time coordinate. Use mark point and omit max_gap_s for this x field"
            )
        result = layer_values(data, tables)
    else:
        needed = {
            "band": "interval",
            "errorbar": "interval",
            "ellipse": "interval xx xy yy radius",
            "contour": "z levels",
            "density": "x_edges y_edges",
            "vector": "u v",
        }[mark]
        optional = "where window_s"
        if mark in ("band", "errorbar"):
            needed += " quantiles" if "quantiles" in data else " lower upper"
            optional += " units" + (" weight" if "quantiles" in data else "")
            if mark == "band":
                needed += " max_gap"
        elif mark == "density":
            optional += " weight"
        shape(data, "source mark x y " + needed, optional)
        if mark == "band":
            _number(data["max_gap"])
            if data["max_gap"] <= 0:
                raise ValueError("Use a positive max_gap")
        _column(table, data["x"], "number")
        base = {k: data[k] for k in ("source", "x", "y", "where", "window_s", "units") if k in data}
        result = layer_values(dict(base, mark="point"), tables)
        _extras(data, result, table)
    if (
        mark == "line"
        and table.fields.get(layer.get("y"), {}).get("role") == "angle"
        and layer.get("wrap", {}).get("period") != 360
    ):
        raise ValueError("Orbital angle lines require wrap with period 360 degrees")
    if "wrap" in layer:
        if mark != "line" or "summary" in layer:
            raise ValueError("Phase wrapping requires a line")
        shape(layer["wrap"], "period origin")
        period, origin = layer["wrap"]["period"], layer["wrap"]["origin"]
        _number(period, origin)
        if period <= 0:
            raise ValueError("Use a positive wrap period")
        mapped = {}
        for r in result["rows"]:
            if r[2] is not None:
                r[2] = (r[2] - origin) % period + origin
                mapped[r[0]] = r[2]
        parts = []
        for segment in result["segments"]:
            for j, index in enumerate(segment):
                if j == 0 or abs(mapped[index] - mapped[segment[j - 1]]) > period / 2:
                    parts.append([])
                parts[-1].append(index)
        result["segments"] = parts
    if (
        "status" in table.fields
        and table.fields["status"]["role"] == "status"
        and (table.paired or "status" not in result or mark not in ("point", "line"))
    ):
        result["population_status"] = dict(Counter(r.get("status") or "missing" for r in table.rows))
    return result
