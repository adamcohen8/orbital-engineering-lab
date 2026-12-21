"""Validate display choices and source-linked annotations."""

from __future__ import annotations

import re

from sim.review.od import _label, _number
from sim.review.visual_science import check_claims
from sim.review.visual_transforms import shape


def caption(value):
    _label(value)
    if len(value) > 160 or any(c in value for c in "$<>\\"):
        raise ValueError("Use plain labels up to 160 characters")


def validate_style(layer):
    if "label" in layer:
        caption(layer["label"])
    style = layer.get("style", {})
    options = {
        "line": "color symbol size line_style width",
        "trajectory": "color symbol size line_style width",
        "point": "color symbol size width",
        "errorbar": "color symbol size width",
        "ellipse": "color symbol size width",
        "contour": "width",
        "density": "",
    }
    shape(style, "", "opacity order " + options.get(layer["mark"], "color"))
    if "color" in style and (
        not isinstance(style["color"], str) or not re.fullmatch("#[0-9a-fA-F]{6}", style["color"])
    ):
        raise ValueError("Use a six-digit hex color")
    for key, limit in (("opacity", 1), ("width", 8), ("size", 24), ("order", 100)):
        if key in style:
            _number(style[key])
            if not 0 < style[key] <= limit:
                raise ValueError(f"Use positive {key} up to {limit}")
    if style.get("symbol", "o") not in ("o", "s", "^", "D", "+", "x", "v", "*"):
        raise ValueError("Unsupported point symbol")
    if style.get("line_style", "-") not in ("-", "--", ":", "-."):
        raise ValueError("Use a solid, dashed, dotted or dash-dot line")


def _pair(values):
    if not isinstance(values, list) or len(values) != 2:
        raise ValueError("Supply two coordinates")
    _number(*values)
    return values


def _anchor(note, layers):
    if not isinstance(note, dict) or "kind" not in note:
        raise ValueError("Declare an annotation kind")
    kind = note["kind"]
    if "at" in note and not all(0 <= v <= 1 for v in _pair(note["at"])):
        raise ValueError("Place display coordinates inside the axes")
    if "text" in note:
        caption(note["text"])
        if any(c.isnumeric() for c in note["text"]):
            raise ValueError("Numbers must come from a linked sample")
    if kind in ("text", "equation"):
        shape(note, "kind text at")
        if kind == "equation" and "=" not in note["text"]:
            raise ValueError("Use a symbolic equation")
        return
    if kind not in ("event", "interval", "measurement", "annotation"):
        raise ValueError("Unknown annotation kind")
    shape(note, "kind layer row" + (" end" if kind == "interval" else ""), "text at")
    if kind == "annotation" and "text" not in note:
        raise ValueError("Declare the authored interpretation")
    index = note["layer"]
    if type(index) is not int or not 0 <= index < len(layers):
        raise ValueError("Choose a layer index in this panel")
    values = layers[index]
    if "membership" in values or "edges" in values:
        raise ValueError("Link annotations to individual samples")
    linked = {row[0]: row for row in values["rows"]}
    for key in ("row", "end"):
        if key in note and (type(note[key]) is not int or note[key] not in linked or None in linked[note[key]]):
            raise ValueError("Missing annotation sample. Use a visible source index")
    if kind == "interval" and linked[note["row"]][1] >= linked[note["end"]][1]:
        raise ValueError("Choose an increasing interval")


def validate_panel(panel, values):
    for key in ("title", "x_label", "y_label", "right_label"):
        if key in panel:
            caption(panel[key])
    for key in ("x_scale", "y_scale", "right_scale"):
        if panel.get(key, "linear") not in ("linear", "log"):
            raise ValueError("Use linear or log scales")
    notes = panel.get("annotations", [])
    if not isinstance(notes, list) or len(notes) > 16:
        raise ValueError("Use at most 16 annotations")
    for note in notes:
        _anchor(note, values)
    axes = {}
    for layer, series in zip(panel["layers"], values, strict=True):
        side = layer.get("axis", "left")
        if side not in ("left", "right"):
            raise ValueError("Use a left or right axis")
        x, y = series["units"]
        if axes.setdefault("x", x) != x or axes.setdefault(side, y) != y:
            raise ValueError("Incompatible axis units. Choose compatible display units or separate panels")
        for j, scale in enumerate(("x_scale", "right_scale" if side == "right" else "y_scale"), 1):
            if panel.get(scale) == "log":
                points = [r[j] for r in series["rows"] if len(r) > j and r[j] is not None]
                if j == 2 and "limits" in series:
                    points.extend(v[0] for v in series["limits"] if v)
                if not points or any(not isinstance(v, (int, float)) or v <= 0 for v in points):
                    raise ValueError("Log scales need strictly positive samples")
                if layer["mark"] not in ("point", "line", "errorbar", "band"):
                    raise ValueError("This mark requires a linear scale")
    if "left" not in axes or "right" not in axes and ("right_label" in panel or "right_scale" in panel):
        raise ValueError("Declare a populated left axis and use right settings only with a second series")
    if "inset" in panel:
        inset = panel["inset"]
        shape(inset, "x_range title")
        caption(inset["title"])
        lo, hi = _pair(inset["x_range"])
        if (
            lo >= hi
            or "right" in axes
            or any(item["mark"] not in ("line", "point") for item in panel["layers"])
            or not any(isinstance(r[1], (int, float)) and lo <= r[1] <= hi for v in values for r in v["rows"])
        ):
            raise ValueError("Inset requires visible points or lines on a single numeric scale")
    return axes


def validate_layout(spec, layers, tables):
    layout = spec["layout"]
    for key in ("share_x", "share_y"):
        if type(layout.get(key, False)) is not bool:
            raise ValueError("Shared axis options are boolean")
    shared = {}
    for panel in spec["panels"]:
        if panel["type"] != "cartesian":
            if layout.get("share_x") or layout.get("share_y"):
                raise ValueError("Do not share Cartesian axes with a spatial scene")
            continue
        scales = validate_panel(panel, layers[panel["id"]])
        for i, layer in enumerate(panel["layers"]):
            side = "right_label" if layer.get("axis") == "right" else "y_label"
            captions = [
                spec.get("title"),
                panel.get("title"),
                panel.get("x_label"),
                panel.get(side),
                panel.get("inset", {}).get("title"),
            ]
            captions.extend(n.get("text") for n in panel.get("annotations", []) if n.get("layer", i) == i)
            check_claims(layer, tables[layer["source"]], captions)
        for dim, key in (("x", "x"), ("y", "left")):
            if layout.get("share_" + dim):
                signature = (scales[key], panel.get(dim + "_scale", "linear"))
                if shared.setdefault(dim, signature) != signature:
                    raise ValueError("Shared axes need matching units and scales")
    if "title" in spec:
        caption(spec["title"])
