"""Bounded inspection of verified evidence projections, rendered pixels and review obligations."""

from __future__ import annotations

import hashlib
import json
import re

from sim.review.od import _digest
from sim.review.visual_transforms import shape

# Only interpret recognized unit suffixes. Parentheses can also describe the observation.
_LABEL_UNITS = frozenset("m km s min h K degC W kW rad deg m/s km/s N V A Hz Pa kPa ms kg".split())


def resources(saved):
    data = saved["data"]
    spec = data["spec"]
    frames = len(data.get("frames", []))
    rows = data.get("projected_rows", data.get("resources", {}).get("row_slots"))
    cols = spec["layout"]["columns"]
    rows_of_panels = (len(spec["panels"]) + cols - 1) // cols
    return dict(
        estimated_rgba_bytes_per_still=int(max(10, 6.45 * cols) * 160)
        * int(max(5.8, 3.35 * rows_of_panels + 1.65) * 160)
        * 4,
        plan_sha256=saved["sha256"],
        panels=len(spec["panels"]),
        frames=frames,
        projected_rows=rows,
        outputs=spec["outputs"],
        preview_max_pixels=[1200, 850],
        plan_bytes=len(json.dumps(saved, indent=2).encode()),
    )


def _luminance(rgb):
    def linear(v):
        return v / 12.92 if v <= 0.04045 else ((v + 0.055) / 1.055) ** 2.4

    return sum(w * linear(v) for w, v in zip((0.2126, 0.7152, 0.0722), rgb))


def _contrast(color, alpha, bg):
    from matplotlib.colors import to_rgb

    fg = [a * alpha + (1 - alpha) * b for a, b in zip(to_rgb(color), bg)]
    high, low = sorted([_luminance(fg), _luminance(bg)], reverse=True)
    return (high + 0.05) / (low + 0.05)


def _artist_checks(fig):
    """Check actual rendered line/point artists, including grouped series and inherited colors."""
    from matplotlib.colors import to_rgb

    issues = []
    for ax in fig.axes:
        previous = {}
        for line in ax.lines:
            name = line.get_label()
            if not name or name.startswith("_"):
                continue
            color = line.get_color()
            ratio = _contrast(color, line.get_alpha() if line.get_alpha() is not None else 1, ax.get_facecolor()[:3])
            if ratio < 2.0:
                issues.append(("contrast", f"{name} contrasts only {ratio:.2f} to 1 with its background"))
            key = (to_rgb(color), line.get_marker(), line.get_linestyle())
            if key in previous:
                issues.append(("legend", f"{name} is indistinguishable from {previous[key]}"))
            previous[key] = name
            path = line.get_path().vertices.tobytes()
            if path in previous:
                issues.append(("occlusion", f"{name} overlays {previous[path]} exactly. Compare separate panels"))
            previous[path] = name
    return issues


def _units(saved, packets):
    data = saved["data"]
    if "model" in data:
        return {layer["id"]: layer["units"] for layer in data["model"]["layers"]}
    if "panels" in data:
        panels = data["panels"]
    else:
        from sim.review.visual_playback import states

        panels = next(states(saved, packets, index=0))["panels"]
    return {f"{panel}.{i}": layer["units"] for panel, layers in panels.items() for i, layer in enumerate(layers)}


def _checks(data, displayed):
    """Flag ambiguous hand-authored display choices beyond the scientific planner's hard errors."""
    from matplotlib.colors import to_rgb

    from sim.plotting.scientific_marks import COLORS
    from sim.plotting.style import OEL_DARK_PALETTE, OEL_LIGHT_PALETTE

    spec = data["spec"]
    theme = spec.get("style", {}).get("theme", "light")
    bg = to_rgb((OEL_DARK_PALETTE if theme == "dark" else OEL_LIGHT_PALETTE)["panel"])
    identities = {}
    issues = []
    for panel in spec["panels"]:
        for index, layer in enumerate(panel["layers"]):
            label = layer.get("label")
            style = layer.get("style", {})
            if label:
                identity = (layer.get("y"), layer.get("xyz"), layer["mark"])
                if identities.setdefault(label, identity) != identity:
                    issues.append(("legend", f"Label {label} refers to different quantities"))
            if "color" in style or "opacity" in style:
                color = style.get("color", COLORS[theme][index % 8])
                if _contrast(color, style.get("opacity", 1), bg) < 2:
                    issues.append(("contrast", f"Increase contrast in {panel['id']} layer {index}"))
            if panel["type"] == "cartesian":
                units = dict(zip(("x", "y"), displayed[f"{panel['id']}.{index}"]))
                for k in ("x", "y"):
                    key = "right" if k == "y" and layer.get("axis") == "right" else k
                    match = re.search(r"\(([^()]+)\)$", panel.get(key + "_label", ""))
                    if match and k in units and match[1] in _LABEL_UNITS and match[1] != units[k]:
                        issues.append(("unit", f"{key} label contradicts displayed unit {units[k]}"))
    return issues


def preview(saved, root, packets):
    """Create a small image of the actual rendered PNG, decoded contact sheet or equivalent frozen view."""
    import numpy as np
    from PIL import Image

    data = saved["data"]
    bundle = root / "bundle"
    issues = _checks(data, _units(saved, packets))
    if "panels" in data:
        from sim.plotting.scientific_view import scientific_figure

        with scientific_figure(saved) as (fig, _, _):
            issues.extend(_artist_checks(fig))
            image = Image.fromarray(np.asarray(fig.canvas.buffer_rgba()).copy())
        origin = "static canvas"
    elif not (bundle / "contact-sheet.png").exists():
        from sim.plotting.linked_view import pixels
        from sim.review.linked_state import freeze

        model = data["model"]
        view = freeze(model, model["initial"]["state"])
        image = Image.fromarray(pixels(model, view)[0])
        origin = "linked frozen projection"
        if view["omitted"]:
            issues.append(("subset", f"Display subset omits {view['omitted']} marks. Report only the visible subset"))
    if "model" in data:
        omitted = max(f["omitted"] for f in data["model"]["frames"])
        if omitted and not any(k == "subset" for k, _ in issues):
            issues.append(
                ("subset", f"Some frames omit up to {omitted} marks. Limit conclusions to the display subset")
            )
    if (bundle / "contact-sheet.png").exists():
        origin = "contact-sheet.png"
    elif (bundle / "figure.png").exists():
        origin = "figure.png"
    if origin.endswith(".png"):
        with Image.open(bundle / origin) as im:
            image = im.convert("RGB")
    image.thumbnail((1200, 850), Image.Resampling.LANCZOS)
    if max(hi - lo for lo, hi in image.convert("RGB").getextrema()) < 16:
        issues.append(("contrast", "Nearly uniform image"))
    image.save(root / "preview.png")
    return dict(
        origin=origin,
        size=list(image.size),
        sha256=hashlib.sha256((root / "preview.png").read_bytes()).hexdigest(),
        issues=[
            dict(code=k, message=v, severity="notice" if k == "subset" else "block") for k, v in dict.fromkeys(issues)
        ],
    )


def obligations(files):
    required = {}
    for name in files:
        if name.endswith((".png", ".svg", ".mp4")):
            required[name] = ["pixels" if name.endswith((".png", ".svg")) else "decoded_motion"]
        if name.endswith(".html"):
            required[name] = ["wide", "narrow", "interaction", "restore"]
    return required


def _position(seq, index):
    if type(index) is not int or not 0 <= index < len(seq):
        raise ValueError(f"Use a zero-based index within {len(seq)} entries")
    return seq[index]


def _linked(data, panel, index, frame):
    from sim.review.linked_state import freeze

    model = data["model"]
    state = model["initial"]["state"]
    if frame is not None:
        tick = _position(data["frames"], frame)["tick"]
        tick_index = next(i for i, f in enumerate(model["frames"]) if f["tick"] == tick)
        view = freeze(model, state, tick_index)
    else:
        view = freeze(model, state)
    series = next(s for s in view["series"] if s["layer"]["id"] == f"{panel}.{index}")
    if not series["visible"]:
        raise ValueError("Hidden layer. Select visible evidence")
    return view, series


def mark(saved, packets, ref):
    """Resolve one mark in a verified plan. Never use a row offset as a cross-source identity."""
    shape(ref, "panel layer position", "frame")
    data = saved["data"]
    panel = next((p for p in data["spec"]["panels"] if p["id"] == ref["panel"]), None)
    if panel is None:
        raise ValueError("Unknown panel")
    layer = _position(panel["layers"], ref["layer"])
    source = layer["source"]
    result = dict(
        ref=ref,
        source=source,
        source_sha256=data["bindings"][source]["sha256"],
        mark=layer["mark"],
        fields={
            k: layer[k] for k in ("x", "y", "xyz", "weight", "group", "summary", "where", "window_s") if k in layer
        },
    )
    pos = ref["position"]
    if "frame" in ref:
        if not data.get("frames"):
            raise ValueError("Only movies accept frame indices")
        _position(data["frames"], ref["frame"])
    if "model" in data:
        view, series = _linked(data, panel["id"], ref["layer"], ref.get("frame"))
        point = _position(series["rows"], pos)
        limits = view["state"]["zoom"].get(panel["id"], data["model"]["panels"][panel["id"]]["bounds"])
        if not point["xy"] or any(x < a or x > b for x, (a, b) in zip(point["xy"], limits)):
            raise ValueError("Select a visible point inside the current limits")
        return dict(
            result,
            tick=view["tick"],
            units=series["layer"]["units"],
            point=point,
            selected=point["selected"],
            denominator=view["denominator"],
            omitted=view["omitted"],
        )
    if "frames" in data:
        from sim.review.visual_playback import seek

        if "frame" not in ref:
            raise ValueError("Choose a frame index for movie evidence")
        state = seek(saved, packets, expected_sha256=saved["sha256"], index=ref["frame"])
        result.update(tick=state["tick"], state_id=state["state_id"])
        panels = state["panels"]
    else:
        panels = data["panels"]
    series = panels[panel["id"]][ref["layer"]]
    row = _position(series["rows"], pos)
    if None in row:
        raise ValueError("Missing sample. Choose a visible mark")
    if "projected" in series:
        xy = dict(series["projected"]).get(row[0])
        if xy is None:
            raise ValueError("Point outside camera")
        result["projected"] = xy
    result.update(coordinates=row[1:], units=series["units"])
    if "keys" in series:
        result["key"] = series["keys"][series["indices"].index(row[0])]
    for k in ("limits", "components", "groups"):
        if k in series:
            result[k] = series[k][pos]
    members = series["membership"][pos]["indices"] if "membership" in series else [row[0]]
    result.update(indices=members[:32], member_count=len(members), member_sha256=_digest(members))
    if "edges" in series or "grid" in series:
        result["scope"] = "Individual contributing sample, not a bin statistic"
    return result
