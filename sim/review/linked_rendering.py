"""Atomic linked outputs. Reuse the playback encoder and independent decode checks."""

from __future__ import annotations

import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory

from sim.plotting.linked_view import document, pixels
from sim.review.linked_state import freeze
from sim.review.od import _digest
from sim.review.visual_rendering import _write


def members(outputs):
    names = {"plan.json", "view.json", "selection.json"}
    for fmt in outputs:
        if fmt == "mp4":
            names.update(("movie.mp4", "frames.json", "contact-sheet.png"))
        else:
            names.add({"html": "viewer.html", "embed": "embed.html", "png": "figure.png", "svg": "figure.svg"}[fmt])
    return names


def _movie(root, checked, model, state):
    from sim.review.playback_rendering import _decode, _encode_frames

    frames = checked["data"]["frames"]
    fps = checked["data"]["spec"]["playback"]["fps"]
    indices = {frame["tick"]: i for i, frame in enumerate(model["frames"])}
    records = []

    def sequence():
        for frame in frames:
            current = freeze(model, state, indices[frame["tick"]])
            current["state_id"] = _digest(current)
            yield current

    try:
        with TemporaryDirectory(dir=root.parent) as folder:
            layout = _encode_frames(root, sequence(), lambda view: pixels(model, view), fps, records, Path(folder))
            quality = _decode(root, checked, records, Path(folder), fps)
    except ImportError as exc:
        raise ValueError("Install imageio and imageio-ffmpeg for MP4 export") from exc
    for item, view in zip(records, sequence(), strict=True):
        item.update({k: view[k] for k in ("tick", "selected", "excluded", "denominator", "omitted")})
    _write(root / "frames.json", records)
    return dict(layout=layout, **quality)


def save_linked(root, checked):
    data = checked["data"]
    outputs = data["spec"]["outputs"]
    model = data["model"]
    record = model["initial"]
    view = freeze(model, record["state"])
    view["state_id"] = _digest(view)
    quality = {}
    if {"png", "svg"}.intersection(outputs):
        rgb, layout = pixels(model, view, root=root, outputs=outputs)
        quality["static"] = dict(layout=layout, rgb_sha256=hashlib.sha256(rgb).hexdigest())
    if "mp4" in outputs:
        quality["movie"] = _movie(root, checked, model, record["state"])
    for target, name in (("html", "viewer.html"), ("embed", "embed.html")):
        if target in outputs:
            (root / name).write_text(document(model, embed=target == "embed"), encoding="utf8")
    _write(root / "plan.json", checked)
    _write(root / "view.json", view)
    _write(root / "selection.json", record)
    files = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in root.iterdir()}
    if set(files) != members(outputs):
        raise ValueError("Incomplete linked export")
    receipt = dict(
        schema="oel.visualization.linked.render.v1",
        renderer="linked",
        files=files,
        state_id=view["state_id"],
        plan_sha256=checked["sha256"],
        quality=quality,
        visual_review_required=True,
        replay=dict(
            module="sim.review.visualization",
            action="replay",
            selection="selection.json",
            plan="plan.json",
            sha256=checked["sha256"],
            sources=data["bindings"],
        ),
    )
    _write(root / "receipt.json", receipt)
    return receipt
