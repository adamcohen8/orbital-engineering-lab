"""Host-side composition of pinned Blender snapshots. No live-scene cache lookup."""

from __future__ import annotations

import hashlib
import json
import re
from io import BytesIO
from pathlib import Path

from sim.security.output_writes import write_output_bytes


def _read(folder, name, limit, digest, *, verify_only=False):
    path = folder / name
    if path.is_symlink() or not path.is_file() or path.stat().st_size > limit:
        raise ValueError(f"Missing, linked or oversized plate file {name}")
    with path.open("rb") as f:
        if verify_only:
            actual = hashlib.sha256()
            for block in iter(lambda: f.read(1024 * 1024), b""):
                actual.update(block)
            if actual.hexdigest() != digest:
                raise ValueError(f"Unexpected digest for {name}")
            return
        raw = f.read(limit + 1)
    if len(raw) > limit or hashlib.sha256(raw).hexdigest() != digest:
        raise ValueError(f"Unexpected digest for {name}")
    return raw


def _load(folder, digest):
    from PIL import Image

    if folder.is_symlink():
        raise ValueError("Choose an original plate directory")
    record = json.loads(_read(folder, "plate.json", 32 << 20, digest))
    if record.get("schema") != "oel.scene.plate.v1" or record["overlay"]["schema"] != "oel.scene.overlay.v1":
        raise ValueError("Unsupported plate version")
    if record["passes"]:
        _read(folder, "passes.exr", 512 << 20, record["sha256"]["passes.exr"], verify_only=True)
    raw = _read(folder, "color.png", 96 << 20, record["sha256"]["color.png"])
    optics = record["overlay"]["projection"]["optics"]
    with Image.open(BytesIO(raw), formats=("PNG",)) as image:
        if image.size != (optics["width"], optics["height"]) or image.width * image.height > 16777216:
            raise ValueError("Plate dimensions do not match a supported camera")
        return record, image.convert("RGBA"), raw


def _png(image):
    buffer = BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


def compose_plate(
    plate,
    destination,
    *,
    expected_sha256,
    preset="engineering",
    caption="",
    credit="",
    accent="#64E4EF",
    layers=None,
    required=(),
    show_obscured=False,
):
    """Write a fresh RGBA overlay, final PNG and receipt for one frozen render."""
    from .drawing import draw

    source = Path(plate)
    dest = Path(destination)
    if dest.exists() or dest.is_symlink() or dest.resolve().is_relative_to(source.resolve()):
        raise ValueError("Choose a fresh composition directory outside the plate")
    if preset not in ("clean", "engineering", "captioned") or type(show_obscured) is not bool:
        raise ValueError("Choose clean, engineering or captioned and a boolean show_obscured")
    if not isinstance(accent, str) or not re.fullmatch("#[a-fA-F0-9]{6}", accent):
        raise ValueError("Choose an RGB hex accent")
    for text in (caption, credit):
        if not isinstance(text, str) or len(text) > 512 or any(ord(c) < 32 for c in text):
            raise ValueError("Use a single line of up to 512 printable characters")
    if preset == "captioned" and not caption.strip():
        raise ValueError("Supply a caption")
    if preset != "captioned" and caption or preset == "clean" and credit:
        raise ValueError("Use captioned for captions and a non-clean preset for credits")
    defaults = {
        "clean": (),
        "engineering": ("names", "paths", "velocity", "acceleration", "tracks"),
        "captioned": ("names",),
    }
    layers = defaults[preset] if layers is None else layers
    allowed = {"names", "paths", "body", "ric", "velocity", "acceleration", "tracks"}
    if (
        not isinstance(layers, (tuple, list))
        or not isinstance(required, (tuple, list))
        or not set(required) <= set(layers) <= allowed
        or (preset == "clean" and layers)
    ):
        raise ValueError("Choose supported overlay layers and require only requested layers")
    record, image, raw = _load(source, expected_sha256)
    settings = dict(
        preset=preset,
        caption=caption,
        credit=credit,
        accent=accent,
        layers=sorted(set(layers)),
        show_obscured=show_obscured,
    )
    layer, receipt = draw(record["overlay"], image.size, **settings)
    missing = set(required) - set(receipt["drawn"])
    if missing:
        raise ValueError(f"Required layers unavailable: {sorted(missing)}")
    image.alpha_composite(layer)
    outputs = {"overlay.png": _png(layer), "frame.png": raw if preset == "clean" else _png(image)}
    receipt.update(
        schema="oel.scene.composition.v1",
        plate_sha256=expected_sha256,
        settings=settings,
        manifest_sha256=record["overlay"]["manifest_sha256"],
        frame=record["overlay"]["frame"],
        sha256={name: hashlib.sha256(body).hexdigest() for name, body in outputs.items()},
    )
    outputs["composition.json"] = json.dumps(receipt, allow_nan=False, sort_keys=True, indent=2).encode()
    dest.mkdir(parents=True)
    for name, content in outputs.items():
        write_output_bytes(dest / name, content)
    return receipt
