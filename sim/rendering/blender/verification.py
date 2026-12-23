"""Read-only integrity checks on a completed local delivery. Never open a project or start a program."""

import json
from fractions import Fraction
from pathlib import Path

from jsonschema import Draft202012Validator

from .composition import _read
from .delivery import _check_sequence, _key, _scene_key
from .plates import _digest
from .schemas import record_schemas


def _document(path, name, limit, pin, schemas):
    value = json.loads(_read(path, name, limit, pin))
    error = next(Draft202012Validator(schemas[name]).iter_errors(value), None)
    if error:
        raise ValueError(f"Invalid {name} at {error.json_path} ({error.validator})")
    return value


def verify_delivery(directory, *, expected_sha256):
    """Check a trusted hashes.json pin, fixed members and their relation to recorded evidence."""
    root = Path(directory)
    if root.is_symlink() or any((root / d).is_symlink() for d in ("scene", "stills")):
        raise ValueError("Use original delivery directories")
    schemas = record_schemas()
    hashes = _document(root, "hashes.json", 1 << 20, expected_sha256, schemas)
    names = {
        "shot.json",
        "frames.json",
        "quality.json",
        "REPLAY.md",
        "movie.mp4",
        "movie.contact-sheet.png",
        "scene/manifest.json",
        "scene/samples.json",
    }
    if not names <= hashes.keys():
        raise ValueError("Incomplete delivery")
    shot, frames, quality = (
        _document(root, k, 64 << 20, hashes[k], schemas) for k in ("shot.json", "frames.json", "quality.json")
    )
    capture = shot["capture"]
    manifest = hashes["scene/manifest.json"]
    rows = frames["frames"]
    n = len(rows)
    fps = quality["fps"]
    plan = _check_sequence(root, capture, frames, delivered=True)
    timing = quality["timing"]
    tick = Fraction(timing["time_base"])
    if (
        any(r["manifest_sha256"] != manifest for r in (capture, frames, quality))
        or quality["movie_sha256"] != hashes["movie.mp4"]
        or quality["contact_sha256"] != hashes["movie.contact-sheet.png"]
        or _key(capture) != shot["capture_sha256"]
        or _scene_key(capture) != shot["scene_sha256"]
        or _key([r["plate_sha256"] for r in rows]) != shot["plates_sha256"]
        or _key([r["composition_sha256"] for r in rows]) != shot["composition_sha256"]
        or plan["fps"] != fps
        or any(a >= b for a, b in zip(timing["pts"], timing["pts"][1:]))
        or plan["size"] != quality["plate_size"]
        or plan["size"] != quality["delivery_size"]
        or not (n == quality["frame_count"] == len(quality["decoded"]) == len(timing["pts"]) == len(capture["plates"]))
        or plan["duration_s"] != quality["duration_s"]
        or tick <= 0
        or tick > Fraction(1, fps)
    ):
        raise ValueError("Inconsistent delivery identity, dimensions or timing")
    for segment in capture["segments"]:
        if "project_sha256" in segment:
            name = f"camera-{segment['start']:04}.blend"
            if hashes.get(name) != segment["project_sha256"]:
                raise ValueError("Unexpected project identity")
            names.add(name)
    for i, row in enumerate(rows):
        name = f"stills/{i:04}.png"
        names.add(name)
        style = shot["styles"].get(str(i), shot["default"])
        if (
            _key([shot["scene_sha256"], row["plate_sha256"], shot["compositor"], style]) != row["composition_sha256"]
            or row["overlay"]["plate_sha256"] != row["plate_sha256"]
            or row["overlay"]["sha256"].get("frame.png") != row["still_sha256"]
            or abs(timing["pts"][i] * tick - Fraction(i, fps)) > tick
            or row["still_sha256"] != hashes.get(name)
            or row["plate_sha256"] != capture["plates"][i]["sha256"]
            or row["overlay"]["manifest_sha256"] != manifest
        ):
            raise ValueError(f"Inconsistent frame {i}")
    if names != hashes.keys():
        raise ValueError("Unexpected delivery inventory or missing samples")
    # Only fixed or locally generated paths reach the filesystem.
    for name in sorted(names):
        member = root / name
        if member.is_symlink() or not member.is_file() or _digest(member) != hashes[name]:
            raise ValueError(f"Changed delivery member {name}")
    return dict(
        manifest_sha256=manifest,
        movie_sha256=quality["movie_sha256"],
        files=len(names),
        frames=n,
        fps=fps,
        visual_qa_status=quality["visual_qa_status"],
        scope="Verified recorded frame mapping and artifact bytes. No new decode or visual review.",
    )
