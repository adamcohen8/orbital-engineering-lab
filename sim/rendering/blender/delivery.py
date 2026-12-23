"""Finish trusted, pinned plate sequences locally. No live Blender or simulation access."""

import hashlib
import json
import shutil
import tempfile
import time
from fractions import Fraction
from pathlib import Path

from sim.review.scene import load_bundle

from . import encoding
from .budget import check_budget, movie_plan, used
from .composition import _load, _read, compose_plate
from .plates import _digest, _encode


def _key(value):
    return hashlib.sha256(_encode(value)).hexdigest()


def _write(path, value):
    with path.open("xb") as stream:
        stream.write(_encode(value))


def _compositor():
    from PIL import __version__, features

    from .drawing import _font

    return dict(
        pillow=__version__,
        freetype=features.version("freetype2"),
        fonts=[_digest(Path(_font(16, bold).path)) for bold in (False, True)],
        code={name: _digest(Path(__file__).with_name(name + ".py")) for name in ("delivery", "composition", "drawing")},
    )


def _inspect(source, pin):
    record = json.loads(_read(source, "capture.json", 32 << 20, pin))
    if record["schema"] != "oel.scene.capture.v1" or record["engine"] != "CYCLES":
        raise ValueError("Unsupported movie capture")
    clock = json.loads(_read(source, "frames.json", 64 << 20, record["frames_sha256"]))
    return record, clock, _check_sequence(source, record, clock, delivered=False)


def _check_sequence(source, record, clock, *, delivered):
    """Bind captured or delivered frames to the same sampled clock and camera segments."""
    rows = clock["frames"]
    plan = record["plan"]
    fps = plan["fps"]
    sizing = movie_plan(len(rows), fps, profile=plan["profile"], passes=record["passes"])
    if plan["size"] != sizing["size"] or plan["count"] != len(rows) or len(record["plates"]) != len(rows):
        raise ValueError("Incomplete frame map")
    bundle = source / "scene"
    if bundle.is_symlink() or clock["manifest_sha256"] != record["manifest_sha256"]:
        raise ValueError("Unexpected scene evidence")
    evidence = load_bundle(bundle, expected_sha256=record["manifest_sha256"])
    samples = iter(evidence.samples)
    sample = None
    for i, row in enumerate(rows):
        if not row["hold"]:
            sample = next(samples, None)
        if (
            sample is None
            or row["index"] != i
            or row["number"] != i + 1
            or row["fps"] != fps
            or Fraction(*row["pts"]) != Fraction(i, fps)
            or row["sample_index"] != sample.sample_index
            or row["time_s"] != sample.time_s
            or row["sample_ids"] != [list(pair) for pair in sample.sample_ids]
            or record["plates"][i]["index"] != i
        ):
            raise ValueError("Frame does not match recorded sample and clock")
    if next(samples, None) is not None:
        raise ValueError("Missing retained samples")
    stop = 0
    for segment in record["segments"]:
        start = segment["start"]
        if start != stop or not start < segment["stop"] <= len(rows):
            raise ValueError("Noncontiguous camera segments")
        stop = segment["stop"]
        if "project_sha256" in segment:
            _read(source, f"camera-{start:04}.blend", 1 << 34, segment["project_sha256"], verify_only=True)
        for row in rows[start:stop]:
            if delivered:
                if row["camera"] != segment["camera"] or row["camera_cut"] != (row["index"] == start):
                    raise ValueError("Delivery disagrees with the captured camera cut")
                continue
            row["camera"] = segment["camera"]
            row["camera_cut"] = row["index"] == start
    if stop != len(rows):
        raise ValueError("Missing camera segments")
    return sizing


def _checkpoint(cache, key, file, produce):
    """Publish only complete immutable entries. Reject modified checkpoints before use."""
    folder = cache / key
    if folder.is_symlink():
        raise ValueError("Linked checkpoint")
    if folder.exists():
        receipts = list(folder.glob("*.receipt"))
        if len(receipts) != 1:
            raise ValueError("Incomplete checkpoint")
        receipt = receipts[0]
        info = json.loads(_read(folder, receipt.name, 8 << 20, receipt.stem))
        if info["key"] != key:
            raise ValueError("Unexpected checkpoint key")
        _read(folder, file, 1 << 30, info["sha256"], verify_only=True)
        return folder / file, info, True
    with tempfile.TemporaryDirectory(dir=cache) as scratch:
        stage = Path(scratch) / "entry"
        stage.mkdir()
        metadata = produce(stage / file)
        info = dict(key=key, sha256=_digest(stage / file), details=metadata)
        _write(stage / (_key(info) + ".receipt"), info)
        stage.rename(folder)
    return folder / file, info, False


def _frame(source, output, cache, record, row, scene, compositor, style):
    i = row["index"]
    plate = source / f"{i:04}"
    pin = record["plates"][i]["sha256"]
    key = _key([scene, pin, compositor, style])
    # Even a cache hit must still match the actual color and optional native passes.
    data, image, _ = _load(plate, pin)
    meta = data["overlay"]
    if (
        list(image.size) != record["plan"]["size"]
        or meta["camera"] != row["camera"]
        or meta["manifest_sha256"] != record["manifest_sha256"]
        or data["transparent"]
        or any(meta["frame"][k] != row[k] for k in ("index", "sample_index", "time_s", "hold", "fps"))
    ):
        raise ValueError("Plate disagrees with camera or recorded frame")

    def compose(path):
        folder = path.parent.parent / "composite"
        receipt = compose_plate(plate, folder, expected_sha256=pin, **style)
        (folder / "frame.png").rename(path)
        return receipt

    path, info, hit = _checkpoint(cache, key, "frame.png", compose)
    target = output / "stills" / f"{i:04}.png"
    shutil.copyfile(path, target)
    if _digest(target) != info["sha256"]:
        raise ValueError("Composed frame changed during delivery")
    row.update(
        plate_sha256=pin,
        composition_sha256=key,
        still_sha256=info["sha256"],
        disposition="reused" if hit else "composed",
        overlay=info["details"],
    )
    return meta.get("limitation")


def _chunks(output, cache, rows, exe, settings, progress):
    paths = []
    for start in range(0, len(rows), 12):
        group = rows[start : start + 12]
        fps = group[0]["fps"]
        key = _key([settings, fps, [(r["composition_sha256"], r["still_sha256"]) for r in group]])

        def encode(path, start=start, group=group, fps=fps):
            encoding.encode_chunk(exe, output / "stills", start, len(group), fps, path)

        path, info, hit = _checkpoint(cache, key, "chunk.h264", encode)
        paths.append(path)
        for row in group:
            row.update(chunk_sha256=info["sha256"], encoding="reused" if hit else "encoded")
        if progress:
            progress(start + len(group), len(rows))
    for path, row in zip(paths, rows[::12], strict=True):
        if _digest(path) != row["chunk_sha256"]:
            raise ValueError("Encoded checkpoint changed before mux")
    return paths


def _scene_key(record):
    return _key(
        {k: v for k, v in record.items() if k not in ("seconds", "bytes_before_receipt", "budget_bytes", "plates")}
    )


def _finish(source, output, cache, pin, record, clock, styles, default, progress):
    rows = clock["frames"]
    plan = record["plan"]
    compositor = _compositor()
    exe, settings = encoding.encoder()
    scene = _scene_key(record)
    (output / "stills").mkdir()
    warnings = set()
    for i, row in enumerate(rows):
        limitation = _frame(source, output, cache, record, row, scene, compositor, styles.get(i, default))
        if limitation:
            warnings.add(limitation)
        small = row["overlay"]["minimum_text_px"]
        if small is not None and small < 16:
            warnings.add("Review overlay text smaller than 16 nominal pixels")
    paths = _chunks(output, cache, rows, exe, settings, progress)
    encoding.mux(exe, output, paths, plan["fps"])
    # Include both sides of camera cuts in addition to uniformly spaced samples.
    indices = {i * (len(rows) - 1) // 8 for i in range(9)}
    for i, row in enumerate(rows):
        if row["event_ids"]:
            indices.add(i)
        if i and (row["camera_cut"] or row["cut"]):
            indices.update((i - 1, i))
    if all("range_m" in r["overlay"]["metrics"] for r in rows):
        for extreme in (min, max):
            indices.add(extreme(rows, key=lambda r: r["overlay"]["metrics"]["range_m"])["index"])
    selected = sorted(indices)
    if len(selected) > 24:
        selected = [selected[j * (len(selected) - 1) // 23] for j in range(24)]
        warnings.add("Contact sheet samples transitions. Inspect remaining cuts in the movie")
    quality = encoding.decode(exe, output, rows, plan["size"], selected)
    for name in ("stream.h264", "decode.log"):
        (output / name).unlink()
    (output / "scene").mkdir()
    for name in ("manifest.json", "samples.json"):
        shutil.copyfile(source / "scene" / name, output / "scene" / name)
    load_bundle(output / "scene", expected_sha256=record["manifest_sha256"])
    for segment in record["segments"]:
        if "project_sha256" in segment:
            name = f"camera-{segment['start']:04}.blend"
            shutil.copyfile(source / name, output / name)
            if _digest(output / name) != segment["project_sha256"]:
                raise ValueError("Project changed during copy")
    _write(output / "frames.json", clock)
    _write(
        output / "shot.json",
        dict(
            capture=record,
            capture_sha256=pin,
            scene_sha256=scene,
            plates_sha256=_key([r["plate_sha256"] for r in rows]),
            composition_sha256=_key([r["composition_sha256"] for r in rows]),
            compositor=compositor,
            encoder=settings,
            default=default,
            styles=styles,
        ),
    )
    (output / "REPLAY.md").write_text(
        f"Reproduce the silent {plan['fps']} fps movie with the trusted script and library revisions in shot.json. "
        "Check the listed asset hashes, rights, Cycles settings and seed. "
        "Keep both scene files together. Projects are editable copies. Changes create a derivative. "
        "Reopen trusted copies in background Blender with auto-execution disabled and verify the listed poses. "
        "Use each camera from start through stop exclusive. Render opaque PNGs without sequencer or compositor. "
        "For exact plate replay use the pinned source capture with deliver_movie and the saved default and integer-index styles. "
        "OEL adds text and guides in display space, then encodes silent H.264. "
        "Inspect the decoded movie and contact sheet at delivery and phone sizes before visual sign-off.\n",
        encoding="utf8",
    )
    quality.update(
        schema="oel.scene.quality.v1",
        visual_qa_status="pending_agent_review",
        movie_sha256=_digest(output / "movie.mp4"),
        contact_sha256=_digest(output / "movie.contact-sheet.png"),
        manifest_sha256=record["manifest_sha256"],
        source=clock["source"],
        frame_count=len(rows),
        fps=plan["fps"],
        duration_s=len(rows) / plan["fps"],
        policy="recorded, 600 frames and 30 s including holds",
        audio=False,
        warnings=sorted(warnings),
        plate_size=plan["size"],
        delivery_size=plan["size"],
        upscaled=False,
        scope="Recorded transforms and verified plate files. Review text, edits, occlusion and appearance manually.",
    )
    return quality


def deliver_movie(
    source, destination, *, expected_sha256, work_dir, budget_bytes, default=None, styles=None, progress=None
):
    """Publish a fresh silent MP4 and evidence packet. Use a dedicated, trusted checkpoint directory."""
    started = time.monotonic()
    source = Path(source).resolve(strict=True)
    dest = Path(destination).absolute()
    cache = Path(work_dir).absolute()
    paths = [source, dest.resolve(), cache.resolve()]
    if (
        any(a.is_relative_to(b) for i, a in enumerate(paths) for j, b in enumerate(paths) if i != j)
        or cache.is_symlink()
    ):
        raise ValueError("Use separate capture, delivery and checkpoint directories")
    if dest.exists() or dest.is_symlink():
        raise FileExistsError(dest)
    record, clock, sizing = _inspect(source, expected_sha256)
    styles = {} if styles is None else styles
    default = {} if default is None else default
    if any(type(i) is not int or not 0 <= i < sizing["count"] for i in styles):
        raise ValueError("Use zero-based integer style indices")
    if type(budget_bytes) is not int:
        raise ValueError("Supply an integer disk budget in bytes")
    needed = sizing["estimated_bytes"] + used(source)
    check_budget(dest, budget_bytes - used(cache), needed)
    check_budget(cache, budget_bytes, needed)
    cache.mkdir(parents=True, exist_ok=True)
    dest.parent.mkdir(parents=True, exist_ok=True)
    try:
        with tempfile.TemporaryDirectory(dir=dest.parent, prefix=".movie-") as scratch:
            output = Path(scratch) / "delivery"
            output.mkdir()
            quality = _finish(source, output, cache, expected_sha256, record, clock, styles, default, progress)
            quality.update(
                seconds=time.monotonic() - started,
                budget_bytes=budget_bytes,
                checkpoint_bytes=used(cache),
                payload_bytes=used(output),
                cleanup="Removed temporary composites, elementary stream and decode log. Retained source plates and verified checkpoints.",
            )
            _write(output / "quality.json", quality)
            hashes = {p.relative_to(output).as_posix(): _digest(p) for p in output.rglob("*") if p.is_file()}
            _write(output / "hashes.json", hashes)
            if used(output) + used(cache) + used(source) > budget_bytes:
                raise ValueError("Delivery exceeds disk budget")
            if dest.exists() or dest.is_symlink():
                raise FileExistsError(dest)
            output.rename(dest)
            return hashes
    except BaseException as exc:
        _write(
            cache / f"failure-{time.time_ns()}.json",
            dict(capture=expected_sha256, error=type(exc).__name__, message=str(exc)),
        )
        raise
