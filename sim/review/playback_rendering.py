"""Encode frozen states and independently check each decoded frame against its source still."""

from __future__ import annotations

import hashlib
import json
import math
import re
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image

from sim.plotting.animation_quality import (
    STRICT_AGENT_ANIMATION_QUALITY as POLICY,
)
from sim.plotting.animation_quality import (
    _write_contact_sheet,
    select_contact_sheet_frames,
    verify_animation_encoding,
)
from sim.plotting.playback_view import frame_pixels
from sim.review.visual_playback import seek, states


def export_frame(saved, packets, *, expected_sha256, output, index=None, tick=None):
    """Export just the selected projection. Never include the source or the full schedule."""
    state = seek(saved, packets, expected_sha256=expected_sha256, index=index, tick=tick)
    rgb, _ = frame_pixels(state)
    target = Path(output)
    if target.exists() or target.is_symlink():
        raise ValueError("Choose a fresh still directory")
    target.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=target.parent) as staging:
        folder = Path(staging) / "still"
        folder.mkdir()
        Image.fromarray(rgb).save(folder / "frame.png")
        (folder / "state.json").write_text(json.dumps(state, indent=2, allow_nan=False) + "\n", encoding="utf8")
        if target.exists() or target.is_symlink():
            raise ValueError("Still destination changed")
        folder.rename(target)
    return dict(
        clock=state["clock"], tick=state["tick"], state_id=state["state_id"], rgb_sha256=hashlib.sha256(rgb).hexdigest()
    )


def _timing(path, fps, n):
    import imageio_ffmpeg

    result = subprocess.run(
        [
            imageio_ffmpeg.get_ffmpeg_exe(),
            "-nostdin",
            "-hide_banner",
            "-i",
            str(path),
            "-vf",
            "showinfo",
            "-f",
            "null",
            "-",
        ],
        capture_output=True,
        timeout=120,
    )
    scale = re.search(rb"config in time_base: (\d+)/(\d+)", result.stderr)
    ticks = re.findall(rb"\bn:\s*\d+\s+pts:\s*(-?\d+)", result.stderr)
    if (
        result.returncode
        or not scale
        or len(ticks) != n
        or any(int(t) * int(scale[1]) * fps != i * int(scale[2]) for i, t in enumerate(ticks))
    ):
        raise ValueError("Unexpected MP4 presentation timestamps")
    return dict(time_base=[int(scale[1]), int(scale[2])], pts=list(map(int, ticks)))


def _encode_frames(root, sequence, pixels, fps, records, stills):
    import imageio_ffmpeg

    writer = None
    previous = None
    signature = None
    try:
        for state in sequence:
            if state["state_id"] != previous:
                rgb, geometry = pixels(state)
                if signature is None:
                    signature = geometry
                if geometry != signature:
                    raise ValueError("Camera, labels or numeric formatting drifted between frames")
                fingerprint = hashlib.sha256(rgb).hexdigest()
                previous = state["state_id"]
                Image.fromarray(rgb).save(stills / (fingerprint + ".png"), compress_level=1)
            if writer is None:
                height, width = rgb.shape[:2]
                writer = imageio_ffmpeg.write_frames(
                    str(root / "movie.mp4"),
                    (width, height),
                    fps=fps,
                    codec="libx264",
                    pix_fmt_in="rgb24",
                    pix_fmt_out="yuv420p",
                    quality=None,
                    macro_block_size=1,
                    output_params=["-crf", "12", "-g", "1", "-bf", "0", "-movflags", "+faststart"],
                )
                writer.send(None)
            writer.send(rgb)
            records.append(dict(state_id=previous, rgb_sha256=fingerprint))
    finally:
        if writer:
            writer.close()
    return signature


def _decode(root, checked, records, stills, fps):
    import imageio.v2 as imageio

    path = root / "movie.mp4"
    report = verify_animation_encoding(path, expected_frames=len(records), expected_fps=fps)
    if (
        not report.decode_ok
        or report.frame_count != len(records)
        or report.fps != fps
        or not math.isclose(report.duration_s, len(records) / fps, abs_tol=0.011)
        or not POLICY.minimum_file_bytes <= report.size_bytes <= POLICY.max_file_bytes
    ):
        raise ValueError(f"Movie integrity failure: {report.error or 'count, fps, duration or file size'}")
    timing = _timing(path, fps, len(records))
    frames = checked["data"]["frames"]
    indices = select_contact_sheet_frames(
        len(records), key_frame_indices=[i for i, r in enumerate(frames) if r["event"]]
    )
    captures = {}
    with imageio.get_reader(str(path)) as reader:
        for i, record in enumerate(records):
            decoded = reader.get_data(i)
            with Image.open(stills / (record["rgb_sha256"] + ".png")) as original:
                diff = np.abs(decoded.astype(np.int16) - np.asarray(original))
            record["mean_absolute_rgb_error"] = float(diff.mean())
            if diff.mean() > 3 or np.mean(diff > 40) > 0.01:
                raise ValueError(f"Decoded frame {i} differs from its source still")
            if i in indices:
                captures[i] = Image.fromarray(decoded)
    _write_contact_sheet(
        captures,
        root / "contact-sheet.png",
        frame_times_s=[r["pts_s"] for r in frames],
        thumbnail_width_px=POLICY.contact_sheet_thumbnail_width_px,
    )
    return dict(encoding=report.to_dict(), timing=timing, contact_indices=indices)


def save_movie(root, checked, packets):
    try:
        import imageio
        import imageio_ffmpeg
    except ImportError as exc:
        raise ValueError("Install OEL's media dependencies for MP4 playback") from exc
    from sim.review.visual_rendering import _write

    fps = checked["data"]["spec"]["playback"]["fps"]
    records = []
    with TemporaryDirectory(dir=root.parent) as folder:
        layout = _encode_frames(root, states(checked, packets), frame_pixels, fps, records, Path(folder))
        qa = _decode(root, checked, records, Path(folder), fps)
    _write(root / "plan.json", checked)
    _write(root / "frames.json", records)
    files = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in root.iterdir()}
    receipt = dict(
        schema="oel.visualization.movie.v1",
        renderer="scientific_playback",
        imageio_version=imageio.__version__,
        ffmpeg_version=imageio_ffmpeg.get_ffmpeg_version(),
        policy=POLICY.policy_id,
        plan_sha256=checked["sha256"],
        files=files,
        layout=layout,
        quality=qa,
        visual_review_required=True,
        replay=dict(
            module="sim.review.visualization",
            action="render",
            plan="plan.json",
            sha256=checked["sha256"],
            sources=checked["data"]["bindings"],
        ),
    )
    _write(root / "receipt.json", receipt)
    return receipt
