"""Independent closed GOPs and a full decode of the silent delivery."""

import hashlib
import re
import shutil
import subprocess
from fractions import Fraction
from pathlib import Path

from .plates import _digest


def encoder():
    import imageio_ffmpeg

    exe = Path(shutil.which(imageio_ffmpeg.get_ffmpeg_exe()) or imageio_ffmpeg.get_ffmpeg_exe()).resolve(strict=True)
    return str(exe), dict(
        ffmpeg=imageio_ffmpeg.get_ffmpeg_version(),
        binary_sha256=_digest(exe),
        code_sha256=_digest(Path(__file__)),
        codec="libx264",
        pixel_format="yuv420p",
        crf=16,
        bframes=0,
    )


def _run(exe, folder, *args):
    result = subprocess.run(
        [exe, "-nostdin", "-v", "error", "-xerror", *map(str, args)],
        cwd=folder,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
        timeout=300,
    )
    if result.returncode:
        raise RuntimeError("Encoding failed. " + result.stderr.decode(errors="replace")[-2000:])


def encode_chunk(exe, stills, start, count, fps, path):
    # One independent Annex B stream per checkpoint. No cross-chunk references or reordered timestamps.
    _run(
        exe,
        stills,
        "-framerate",
        fps,
        "-start_number",
        start,
        "-i",
        "%04d.png",
        "-frames:v",
        count,
        "-an",
        "-c:v",
        "libx264",
        "-threads",
        "4",
        "-pix_fmt",
        "yuv420p",
        "-crf",
        16,
        "-bf",
        0,
        "-f",
        "h264",
        path,
    )


def mux(exe, folder, chunks, fps):
    with (folder / "stream.h264").open("xb") as sink:
        for path in chunks:
            with path.open("rb") as source:
                shutil.copyfileobj(source, sink)
    _run(
        exe,
        folder,
        "-fflags",
        "+genpts",
        "-r",
        fps,
        "-f",
        "h264",
        "-i",
        "stream.h264",
        "-c:v",
        "copy",
        "-an",
        "-video_track_timescale",
        1000 * fps,
        "-movflags",
        "+faststart",
        "movie.mp4",
    )


def check_ticks(log, rows):
    match = re.search(r"config in time_base:\s*(\d+/\d+)", log)
    pts = [int(p) for p in re.findall(r"\bn:\s*\d+\s+pts:\s*(-?\d+)", log)]
    if not match or len(pts) != len(rows):
        raise ValueError("Missing decoded presentation timestamps")
    tick = Fraction(match[1])
    if tick <= 0 or tick > Fraction(1, rows[0]["fps"]) or any(a >= b for a, b in zip(pts, pts[1:])):
        raise ValueError("Invalid movie time base or ordering")
    errors = [abs(t * tick - Fraction(*r["pts"])) / tick for t, r in zip(pts, rows, strict=True)]
    if max(errors) > 1:
        raise ValueError("Presentation time drift exceeds one container tick")
    return dict(time_base=str(tick), pts=pts, max_error_ticks=float(max(errors)))


def decode(exe, folder, rows, size, selected):
    from PIL import Image, ImageChops, ImageStat

    w, h = size
    sheet = Image.new("RGB", (3 * 480, 270 * ((len(selected) + 2) // 3)))
    checks = []
    args = [
        exe,
        "-nostdin",
        "-hide_banner",
        "-nostats",
        "-xerror",
        "-copyts",
        "-i",
        "movie.mp4",
        "-vf",
        "showinfo",
        "-fps_mode",
        "passthrough",
        "-pix_fmt",
        "rgb24",
        "-f",
        "rawvideo",
        "pipe:1",
    ]
    with (
        (folder / "decode.log").open("xb") as log,
        subprocess.Popen(args, cwd=folder, stdout=subprocess.PIPE, stderr=log) as process,
    ):
        try:
            for i in range(len(rows)):
                raw = process.stdout.read(w * h * 3)
                if len(raw) != w * h * 3:
                    raise ValueError("Missing decoded frame")
                decoded = Image.frombytes("RGB", (w, h), raw)
                with Image.open(folder / "stills" / f"{i:04}.png") as im:
                    delta = ImageChops.difference(im.convert("RGB"), decoded)
                error = sum(ImageStat.Stat(delta).mean) / 3
                if error > 12:
                    raise ValueError(f"Excessive decoded RGB difference at frame {i}")
                checks.append(dict(rgb_sha256=hashlib.sha256(raw).hexdigest(), mean_absolute_error=error))
                if i in selected:
                    j = selected.index(i)
                    sheet.paste(decoded.resize((480, 270), Image.Resampling.LANCZOS), (480 * (j % 3), 270 * (j // 3)))
            if process.stdout.read(1) or process.wait(timeout=30):
                raise ValueError("Unexpected decode length or FFmpeg failure")
        finally:
            if process.poll() is None:
                process.kill()
    log = (folder / "decode.log").read_text(errors="replace")
    sizes = re.findall(r"\bs:(\d+x\d+)\s", log)
    if sizes != [f"{w}x{h}"] * len(rows) or "Audio:" in log:
        raise ValueError("Unexpected movie dimensions or audio stream")
    sheet.save(folder / "movie.contact-sheet.png")
    return dict(timing=check_ticks(log, rows), decoded=checks, contact_indices=selected)
