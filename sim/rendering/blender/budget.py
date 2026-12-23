"""Resource estimates shared by Blender and the local movie finisher."""

import math
import shutil
from pathlib import Path

SIZES = {"720p": (1280, 720), "1080p": (1920, 1080), "4K": (3840, 2160)}


def movie_plan(
    count, fps, *, profile="1080p", passes=(), geometry_bytes=0, texture_bytes=0, startup_s=None, frame_times_s=None
):
    """Count every scheduled tick, including holds. Supply first, complex and last timings together."""
    if (
        type(count) is not int
        or type(fps) is not int
        or not 1 <= count <= 600
        or not 1 <= fps <= 60
        or count > 30 * fps
    ):
        raise ValueError("Review movies require integer fps, at most 600 frames and 30 seconds including holds")
    if profile not in SIZES or not set(passes) <= {"depth", "id"}:
        raise ValueError("Choose 720p, 1080p or 4K and optional depth and id passes")
    if any(type(v) is not int or v < 0 for v in (geometry_bytes, texture_bytes)):
        raise ValueError("Supply nonnegative byte counts")
    seconds = None
    if startup_s is not None or frame_times_s is not None:
        if (
            startup_s is None
            or frame_times_s is None
            or len(frame_times_s) != 3
            or not all(math.isfinite(t) and t >= 0 for t in (startup_s, *frame_times_s))
        ):
            raise ValueError("Measure startup and three representative frames")
        seconds = startup_s + count * sum(frame_times_s) / 3
    w, h = SIZES[profile]
    rgba = w * h * 4
    colors = count * rgba
    # Multilayer EXR includes float Combined in addition to each single-channel pass.
    disk = dict(
        geometry=geometry_bytes,
        textures=texture_bytes,
        color=colors,
        multilayer=colors * (4 + len(set(passes))) if passes else 0,
        composition=2 * colors,
        temporary=12 * rgba,
        encoding=3 * colors,
        retained_stills=colors,
        records=(count + 1) * (1 << 20),
    )
    return dict(
        profile=profile,
        size=[w, h],
        count=count,
        fps=fps,
        duration_s=count / fps,
        estimated_bytes=sum(disk.values()),
        breakdown_bytes=disk,
        estimated_render_s=seconds,
    )


def check_budget(folder, budget, needed):
    if type(budget) is not int or budget < needed:
        raise ValueError(f"Insufficient explicit disk budget for {needed} bytes")
    path = Path(folder).absolute()
    while not path.exists():
        path = path.parent
    if shutil.disk_usage(path).free < needed:
        raise OSError("Insufficient free space for review movie")


def used(folder):
    return sum(p.stat().st_size for p in folder.rglob("*") if p.is_file() and not p.is_symlink())
