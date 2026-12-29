"""Deterministically package the shared reader and scene helpers for Blender Python."""

from __future__ import annotations

from io import BytesIO
from pathlib import Path
from zipfile import ZipFile, ZipInfo

from sim.security.output_writes import write_output_bytes


def library_bytes() -> bytes:
    here = Path(__file__).parent
    common = here.parents[1] / "review" / "scene"
    files = {
        "earth_reference.py": (here.parents[1] / "earth_reference.py").read_bytes(),
        "__init__.py": b"from .earth_reference import EARTH_RADIUS_KM\nfrom .earth_context import load_earth_context\n"
        b"from .replay import load_replay\nfrom .engineering import EngineeringRig, nozzle\n"
        b"from .binary import load_binary\nfrom .capture import verify_projects\nfrom .budget import movie_plan\nfrom .native import Scene\nfrom .portable import load\n"
        b"from .assets import register_asset, twin_summary\nfrom .models import builtin_asset\n",
    }
    for name in (
        "live.py",
        "live_rig.py",
        "live_panel.py",
        "earth.py",
        "earth_material.py",
        "native.py",
        "engineering.py",
        "binary.py",
        "budget.py",
        "capture.py",
        "camera_geometry.py",
        "cameras.py",
        "projection.py",
        "overlay.py",
        "plates.py",
        "bake.py",
        "assets.py",
        "display.py",
        "glb.py",
        "models.py",
    ):
        files[name] = (here / name).read_bytes()
    for name in (
        "earth_context.py",
        "clock.py",
        "geometry.py",
        "timeline.py",
        "codec.py",
        "schema.py",
        "records.py",
        "portable.py",
        "replay.py",
    ):
        files[name] = (common / name).read_bytes()
    # Ship the same read-only wire client without importing the engine or worker.
    files["ril/__init__.py"] = b""
    for name in ("requests.py", "presentation.py", "contracts/__init__.py", "transports/__init__.py",
                 "transports/framing.py", "transports/loopback.py", "transports/polling.py"):
        files["ril/" + name] = (here.parents[1] / "ril" / name).read_bytes()
    buffer = BytesIO()
    with ZipFile(buffer, "w") as archive:
        for name, body in sorted(files.items()):
            info = ZipInfo("oel_blender/" + name)
            info.create_system = 3
            info.external_attr = 0o100644 << 16
            archive.writestr(info, body)
    return buffer.getvalue()


def build_library(destination: str | Path) -> Path:
    """Create an importable ZIP without installing anything in Blender."""
    path = Path(destination)
    if path.exists() or path.is_symlink():
        raise FileExistsError(path)
    return write_output_bytes(path, library_bytes())
