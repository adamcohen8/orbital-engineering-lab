"""Opt-in Blender readiness and a bounded single-sample CPU marker check."""

from __future__ import annotations

import hashlib
import json
import math
import shutil
import tempfile
import time
from pathlib import Path

from sim.review.scene import load_bundle
from sim.review.scene.codec import _encode
from sim.review.scene.geometry import local_m
from sim.security.output_writes import (
    current_output_writer,
    secure_write_primitives_available,
    staged_output,
    write_output_bytes,
)

from .package import library_bytes
from .process import MAX_SCRATCH, BlenderError, discover, executable_id, invoke

SUPPORTED_VERSION = (4, 5, 18)
SUPPORTED_BUILD = "4b433dc91dcc"


def _deadline(timeout_s):
    if type(timeout_s) not in (float, int) or not 0 < timeout_s <= 300:
        raise ValueError("Use a timeout in (0, 300] seconds")
    return time.monotonic() + timeout_s


def _probe(executable, deadline, cancel):
    path = discover(executable)
    status = dict(
        installed=path is not None, compatible=False, device_available=False, smoke_tested=False, qualified=False
    )
    if path is None:
        return dict(status, reason="missing_executable")
    binary = executable_id(path)
    with tempfile.TemporaryDirectory(prefix="oel-probe-") as tmp:
        folder = Path(tmp).resolve()
        caps, process = invoke(path, "probe", folder, deadline, cancel)
        space = shutil.disk_usage(folder).free
    if (
        not isinstance(caps.get("version"), list)
        or len(caps["version"]) != 3
        or not all(type(x) is int for x in caps["version"])
        or not isinstance(caps.get("build"), str)
        or caps.get("background") is not True
        or type(caps.get("ffmpeg")) is not bool
        or type(caps.get("gltf")) is not bool
        or not all(
            isinstance(caps.get(k), list) and all(isinstance(x, str) for x in caps[k])
            for k in ("engines", "gpu_devices")
        )
    ):
        raise BlenderError("invalid_response", "Incomplete runtime probe")
    status.update(
        executable=str(path),
        executable_sha256=binary,
        runtime=caps,
        probe_process=process,
        compatible=tuple(caps["version"]) == SUPPORTED_VERSION and caps["build"] == SUPPORTED_BUILD,
        device_available="CYCLES" in caps["engines"],
        writable_bytes=space,
        scratch_limit_bytes=MAX_SCRATCH,
    )
    return status


def probe(executable=None, *, timeout_s=30, cancel=None):
    """Run the fixed capability probe on a trusted local Blender installation."""
    return _probe(executable, _deadline(timeout_s), cancel)


def _policy(status, device, allow_cpu_fallback, require_gltf):
    if not status["installed"]:
        raise BlenderError("missing_executable", "Supply an absolute path to a trusted Blender executable")
    if not status["compatible"]:
        raise BlenderError(
            "incompatible_build", f"Tested profile requires Blender {SUPPORTED_VERSION} build {SUPPORTED_BUILD}"
        )
    if require_gltf and not status["runtime"]["gltf"]:
        raise BlenderError("missing_importer", "The glTF importer is unavailable")
    if not status["device_available"]:
        raise BlenderError("no_cycles", "CPU Cycles unavailable")
    if device == "GPU":
        why = "GPU unavailable" if not status["runtime"]["gpu_devices"] else "GPU checks are not qualified"
        if not allow_cpu_fallback:
            raise BlenderError("gpu_unavailable", why + ". Explicit CPU fallback required")
        return why + ". Using two CPU threads, which may increase render time"
    return None


def _verify(root, report, selection, sample, digest, caps):
    from PIL import Image

    if (
        any(report.get(k) != caps[k] for k in ("version", "build", "background"))
        or report.get("sha256") != digest
        or report.get("device") != "CPU"
        or type(report.get("sample_index")) is not int
        or type(report.get("time_s")) not in (int, float)
        or report.get("sample_index") != sample.sample_index
        or report.get("time_s") != sample.time_s
    ):
        raise BlenderError("identity", "Worker disagrees with selected runtime, sample or evidence")
    positions = report.get("positions_m")
    matrix = report.get("camera_matrix")

    def vec(v, n):
        return isinstance(v, list) and len(v) == n and all(type(x) in (int, float) and math.isfinite(x) for x in v)

    if (
        not isinstance(positions, dict)
        or set(positions) != set(selection.objects)
        or not all(vec(p, 3) for p in positions.values())
        or not isinstance(matrix, list)
        or len(matrix) != 4
        or not all(vec(row, 4) for row in matrix)
    ):
        raise BlenderError("transforms", "Invalid evaluated transforms")
    error = 0.0
    for state in sample.states:
        expected = local_m(state.position_km, sample.states[0].position_km)
        error = max(error, math.dist(expected, positions[state.object_id]))
    if not math.isfinite(error) or error > 0.001:
        raise BlenderError("precision", "Evaluated position error exceeds one millimetre")
    path = root / "markers.png"
    if path.is_symlink() or not path.is_file() or path.stat().st_size > 2_000_000:
        raise BlenderError("missing_image", "Missing or oversized render")
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != report.get("image_sha256"):
        raise BlenderError("image_digest", "Image digest mismatch")
    try:
        with Image.open(path, formats=["PNG"]) as im:
            if im.size != (640, 360):
                raise ValueError("Unexpected size")
            im.load()
            low, high = im.convert("L").getextrema()
            if high - low < 20:
                raise ValueError("Blank image")
    except (ValueError, OSError) as exc:
        raise BlenderError("invalid_image", "Could not validate rendered PNG") from exc
    return error, raw


def _publish(path, image, result):
    files = {"markers.png": image, "check.json": json.dumps(result, indent=2, allow_nan=False).encode()}
    if current_output_writer() is None and secure_write_primitives_available():
        with staged_output(path, approved_roots=[path.parent]) as tx:
            for name, data in files.items():
                tx.staging.write_bytes(name, data)
    else:
        if current_output_writer() is None:
            path.mkdir(exist_ok=False)
        for name, data in files.items():
            write_output_bytes(path / name, data)


def check(
    bundle,
    output,
    *,
    expected_sha256,
    sample_index,
    executable=None,
    timeout_s=60,
    cancel=None,
    device="CPU",
    allow_cpu_fallback=False,
    require_gltf=False,
):
    """Verify one sample and publish only the checked PNG and JSON receipt.

    The configured executable is trusted. No arbitrary scripts or script arguments
    can be selected through the evidence or request.
    """
    deadline = _deadline(timeout_s)
    if (
        not isinstance(expected_sha256, str)
        or device not in ("CPU", "GPU")
        or any(type(v) is not bool for v in (allow_cpu_fallback, require_gltf))
    ):
        raise ValueError("Invalid marker check arguments")
    if Path(output).is_symlink():
        raise ValueError("Choose a fresh destination")
    path = Path(output).resolve()
    if path.exists() or not path.parent.is_dir() or path.is_relative_to(Path(bundle).resolve()):
        raise ValueError("Choose a fresh destination outside the source under an existing directory")
    selection = load_bundle(bundle, expected_sha256=expected_sha256)
    sample = selection.at(sample_index)
    status = _probe(executable, deadline, cancel)
    fallback = _policy(status, device, allow_cpu_fallback, require_gltf)
    exe = Path(status["executable"])
    with tempfile.TemporaryDirectory(prefix="oel-check-") as tmp:
        root = Path(tmp).resolve()
        inputs = root / "input"
        inputs.mkdir()
        for name, data in _encode(selection).items():
            (inputs / name).write_bytes(data)
        archive = library_bytes()
        (root / "oel_blender.zip").write_bytes(archive)
        (root / "request.json").write_text(json.dumps(dict(sha256=expected_sha256, sample_index=sample_index)))
        if executable_id(exe) != status["executable_sha256"]:
            raise BlenderError("executable_changed", "Blender changed since discovery")
        report, process = invoke(exe, "check", root, deadline, cancel)
        error, image = _verify(root, report, selection, sample, expected_sha256, status["runtime"])
    load_bundle(bundle, expected_sha256=expected_sha256)
    if cancel is not None and cancel.is_set():
        raise BlenderError("cancelled", "Cancelled before publication")
    if time.monotonic() >= deadline:
        raise BlenderError("timeout", "Budget expired before publication")
    status.update(
        smoke_tested=True,
        worker=report,
        process=process,
        requested_device=device,
        fallback=fallback,
        max_position_error_m=error,
        library_sha256=hashlib.sha256(archive).hexdigest(),
    )
    _publish(path, image, status)
    return status
