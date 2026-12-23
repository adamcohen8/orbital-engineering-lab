"""Private process boundary for the two fixed Blender smoke operations."""

from __future__ import annotations

import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

MAX_LOG = 32768
MAX_SCRATCH = 256 * 1024 * 1024


class BlenderError(RuntimeError):
    def __init__(self, code, message, *, log="", exit_code=None):
        super().__init__(message)
        self.code = code
        self.log = log
        self.exit_code = exit_code


def discover(executable=None):
    if executable is not None:
        candidates = [Path(executable).expanduser()]
    else:
        candidates = []
        if sys.platform == "darwin":
            candidates.append(Path("/Applications/Blender.app/Contents/MacOS/Blender"))
        elif os.name == "nt":
            candidates.append(
                Path(os.environ.get("ProgramFiles", r"C:\Program Files"))
                / "Blender Foundation"
                / "Blender 4.5"
                / "blender.exe"
            )
        else:
            candidates.extend([Path("/usr/bin/blender"), Path("/usr/local/bin/blender")])
        found = shutil.which("blender")
        if found:
            candidates.append(Path(found))
    for path in candidates:
        if path.is_absolute() and path.is_file() and os.access(path, os.X_OK):
            return path.resolve()
    return None


def executable_id(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _environment(root):
    env = {k: os.environ[k] for k in ("SYSTEMROOT", "WINDIR", "COMSPEC", "LANG", "LC_ALL") if k in os.environ}
    env.update(
        PATH=os.defpath,
        HOME=str(root),
        USERPROFILE=str(root),
        TEMP=str(root),
        TMP=str(root),
        TMPDIR=str(root),
        BLENDER_USER_CONFIG=str(root / "config"),
        BLENDER_USER_SCRIPTS=str(root / "scripts"),
        BLENDER_USER_EXTENSIONS=str(root / "extensions"),
        PYTHONNOUSERSITE="1",
        OMP_NUM_THREADS="2",
    )
    return env


def _budget(root):
    total = 0
    for item in root.rglob("*"):
        if item.is_symlink():
            raise BlenderError("invalid_output", "Unexpected link in worker scratch")
        if item.is_file():
            try:
                total += item.stat().st_size
            except FileNotFoundError:  # Blender can remove temporary files during a render.
                continue
            if total > MAX_SCRATCH:
                raise BlenderError("budget", "Blender scratch limit exceeded")
    return total


def _stop(child):
    if child.poll() is None:
        child.terminate()
        try:
            child.wait(timeout=2)
        except subprocess.TimeoutExpired:
            child.kill()
            child.wait()


def _drain(stream, tail):
    with stream:
        while block := stream.read(8192):
            tail.extend(block)
            del tail[:-MAX_LOG]


def _supervise(child, root, deadline, cancel):
    tail = bytearray()
    drain = threading.Thread(target=_drain, args=(child.stdout, tail), daemon=True)
    drain.start()
    failure = None
    try:
        while child.poll() is None:
            if cancel is not None and cancel.is_set():
                raise BlenderError("cancelled", "Blender check cancelled")
            if time.monotonic() >= deadline:
                raise BlenderError("timeout", "Blender check timed out")
            _budget(root)
            time.sleep(0.04)
    except BlenderError as error:
        failure = error
    finally:
        _stop(child)
        drain.join(timeout=2)
    log = tail.decode("utf-8", errors="replace")
    if failure is not None:
        failure.exit_code = child.returncode
        failure.log = log
        raise failure
    if child.returncode:
        raise BlenderError(
            "worker_exit", f"Blender exited with {child.returncode}", log=log, exit_code=child.returncode
        )
    return log


def invoke(exe, mode, root, deadline, cancel):
    if mode not in ("probe", "check"):
        raise ValueError("Unknown managed operation")
    if not math.isfinite(deadline) or time.monotonic() >= deadline:
        raise BlenderError("timeout", "No time remaining")
    if cancel is not None and cancel.is_set():
        raise BlenderError("cancelled", "Blender check cancelled")
    if shutil.disk_usage(root).free < MAX_SCRATCH:
        raise BlenderError("budget", "Insufficient space for a Blender check")
    entry = Path(__file__).with_name("worker.py").resolve()
    args = [
        str(exe),
        "-b",
        "-t",
        "2",
        "--factory-startup",
        "--disable-autoexec",
        "--python-exit-code",
        "1",
        "--python",
        str(entry),
        "--",
        mode,
        str(root),
    ]
    try:
        child = subprocess.Popen(
            args,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            cwd=root,
            env=_environment(root),
            shell=False,
        )
    except OSError as exc:
        raise BlenderError("startup", "Could not launch the configured Blender executable") from exc
    log = _supervise(child, root, deadline, cancel)
    used = _budget(root)
    response = root / "response.json"
    if not response.is_file() or response.stat().st_size > 65536:
        raise BlenderError("missing_response", "No bounded worker response", log=log, exit_code=0)
    try:
        data = json.loads(response.read_bytes())
        if not isinstance(data, dict):
            raise ValueError
    except (ValueError, RecursionError) as exc:
        raise BlenderError("invalid_response", "Malformed Blender response", log=log, exit_code=0) from exc
    return data, dict(
        exit_code=0,
        scratch_bytes=used,
        log_tail=log,
        progress=[s.removeprefix("OEL_PROGRESS ") for s in log.splitlines() if s.startswith("OEL_PROGRESS ")],
        warnings=[s for s in log.splitlines() if "warn" in s.lower()],
    )
