"""A bounded, local camera channel for the optical docking experiment."""

from __future__ import annotations

import base64
import io
import json
import subprocess
import time
import zlib
from contextlib import suppress
from dataclasses import asdict, dataclass
from hashlib import sha256
from pathlib import Path
from queue import Empty, Full, Queue
from threading import Thread

import numpy as np
from PIL import Image

from sim.flight_software.optical_docking import SENSOR
from sim.flight_software.optical_docking import TICK_NS as PERIOD_NS

VERSION = "oel.camera.v1"
MAX_PNG = 300_000
CALIBRATION = dict(
    sensor=SENSOR,
    provider="blender.cycles",
    focal_px=400,
    principal_px=[160, 120],
    size_px=[320, 240],
    format="PNG/RGB8",
    distortion="none",
    exposure_ns=0,
    tick_ns=PERIOD_NS,
    tolerance_ns=0,
    clock="simulation_ns",
    near_far_m=[0.01, 10.0],
    camera_from_body="identity",
    axes="right,down,forward",
    origin="top-left corner",
)
MARKS_M = np.array([[-0.065, 0.0, 0.0], [0.065, 0.0, 0.0], [0.02, 0.06, 0.0]])


def _quaternion_to_dcm_bn(quaternion: np.ndarray) -> np.ndarray:
    """Resolve authorized pose geometry through the native frame owner.

    Pixel decoding and feature extraction remain deliberately host-side.  The
    transform that binds a pose sample to the camera fixture is engine-owned.
    """

    from sim.flight_software.rust_game_frames import quaternion_to_dcm_bn

    return np.asarray(quaternion_to_dcm_bn(quaternion), dtype=float)


@dataclass(frozen=True)
class Capture:
    session: str
    generation: str
    tick: int
    sample_ns: int
    exposure_ns: int = 0

    def __post_init__(self):
        if (
            not self.session
            or not self.generation
            or type(self.tick) is not int
            or self.tick < 0
            or type(self.sample_ns) is not int
            or self.sample_ns != self.tick * PERIOD_NS
            or type(self.exposure_ns) is not int
            or self.exposure_ns != 0
        ):
            raise ValueError("Require instantaneous tick-aligned capture")

    @property
    def key(self):
        return sha256(json.dumps(asdict(self), sort_keys=True).encode()).hexdigest()


def fixture(view):
    """Owner only. Build a port-to-camera transform from the authorized pose sample."""
    tick = int(view["tick"])
    ns = view["time_s"] * 1e9
    if abs(ns - round(ns)) > 1e-4:
        raise ValueError("Sub-nanosecond timestamp")
    capture = Capture(view["session"], view["generation"], tick, round(ns))
    poses = {o["id"]: o["pose"] for o in view["objects"]}
    chaser, target = poses["chaser"], poses["target"]
    c, t = (_quaternion_to_dcm_bn(np.array(p["q_bn_wxyz"])) for p in (chaser, target))
    matrix = np.eye(4)
    matrix[:3, :3] = c @ t.T
    delta = np.subtract(target["position_eci_km"], chaser["position_eci_km"])
    matrix[:3, 3] = c @ (1000 * delta + 0.5 * t[2])
    return capture, matrix


def project(matrix):
    """Independent analytic evaluator. Never passed to image processing."""
    xyz = MARKS_M @ matrix[:3, :3].T + matrix[:3, 3]
    with np.errstate(divide="ignore", invalid="ignore"):
        return xyz[:, :2] * (400 / xyz[:, 2:]) + [160, 120]


def _verify_scanlines(png):
    # Pillow's verify checks chunk CRCs, but loading can stop as soon as
    # the last pixel is available, before the zlib trailer arrives.
    compressed = bytearray()
    offset = 8
    while offset + 12 <= len(png):
        size = int.from_bytes(png[offset:offset + 4], "big")
        kind = png[offset + 4:offset + 8]
        if kind == b"IEND":
            break
        if kind == b"IDAT":
            compressed.extend(png[offset + 8:offset + 8 + size])
        offset += size + 12
    # One filter byte per row, or per nonempty pass row for Adam7.
    rows = 240 if png[28] == 0 else 3 * 30 + 2 * 60 + 2 * 120
    expected = 320 * 240 * 3 + rows
    stream = zlib.decompressobj()
    try:
        data = stream.decompress(compressed, expected + 1)
    except zlib.error as exc:
        raise ValueError("Invalid PNG compressed stream") from exc
    if not stream.eof or len(data) != expected:
        raise ValueError("Invalid PNG scanlines")


def decode(png):
    if type(png) is not bytes or len(png) > MAX_PNG:
        raise ValueError("Invalid buffer")
    # Pillow exposes 16-bit truecolor as RGB too and can load a partial PNG.
    # Require RGB8 in IHDR and a complete IEND before checking the chunk CRCs.
    if png[24:26] != b"\x08\x02" or not png.endswith(b"\0\0\0\0IEND\xaeB\x60\x82"):
        raise ValueError("Invalid RGB8 frame")
    with Image.open(io.BytesIO(png), formats=["PNG"]) as image:
        if image.mode != "RGB" or image.size != (320, 240) or image.is_animated:
            raise ValueError("Invalid RGB8 frame")
        image.verify()
    _verify_scanlines(png)
    with Image.open(io.BytesIO(png), formats=["PNG"]) as image:
        return np.array(image)


def features(rgb):
    """Extract isolated, fully visible color centroids in corner-origin pixels."""
    centers = []
    for channel in np.moveaxis(rgb, -1, 0):
        y, x = np.nonzero(channel)
        if (
            not 60 <= len(x) <= 500
            or x.min() == 0
            or x.max() == 319
            or y.min() == 0
            or y.max() == 239
            or np.ptp(x) > 24
            or np.ptp(y) > 24
        ):
            return None
        centers.append(np.average([x + 0.5, y + 0.5], weights=channel[y, x], axis=1))
    return np.array(centers)


def locate(centers, *, cx=160.0):
    """Frontal, known-scale target. Recover the port center in camera metres."""
    if centers is None:
        return None
    left, right, blue = centers
    u, v = (left + right) / 2
    width = right[0] - left[0]
    if (
        not 65 < width < 120
        or abs(right[1] - left[1]) > 2
        or np.linalg.norm(blue - [u, v] - width / 0.13 * np.array([0.02, -0.06])) > 2
    ):
        return None
    return np.array([u - cx, v - 120.0, 400.0]) * (0.13 / width)


def validate(capture, reply):
    """Return status and owned RGB copy. The PNG is released with the reply."""
    if reply is None:
        return "missing", None
    if not isinstance(reply, dict):
        return "corrupt", None
    if reply.get("sensor") != SENSOR:
        return "wrong_camera", None
    if (reply.get("key") != capture.key or type(reply.get("sample_ns")) is not int
            or reply["sample_ns"] != capture.sample_ns):
        return "stale", None
    try:
        if (
            reply["version"] != VERSION
            or len(reply["png"]) > MAX_PNG * 4 // 3
            or any(type(reply[k]) is not int or reply[k] < 0 for k in ("render_ns", "readback_ns"))
        ):
            raise ValueError
        png = base64.b64decode(reply["png"], validate=True)
        if sha256(png).hexdigest() != reply["digest"]:
            raise ValueError
        return "valid", decode(png)
    except (KeyError, OSError, SyntaxError, TypeError, ValueError, Image.DecompressionBombError):
        return "corrupt", None


class BlenderCamera:
    """Single in-flight request. An expired read occupies its slot until drained."""

    def __init__(self, executable):
        from examples.ril import camera_worker

        script = Path(camera_worker.__file__)
        self.process = subprocess.Popen(
            [
                str(Path(executable).resolve(strict=True)),
                "--background",
                "--factory-startup",
                "--disable-autoexec",
                "--python-exit-code",
                "1",
                "--python",
                str(script),
            ],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
        )
        self.inbox = Queue(maxsize=2)
        self.pending = None
        self.previous = None
        self.last_reply = None
        self.reader = Thread(target=self._read, daemon=True)
        self.reader.start()
        try:
            hello = self.inbox.get(timeout=45)[1]
            if (
                not isinstance(hello, dict)
                or hello.get("version") != VERSION
                or not hello.get("blender")
                or not hello.get("build")
            ):
                raise RuntimeError("Blender camera startup failed")
            self.identity = dict(
                **hello,
                scene_sha256=sha256(script.read_bytes()).hexdigest(),
                calibration_sha256=sha256(json.dumps(CALIBRATION, sort_keys=True).encode()).hexdigest(),
            )
        except BaseException:
            self.close()
            raise

    def _read(self):
        try:
            while line := self.process.stdout.readline(410000):
                if line.startswith(b"OELCAM "):
                    try:
                        data = json.loads(line[7:])
                    except (ValueError, UnicodeError):
                        data = False  # malformed frame, distinct from end-of-stream
                    self.inbox.put_nowait((time.monotonic_ns(), data))
        except Full:
            # A misbehaving worker may never build a backlog.
            self.process.kill()
        finally:
            with suppress(Full):
                self.inbox.put_nowait((time.monotonic_ns(), None))

    def close(self):
        with suppress(BrokenPipeError):
            self.process.stdin.close()
        try:
            self.process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            self.process.kill()
            self.process.wait()
        self.reader.join(timeout=2)
        self.process.stdout.close()

    def request(self, capture, matrix, *, occluded=False, deadline_ns=None):
        if self.pending:
            if capture == self.pending:
                return "duplicate"
            if not self.expired or self.inbox.empty():
                return "busy"
            self.inbox.get_nowait()
            self.pending = None
        if self.previous and (capture.session, capture.generation) == (self.previous.session, self.previous.generation):
            if capture.tick <= self.previous.tick:
                return "duplicate" if capture.tick == self.previous.tick else "stale"
        if matrix.shape != (4, 4) or not np.isfinite(matrix).all():
            raise ValueError("Expected finite fixture transform")
        if not self.inbox.empty():
            _, unexpected = self.inbox.get_nowait()
            return "duplicate" if unexpected else "missing"
        data = dict(
            version=VERSION,
            key=capture.key,
            sample_ns=capture.sample_ns,
            sensor=SENSOR,
            matrix=matrix.tolist(),
            occluded=occluded,
        )
        self.started = time.monotonic_ns()
        if deadline_ns is not None and self.started >= deadline_ns:
            return "late"
        try:
            self.process.stdin.write(json.dumps(data).encode() + b"\n")
            self.process.stdin.flush()
        except BrokenPipeError:
            return "missing"
        self.expired = False
        self.deadline = deadline_ns
        self.pending = self.previous = capture
        return "pending"

    def receive(self):
        if not self.pending or self.expired:
            raise RuntimeError("No outstanding exposure")
        wait = 30.0 if self.deadline is None else max(0.0, (self.deadline - time.monotonic_ns()) / 1e9)
        try:
            arrived, reply = self.inbox.get(timeout=wait)
        except Empty:
            self.expired = True
            return ("missing" if self.deadline is None else "late"), None, {}
        capture, self.pending = self.pending, None
        timing = dict(request_to_reply_ns=arrived - self.started)
        if self.deadline is not None and arrived > self.deadline:
            return "late", None, timing
        start = time.monotonic_ns()
        if isinstance(reply, dict) and self.last_reply and reply.get("key") == self.last_reply:
            return "duplicate", None, timing
        status, rgb = validate(capture, reply)
        timing["decode_ns"] = time.monotonic_ns() - start
        if status == "valid":
            self.last_reply = capture.key
            timing.update(render_ns=reply["render_ns"], readback_ns=reply["readback_ns"])
        return status, rgb, timing
