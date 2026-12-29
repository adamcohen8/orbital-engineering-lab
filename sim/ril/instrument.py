"""Owner-side, single-slot renderer input. Never uses interpolated view poses."""

from __future__ import annotations

import json
import math
import time
from dataclasses import asdict, dataclass
from hashlib import sha256
from pathlib import Path

import numpy as np

from .camera import _quaternion_to_dcm_bn
from .camera_input import CameraInput, Exposure
from .contracts import Error, names

VERSION = "oel.ril.instrument.v1"
LIMIT = 16384


def _encode(data):
    raw = json.dumps(data, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    if len(raw) > LIMIT:
        raise Error("camera_metadata_limit")
    return raw


def _vector(values, length):
    if (not isinstance(values, (tuple, list)) or len(values) != length or any(type(v) not in (float, int) or not math.isfinite(v) for v in values)):
        raise Error("invalid_camera_geometry")
    return tuple(map(float, values))


@dataclass(frozen=True, slots=True)
class Optics:
    """Pinhole at a fixed body offset. Pixels originate at the top-left corner."""

    focal_px: float = 400.0
    near_m: float = 0.01
    far_m: float = 500.0
    offset_m: tuple = (0.0, 0.0, 0.0)
    camera_from_body_wxyz: tuple = (1.0, 0.0, 0.0, 0.0)

    def __post_init__(self):
        _vector((self.focal_px, self.near_m, self.far_m), 3)
        q = _vector(self.camera_from_body_wxyz, 4)
        if not (self.focal_px > 0 and 0 < self.near_m < self.far_m and abs(math.hypot(*q) - 1) < 1e-8):
            raise Error("invalid_camera_geometry")
        object.__setattr__(self, "offset_m", _vector(self.offset_m, 3))
        object.__setattr__(self, "camera_from_body_wxyz", q)


@dataclass(frozen=True, slots=True)
class Ticket:
    exposure: Exposure
    binding: bytes

    @property
    def key(self):
        return sha256(_encode(asdict(self.exposure)) + self.binding).hexdigest()

    def request(self):
        exp = {k: str(v) for k, v in asdict(self.exposure).items()}
        return _encode(dict(json.loads(self.binding), **exp, key=self.key))


class Instrument:
    """Bind a target to an existing camera port. Only the owner can submit or replay."""

    def __init__(self, port: CameraInput, target: str, *, scene: str, optics=None):
        names((target,))
        names((scene,))
        if optics is None:
            optics = Optics()
        if not isinstance(optics, Optics):
            raise Error("invalid_camera_geometry")
        self.port, self.target, self.scene, self.optics = port, target, scene, optics

    def capture(self) -> Ticket:
        port = self.port
        exposure = port.capture()
        stream = port._owner._stream
        sample = stream.latest
        try:
            host, target = sample.poses[port._object_id], sample.poses[self.target]
        except KeyError:
            raise Error("camera_pose_unavailable") from None
        mount = _quaternion_to_dcm_bn(np.asarray(self.optics.camera_from_body_wxyz))
        body = _quaternion_to_dcm_bn(np.asarray(host[3:7]))
        obj = _quaternion_to_dcm_bn(np.asarray(target[3:7]))
        translation = mount @ (body @ (1000 * np.subtract(target[:3], host[:3])) - self.optics.offset_m)
        matrix = np.column_stack((mount @ body @ obj.T, translation))
        source = _encode(dict(host=host, target=target, seed=stream.identity["seed"],
                              config=stream.identity["config_sha256"]))
        return Ticket(exposure, _encode(dict(
            v=VERSION, scene=self.scene, target=self.target, encoding="rgb8", exposure_ns="0",
            width=port._size[0], height=port._size[1], axes="right-down-forward",
            matrix=matrix.ravel().tolist(), state_sha256=sha256(source).hexdigest(), **asdict(self.optics),
        )))

    def submit(self, ticket: Ticket, rgb: bytes):
        if ticket != self.capture():
            raise Error("stale_or_foreign_exposure")
        self.port.submit(ticket.exposure, rgb, _binding=ticket.binding)

    def replay(self, directory: Path):
        ticket = self.capture()
        self.port.replay(directory, _binding=ticket.binding)

    def render(self, link, *, timeout_s=2.0):
        ticket = self.capture()
        data = link.exchange(ticket, timeout_s=timeout_s)
        self.submit(ticket, data)
        return data


class Mailbox:
    """Local trusted renderer, one outstanding request. Discard the link on failure."""

    def __init__(self, directory: Path, *, provider: str, scene: str):
        names((provider,))
        names((scene,))
        self.directory = Path(directory).absolute()
        self.directory.mkdir(mode=0o700, exist_ok=False)
        self.provider, self.scene = provider, scene
        self._ready = self._pending = self._closed = False

    def _read(self, name, limit, deadline, process=None):
        path = self.directory / name
        while time.monotonic() < deadline:
            if process is not None and process.poll() is not None:
                raise Error("camera_provider_exited")
            if path.is_symlink():
                raise Error("invalid_camera_reply")
            if path.exists():
                if not path.is_file() or path.stat().st_size > limit:
                    raise Error("invalid_camera_reply")
                with path.open("rb") as stream:
                    raw = stream.read(limit + 1)
                path.unlink()
                if len(raw) > limit:
                    raise Error("invalid_camera_reply")
                if time.monotonic() >= deadline:
                    break
                return raw
            time.sleep(0.001)
        raise Error("camera_timeout")

    @staticmethod
    def _deadline(timeout):
        if type(timeout) not in (int, float) or not 0 < timeout <= 300:
            raise Error("invalid_camera_timeout")
        return time.monotonic() + timeout

    def negotiate(self, *, timeout_s=30.0, process=None):
        if self._ready or self._closed:
            raise Error("camera_unavailable")
        try:
            raw = self._read("hello", LIMIT, self._deadline(timeout_s), process)
            try:
                info = json.loads(raw)
            except (ValueError, RecursionError):
                raise Error("invalid_camera_capabilities") from None
            if (not isinstance(info, dict) or info.get("v") != VERSION or info.get("provider") != self.provider
                    or info.get("encoding") != "rgb8" or not isinstance(info.get("scenes"), list)
                    or self.scene not in info["scenes"] or type(info.get("max_pixels")) is not int
                    or not 0 < info["max_pixels"] <= 4096 * 2160):
                raise Error("incompatible_camera")
            self._limit = info["max_pixels"]
            self._process = process
            self._ready = True
            return info
        except BaseException:
            self.close()
            raise

    def exchange(self, ticket: Ticket, *, timeout_s=2.0):
        if not self._ready or self._pending or self._closed:
            raise Error("camera_unavailable")
        deadline = self._deadline(timeout_s)
        request = ticket.request()
        spec = json.loads(request)
        w, h = spec["width"], spec["height"]
        if (spec["scene"] != self.scene or spec["encoding"] != "rgb8" or spec["v"] != VERSION
                or type(w) is not int or type(h) is not int or min(w, h) < 1 or w * h > self._limit
                or (self.provider in ("godot", "unity") and max(w, h) > 2048)):
            raise Error("incompatible_camera")
        self._pending = True
        try:
            temp = self.directory / "request.tmp"
            with temp.open("xb") as stream:
                stream.write(request)
            temp.replace(self.directory / "request")
            size = w * h * 3
            reply = self._read("response", 128 + size, deadline, self._process)
            if len(reply) != 128 + size or (self.directory / "request").exists():
                raise Error("invalid_camera_reply")
            if reply[:64] != ticket.key.encode():
                raise Error("stale_or_foreign_exposure")
            rgb = reply[128:]
            if reply[64:128] != sha256(rgb).hexdigest().encode():
                raise Error("corrupt_camera_image")
            if time.monotonic() >= deadline:
                raise Error("camera_timeout")
            return rgb
        except BaseException:
            self.close()
            raise
        finally:
            self._pending = False

    def close(self):
        if not self._closed:
            self._closed = True
            (self.directory / "stop").touch(exist_ok=True)
