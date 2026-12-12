"""Evidence-bound 3-D atmospheric-pass film renderer.

This renderer consumes the portable ``aero_mission`` evidence product.  It is
kept separate from the review-store renderer because a mission run contains
attitude, force vectors and thermal-zone values that are not present in the
legacy review animation tables.  It never advances a trajectory or invents
telemetry.  Every displayed numerical value is interpolated from the supplied
sample history.

The spacecraft is an illustrative lifting body.  Its shape is presentation
geometry, while its vectors, attitude, temperature and orbital telemetry come
from the evidence product.
"""

from __future__ import annotations

import hashlib
import json
import math
import shutil
import subprocess
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any, Mapping

import numpy as np
from PIL import Image, ImageDraw, ImageFont

try:
    import imageio_ffmpeg
except ImportError:  # pragma: no cover - optional until rendering is requested
    imageio_ffmpeg = None

from sim.review.entry_earth import HORIZONTAL_FOV_DEG, earth_texture, orbital_background
from sim.utils.quaternion import quaternion_to_dcm_bn

SCHEMA_VERSION = "oel.atmospheric_pass.v1"
DEFAULT_FPS = 24
DEFAULT_DURATION_S = 60.0
W, H, SCENE_W = 1280, 720, 916

MINT = (105, 222, 210)
WHITE = (236, 243, 245)
STEEL = (137, 163, 180)
WARM = (252, 168, 107)
PLANE = (164, 186, 253)


@dataclass(frozen=True)
class EntryFilmResult:
    """Paths and immutable metadata written by :func:`render_entry_film`."""

    movie_path: Path
    contact_sheet_path: Path
    quality_path: Path
    frame_count: int
    fps: int
    duration_s: float
    evidence_sha256: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "movie_path": str(self.movie_path),
            "contact_sheet_path": str(self.contact_sheet_path),
            "quality_path": str(self.quality_path),
            "frame_count": self.frame_count,
            "fps": self.fps,
            "duration_s": self.duration_s,
            "evidence_sha256": self.evidence_sha256,
            "schema_version": SCHEMA_VERSION,
        }


def _unit(value: Any) -> np.ndarray:
    vector = np.asarray(value, dtype=float).reshape(3)
    norm = float(np.linalg.norm(vector))
    return vector / max(norm, 1.0e-12)


def _finite(value: Any, default: float = 0.0) -> float:
    try:
        value = float(value)
    except (TypeError, ValueError, OverflowError):
        return default
    return value if math.isfinite(value) else default


def _canonical_json(value: Any) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")


def _load_product(evidence: str | Path | Mapping[str, Any]) -> tuple[dict[str, Any], str]:
    if isinstance(evidence, Mapping):
        product = json.loads(json.dumps(evidence, allow_nan=False))
        encoded = _canonical_json(product)
    else:
        path = Path(evidence)
        encoded = path.read_bytes()
        product = json.loads(encoded)
    if not isinstance(product, dict) or not isinstance(product.get("samples"), list):
        raise ValueError("Atmospheric-pass evidence must contain a samples list.")
    samples = product["samples"]
    if len(samples) < 2:
        raise ValueError("Atmospheric-pass evidence needs at least two samples.")
    times = [_finite(row.get("time_s"), math.nan) for row in samples if isinstance(row, Mapping)]
    if len(times) != len(samples) or not np.all(np.isfinite(times)) or not np.all(np.diff(times) > 0.0):
        raise ValueError("Atmospheric-pass sample times must be finite and strictly increasing.")
    vectors = {
        "position_eci_km": 3,
        "velocity_eci_km_s": 3,
        "attitude_quat_bn": 4,
        "force_eci_n": 3,
        "lift_eci_n": 3,
        "drag_eci_n": 3,
    }
    zones = samples[0].get("temperatures_k")
    if not isinstance(zones, dict) or not zones:
        raise ValueError("Full thermal history required for the 3-D film.")
    for row in samples:
        if not isinstance(row.get("temperatures_k"), dict) or row["temperatures_k"].keys() != zones.keys():
            raise ValueError("Inconsistent temperature zones.")
        for key, size in vectors.items():
            v = np.asarray(row.get(key), dtype=float)
            if v.shape != (size,) or not np.isfinite(v).all():
                raise ValueError(f"Missing or invalid {key}")
        if abs(np.linalg.norm(row["attitude_quat_bn"]) - 1) > 1e-5:
            raise ValueError("Expected unit attitude quaternion.")
        for k in (
            "mass_kg",
            "altitude_km",
            "inclination_deg",
            "eccentricity",
            "heat_rate_w_m2",
            "delta_v_m_s",
            "pressure_pa",
            "load_g",
            "alpha_deg",
            "beta_deg",
            "bank_deg",
        ):
            if not math.isfinite(_finite(row.get(k), math.nan)):
                raise ValueError(f"Missing or invalid {k}")
        if not all(math.isfinite(_finite(t, math.nan)) for t in row["temperatures_k"].values()):
            raise ValueError("Non-finite temperature.")
    return product, hashlib.sha256(encoded).hexdigest()


def _sample_vectors(row: Mapping[str, Any], key: str, size: int = 3) -> np.ndarray:
    value = row.get(key, [0.0] * size)
    array = np.asarray(value, dtype=float).reshape(size)
    return np.where(np.isfinite(array), array, 0.0)


def _quaternion_lerp(a: np.ndarray, b: np.ndarray, fraction: float) -> np.ndarray:
    if float(np.dot(a, b)) < 0.0:
        b = -b
    result = (1.0 - fraction) * a + fraction * b
    return result / max(float(np.linalg.norm(result)), 1.0e-12)


def _interpolator(product: Mapping[str, Any]):
    rows = product["samples"]
    times = np.asarray([float(row["time_s"]) for row in rows], dtype=float)
    zone_names = sorted({str(zone) for row in rows for zone in (row.get("temperatures_k", {}) or {})})

    def value(time_s: float) -> dict[str, Any]:
        index = int(np.searchsorted(times, time_s, side="right") - 1)
        index = max(0, min(index, len(rows) - 2))
        left, right = rows[index], rows[index + 1]
        span = max(times[index + 1] - times[index], 1.0e-12)
        f = float(np.clip((time_s - times[index]) / span, 0.0, 1.0))

        def scalar(name: str, default: float = 0.0) -> float:
            return (1.0 - f) * _finite(left.get(name), default) + f * _finite(right.get(name), default)

        position = (1.0 - f) * _sample_vectors(left, "position_eci_km") + f * _sample_vectors(right, "position_eci_km")
        velocity = (1.0 - f) * _sample_vectors(left, "velocity_eci_km_s") + f * _sample_vectors(
            right, "velocity_eci_km_s"
        )
        q0 = _sample_vectors({"q": left.get("attitude_quat_bn", [1, 0, 0, 0])}, "q", 4)
        q1 = _sample_vectors({"q": right.get("attitude_quat_bn", [1, 0, 0, 0])}, "q", 4)
        zones = {
            zone: (1.0 - f) * _finite((left.get("temperatures_k", {}) or {}).get(zone), 300.0)
            + f * _finite((right.get("temperatures_k", {}) or {}).get(zone), 300.0)
            for zone in zone_names
        }
        result = {
            "time_s": float(time_s),
            "position_eci_km": position,
            "velocity_eci_km_s": velocity,
            "attitude_quat_bn": _quaternion_lerp(q0, q1, f),
            "mass_kg": scalar("mass_kg"),
            "altitude_km": scalar("altitude_km"),
            "inclination_deg": scalar("inclination_deg"),
            "eccentricity": scalar("eccentricity"),
            "alpha_deg": scalar("alpha_deg"),
            "beta_deg": scalar("beta_deg"),
            "bank_deg": scalar("bank_deg"),
            "pressure_pa": scalar("pressure_pa"),
            "load_g": scalar("load_g"),
            "heat_rate_w_m2": scalar("heat_rate_w_m2"),
            "delta_v_m_s": scalar("delta_v_m_s"),
            "lift_eci_n": (1.0 - f) * _sample_vectors(left, "lift_eci_n") + f * _sample_vectors(right, "lift_eci_n"),
            "drag_eci_n": (1.0 - f) * _sample_vectors(left, "drag_eci_n") + f * _sample_vectors(right, "drag_eci_n"),
            "force_eci_n": _sample_vectors(left if f < 1 else right, "force_eci_n"),
            "temperatures_k": zones,
            "phase": left.get("phase", "coast") if f < 1 else right.get("phase", "coast"),
        }
        return result

    return times, zone_names, value


def _time_map(times: np.ndarray, product: Mapping[str, Any], duration_s: float) -> tuple[np.ndarray, np.ndarray]:
    """Return physical key times and film key times, preserving mission events."""
    end = float(times[-1])
    start = float(times[0])
    # Preserve all delivered engine intervals including brief corrections.
    rows = product["samples"]
    on = [bool(np.linalg.norm(row["force_eci_n"]) > 1e-9) for row in rows]
    edges = [0, *(i for i in range(1, len(rows) - 1) if on[i] != on[i - 1]), len(rows) - 1]
    anchors = {float(times[i]) for i in edges}
    rollout = next((e["time_s"] for e in product.get("events", []) if e["phase"] == "rollout_command"), None)
    if rollout is not None and len(edges) == 10 and rows[0]["phase"] == "entry":
        _, first, turn, raise_start, raise_end, trim, trim_end, circ, verify, _ = times[edges]
        exit_time = next((e["time_s"] for e in product["events"] if e["phase"] == "recovery"), raise_start)
        keys = [
            start,
            first,
            turn,
            turn + 163,
            turn + 568,
            turn + 1468,
            rollout - 410,
            rollout,
            rollout + 80,
            exit_time,
            raise_start,
            min(raise_start + 35, (raise_start + raise_end) / 2),
            raise_end,
            trim,
            trim_end,
            circ,
            verify,
            end,
        ]
        if np.all(np.diff(keys) > 0):
            film = [0, 0.45, 3.1, 8, 12, 17, 22, 25, 29, 32, 38, 42, 43.5, 46, 46.6, 50, 55, 60]
            return np.array(keys), np.array(film) * duration_s / 60
    anchors.update(float(e["time_s"]) for e in product.get("events", []) if start < e["time_s"] < end)
    ordered = sorted(anchors)
    weights = np.sqrt(np.diff(ordered)) + 3
    pairs = list(zip(ordered, np.r_[0, np.cumsum(weights)] * duration_s / weights.sum()))
    compact: list[tuple[float, float]] = []
    for physical_time, film_time in pairs:
        physical_time = float(np.clip(physical_time, start, end))
        film_time = float(np.clip(film_time, 0.0, duration_s))
        if compact and physical_time <= compact[-1][0] + 1.0e-9:
            compact[-1] = (physical_time, max(compact[-1][1], film_time))
        else:
            compact.append((physical_time, film_time))
    if len(compact) < 2:
        raise ValueError("Atmospheric-pass evidence has no usable time span.")
    compact[-1] = (compact[-1][0], duration_s)
    return np.asarray([pair[0] for pair in compact]), np.asarray([pair[1] for pair in compact])


def _body_faces() -> list[tuple[np.ndarray, tuple[int, int, int], str]]:
    """Create an X-37-like generic lifting-body mesh in body coordinates."""
    faces: list[tuple[np.ndarray, tuple[int, int, int], str]] = []
    sections = [
        (-3.6, 0.66, 0.56),
        (-3.3, 0.87, 0.74),
        (-2.65, 0.99, 0.83),
        (-1.7, 1.02, 0.86),
        (-0.7, 1.02, 0.86),
        (0.5, 0.99, 0.84),
        (1.4, 0.91, 0.76),
        (2.1, 0.76, 0.62),
        (2.75, 0.53, 0.43),
        (3.22, 0.32, 0.28),
        (3.48, 0.12, 0.12),
        (3.54, 0.025, 0.04),
    ]
    angles = np.linspace(0.0, 2.0 * math.pi, 25)

    def profile(section: tuple[float, float, float], angle: float) -> list[float]:
        x, width, height = section
        return [x, width * math.cos(angle), height * math.sin(angle) * (0.68 if math.sin(angle) < 0 else 1.0)]

    for index, (left, right) in enumerate(zip(sections, sections[1:])):
        for side_index, (a, b) in enumerate(zip(angles[:-1], angles[1:])):
            color = (205, 209, 209) if math.sin((a + b) / 2.0) >= -0.02 and index < 8 else (50, 61, 70)
            zone = (
                "windward_tile"
                if math.sin((a + b) / 2.0) < -0.02
                else ("left_leading_edge" if side_index < 4 else "primary_structure")
            )
            faces.append(
                (
                    np.asarray([profile(left, a), profile(right, a), profile(right, b), profile(left, b)], dtype=float),
                    color,
                    zone,
                )
            )
    for side in (-1.0, 1.0):
        wing = [
            (1.20, side * 0.64, 0.01),
            (-1.7, side * 3.32, 0.10),
            (-2.42, side * 3.45, 0.12),
            (-2.76, side * 2.95, 0.1),
            (-2.8, side * 0.65, 0.02),
        ]
        faces.append(
            (np.asarray(wing, dtype=float), (160, 172, 178), "left_leading_edge" if side < 0 else "right_leading_edge")
        )
        faces.append(
            (
                np.asarray(
                    [wing[0], wing[1], wing[2], (-1.79, side * 3.05, 0.13), (0.71, side * 0.73, 0.055)], dtype=float
                ),
                (57, 66, 72),
                "leeward_tile",
            )
        )
        fin = [
            (-1.45, side * 0.63, 0.35),
            (-2.77, side * 1.39, 1.69),
            (-3.22, side * 1.47, 1.80),
            (-3.48, side * 1.35, 1.51),
            (-3.27, side * 0.65, 0.37),
        ]
        faces.append((np.asarray(fin, dtype=float), (170, 178, 180), "primary_structure"))
    faces.append(
        (
            np.asarray(
                [(-2.65, -0.025, 0.838), (0.61, -0.025, 0.856), (0.61, 0.025, 0.856), (-2.65, 0.025, 0.838)],
                dtype=float,
            ),
            (93, 105, 109),
            "avionics_bay",
        )
    )
    return faces


@lru_cache(maxsize=32)
def _font(size: int, style: str) -> ImageFont.FreeTypeFont:
    paths = {
        "regular": "/System/Library/Fonts/Avenir Next.ttc",
        "bold": "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
        "mono": "/System/Library/Fonts/Menlo.ttc",
    }
    try:
        return ImageFont.truetype(paths.get(style, paths["regular"]), size)
    except OSError:
        return ImageFont.load_default()


def _label(
    draw: ImageDraw.ImageDraw,
    x: float,
    y: float,
    value: str,
    size: int = 18,
    color: tuple[int, int, int] = WHITE,
    style: str = "regular",
    anchor: str | None = None,
) -> None:
    draw.text((x, y), value, font=_font(size, style), fill=color, anchor=anchor)


def _project_model(
    faces, look: np.ndarray, right: np.ndarray, up: np.ndarray, sun: np.ndarray, heat: Mapping[str, float]
) -> Image.Image:
    image = Image.new("RGBA", (520, 490), (0, 0, 0, 0))
    draw = ImageDraw.Draw(image)
    for vertices, color, zone in sorted(faces, key=lambda item: float(np.mean(item[0] @ look)), reverse=True):
        normal = _unit(np.cross(vertices[1] - vertices[0], vertices[2] - vertices[0]))
        if float(normal @ look) > 0.0:
            normal = -normal
        shade = 0.66 + 0.34 * max(0.0, float(normal @ sun))
        base = np.asarray(color, dtype=float) * shade
        temperature = _finite(heat.get(zone), 300.0)
        heat_fraction = np.clip((temperature - 450.0) / 1100.0, 0.0, 1.0)
        base = base * (1.0 - 0.48 * heat_fraction) + np.asarray((255.0, 96.0, 42.0)) * (0.48 * heat_fraction)
        points = [(260.0 + 59.0 * float(vertex @ right), 245.0 - 59.0 * float(vertex @ up)) for vertex in vertices]
        draw.polygon(points, fill=tuple(np.uint8(np.clip(base, 0, 255))) + (255,))
    return image.resize((520, 490), Image.Resampling.LANCZOS)


def _safe_logo(path: Path | None, max_size: tuple[int, int] = (150, 80)) -> Image.Image | None:
    if path is None:
        path = Path(__file__).resolve().parents[1] / "game" / "assets" / "oel-logo-cursive-satellites-transparent.png"
    if not path.is_file():
        return None
    logo = Image.open(path).convert("RGBA")
    alpha = logo.getchannel("A")
    box = alpha.getbbox()
    if box:
        logo = logo.crop(box)
    logo.thumbnail(max_size, Image.Resampling.LANCZOS)
    return logo


def _arrow(
    draw: ImageDraw.ImageDraw,
    start: tuple[float, float],
    vector: np.ndarray,
    color: tuple[int, int, int],
    scale: float,
    width: int = 3,
) -> None:
    vector = np.asarray(vector, dtype=float).reshape(2)
    magnitude = float(np.linalg.norm(vector))
    if magnitude <= 1.0e-12:
        return
    direction = vector / magnitude
    length = float(scale * magnitude)
    end = (start[0] + float(direction[0]) * length, start[1] + float(direction[1]) * length)
    draw.line((*start, *end), fill=color, width=width)
    angle = math.atan2(end[1] - start[1], end[0] - start[0])
    wing = 8.0
    points = [
        end,
        (end[0] - wing * math.cos(angle - 0.55), end[1] - wing * math.sin(angle - 0.55)),
        (end[0] - wing * math.cos(angle + 0.55), end[1] - wing * math.sin(angle + 0.55)),
    ]
    draw.polygon(points, fill=color)


def _render_frame(
    sample: Mapping[str, Any], faces, earth, logo, panel_bg, max_forces: tuple[float, float], title: str
) -> Image.Image:
    r = np.asarray(sample["position_eci_km"], dtype=float)
    v = np.asarray(sample["velocity_eci_km_s"], dtype=float)
    q = np.asarray(sample["attitude_quat_bn"], dtype=float)
    cbn = quaternion_to_dcm_bn(q / max(float(np.linalg.norm(q)), 1.0e-12))
    radial = _unit(r)
    forward = _unit(v - float(v @ radial) * radial)
    left = _unit(np.cross(radial, forward))
    local = np.column_stack((forward, left, radial))
    # Use the same local camera convention as the original atmospheric-pass
    # film.  The positive-forward component keeps the nose toward the camera
    # at the opening, while the slow azimuth slew follows the attitude turn.
    camera_mix = float(np.clip((_finite(sample.get("time_s")) - 630.0) / 870.0, 0.0, 1.0))
    smooth_mix = 0.5 - 0.5 * math.cos(math.pi * camera_mix)
    azimuth = math.radians(123.0 - 54.0 * smooth_mix)
    elevation = math.radians(21.0 + 3.8 * _finite(sample.get("altitude_km"), 500.0) / 500.0)
    eye_local = np.asarray(
        (math.cos(azimuth) * math.cos(elevation), math.sin(azimuth) * math.cos(elevation), math.sin(elevation))
    )
    eye_world = local @ eye_local
    look_world = -_unit(eye_world)
    right_world = _unit(np.cross(look_world, radial))
    up_world = _unit(np.cross(right_world, look_world))
    look_body = _unit(cbn @ look_world)
    right_body = _unit(cbn @ right_world)
    up_body = _unit(cbn @ up_world)
    base = orbital_background(
        earth, (SCENE_W, H), radial, look_world, right_world, up_world, sample["altitude_km"], sample["time_s"]
    ).convert("RGBA")
    craft = _project_model(
        faces, look_body, right_body, up_body, _unit(np.asarray((0.35, 0.55, 0.9))), sample.get("temperatures_k", {})
    )
    base.alpha_composite(craft, (203, 84))
    scene_draw = ImageDraw.Draw(base)
    center = np.asarray((463.0, 329.0))
    # Body +Z top point is the origin for lift, as required by the study.
    origin_body = np.asarray((-0.18, 0.0, 0.87))
    origin_world = cbn.T @ origin_body
    origin = (463.0 + 59.0 * float(origin_world @ right_world), 329.0 - 59.0 * float(origin_world @ up_world))
    for name, color, key, max_force in (
        ("LIFT", (109, 245, 223), "lift_eci_n", max_forces[0]),
        ("DRAG", (255, 195, 72), "drag_eci_n", max_forces[1]),
    ):
        vector = np.asarray(sample.get(key, [0.0, 0.0, 0.0]), dtype=float)
        if max_force > 0.0 and float(np.linalg.norm(vector)) > max(1.0e-6, 0.01 * max_force):
            direction = _unit(vector)
            arrow_length = 148.0 * math.sqrt(float(np.linalg.norm(vector)) / max_force)
            projected = np.asarray((float(direction @ right_world), -float(direction @ up_world)))
            _arrow(scene_draw, origin if name == "LIFT" else center, projected * arrow_length, color, 1.0, 3)
    thrust = np.asarray(sample.get("force_eci_n", [0.0, 0.0, 0.0]), dtype=float)
    if float(np.linalg.norm(thrust)) > 1.0e-9:
        nozzle_body = np.asarray((-3.65, 0.0, 0.055))
        nozzle_world = cbn.T @ nozzle_body
        nozzle = (463.0 + 59.0 * float(nozzle_world @ right_world), 329.0 - 59.0 * float(nozzle_world @ up_world))
        exhaust = -_unit(thrust)
        direction = np.asarray((float(exhaust @ right_world), -float(exhaust @ up_world)))
        length = 45.0 + 65.0 * min(1.0, float(np.linalg.norm(thrust)) / 800.0)
        end = (nozzle[0] + direction[0] * length, nozzle[1] + direction[1] * length)
        width = 2 + 11 * min(1.0, np.linalg.norm(thrust) / 800)
        across = width * np.array([-direction[1], direction[0]])
        scene_draw.polygon([tuple(nozzle + across), end, tuple(nozzle - across)], fill=(98, 180, 255))
        scene_draw.line((*nozzle, *end), fill=(165, 220, 255), width=4)
        scene_draw.line((*nozzle, end[0] - direction[0] * 8, end[1] - direction[1] * 8), fill=(255, 248, 210), width=2)
        scene_draw.ellipse((nozzle[0] - 5, nozzle[1] - 5, nozzle[0] + 5, nozzle[1] + 5), fill=(225, 248, 255))
    # Subtle lower vignette keeps labels readable without hiding the vehicle.
    overlay = Image.new("RGBA", (SCENE_W, H), (0, 0, 0, 0))
    overlay_draw = ImageDraw.Draw(overlay)
    overlay_draw.rectangle((0, 0, SCENE_W, 82), fill=(2, 8, 16, 90))
    overlay_draw.rectangle((0, 574, SCENE_W, H), fill=(2, 8, 16, 205))
    base = Image.alpha_composite(base.convert("RGBA"), overlay)
    draw = ImageDraw.Draw(base)
    _label(draw, 32, 23, "ORBITAL ENGINEERING LAB", 16, MINT, "bold")
    _label(draw, 31, 51, title, 32, WHITE, "bold")
    _label(draw, 33, 109, f"LIFT   {np.linalg.norm(sample['lift_eci_n']):.2f} N", 14, MINT, "bold")
    _label(draw, 33, 130, f"DRAG   {np.linalg.norm(sample['drag_eci_n']):.2f} N", 14, (255, 195, 72), "bold")
    _label(draw, 33, 152, "Projected length   148 px × √(force / peak)", 13, STEEL)
    if "comparison" in sample:
        _label(draw, 275, 606, "SAME PLANE CHANGE  /  DIRECT", 15, MINT, "bold")
        _label(draw, 275, 634, sample["comparison"], 20, WHITE, "bold")
        _label(draw, 275, 666, "Illustrative vehicle and thermal limits", 15, STEEL)
    time_s = _finite(sample.get("time_s"))
    minutes, seconds = divmod(round(time_s), 60)
    _label(draw, 33, 605, f"T + {minutes:02d}:{seconds:02d}", 17, MINT, "mono")
    phase = str(sample["phase"])
    phase_title = {"entry": "Lower orbit", "verify": "Orbit check", "raise": "Raise orbit"}.get(
        phase, phase.replace("_", " ").title()
    )
    if phase == "descent":
        if r @ v > 0:
            phase_title = "Climb out"
        elif sample["altitude_km"] <= 125:
            phase_title = "Banked pass"
    _label(draw, 33, 638, phase_title, 29, WHITE, "bold")
    # Plane inset uses the measured angular momentum. The line is intentionally
    # magnified and labeled so it cannot be mistaken for a geometric scale.
    inset = (684, 568, 892, 680)
    draw.rounded_rectangle(inset, radius=7, fill=(7, 21, 34, 225), outline=(48, 75, 93), width=1)
    _label(draw, 697, 578, "PLANE TILT  × 30", 12, MINT, "bold")
    cx, cy = 788, 632
    draw.ellipse((cx - 22, cy - 22, cx + 22, cy + 22), fill=(37, 64, 85), outline=(79, 106, 127), width=1)
    angle = math.radians(30 * _finite(sample.get("inclination_deg")))
    dx, dy = 79.0 * math.cos(angle), 79.0 * math.sin(angle)
    draw.line((cx - dx, cy + dy, cx + dx, cy - dy), fill=PLANE, width=2)
    _label(draw, 697, 656, f"Δ plane {_finite(sample.get('inclination_deg')):.3f}°", 12, WHITE, "mono")
    # Right-side telemetry panel.
    panel = panel_bg.copy()
    pdraw = ImageDraw.Draw(panel)
    _label(pdraw, 31, 25, "Pass telemetry", 27, WHITE, "bold")
    pdraw.line((31, 72, 333, 72), fill=(52, 75, 90), width=1)
    altitude = _finite(sample.get("altitude_km"), 0.0)
    inclination = _finite(sample.get("inclination_deg"), 0.0)
    ecc = _finite(sample.get("eccentricity"), 0.0)
    flux = _finite(sample.get("heat_rate_w_m2"), 0.0)
    temperatures = sample.get("temperatures_k", {}) or {}
    peak_temp = max((_finite(v, 300.0) for v in temperatures.values()), default=300.0)
    peak_zone = max(temperatures, key=lambda key: _finite(temperatures[key], 300.0), default="n/a")
    rows = [
        ("ALTITUDE", f"{altitude:,.2f} km", MINT),
        ("PLANE ROTATION", f"{inclination:.3f}°", PLANE),
        ("ECCENTRICITY", f"{ecc:.6f}", (151, 203, 247)),
        ("HEAT RATE", f"{flux / 1000.0:,.1f} kW/m²", WARM),
        ("HOTTEST ZONE", f"{peak_temp - 273.15:,.0f} °C", (244, 205, 133)),
        ("MASS", f"{_finite(sample.get('mass_kg')):,.2f} kg", WHITE),
    ]
    for index, (name, value, color) in enumerate(rows):
        y = 95 + index * 70
        _label(pdraw, 31, y, name, 12, STEEL, "bold")
        _label(pdraw, 31, y + 18, value, 24 if index != 4 else 21, color, "bold")
    _label(pdraw, 31, 518, f"THERMAL ZONE  {peak_zone.replace('_', ' ')}", 11, STEEL, "mono")
    _label(
        pdraw,
        31,
        543,
        f"α {_finite(sample.get('alpha_deg')):.1f}°   β {_finite(sample.get('beta_deg')):.1f}°",
        13,
        MINT,
        "mono",
    )
    _label(
        pdraw,
        31,
        570,
        f"BANK {_finite(sample.get('bank_deg')):.1f}°   q {_finite(sample.get('pressure_pa')):.1f} Pa",
        12,
        STEEL,
        "mono",
    )
    engine = float(np.linalg.norm(thrust)) > 1.0e-9
    _label(
        pdraw,
        31,
        604,
        f"ENGINE ON  {np.linalg.norm(thrust):.2f} N" if engine else "ENGINE OFF",
        15,
        (156, 225, 255) if engine else STEEL,
        "mono",
    )
    _label(pdraw, 31, 632, f"Δv {_finite(sample.get('delta_v_m_s')):,.1f} m/s", 14, WHITE, "mono")
    _label(pdraw, 31, 658, f"LOAD {_finite(sample.get('load_g')):.2f} g", 14, STEEL, "mono")
    full = Image.new("RGBA", (W, H), (8, 19, 30, 255))
    full.paste(base, (0, 0))
    full.paste(panel, (SCENE_W, 0))
    if logo is not None:
        # The logo belongs to the scene canvas. Keeping it left of the sidebar
        # avoids competing with the telemetry heading.
        full.alpha_composite(logo, (SCENE_W - logo.width - 24, 17))
    return full.convert("RGB")


def _write_contact_sheet(movie_path: Path, contact_path: Path, ffmpeg: str, frame_count: int, fps: int) -> None:
    indices = [int(f * (frame_count - 1)) for f in (0, 0.03, 0.11, 0.32, 0.43, 0.665, 0.77, 0.88, 1)]
    select = "+".join(f"eq(n\\,{int(index)})" for index in sorted(set(indices)))
    subprocess.run(
        [
            ffmpeg,
            "-v",
            "error",
            "-i",
            str(movie_path),
            "-vf",
            f"select={select},scale=448:252,tile=3x3",
            "-frames:v",
            "1",
            str(contact_path),
        ],
        check=True,
    )


def render_entry_film(
    evidence: str | Path | Mapping[str, Any],
    output_path: str | Path,
    *,
    fps: int = DEFAULT_FPS,
    duration_s: float = DEFAULT_DURATION_S,
    texture_path: str | Path | None = None,
    logo_path: str | Path | None = None,
    title: str = "3-D atmospheric steering",
    crf: int = 18,
    comparison: str | Path | None = None,
    expected_sha256: str | None = None,
    plan_id: str | None = None,
) -> EntryFilmResult:
    """Render a 60-second MP4, contact sheet and quality receipt.

    ``evidence`` may be the mapping returned by ``run_case`` or a JSON path.
    The time map preserves all engine transitions on the interval clock.
    """
    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe() if imageio_ffmpeg is not None else shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError("Rendering requires imageio-ffmpeg or an ffmpeg executable.")
    if int(fps) < 1 or int(fps) > 60 or not math.isfinite(float(duration_s)) or duration_s <= 0.0:
        raise ValueError("fps and duration_s must be positive and bounded.")
    product, evidence_sha256 = _load_product(evidence)
    if expected_sha256 is not None and evidence_sha256 != expected_sha256:
        raise ValueError("Evidence changed after planning.")
    times, _, sample_at = _interpolator(product)
    key_physical, key_film = _time_map(times, product, float(duration_s))
    frame_count = int(round(float(fps) * float(duration_s)))
    if not 2 <= frame_count <= 1800 or duration_s > 60:
        raise ValueError("Use 2–1800 frames over at most 60 seconds.")
    comparison_sha = None
    caption = None
    if comparison:
        raw = Path(comparison).read_bytes()
        comparison_sha = hashlib.sha256(raw).hexdigest()
        control = json.loads(raw)
        match = control["summary"]
        if (
            not match["feasible"]
            or control["config"]["mode"] != "direct"
            or control["config"]["mass_kg"] != product["config"]["mass_kg"]
            or abs(match["plane_change_deg"] - product["summary"]["plane_change_deg"]) > 0.01
        ):
            raise ValueError("Direct comparison must match the recovered plane and mass.")
        caption = f"{match['delta_v_m_s']:.1f} m/s   ·   {match['fuel_kg']:.2f} kg fuel"
    film_times = np.linspace(0.0, float(duration_s), frame_count)
    physical_times = np.interp(film_times, key_film, key_physical)
    if np.any(np.diff(key_film) < duration_s / (frame_count - 1)):
        raise ValueError("Insufficient frames to show every event.")
    faces = _body_faces()
    earth = earth_texture(Path(texture_path) if texture_path else None)
    logo = _safe_logo(Path(logo_path) if logo_path else None)
    panel_bg = Image.new("RGBA", (W - SCENE_W, H), (8, 19, 30, 255))
    all_lift = [float(np.linalg.norm(_sample_vectors(row, "lift_eci_n"))) for row in product["samples"]]
    all_drag = [float(np.linalg.norm(_sample_vectors(row, "drag_eci_n"))) for row in product["samples"]]
    max_forces = (max(all_lift, default=1.0), max(all_drag, default=1.0))
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    movie = output
    if movie.suffix.lower() != ".mp4":
        movie = movie.with_suffix(".mp4")
    command = [
        ffmpeg,
        "-v",
        "error",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{W}x{H}",
        "-r",
        str(int(fps)),
        "-i",
        "-",
        "-an",
        "-c:v",
        "libx264",
        "-threads",
        "3",
        "-preset",
        "veryfast",
        "-crf",
        str(int(crf)),
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(movie),
    ]
    with subprocess.Popen(command, stdin=subprocess.PIPE) as process:
        assert process.stdin is not None
        for time_s in physical_times:
            sample = sample_at(float(time_s))
            if caption and sample["phase"] == "verify":
                sample["comparison"] = caption
            process.stdin.write(_render_frame(sample, faces, earth, logo, panel_bg, max_forces, title).tobytes())
        process.stdin.close()
        if process.wait() != 0:
            raise RuntimeError("The MP4 encoder failed.")
    contact = movie.with_name(movie.stem + ".contact-sheet.png")
    _write_contact_sheet(movie, contact, ffmpeg, frame_count, int(fps))
    quality = movie.with_name(movie.stem + ".quality.json")
    texture_file = Path(texture_path) if texture_path else None
    texture_digest = (
        hashlib.sha256(texture_file.read_bytes()).hexdigest() if texture_file and texture_file.is_file() else None
    )
    receipt = {
        "schema_version": SCHEMA_VERSION,
        "renderer": "sim.review.entry_film",
        "comparison_sha256": comparison_sha,
        "animation_plan_id": plan_id,
        "title": title,
        "movie_sha256": hashlib.sha256(movie.read_bytes()).hexdigest(),
        "evidence_sha256": evidence_sha256,
        "frame_count": frame_count,
        "fps": int(fps),
        "duration_s": float(duration_s),
        "width": W,
        "height": H,
        "physical_start_s": float(physical_times[0]),
        "physical_end_s": float(physical_times[-1]),
        "time_map_physical_s": key_physical.tolist(),
        "time_map_film_s": key_film.tolist(),
        "earth_projection": "perspective_sphere",
        "scene_horizontal_fov_deg": HORIZONTAL_FOV_DEG,
        "earth_texture_path": str(texture_file) if texture_file else None,
        "earth_texture_sha256": texture_digest,
        "visual_qa_status": "pending_agent_review",
        "presentation_limits": "Illustrative mesh. Horizon follows altitude and camera orientation. Terrain registration, clouds and haze are illustrative. Telemetry and vectors are evidence-bound.",
    }
    quality.write_text(json.dumps(receipt, indent=2) + "\n")
    return EntryFilmResult(movie, contact, quality, frame_count, int(fps), float(duration_s), evidence_sha256)


__all__ = ["EntryFilmResult", "SCHEMA_VERSION", "render_entry_film"]
