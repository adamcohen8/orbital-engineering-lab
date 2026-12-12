"""Perspective Earth backdrop for the atmospheric-pass camera."""

from __future__ import annotations

import math
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from sim.dynamics.orbit.environment import EARTH_RADIUS_KM

# Horizontal field across the scene only, excluding the telemetry column.
HORIZONTAL_FOV_DEG = 68.0
OPTICAL_CENTER = (463.0, 329.0)


def earth_texture(path: Path | None) -> np.ndarray:
    """Prepare an equirectangular map with a fixed illustrative cloud layer."""
    if path is None:
        image = Image.new("RGB", (4096, 2048), (8, 56, 105))
    else:
        with Image.open(path) as source:
            source.thumbnail((5400, 2700), Image.Resampling.LANCZOS)
            image = source.convert("RGB")
    # Multi-scale noise stays fixed to the rotating surface throughout the pass.
    rng = np.random.default_rng(127)
    width, height = image.size
    field = np.zeros((height, width), dtype=np.float32)
    for i in range(8):
        grid = rng.standard_normal((23 << i, 32 << i), dtype=np.float32)
        grid[:, -1] = grid[:, 0]
        layer = Image.fromarray(grid).resize(image.size, Image.Resampling.BICUBIC)
        field += np.asarray(layer) * (0.86**i)
    opacity = np.clip((field - 0.24) * 0.28, 0, 0.86)
    sky = Image.new("RGB", image.size, (214, 228, 245))
    image.paste(sky, mask=Image.fromarray((opacity * 255).astype(np.uint8)))
    return np.asarray(image)


@lru_cache(maxsize=2)
def _camera_grid(size: tuple[int, int]):
    width, height = size
    focal = width * 0.5 / math.tan(math.radians(HORIZONTAL_FOV_DEG / 2))
    # Two-pixel sampling with reconstruction keeps texture shimmer low.
    x = (np.arange(1, width, 2, dtype=np.float32)[None, :] - OPTICAL_CENTER[0]) / focal
    y = (OPTICAL_CENTER[1] - np.arange(1, height, 2, dtype=np.float32)[:, None]) / focal
    stars = Image.new("RGB", (x.size, y.size), (4, 10, 21))
    draw = ImageDraw.Draw(stars)
    rng = np.random.default_rng(43)
    for _ in range(70):
        value = int(rng.uniform(40, 112))
        draw.point((int(rng.uniform(0, x.size)), int(rng.uniform(0, y.size))), (value, value, value + 10))
    return x, y, 1 + x * x + y * y, np.asarray(stars)


def _intersection(distance, inward, norm2):
    """Nearest positive intersection with Earth and signed tangent clearance in km."""
    impact2 = distance**2 * np.maximum(0, 1 - inward**2 / norm2)
    clearance = np.sqrt(impact2) - EARTH_RADIUS_KM
    clearance = np.where(inward > 0, clearance, distance - EARTH_RADIUS_KM)
    # Rationalized near root avoids cancellation at low altitude.
    length = (distance**2 - EARTH_RADIUS_KM**2) / np.maximum(
        distance * inward + np.sqrt(norm2 * np.maximum(0, EARTH_RADIUS_KM**2 - impact2)), 1e-8
    )
    return length, clearance


def orbital_background(texture, size, radial, look, right, up, altitude_km, t):
    """Trace camera rays from spacecraft altitude against a spherical Earth."""
    x, y, norm2, stars = _camera_grid(size)
    distance = EARTH_RADIUS_KM + float(altitude_km)
    inward = -(float(look @ radial) + y * float(up @ radial) + x * float(right @ radial))
    length, clearance = _intersection(distance, inward, norm2)
    visible = clearance <= 0

    # Use the same inertial camera axes as the spacecraft and force vectors.
    # The map's initial prime meridian is illustrative. No epoch is required.
    def component(k):
        ray = float(look[k]) + x * float(right[k]) + y * float(up[k])
        return float(radial[k]) * distance + length[visible] * ray[visible]

    lon = np.arctan2(component(1), component(0)) - 7.29211514670698e-5 * t
    lat = np.arcsin(np.clip(component(2) / EARTH_RADIUS_KM, -1, 1))
    h, w = texture.shape[:2]
    u = (0.5 + lon / (2 * np.pi)) * w
    v = np.clip((0.5 - lat / np.pi) * h, 0, h - 1)
    # Periodic longitude and bilinear filtering avoid a seam at the date line.
    ix, iy = np.floor(u).astype(np.int32), v.astype(np.int32)
    dx, dy = (u - ix.astype(np.float32))[:, None], (v - iy.astype(np.float32))[:, None]
    x0, x1, y1 = ix % w, (ix + 1) % w, np.minimum(iy + 1, h - 1)
    surface = (1 - dy) * ((1 - dx) * texture[iy, x0] + dx * texture[iy, x1]) + dy * (
        (1 - dx) * texture[y1, x0] + dx * texture[y1, x1]
    )
    # Haze and limb lighting are presentation effects, separate from the
    # simulated atmospheric density and heating.
    rgb = stars.astype(np.float32)
    surface = surface * 0.85 + np.array([6, 35, 72], np.float32)
    rgb[visible] = surface
    # Continuous transition from thin air above the tangent to ground haze.
    haze = np.exp(np.minimum(clearance / 90, -clearance / 14))
    rgb += (np.array([65, 136, 202], np.float32) - rgb) * haze[..., None]
    glow = np.exp(-np.square(clearance / 9))
    rgb += glow[..., None] * np.array([69, 77, 65], np.float32)
    return Image.fromarray(np.clip(rgb, 0, 255).astype(np.uint8)).resize(size, Image.Resampling.BILINEAR)
