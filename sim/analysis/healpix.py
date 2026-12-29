"""Dependency-free HEALPix NESTED centers on the WGS84 authalic sphere.

The indexing equations follow the published HEALPix NESTED ``pix2loc``
definition. OEL maps the equal-area sphere to WGS84 with Snyder's authalic
latitude transform; physical coverage geometry continues to use the WGS84
ellipsoid.
"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
from threading import RLock

import numpy as np

from sim.utils.geodesy import WGS84_A_KM, WGS84_B_KM, WGS84_E2

HEALPIX_GRID_ID = "healpix_nest_wgs84_authalic_v1"
WGS84_AUTHALIC_INVERSE_TOLERANCE_RAD = 1.0e-13

_WGS84_E = float(np.sqrt(WGS84_E2))
_HALF_PI = 0.5 * np.pi
_AUTHALIC_POLE_SWITCH_COLATITUDE_RAD = 1.0e-1
_JRLL = np.array([2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4], dtype=np.int64)
_JPLL = np.array([1, 3, 5, 7, 0, 2, 4, 6, 1, 3, 5, 7], dtype=np.int64)
_CENTER_CACHE_MAX_BYTES = 128 * 1024 * 1024
_CENTER_CACHE_MAX_ENTRIES = 256
_CENTER_CACHE_ENTRY_OVERHEAD_BYTES = 512
_CENTER_CACHE: OrderedDict[tuple[int, tuple[int, ...]], tuple[HealpixWGS84Centers, int]] = OrderedDict()
_CENTER_CACHE_BYTES = 0
_CENTER_CACHE_LOCK = RLock()


def _authalic_q(geodetic_latitude_rad: np.ndarray) -> np.ndarray:
    phi = np.asarray(geodetic_latitude_rad, dtype=float)
    sin_phi = np.sin(phi)
    e_sin_phi = _WGS84_E * sin_phi
    denominator = 1.0 - WGS84_E2 * sin_phi * sin_phi
    logarithm = np.log((1.0 - e_sin_phi) / (1.0 + e_sin_phi))
    return (1.0 - WGS84_E2) * (
        sin_phi / denominator - logarithm / (2.0 * _WGS84_E)
    )


def _authalic_q_pole_deficit(colatitude_rad: np.ndarray) -> np.ndarray:
    """Return ``q_p - q(pi/2 - colatitude)`` without pole cancellation."""

    theta = np.asarray(colatitude_rad, dtype=float)
    # d = 1 - cos(theta) evaluated through a half-angle identity remains
    # representable for the first high-order HEALPix polar rings.
    deficit = 2.0 * np.sin(0.5 * theta) ** 2
    cosine = 1.0 - deficit
    denominator = 1.0 - WGS84_E2 * cosine * cosine
    first_term = deficit * (1.0 + WGS84_E2 * cosine) / denominator
    atanh_argument = _WGS84_E * deficit / (1.0 - WGS84_E2 * cosine)
    second_term = (1.0 - WGS84_E2) / _WGS84_E * np.arctanh(atanh_argument)
    return first_term + second_term


WGS84_AUTHALIC_QP = float(_authalic_q(np.array(_HALF_PI)))
WGS84_AUTHALIC_RADIUS_KM = float(WGS84_A_KM * np.sqrt(0.5 * WGS84_AUTHALIC_QP))
WGS84_SURFACE_AREA_KM2 = float(4.0 * np.pi * WGS84_AUTHALIC_RADIUS_KM**2)


@dataclass(frozen=True)
class HealpixWGS84Centers:
    """Canonical centers for a sorted set of NESTED HEALPix cell indices."""

    order: int
    cell_index: np.ndarray
    authalic_latitude_rad: np.ndarray
    longitude_rad: np.ndarray
    geodetic_latitude_rad: np.ndarray
    ecef_km: np.ndarray
    outward_normal_ecef: np.ndarray

    @property
    def cell_area_km2(self) -> float:
        return WGS84_SURFACE_AREA_KM2 / healpix_npix(self.order)


def healpix_nside(order: int) -> int:
    order_int = int(order)
    if isinstance(order, (bool, np.bool_)) or order_int != order:
        raise ValueError("HEALPix order must be an integer.")
    if not 0 <= order_int <= 29:
        raise ValueError("HEALPix order must be within [0, 29].")
    return 1 << order_int


def healpix_npix(order: int) -> int:
    nside = healpix_nside(order)
    return 12 * nside * nside


def authalic_latitude_rad(geodetic_latitude_rad: np.ndarray | float) -> np.ndarray:
    """Map WGS84 geodetic latitude to equal-area authalic latitude."""

    phi = np.asarray(geodetic_latitude_rad, dtype=float)
    if not np.all(np.isfinite(phi)):
        raise ValueError("Geodetic latitude must be finite.")
    if np.any(np.abs(phi) > _HALF_PI + WGS84_AUTHALIC_INVERSE_TOLERANCE_RAD):
        raise ValueError("Geodetic latitude must be within [-pi/2, pi/2].")
    phi = np.clip(phi, -_HALF_PI, _HALF_PI)
    direct = np.arcsin(np.clip(_authalic_q(phi) / WGS84_AUTHALIC_QP, -1.0, 1.0))
    # Compute the pole deficit only near a pole.  Forming q/q_p and then
    # arcsin loses the first polar rings at high order because 1 - sin(beta)
    # is below one ulp, while the deficit form is less accurate near the
    # equator where 1 - cos(colatitude) itself is close to one.
    geodetic_colatitude = _HALF_PI - np.abs(phi)
    q_deficit = _authalic_q_pole_deficit(geodetic_colatitude)
    authalic_colatitude = 2.0 * np.arcsin(
        np.sqrt(np.clip(q_deficit / (2.0 * WGS84_AUTHALIC_QP), 0.0, 1.0))
    )
    stable = np.sign(phi) * (_HALF_PI - authalic_colatitude)
    result = np.where(
        geodetic_colatitude < _AUTHALIC_POLE_SWITCH_COLATITUDE_RAD,
        stable,
        direct,
    )
    return np.where(phi == 0.0, 0.0, result)


def geodetic_latitude_from_authalic_rad(
    authalic_latitude: np.ndarray | float,
    *,
    tolerance_rad: float = WGS84_AUTHALIC_INVERSE_TOLERANCE_RAD,
    max_iterations: int = 64,
) -> np.ndarray:
    """Invert WGS84 authalic latitude with a deterministic bracketed solve."""

    beta = np.asarray(authalic_latitude, dtype=float)
    if not np.all(np.isfinite(beta)):
        raise ValueError("Authalic latitude must be finite.")
    if np.any(np.abs(beta) > _HALF_PI + tolerance_rad):
        raise ValueError("Authalic latitude must be within [-pi/2, pi/2].")
    if not np.isfinite(float(tolerance_rad)) or float(tolerance_rad) <= 0.0:
        raise ValueError("Authalic inverse tolerance must be positive and finite.")
    if int(max_iterations) <= 0:
        raise ValueError("Authalic inverse max_iterations must be positive.")

    clipped = np.clip(beta, -_HALF_PI, _HALF_PI)
    flat = clipped.reshape(-1)
    result = np.empty_like(flat)
    north = flat == _HALF_PI
    south = flat == -_HALF_PI
    equator = flat == 0.0
    polar = north | south | equator
    result[north] = _HALF_PI
    result[south] = -_HALF_PI
    result[equator] = 0.0

    active = ~polar
    if np.any(active):
        # Solve one positive-magnitude problem and restore the sign.  Besides
        # halving the bracket, this preserves the exact odd symmetry of the
        # authalic transform and keeps an equatorial center exactly on the
        # equator rather than nudging it to the negative side of the bracket.
        active_values = flat[active]
        signs = np.sign(active_values)
        magnitudes = np.abs(active_values)
        beta_colatitude = _HALF_PI - magnitudes
        target = WGS84_AUTHALIC_QP * (2.0 * np.sin(0.5 * beta_colatitude) ** 2)
        lower = np.zeros(target.shape, dtype=float)
        upper = np.full(target.shape, _HALF_PI, dtype=float)
        colatitude = beta_colatitude.copy()
        converged = False
        for _ in range(int(max_iterations)):
            residual = _authalic_q_pole_deficit(colatitude) - target
            lower = np.where(residual < 0.0, colatitude, lower)
            upper = np.where(residual >= 0.0, colatitude, upper)
            sine_colatitude = np.sin(colatitude)
            cosine_colatitude = np.cos(colatitude)
            derivative = (
                2.0
                * (1.0 - WGS84_E2)
                * sine_colatitude
                / (1.0 - WGS84_E2 * cosine_colatitude * cosine_colatitude) ** 2
            )
            midpoint = 0.5 * (lower + upper)
            with np.errstate(divide="ignore", invalid="ignore"):
                newton = colatitude - residual / derivative
            exact = residual == 0.0
            use_newton = np.isfinite(newton) & (newton > lower) & (newton < upper)
            next_colatitude = np.where(exact, colatitude, np.where(use_newton, newton, midpoint))
            if float(np.max(np.abs(next_colatitude - colatitude))) <= 0.25 * float(tolerance_rad):
                colatitude = next_colatitude
                converged = True
                break
            colatitude = next_colatitude
        if not converged and float(np.max(upper - lower)) > 2.0 * float(tolerance_rad):
            raise RuntimeError("WGS84 authalic inverse did not converge.")
        result[active] = signs * (_HALF_PI - colatitude)
    return result.reshape(clipped.shape)


def _validate_cell_indices(order: int, cell_indices: np.ndarray | None) -> np.ndarray:
    npix = healpix_npix(order)
    if cell_indices is None:
        return np.arange(npix, dtype=np.int64)
    raw = np.asarray(cell_indices)
    if raw.ndim != 1:
        raise ValueError("HEALPix cell indices must be a one-dimensional array.")
    if raw.dtype.kind not in {"i", "u"}:
        raise ValueError("HEALPix cell indices must be integers.")
    indices = raw.astype(np.int64, copy=False)
    if np.any(indices < 0) or np.any(indices >= npix):
        raise ValueError(f"HEALPix cell indices must be within [0, {npix}).")
    if indices.size > 1 and np.any(indices[1:] <= indices[:-1]):
        raise ValueError("HEALPix cell indices must be unique and strictly increasing.")
    return indices


def healpix_nested_centers_authalic(
    order: int,
    cell_indices: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Return canonical NESTED center authalic latitude and longitude."""

    nside = healpix_nside(order)
    order_int = int(order)
    indices = _validate_cell_indices(order_int, cell_indices)
    npface = nside * nside
    face = indices // npface
    intra_face = indices % npface

    ix = np.zeros(indices.shape, dtype=np.int64)
    iy = np.zeros(indices.shape, dtype=np.int64)
    for bit in range(order_int):
        ix |= ((intra_face >> (2 * bit)) & 1) << bit
        iy |= ((intra_face >> (2 * bit + 1)) & 1) << bit

    jr = _JRLL[face] * nside - ix - iy - 1
    north = jr < nside
    south = jr > 3 * nside
    nr = np.where(north, jr, np.where(south, 4 * nside - jr, nside))
    fact2 = 1.0 / (3.0 * nside * nside)
    fact1 = 2.0 / (3.0 * nside)
    z = np.where(
        north,
        1.0 - nr * nr * fact2,
        np.where(south, nr * nr * fact2 - 1.0, (2 * nside - jr) * fact1),
    )
    tmp = _JPLL[face] * nr + ix - iy
    tmp = np.mod(tmp, 8 * nr)
    longitude = np.where(
        nr == nside,
        np.pi * tmp / (4.0 * nside),
        np.pi * tmp / (4.0 * nr),
    )
    # Near a pole, ``z`` rounds to +/-1 before arcsin can resolve the ring
    # separation (at order 29 the first polar-ring deficit is ~1e-19).  The
    # polar formula gives sin(colatitude / 2) directly and remains conditioned
    # in that regime; use it instead of recovering colatitude from 1 - z.
    polar_half_sine = nr / (np.sqrt(6.0) * nside)
    polar_colatitude = 2.0 * np.arcsin(np.clip(polar_half_sine, 0.0, 1.0))
    authalic_latitude = np.where(
        north,
        _HALF_PI - polar_colatitude,
        np.where(south, -_HALF_PI + polar_colatitude, np.arcsin(np.clip(z, -1.0, 1.0))),
    )
    longitude = (longitude + np.pi) % (2.0 * np.pi) - np.pi
    return authalic_latitude.astype(float), longitude.astype(float)


def healpix_nested_cell_indices(
    order: int,
    authalic_latitude: np.ndarray | float,
    longitude: np.ndarray | float,
) -> np.ndarray:
    """Map authalic-sphere coordinates to canonical HEALPix NESTED cells.

    Inputs broadcast using NumPy rules. Longitudes are periodic and normalized
    internally; latitude must be within the closed spherical range.
    """

    nside = healpix_nside(order)
    order_int = int(order)
    beta, phi = np.broadcast_arrays(
        np.asarray(authalic_latitude, dtype=float),
        np.asarray(longitude, dtype=float),
    )
    if not np.all(np.isfinite(beta)) or not np.all(np.isfinite(phi)):
        raise ValueError("HEALPix latitude and longitude must be finite.")
    if np.any(np.abs(beta) > _HALF_PI + WGS84_AUTHALIC_INVERSE_TOLERANCE_RAD):
        raise ValueError("HEALPix latitude must be within [-pi/2, pi/2].")

    shape = beta.shape
    beta_flat = np.clip(beta, -_HALF_PI, _HALF_PI).reshape(-1)
    z = np.sin(beta_flat)
    tt = (np.mod(phi, 2.0 * np.pi) / _HALF_PI).reshape(-1)
    face = np.empty(z.shape, dtype=np.int64)
    ix = np.empty(z.shape, dtype=np.int64)
    iy = np.empty(z.shape, dtype=np.int64)

    # Include the junction in the caps, as in Astropy HEALPix xyztohp.
    # The belt's jp tie rule can skip a face at a junction vertex and
    # even produce face -1 at the prime meridian.
    boundary = np.arcsin(2.0 / 3.0)
    equatorial = np.abs(beta_flat) < boundary
    if np.any(equatorial):
        z_eq = z[equatorial]
        tt_eq = tt[equatorial]
        jp_boundary = nside * (0.5 + tt_eq - 0.75 * z_eq)
        # HEALPix assigns an exact ascending-edge tie to the adjacent cell on
        # the lower-jp side.  Express the tie explicitly instead of depending
        # on platform-specific transcendental rounding at cardinal meridians.
        jp = np.floor(np.nextafter(jp_boundary, -np.inf)).astype(np.int64)
        jm = np.floor(nside * (0.5 + tt_eq + 0.75 * z_eq)).astype(np.int64)
        # Just inside the northern boundary, rounding both edges to
        # integers can also skip a face. The belt then ends in the
        # northernmost cell of the intervening equatorial face.
        skipped = (jm >> order_int) > (jp >> order_int) + 1
        jp += skipped
        jm -= skipped
        ifp = jp >> order_int
        ifm = jm >> order_int
        face_eq = np.where(
            ifp == ifm,
            ifp | 4,
            np.where(ifp < ifm, ifp, ifm + 8),
        )
        face[equatorial] = face_eq
        ix[equatorial] = jm & (nside - 1)
        iy[equatorial] = nside - (jp & (nside - 1)) - 1

    polar = ~equatorial
    if np.any(polar):
        beta_pol = beta_flat[polar]
        tt_pol = tt[polar]
        ntt = np.minimum(3, np.floor(tt_pol).astype(np.int64))
        tp = tt_pol - ntt
        # ``1 - abs(sin(beta))`` collapses the first polar rings at high
        # order.  Express the same radial coordinate through the conditioned
        # half-angle identity instead.
        polar_half_sine = np.sin(0.5 * (_HALF_PI - np.abs(beta_pol)))
        # At either junction the face coordinates are exactly
        # (tp, 1-tp) * nside before flooring. Avoid rounding the
        # radius below nside or reflecting an already floored tie.
        junction = np.abs(beta_pol) == boundary
        radial = np.where(junction, nside, nside * np.sqrt(6.0) * polar_half_sine)
        jp = np.minimum(nside - 1, np.floor(tp * radial).astype(np.int64))
        jm = np.minimum(nside - 1, np.floor((1.0 - tp) * radial).astype(np.int64))
        north = beta_pol >= 0.0
        face[polar] = np.where(north, ntt, ntt + 8)
        ix[polar] = np.where(north & ~junction, nside - jm - 1, jp)
        iy[polar] = np.where(north & ~junction, nside - jp - 1, jm)

    intra_face = np.zeros(z.shape, dtype=np.int64)
    for bit in range(order_int):
        intra_face |= ((ix >> bit) & 1) << (2 * bit)
        intra_face |= ((iy >> bit) & 1) << (2 * bit + 1)
    result = (face << (2 * order_int)) + intra_face
    return result.reshape(shape)


def wgs84_points_to_healpix_nested(
    order: int,
    geodetic_latitude_deg: np.ndarray | float,
    longitude_deg: np.ndarray | float,
) -> np.ndarray:
    """Map zero-height WGS84 points to canonical HEALPix NESTED cells."""

    latitude = np.asarray(geodetic_latitude_deg, dtype=float)
    longitude = np.asarray(longitude_deg, dtype=float)
    if not np.all(np.isfinite(latitude)) or not np.all(np.isfinite(longitude)):
        raise ValueError("WGS84 point latitude and longitude must be finite.")
    if np.any(np.abs(latitude) > 90.0):
        raise ValueError("WGS84 geodetic latitude must be within [-90, 90] degrees.")
    latitude, longitude = np.broadcast_arrays(latitude, longitude)
    beta = authalic_latitude_rad(np.deg2rad(latitude))
    return healpix_nested_cell_indices(order, beta, np.deg2rad(longitude))


def _immutable_array_copy(values: np.ndarray) -> np.ndarray:
    """Return a C-order array whose ultimate backing store is immutable bytes."""

    contiguous = np.ascontiguousarray(values)
    return np.frombuffer(contiguous.tobytes(order="C"), dtype=contiguous.dtype).reshape(
        contiguous.shape
    )


def healpix_wgs84_centers(
    order: int,
    cell_indices: np.ndarray | None = None,
) -> HealpixWGS84Centers:
    """Return WGS84 surface centers and unit ellipsoid normals."""

    indices = _validate_cell_indices(order, cell_indices)
    beta, longitude = healpix_nested_centers_authalic(order, indices)
    latitude = geodetic_latitude_from_authalic_rad(beta)
    sin_lat = np.sin(latitude)
    cos_lat = np.cos(latitude)
    prime_vertical_radius = WGS84_A_KM / np.sqrt(1.0 - WGS84_E2 * sin_lat * sin_lat)
    ecef = np.column_stack(
        (
            prime_vertical_radius * cos_lat * np.cos(longitude),
            prime_vertical_radius * cos_lat * np.sin(longitude),
            prime_vertical_radius * (1.0 - WGS84_E2) * sin_lat,
        )
    )
    normal = np.column_stack(
        (
            ecef[:, 0] / (WGS84_A_KM**2),
            ecef[:, 1] / (WGS84_A_KM**2),
            ecef[:, 2] / (WGS84_B_KM**2),
        )
    )
    normal /= np.linalg.norm(normal, axis=1)[:, None]
    return HealpixWGS84Centers(
        order=int(order),
        cell_index=indices,
        authalic_latitude_rad=beta,
        longitude_rad=longitude,
        geodetic_latitude_rad=latitude,
        ecef_km=ecef,
        outward_normal_ecef=normal,
    )


def cached_healpix_wgs84_centers(
    order: int,
    cell_indices: np.ndarray | None = None,
) -> HealpixWGS84Centers:
    """Return immutable exact-shape centers from a bounded process-local cache.

    The cache key retains the exact requested index vector.  This matters for
    bitwise reproducibility because the inverse-authalic convergence test is
    evaluated over the supplied vector rather than independently per cell.
    """

    indices = _validate_cell_indices(order, cell_indices).copy()
    contiguous = indices.size > 1 and np.all(np.diff(indices) == 1)
    if contiguous:
        index_key = (-1, int(indices[0]), int(indices[-1]) + 1)
    elif indices.size > 4096:
        return healpix_wgs84_centers(order, indices)
    else:
        index_key = (-2, *(int(value) for value in indices))
    key = (int(order), index_key)
    with _CENTER_CACHE_LOCK:
        cached = _CENTER_CACHE.get(key)
        if cached is not None:
            _CENTER_CACHE.move_to_end(key)
            return cached[0]

    computed = healpix_wgs84_centers(order, indices)
    centers = HealpixWGS84Centers(
        order=computed.order,
        cell_index=_immutable_array_copy(computed.cell_index),
        authalic_latitude_rad=_immutable_array_copy(computed.authalic_latitude_rad),
        longitude_rad=_immutable_array_copy(computed.longitude_rad),
        geodetic_latitude_rad=_immutable_array_copy(computed.geodetic_latitude_rad),
        ecef_km=_immutable_array_copy(computed.ecef_km),
        outward_normal_ecef=_immutable_array_copy(computed.outward_normal_ecef),
    )
    arrays = (
        centers.cell_index,
        centers.authalic_latitude_rad,
        centers.longitude_rad,
        centers.geodetic_latitude_rad,
        centers.ecef_km,
        centers.outward_normal_ecef,
    )
    size_bytes = (
        sum(int(values.nbytes) for values in arrays)
        + _CENTER_CACHE_ENTRY_OVERHEAD_BYTES
        + len(index_key) * 32
    )
    global _CENTER_CACHE_BYTES
    with _CENTER_CACHE_LOCK:
        existing = _CENTER_CACHE.get(key)
        if existing is not None:
            _CENTER_CACHE.move_to_end(key)
            return existing[0]
        while _CENTER_CACHE and (
            _CENTER_CACHE_BYTES + size_bytes > _CENTER_CACHE_MAX_BYTES
            or len(_CENTER_CACHE) >= _CENTER_CACHE_MAX_ENTRIES
        ):
            _, (_, evicted_bytes) = _CENTER_CACHE.popitem(last=False)
            _CENTER_CACHE_BYTES -= evicted_bytes
        if size_bytes <= _CENTER_CACHE_MAX_BYTES:
            _CENTER_CACHE[key] = (centers, size_bytes)
            _CENTER_CACHE_BYTES += size_bytes
    return centers


def clear_healpix_center_cache() -> None:
    """Clear the internal center cache for deterministic cache-state tests."""

    global _CENTER_CACHE_BYTES
    with _CENTER_CACHE_LOCK:
        _CENTER_CACHE.clear()
        _CENTER_CACHE_BYTES = 0


__all__ = [
    "HEALPIX_GRID_ID",
    "HealpixWGS84Centers",
    "WGS84_AUTHALIC_INVERSE_TOLERANCE_RAD",
    "WGS84_AUTHALIC_QP",
    "WGS84_AUTHALIC_RADIUS_KM",
    "WGS84_SURFACE_AREA_KM2",
    "authalic_latitude_rad",
    "geodetic_latitude_from_authalic_rad",
    "healpix_nested_cell_indices",
    "healpix_nested_centers_authalic",
    "healpix_npix",
    "healpix_nside",
    "healpix_wgs84_centers",
    "wgs84_points_to_healpix_nested",
]
