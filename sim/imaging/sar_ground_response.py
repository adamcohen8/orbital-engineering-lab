"""Physical SAR ground-direction response from retained trajectory geometry.

The ordinary SAR quality ledger reports the historical range projection and
the slant-plane azimuth width.  This module provides the opt-in directional
ground convention used when a point query must be comparable with a measured
ground-direction half-power cut.  It consumes only the WGS84 target and the
retained ECEF observer/LOS samples over the usable aperture; delivered image
grids and SICD metadata are deliberately outside this contract.

The response is a separable continuous Fourier cut through the known slant
image axes.  Uniform processing uses sinc-squared power; Hamming and Hann use
their exact centered cosine-window transforms.  It is therefore available
only for the declared standard half-power windows.  An unsupported criterion,
a near-nadir tangent projection, or a degenerate aperture returns an explicit
unavailable result rather than inventing an axis or falling back to a
case-specific calibration.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import Any, Mapping, Sequence

import numpy as np

from sim.utils.geodesy import ecef_to_geodetic_deg_km

SAR_GROUND_RESPONSE_MODEL = "oel.sar-ground-response.v1"
RANGE_PROJECTION_CONVENTION = "range_projection"
DIRECTIONAL_HALF_POWER_CONVENTION = "directional_half_power"
SUPPORTED_GROUND_RESOLUTION_CONVENTIONS = frozenset(
    {RANGE_PROJECTION_CONVENTION, DIRECTIONAL_HALF_POWER_CONVENTION}
)
SUPPORTED_HALF_POWER_CRITERIA = frozenset({"three_db_width", "power_half_width"})
SUPPORTED_HALF_POWER_WINDOWS = frozenset({"uniform", "hamming", "hann"})
_EPS = 1.0e-12

# Keep these conventions local rather than importing ``sim.imaging.sar``:
# ``sar.py`` imports this module's public result type, so importing it back
# here would create a circular dependency.  The constants mirror the
# continuous transform convention used by SARMode.
_WINDOW_COEFFICIENTS = {
    "hamming": (0.54, 0.46),
    "hann": (0.50, 0.50),
}
_PROCESSING_WEIGHT_ALIASES = {
    "rect": "uniform",
    "rectangular": "uniform",
    "uniform": "uniform",
    "hamming": "hamming",
    "hann": "hann",
    "hanning": "hann",
}


def _sinc(value: float) -> float:
    if abs(value) <= 1.0e-14:
        return 1.0
    return math.sin(math.pi * value) / (math.pi * value)


def _windowed_spectral_response(value: float, processing_weight: str) -> float:
    """Continuous normalized Fourier response of one standard cosine window."""

    weight = _PROCESSING_WEIGHT_ALIASES.get(str(processing_weight).strip().lower(), str(processing_weight).strip().lower())
    if weight == "uniform":
        return _sinc(value)
    try:
        a0, a1 = _WINDOW_COEFFICIENTS[weight]
    except KeyError as exc:
        raise ValueError(f"Unsupported standard processing weight {processing_weight!r}.") from exc
    response = a0 * _sinc(value) + 0.5 * a1 * (_sinc(value - 1.0) + _sinc(value + 1.0))
    return response / a0


def _power_half_width_factor(processing_weight: str) -> float:
    """Full-width multiplier relative to the ideal directional scale."""

    weight = _PROCESSING_WEIGHT_ALIASES.get(str(processing_weight).strip().lower(), str(processing_weight).strip().lower())
    if weight == "uniform":
        return 0.8858929413789047
    if weight not in _WINDOW_COEFFICIENTS:
        raise ValueError(f"Unsupported standard processing weight {processing_weight!r}.")
    low, high = 0.0, 1.0
    for _ in range(80):
        middle = 0.5 * (low + high)
        response = _windowed_spectral_response(middle, weight)
        if response * response > 0.5:
            low = middle
        else:
            high = middle
    return low + high


def _finite(value: Any, field: str) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{field} must be finite.")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{field} must be finite.")
    return result


def _unit(value: Sequence[float], field: str) -> np.ndarray:
    vector = np.asarray(value, dtype=float).reshape(-1)
    if vector.size != 3 or not np.all(np.isfinite(vector)):
        raise ValueError(f"{field} must contain three finite values.")
    norm = float(np.linalg.norm(vector))
    if norm <= _EPS:
        raise ValueError(f"{field} must have nonzero magnitude.")
    return vector / norm


def _normal_ecef(target_ecef_km: Sequence[float]) -> np.ndarray:
    point = np.asarray(target_ecef_km, dtype=float).reshape(-1)
    if point.size != 3 or not np.all(np.isfinite(point)):
        raise ValueError("target_ecef_km must contain three finite values.")
    try:
        latitude_deg, longitude_deg, _ = ecef_to_geodetic_deg_km(point)
    except (TypeError, ValueError, FloatingPointError) as exc:
        raise ValueError("target_ecef_km does not define a WGS84 geodetic normal.") from exc
    latitude = math.radians(float(latitude_deg))
    longitude = math.radians(float(longitude_deg))
    # The geodetic normal is the direction specified by geodetic latitude and
    # longitude.  It is not the ECEF radius and not the ellipsoid-gradient
    # vector with unequal a/b scale factors.
    return _unit(
        np.array(
            [math.cos(latitude) * math.cos(longitude),
             math.cos(latitude) * math.sin(longitude),
             math.sin(latitude)],
            dtype=float,
        ),
        "WGS84 target normal",
    )


def wgs84_geodetic_normal_ecef(latitude_deg: float, longitude_deg: float) -> np.ndarray:
    """Return the outward WGS-84 geodetic normal as an ECEF unit vector."""

    latitude = _finite(latitude_deg, "latitude_deg")
    longitude = _finite(longitude_deg, "longitude_deg")
    if not -90.0 <= latitude <= 90.0:
        raise ValueError("latitude_deg must lie within [-90, 90].")
    if not -180.0 <= longitude <= 180.0:
        raise ValueError("longitude_deg must lie within [-180, 180].")
    lat = math.radians(latitude)
    lon = math.radians(longitude)
    return np.array(
        [math.cos(lat) * math.cos(lon), math.cos(lat) * math.sin(lon), math.sin(lat)],
        dtype=float,
    )


def _coerce_history(values: Sequence[Sequence[float]], field: str) -> np.ndarray:
    array = np.asarray(values, dtype=float)
    if array.ndim != 2 or array.shape[1] != 3 or array.shape[0] < 2 or not np.all(np.isfinite(array)):
        raise ValueError(f"{field} must contain at least two finite 3-vectors.")
    return array


def _unit_history_at(
    times_s: np.ndarray,
    unit_history: np.ndarray,
    time_s: float,
    *,
    tolerance_s: float = 1.0e-10,
) -> np.ndarray:
    """Interpolate a retained unit-LOS history at an aperture epoch.

    The physical slant row belongs at the aperture midpoint, not necessarily
    at ``samples[len(samples) // 2]``.  This distinction matters for even or
    nonuniform retained samples.  Interpolating the unit vectors and
    renormalizing keeps the result on the LOS sphere without inventing an
    extrapolated endpoint.
    """

    epoch = _finite(time_s, "aperture midpoint time_s")
    if epoch < float(times_s[0]) - tolerance_s or epoch > float(times_s[-1]) + tolerance_s:
        raise ValueError("aperture midpoint is not covered by retained LOS samples.")
    clipped = min(max(epoch, float(times_s[0])), float(times_s[-1]))
    interpolated = np.array(
        [np.interp(clipped, times_s, unit_history[:, index]) for index in range(3)],
        dtype=float,
    )
    return _unit(interpolated, "interpolated midpoint line of sight")


def _finite_width(value: Any, field: str) -> float:
    result = _finite(value, field)
    if result <= 0.0:
        raise ValueError(f"{field} must be positive.")
    return result


def _half_power_cut_width(
    *,
    ground_direction_ecef: np.ndarray,
    slant_range_axis_ecef: np.ndarray,
    slant_azimuth_axis_ecef: np.ndarray,
    slant_range_width_m: float,
    slant_azimuth_width_m: float,
    processing_weight: str = "uniform",
    range_width_factor: float | None = None,
    azimuth_width_factor: float | None = None,
    widths_are_half_power: bool = True,
) -> float:
    """Return the first half-power cut width along one ground direction.

    The supplied directional widths are full, already-calibrated widths.  A
    supported standard window is normalized by its intrinsic half-power
    crossing before the coupled response is evaluated.  Explicit directional
    factors are provenance for the calibration that produced those widths;
    they are deliberately not divided out a second time.  ``ideal`` callers
    may set ``widths_are_half_power=False`` when their supplied widths are the
    legacy pre-FWHM scales.
    """

    range_component = float(ground_direction_ecef @ slant_range_axis_ecef)
    azimuth_component = float(ground_direction_ecef @ slant_azimuth_axis_ecef)
    if abs(range_component) <= _EPS and abs(azimuth_component) <= _EPS:
        raise ValueError("ground direction has no finite projection into the slant image plane.")
    weight = _PROCESSING_WEIGHT_ALIASES.get(
        str(processing_weight).strip().lower(), str(processing_weight).strip().lower()
    )
    if weight not in {"uniform", "hamming", "hann"}:
        raise ValueError(f"Unsupported standard processing weight {processing_weight!r}.")
    intrinsic_factor = _power_half_width_factor(weight)
    # Validate and retain explicit factors as audit metadata at the enclosing
    # response object, but do not let them undo the actual supplied FWHM.
    if range_width_factor is not None:
        _finite_width(range_width_factor, "range_width_factor")
    if azimuth_width_factor is not None:
        _finite_width(azimuth_width_factor, "azimuth_width_factor")
    range_scale = (
        slant_range_width_m / intrinsic_factor
        if widths_are_half_power
        else slant_range_width_m
    )
    azimuth_scale = (
        slant_azimuth_width_m / intrinsic_factor
        if widths_are_half_power
        else slant_azimuth_width_m
    )

    def power(distance_m: float) -> float:
        range_response = _windowed_spectral_response(
            distance_m * range_component / range_scale,
            weight,
        )
        azimuth_response = _windowed_spectral_response(
            distance_m * azimuth_component / azimuth_scale,
            weight,
        )
        value = range_response * azimuth_response
        return float(value * value)

    # The intrinsic factor determines the first half-power crossing.  With
    # calibrated FWHM inputs this makes a pure image-axis cut exactly equal to
    # that supplied width, independent of the factor recorded as provenance.
    spectral_factor = intrinsic_factor
    candidates = []
    if abs(range_component) > _EPS:
        candidates.append(
            range_scale * spectral_factor / (2.0 * abs(range_component))
        )
    if abs(azimuth_component) > _EPS:
        candidates.append(
            azimuth_scale * spectral_factor / (2.0 * abs(azimuth_component))
        )
    high = min(candidates)
    low = 0.0
    # For each supported window, the supplied directional half-power width is
    # the first main-lobe crossing.  At the minimum individual half-width one
    # factor is already at <= 1/2 and the other factor is <= 1, so the product
    # is bracketed without a sampled scan.  This is important in tiled
    # coverage where this helper may be called for every retained point.
    if power(high) > 0.5 + 1.0e-12:
        raise ValueError("standard SAR ground response did not reach half power at its analytic bracket.")
    for _ in range(80):
        middle = 0.5 * (low + high)
        if power(middle) > 0.5:
            low = middle
        else:
            high = middle
    return low + high


@dataclass(frozen=True)
class SARGroundResponse:
    """One physical ground-direction response result and provenance."""

    convention: str
    disposition: str
    reason: str | None
    slant_range_resolution_m: float | None
    slant_azimuth_resolution_m: float | None
    ground_range_resolution_m: float | None
    ground_azimuth_resolution_m: float | None
    coarser_resolution_m: float | None
    slant_range_axis_ecef: tuple[float, float, float] | None
    slant_azimuth_axis_ecef: tuple[float, float, float] | None
    ground_range_axis_ecef: tuple[float, float, float] | None
    ground_azimuth_axis_ecef: tuple[float, float, float] | None
    provenance: Mapping[str, Any]
    # These fields are optional so the trajectory-facing contract remains
    # compatible with existing construction and serialized review rows.
    projection_matrix: tuple[tuple[float, float], tuple[float, float]] | None = None
    ground_area_jacobian: float | None = None
    legacy_ground_range_resolution_m: float | None = None
    ground_response_area_m2: float | None = None
    coarser_resolution_label: str = "max_ground_range_and_ground_azimuth_named_cuts"
    range_width_factor: float | None = None
    azimuth_width_factor: float | None = None
    units: str = "widths in m; response area in m^2; Jacobian in m^2_ground/m^2_slant"

    @property
    def available(self) -> bool:
        return self.disposition == "available"

    @property
    def azimuth_resolution_m(self) -> float | None:
        return self.ground_azimuth_resolution_m

    @property
    def physical_ground_range_resolution_m(self) -> float | None:
        return self.ground_range_resolution_m

    @property
    def physical_ground_azimuth_resolution_m(self) -> float | None:
        return self.ground_azimuth_resolution_m

    @property
    def ground_range_direction_ecef(self) -> tuple[float, float, float] | None:
        """Compatibility name for the physical ground-range tangent axis."""

        return self.ground_range_axis_ecef

    @property
    def ground_azimuth_direction_ecef(self) -> tuple[float, float, float] | None:
        """Compatibility name for the physical ground-azimuth tangent axis."""

        return self.ground_azimuth_axis_ecef

    @property
    def ground_to_slant_area_jacobian(self) -> float | None:
        return None if self.ground_area_jacobian is None else 1.0 / self.ground_area_jacobian

    @property
    def slant_to_ground_area_jacobian(self) -> float | None:
        return self.ground_area_jacobian

    def to_dict(self) -> dict[str, Any]:
        return {
            "model": SAR_GROUND_RESPONSE_MODEL,
            "ground_resolution_convention": self.convention,
            "ground_resolution_disposition": self.disposition,
            "ground_resolution_reason": self.reason,
            "slant_range_resolution_m": self.slant_range_resolution_m,
            "slant_azimuth_resolution_m": self.slant_azimuth_resolution_m,
            "ground_range_resolution_m": self.ground_range_resolution_m,
            "ground_azimuth_resolution_m": self.ground_azimuth_resolution_m,
            "coarser_resolution_m": self.coarser_resolution_m,
            "slant_range_axis_ecef": self.slant_range_axis_ecef,
            "slant_azimuth_axis_ecef": self.slant_azimuth_axis_ecef,
            "ground_range_axis_ecef": self.ground_range_axis_ecef,
            "ground_azimuth_axis_ecef": self.ground_azimuth_axis_ecef,
            "projection_matrix": self.projection_matrix,
            "ground_area_jacobian": self.ground_area_jacobian,
            "ground_to_slant_area_jacobian": self.ground_to_slant_area_jacobian,
            "slant_to_ground_area_jacobian": self.slant_to_ground_area_jacobian,
            "legacy_ground_range_resolution_m": self.legacy_ground_range_resolution_m,
            "ground_response_area_m2": self.ground_response_area_m2,
            "coarser_resolution_label": self.coarser_resolution_label,
            "range_width_factor": self.range_width_factor,
            "azimuth_width_factor": self.azimuth_width_factor,
            "units": self.units,
            "ground_resolution_provenance": dict(self.provenance),
        }


def _unavailable(
    *,
    convention: str,
    reason: str,
    slant_range_width_m: float | None,
    slant_azimuth_width_m: float | None,
    provenance: Mapping[str, Any] | None = None,
) -> SARGroundResponse:
    return SARGroundResponse(
        convention=convention,
        disposition="unavailable",
        reason=reason,
        slant_range_resolution_m=slant_range_width_m,
        slant_azimuth_resolution_m=slant_azimuth_width_m,
        ground_range_resolution_m=None,
        ground_azimuth_resolution_m=None,
        coarser_resolution_m=None,
        slant_range_axis_ecef=None,
        slant_azimuth_axis_ecef=None,
        ground_range_axis_ecef=None,
        ground_azimuth_axis_ecef=None,
        provenance=dict(provenance or {}),
    )


def _normal_from_inputs(
    surface_normal_ecef: Sequence[float] | None,
    latitude_deg: float | None,
    longitude_deg: float | None,
) -> np.ndarray:
    if surface_normal_ecef is not None and (latitude_deg is not None or longitude_deg is not None):
        raise ValueError("provide surface_normal_ecef or latitude_deg/longitude_deg, not both.")
    if surface_normal_ecef is not None:
        return _unit(surface_normal_ecef, "surface_normal_ecef")
    if latitude_deg is None or longitude_deg is None:
        raise ValueError("surface_normal_ecef or both latitude_deg and longitude_deg are required.")
    return wgs84_geodetic_normal_ecef(latitude_deg, longitude_deg)


def derive_orthogonal_slant_image_basis(
    *,
    line_of_sight_ecef: Sequence[float],
    line_of_sight_history_ecef: Sequence[Sequence[float]] | None = None,
    relative_velocity_ecef: Sequence[float] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Derive an orthogonal slant row/Col basis from physical ARP geometry.

    ``line_of_sight_ecef`` is the observer-to-target direction.  The returned
    row points target-to-observer, matching the image-range convention.  The
    Col is derived from the normalized LOS/Doppler gradient or, when no
    history is supplied, from relative velocity after its radial component is
    removed.  Supplying both routes is rejected so a caller cannot silently
    choose two inconsistent physical apertures.

    This helper is the required route for physical ARP inputs.  The direct
    axis entrypoint intentionally still accepts a non-orthogonal custom image
    basis for delivered-product conventions, but such axes must be supplied
    explicitly and are not inferred from ARP motion.
    """

    row_axis = -_unit(line_of_sight_ecef, "line_of_sight_ecef")
    if line_of_sight_history_ecef is not None and relative_velocity_ecef is not None:
        raise ValueError("provide line_of_sight_history_ecef or relative_velocity_ecef, not both.")
    if line_of_sight_history_ecef is not None:
        history = _coerce_history(line_of_sight_history_ecef, "line_of_sight_history_ecef")
        unit_history = np.vstack([_unit(vector, "line_of_sight_history_ecef") for vector in history])
        midpoint = unit_history.shape[0] // 2
        gradient = unit_history[-1] - unit_history[0]
        if float(np.linalg.norm(gradient)) <= 1.0e-10 and 0 < midpoint < unit_history.shape[0] - 1:
            gradient = unit_history[midpoint + 1] - unit_history[midpoint - 1]
        if float(np.linalg.norm(gradient)) <= 1.0e-10:
            # A symmetric aperture can have a zero endpoint and centered
            # finite difference even though one adjacent slope still carries
            # usable Doppler direction evidence.  Try both one-sided local
            # derivatives before failing closed.
            for left, right in (
                (midpoint - 1, midpoint),
                (midpoint, midpoint + 1),
            ):
                if left < 0 or right >= unit_history.shape[0]:
                    continue
                candidate = unit_history[right] - unit_history[left]
                if float(np.linalg.norm(candidate)) > 1.0e-10:
                    gradient = candidate
                    break
        source = gradient
    elif relative_velocity_ecef is not None:
        source = np.asarray(relative_velocity_ecef, dtype=float).reshape(-1)
        if source.size != 3 or np.any(~np.isfinite(source)):
            raise ValueError("relative_velocity_ecef must contain three finite values.")
    else:
        raise ValueError("a LOS history or relative_velocity_ecef is required to derive slant azimuth.")
    projected = source - float(source @ row_axis) * row_axis
    col_axis = _unit(projected, "slant azimuth axis")
    return row_axis, col_axis


def derive_slant_image_basis_from_arp(
    *,
    target_ecef_km: Sequence[float],
    arp_ecef_km: Sequence[float],
    arp_history_ecef_km: Sequence[Sequence[float]] | None = None,
    relative_velocity_ecef_km_s: Sequence[float] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Derive an orthogonal slant basis from a target and physical ARP.

    A history is preferred because its unit-LOS gradient naturally removes
    radial motion.  If only one ARP state is available, callers must provide
    relative velocity so the transverse Doppler direction is identifiable.
    """

    target = np.asarray(target_ecef_km, dtype=float).reshape(-1)
    arp = np.asarray(arp_ecef_km, dtype=float).reshape(-1)
    if target.size != 3 or arp.size != 3 or np.any(~np.isfinite(target)) or np.any(~np.isfinite(arp)):
        raise ValueError("target_ecef_km and arp_ecef_km must contain three finite values.")
    los = target - arp
    if arp_history_ecef_km is not None:
        history = np.asarray(arp_history_ecef_km, dtype=float)
        if history.ndim != 2 or history.shape[1] != 3:
            raise ValueError("arp_history_ecef_km must have shape (samples, 3).")
        los_history = target[None, :] - history
    else:
        los_history = None
    return derive_orthogonal_slant_image_basis(
        line_of_sight_ecef=los,
        line_of_sight_history_ecef=los_history,
        relative_velocity_ecef=relative_velocity_ecef_km_s,
    )


def compute_sar_ground_response(
    *,
    row_axis_ecef: Sequence[float],
    col_axis_ecef: Sequence[float],
    slant_range_resolution_m: float,
    slant_azimuth_resolution_m: float,
    processing_weight: str = "uniform",
    resolution_criterion: str = "ideal",
    range_width_factor: float | None = None,
    azimuth_width_factor: float | None = None,
    surface_normal_ecef: Sequence[float] | None = None,
    latitude_deg: float | None = None,
    longitude_deg: float | None = None,
    legacy_ground_range_resolution_m: float | None = None,
    convention: str = DIRECTIONAL_HALF_POWER_CONVENTION,
    require_orthogonal_slant_axes: bool = False,
) -> SARGroundResponse:
    """Evaluate physical horizontal ground-range and ground-azimuth cuts.

    The two supplied ECEF axes are the centered LOS/range row and the
    finite-aperture azimuth column.  They need not be orthogonal: retaining
    their cross term is what captures squint coupling.  Directional widths are
    the existing slant widths from ``SARMode``.  Standard half-power criteria
    resolve the intrinsic continuous-window crossing automatically.  Explicit
    directional factors are accepted as calibration provenance; the supplied
    slant widths already include those factors and are not divided by them
    again.

    ``surface_normal_ecef`` may be replaced by geodetic latitude/longitude.
    Custom or unsupported responses return an unavailable result with the
    legacy scalar ground-range value and geometric Jacobian retained.
    Physical ARP callers should first use
    :func:`derive_orthogonal_slant_image_basis` and set
    ``require_orthogonal_slant_axes=True``.  Non-orthogonal axes remain
    available only as an explicit custom delivered-image convention.
    """

    convention_key = str(convention).strip().lower()
    if convention_key not in SUPPORTED_GROUND_RESOLUTION_CONVENTIONS:
        raise ValueError(
            f"ground_resolution_convention must be one of {sorted(SUPPORTED_GROUND_RESOLUTION_CONVENTIONS)}."
        )
    range_width = _finite_width(slant_range_resolution_m, "slant_range_resolution_m")
    azimuth_width = _finite_width(slant_azimuth_resolution_m, "slant_azimuth_resolution_m")
    criterion = str(resolution_criterion).strip().lower().replace("-", "_").replace(" ", "_")
    weight = _PROCESSING_WEIGHT_ALIASES.get(
        str(processing_weight).strip().lower().replace("-", "_").replace(" ", "_"),
        str(processing_weight).strip().lower(),
    )
    if criterion not in {"ideal", "three_db_width", "power_half_width", "custom"}:
        raise ValueError(
            "resolution_criterion must be ideal, three_db_width, power_half_width, or custom."
        )
    if weight not in SUPPORTED_HALF_POWER_WINDOWS and criterion != "custom":
        raise ValueError(
            "processing_weight must be uniform, hamming, or hann for a standard ground response; "
            "use custom for an external impulse response."
        )
    normal = _normal_from_inputs(surface_normal_ecef, latitude_deg, longitude_deg)
    row_axis = _unit(row_axis_ecef, "row_axis_ecef")
    col_axis = _unit(col_axis_ecef, "col_axis_ecef")
    if require_orthogonal_slant_axes and abs(float(row_axis @ col_axis)) > 1.0e-10:
        raise ValueError("physical slant range and azimuth axes must be orthogonal within 1e-10.")
    tangent_range = row_axis - float(row_axis @ normal) * normal
    tangent_range_norm = float(np.linalg.norm(tangent_range))
    if tangent_range_norm <= 1.0e-10:
        raise ValueError("row_axis_ecef has no horizontal projection; ground range is undefined at nadir.")
    ground_range = tangent_range / tangent_range_norm
    ground_azimuth = _unit(np.cross(normal, ground_range), "ground azimuth direction")
    projection = np.array(
        [
            [float(ground_range @ row_axis), float(ground_range @ col_axis)],
            [float(ground_azimuth @ row_axis), float(ground_azimuth @ col_axis)],
        ],
        dtype=float,
    )
    determinant = float(np.linalg.det(projection))
    if abs(determinant) <= _EPS:
        raise ValueError("row_axis_ecef and col_axis_ecef do not span the local ground plane.")
    area_jacobian = 1.0 / abs(determinant)
    legacy_ground = (
        _finite_width(legacy_ground_range_resolution_m, "legacy_ground_range_resolution_m")
        if legacy_ground_range_resolution_m is not None
        else range_width / tangent_range_norm
    )
    if criterion == "custom" or weight not in SUPPORTED_HALF_POWER_WINDOWS:
        reason = "custom or nonstandard impulse response requires an external ground response model"
        return SARGroundResponse(
            convention=convention_key,
            disposition="unavailable",
            reason=reason,
            slant_range_resolution_m=range_width,
            slant_azimuth_resolution_m=azimuth_width,
            ground_range_resolution_m=None,
            ground_azimuth_resolution_m=None,
            coarser_resolution_m=None,
            slant_range_axis_ecef=tuple(float(value) for value in row_axis),
            slant_azimuth_axis_ecef=tuple(float(value) for value in col_axis),
            ground_range_axis_ecef=tuple(float(value) for value in ground_range),
            ground_azimuth_axis_ecef=tuple(float(value) for value in ground_azimuth),
            provenance={
                "model": SAR_GROUND_RESPONSE_MODEL,
                "source": "axis_entrypoint",
                "surface_model": "WGS84_geodetic_tangent_plane",
                "resolution_criterion": criterion,
                "processing_weight": weight,
                "projection_matrix": projection.tolist(),
            },
            projection_matrix=(
                (float(projection[0, 0]), float(projection[0, 1])),
                (float(projection[1, 0]), float(projection[1, 1])),
            ),
            ground_area_jacobian=area_jacobian,
            legacy_ground_range_resolution_m=legacy_ground,
        )
    if criterion == "ideal" and weight != "uniform":
        raise ValueError(
            "ideal resolution_criterion preserves the uniform legacy width; "
            "select three_db_width/power_half_width for Hamming or Hann processing."
        )
    default_factor = 1.0 if criterion == "ideal" else _power_half_width_factor(weight)
    range_factor = default_factor if range_width_factor is None else _finite_width(range_width_factor, "range_width_factor")
    azimuth_factor = default_factor if azimuth_width_factor is None else _finite_width(azimuth_width_factor, "azimuth_width_factor")
    ground_range_width = _half_power_cut_width(
        ground_direction_ecef=ground_range,
        slant_range_axis_ecef=row_axis,
        slant_azimuth_axis_ecef=col_axis,
        slant_range_width_m=range_width,
        slant_azimuth_width_m=azimuth_width,
        processing_weight=weight,
        range_width_factor=range_factor,
        azimuth_width_factor=azimuth_factor,
        widths_are_half_power=criterion != "ideal",
    )
    ground_azimuth_width = _half_power_cut_width(
        ground_direction_ecef=ground_azimuth,
        slant_range_axis_ecef=row_axis,
        slant_azimuth_axis_ecef=col_axis,
        slant_range_width_m=range_width,
        slant_azimuth_width_m=azimuth_width,
        processing_weight=weight,
        range_width_factor=range_factor,
        azimuth_width_factor=azimuth_factor,
        widths_are_half_power=criterion != "ideal",
    )
    return SARGroundResponse(
        convention=convention_key,
        disposition="available",
        reason=None,
        slant_range_resolution_m=range_width,
        slant_azimuth_resolution_m=azimuth_width,
        ground_range_resolution_m=ground_range_width,
        ground_azimuth_resolution_m=ground_azimuth_width,
        coarser_resolution_m=max(ground_range_width, ground_azimuth_width),
        slant_range_axis_ecef=tuple(float(value) for value in row_axis),
        slant_azimuth_axis_ecef=tuple(float(value) for value in col_axis),
        ground_range_axis_ecef=tuple(float(value) for value in ground_range),
        ground_azimuth_axis_ecef=tuple(float(value) for value in ground_azimuth),
        provenance={
            "model": SAR_GROUND_RESPONSE_MODEL,
            "source": "axis_entrypoint",
            "surface_model": "WGS84_geodetic_tangent_plane",
            "response_model": "separable_continuous_cosine_window_power_half_width",
            "resolution_criterion": criterion,
            "processing_weight": weight,
            "projection_matrix": projection.tolist(),
            "axes_units": "unit ECEF vectors; widths in metres",
        },
        projection_matrix=(
            (float(projection[0, 0]), float(projection[0, 1])),
            (float(projection[1, 0]), float(projection[1, 1])),
        ),
        ground_area_jacobian=area_jacobian,
        legacy_ground_range_resolution_m=legacy_ground,
        ground_response_area_m2=range_width * azimuth_width * area_jacobian,
        coarser_resolution_label="max_ground_range_and_ground_azimuth_named_cuts",
        range_width_factor=range_factor,
        azimuth_width_factor=azimuth_factor,
    )


def derive_sar_ground_response(
    *,
    convention: str,
    target_ecef_km: Sequence[float],
    observer_ecef_history_km: Sequence[Sequence[float]],
    line_of_sight_ecef_history: Sequence[Sequence[float]],
    aperture_sample_times_s: Sequence[float],
    slant_range_resolution_m: float,
    slant_azimuth_resolution_m: float,
    resolution_criterion: str,
    processing_weight: str,
    aperture_start_s: float,
    aperture_end_s: float,
    range_width_factor: float | None = None,
    azimuth_width_factor: float | None = None,
) -> SARGroundResponse:
    """Derive two WGS84 tangent-plane half-power cuts from an aperture.

    The normalized finite-aperture LOS/Doppler gradient, projected
    perpendicular to midpoint LOS, supplies an orthogonal slant azimuth axis.
    The ground range axis is the LOS projection into the WGS84 tangent plane
    and the ground azimuth axis is its tangent-plane perpendicular, so squint
    coupling survives in the physical ground projection rather than
    contaminating the slant Col.

    ``range_width_factor`` and ``azimuth_width_factor`` may be supplied when
    the payload has an explicit standard-window directional calibration.  The
    widths themselves remain the already modeled point-specific slant FWHMs;
    the factors are retained as provenance and are never divided out a second
    time.  The selected processing window's intrinsic half-power crossing is
    used to normalize the coupled physical cuts.
    """

    convention = str(convention).strip().lower()
    if convention not in SUPPORTED_GROUND_RESOLUTION_CONVENTIONS:
        raise ValueError(
            f"ground_resolution_convention must be one of {sorted(SUPPORTED_GROUND_RESOLUTION_CONVENTIONS)}."
        )
    slant_range = _finite_width(slant_range_resolution_m, "slant_range_resolution_m")
    slant_azimuth = _finite_width(slant_azimuth_resolution_m, "slant_azimuth_resolution_m")
    start = _finite(aperture_start_s, "aperture_start_s")
    end = _finite(aperture_end_s, "aperture_end_s")
    if end <= start:
        raise ValueError("aperture_end_s must exceed aperture_start_s.")
    times = np.asarray(aperture_sample_times_s, dtype=float).reshape(-1)
    if times.size < 2 or not np.all(np.isfinite(times)) or np.any(np.diff(times) <= 0.0):
        return _unavailable(
            convention=convention,
            reason="aperture_baseline_degenerate",
            slant_range_width_m=slant_range,
            slant_azimuth_width_m=slant_azimuth,
            provenance={"model": SAR_GROUND_RESPONSE_MODEL, "source": "retained_trajectory_ecef"},
        )
    if times[0] < start - _EPS or times[-1] > end + _EPS:
        return _unavailable(
            convention=convention,
            reason="aperture_samples_outside_interval",
            slant_range_width_m=slant_range,
            slant_azimuth_width_m=slant_azimuth,
            provenance={"model": SAR_GROUND_RESPONSE_MODEL, "source": "retained_trajectory_ecef"},
        )
    criterion_key = str(resolution_criterion).strip().lower().replace("-", "_").replace(" ", "_")
    if (
        convention == DIRECTIONAL_HALF_POWER_CONVENTION
        and criterion_key not in SUPPORTED_HALF_POWER_CRITERIA
        and criterion_key != "custom"
    ):
        return _unavailable(
            convention=convention,
            reason="unsupported_half_power_resolution_criterion",
            slant_range_width_m=slant_range,
            slant_azimuth_width_m=slant_azimuth,
            provenance={
                "model": SAR_GROUND_RESPONSE_MODEL,
                "source": "retained_trajectory_ecef",
                "resolution_criterion": criterion_key,
            },
        )
    weight = _PROCESSING_WEIGHT_ALIASES.get(
        str(processing_weight).strip().lower().replace("-", "_").replace(" ", "_"),
        str(processing_weight).strip().lower(),
    )
    if (
        convention == DIRECTIONAL_HALF_POWER_CONVENTION
        and weight not in SUPPORTED_HALF_POWER_WINDOWS
        and criterion_key != "custom"
    ):
        return _unavailable(
            convention=convention,
            reason="unsupported_half_power_processing_window",
            slant_range_width_m=slant_range,
            slant_azimuth_width_m=slant_azimuth,
            provenance={
                "model": SAR_GROUND_RESPONSE_MODEL,
                "source": "retained_trajectory_ecef",
                "processing_weight": weight,
            },
        )
    observers = _coerce_history(observer_ecef_history_km, "observer_ecef_history_km")
    los_history = _coerce_history(line_of_sight_ecef_history, "line_of_sight_ecef_history")
    if observers.shape[0] != los_history.shape[0] or observers.shape[0] != times.size:
        return _unavailable(
            convention=convention,
            reason="aperture_history_length_mismatch",
            slant_range_width_m=slant_range,
            slant_azimuth_width_m=slant_azimuth,
            provenance={"model": SAR_GROUND_RESPONSE_MODEL, "source": "retained_trajectory_ecef"},
        )
    try:
        los_unit_history = np.vstack(
            [_unit(vector, "line_of_sight_ecef_history") for vector in los_history]
        )
    except ValueError as exc:
        return _unavailable(
            convention=convention,
            reason="target_geometry_unavailable",
            slant_range_width_m=slant_range,
            slant_azimuth_width_m=slant_azimuth,
            provenance={
                "model": SAR_GROUND_RESPONSE_MODEL,
                "source": "retained_trajectory_ecef",
                "error": str(exc),
            },
        )
    midpoint_time = 0.5 * (start + end)
    try:
        target = np.asarray(target_ecef_km, dtype=float).reshape(3)
        normal = _normal_ecef(target)
        # Use the physical aperture midpoint rather than the central array
        # element.  The latter is biased for even or nonuniform retained
        # samples and can rotate both the row projection and its ground cut.
        los = _unit_history_at(times, los_unit_history, midpoint_time)
    except ValueError as exc:
        return _unavailable(
            convention=convention,
            reason=(
                "aperture_midpoint_unavailable"
                if "midpoint" in str(exc)
                else "target_geometry_unavailable"
            ),
            slant_range_width_m=slant_range,
            slant_azimuth_width_m=slant_azimuth,
            provenance={
                "model": SAR_GROUND_RESPONSE_MODEL,
                "source": "retained_trajectory_ecef",
                "error": str(exc),
            },
        )
    # The slant range sign is irrelevant to widths; orient it from the target
    # toward the observer so its provenance agrees with a conventional image
    # range look vector.
    slant_range_axis = -los
    tangent_range = slant_range_axis - float(slant_range_axis @ normal) * normal
    tangent_range_norm = float(np.linalg.norm(tangent_range))
    if tangent_range_norm <= 1.0e-10:
        return _unavailable(
            convention=convention,
            reason="ground_range_axis_degenerate_near_nadir",
            slant_range_width_m=slant_range,
            slant_azimuth_width_m=slant_azimuth,
            provenance={
                "model": SAR_GROUND_RESPONSE_MODEL,
                "source": "retained_trajectory_ecef",
                "incidence_projection_norm": tangent_range_norm,
            },
        )
    ground_range_axis = tangent_range / tangent_range_norm

    # Use endpoint unit-LOS gradients first.  If the supplied aperture has a
    # symmetric or numerically collapsed endpoint gradient, use the centered
    # derivative so a valid local aperture is not rejected merely because of
    # cancellation.
    observer_baseline = observers[-1] - observers[0]
    # The finite-aperture azimuth direction is the Doppler/LOS gradient, not
    # the raw observer displacement.  Normalize each LOS sample first and
    # remove its radial component relative to midpoint LOS.  A large radial
    # velocity at squint therefore cannot rotate the image Col axis.
    los_baseline = los_unit_history[-1] - los_unit_history[0]
    baseline_source = "endpoint_unit_los_gradient"
    midpoint_index = times.size // 2
    if float(np.linalg.norm(los_baseline)) <= 1.0e-10:
        if 0 < midpoint_index < times.size - 1:
            baseline_source = "centered_unit_los_gradient"
        else:
            baseline_source = "no_unit_los_gradient"
    try:
        _derived_range_axis, slant_azimuth_axis = derive_orthogonal_slant_image_basis(
            line_of_sight_ecef=los,
            line_of_sight_history_ecef=los_unit_history,
        )
    except ValueError:
        return _unavailable(
            convention=convention,
            reason="aperture_baseline_degenerate",
            slant_range_width_m=slant_range,
            slant_azimuth_width_m=slant_azimuth,
            provenance={
                "model": SAR_GROUND_RESPONSE_MODEL,
                "source": "retained_trajectory_ecef",
                "baseline_source": baseline_source,
            },
        )
    ground_azimuth_axis = _unit(np.cross(normal, ground_range_axis), "ground azimuth axis")
    # ``range_projection`` is the legacy contract: preserve the historical
    # slant-range secant and slant-plane azimuth width exactly.  The physical
    # coupled cuts are opt-in under ``directional_half_power``.
    if convention == RANGE_PROJECTION_CONVENTION:
        determinant = float(
            np.linalg.det(
                np.array(
                    [
                        [ground_range_axis @ slant_range_axis, ground_range_axis @ slant_azimuth_axis],
                        [ground_azimuth_axis @ slant_range_axis, ground_azimuth_axis @ slant_azimuth_axis],
                    ],
                    dtype=float,
                )
            )
        )
        if abs(determinant) <= _EPS:
            return _unavailable(
                convention=convention,
                reason="ground_direction_projection_unavailable",
                slant_range_width_m=slant_range,
                slant_azimuth_width_m=slant_azimuth,
                provenance={"model": SAR_GROUND_RESPONSE_MODEL, "source": "retained_trajectory_ecef"},
            )
        projection = np.array(
            [
                [ground_range_axis @ slant_range_axis, ground_range_axis @ slant_azimuth_axis],
                [ground_azimuth_axis @ slant_range_axis, ground_azimuth_axis @ slant_azimuth_axis],
            ],
            dtype=float,
        )
        return SARGroundResponse(
            convention=convention,
            disposition="available",
            reason=None,
            slant_range_resolution_m=slant_range,
            slant_azimuth_resolution_m=slant_azimuth,
            ground_range_resolution_m=slant_range / tangent_range_norm,
            ground_azimuth_resolution_m=slant_azimuth,
            coarser_resolution_m=max(slant_range / tangent_range_norm, slant_azimuth),
            slant_range_axis_ecef=tuple(float(value) for value in slant_range_axis),
            slant_azimuth_axis_ecef=tuple(float(value) for value in slant_azimuth_axis),
            ground_range_axis_ecef=tuple(float(value) for value in ground_range_axis),
            ground_azimuth_axis_ecef=tuple(float(value) for value in ground_azimuth_axis),
            provenance={
                "model": SAR_GROUND_RESPONSE_MODEL,
                "source": "retained_trajectory_ecef",
                "surface_model": "WGS84_geodetic_tangent_plane",
                "response_model": "legacy_slant_over_sin_incidence",
                "baseline_source": baseline_source,
                "incidence_projection_norm": tangent_range_norm,
                "axes_units": "unit ECEF vectors; widths in metres",
            },
            projection_matrix=(
                (float(projection[0, 0]), float(projection[0, 1])),
                (float(projection[1, 0]), float(projection[1, 1])),
            ),
            ground_area_jacobian=1.0 / abs(determinant),
            legacy_ground_range_resolution_m=slant_range / tangent_range_norm,
            ground_response_area_m2=slant_range * slant_azimuth / abs(determinant),
        )
    try:
        result = compute_sar_ground_response(
            convention=convention,
            row_axis_ecef=slant_range_axis,
            col_axis_ecef=slant_azimuth_axis,
            surface_normal_ecef=normal,
            slant_range_resolution_m=slant_range,
            slant_azimuth_resolution_m=slant_azimuth,
            resolution_criterion=criterion_key,
            processing_weight=processing_weight,
            legacy_ground_range_resolution_m=slant_range / tangent_range_norm,
            range_width_factor=range_width_factor,
            azimuth_width_factor=azimuth_width_factor,
        )
    except ValueError as exc:
        return _unavailable(
            convention=convention,
            reason="ground_direction_projection_unavailable",
            slant_range_width_m=slant_range,
            slant_azimuth_width_m=slant_azimuth,
            provenance={
                "model": SAR_GROUND_RESPONSE_MODEL,
                "source": "retained_trajectory_ecef",
                "baseline_source": baseline_source,
                "error": str(exc),
            },
        )
    provenance = dict(result.provenance)
    provenance.update(
        {
            "source": "retained_trajectory_ecef",
            "surface_model": "WGS84_geodetic_tangent_plane",
            "aperture_start_s": start,
            "aperture_end_s": end,
            "midpoint_time_s": midpoint_time,
            "sample_count": int(times.size),
            "baseline_source": baseline_source,
            "observer_baseline_m": float(np.linalg.norm(observer_baseline) * 1000.0),
            "los_baseline_norm": float(np.linalg.norm(los_baseline)),
            "incidence_projection_norm": tangent_range_norm,
            "surface_normal_ecef": tuple(float(value) for value in normal),
            "slant_range_axis_ecef": tuple(float(value) for value in slant_range_axis),
            "slant_azimuth_axis_ecef": tuple(float(value) for value in slant_azimuth_axis),
            "ground_range_axis_ecef": tuple(float(value) for value in ground_range_axis),
            "ground_azimuth_axis_ecef": tuple(float(value) for value in ground_azimuth_axis),
            "range_width_factor": (
                result.range_width_factor
                if result.range_width_factor is not None
                else range_width_factor
            ),
            "azimuth_width_factor": (
                result.azimuth_width_factor
                if result.azimuth_width_factor is not None
                else azimuth_width_factor
            ),
        }
    )
    return replace(result, provenance=provenance)


__all__ = [
    "DIRECTIONAL_HALF_POWER_CONVENTION",
    "RANGE_PROJECTION_CONVENTION",
    "SAR_GROUND_RESPONSE_MODEL",
    "SARGroundResponse",
    "SUPPORTED_GROUND_RESOLUTION_CONVENTIONS",
    "SUPPORTED_HALF_POWER_CRITERIA",
    "SUPPORTED_HALF_POWER_WINDOWS",
    "compute_sar_ground_response",
    "derive_sar_ground_response",
    "derive_orthogonal_slant_image_basis",
    "derive_slant_image_basis_from_arp",
    "wgs84_geodetic_normal_ecef",
]
