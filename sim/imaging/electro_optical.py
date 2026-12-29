"""Directional first-order EO quality models for completed-run analysis.

The model is deliberately independent of propagation. A completed trajectory
post-processor supplies slant range, incidence, ground velocity, and optional
pointing or response evidence. The output keeps detector sampling,
diffraction, exposure smear, jitter, and measured response contributions
separate so a review query can explain the reported resolution.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np

from sim.numeric_backend import DEFAULT_RUST
from sim.utils.geodesy import (
    ecef_to_enu_rotation,
    ecef_to_geodetic_deg_km,
)

EO_MODEL_VERSION = "oel.electro-optical-resolution.v1"
_MODES = frozenset({"framing", "pushbroom"})
_CRITERIA = frozenset({"fwhm", "width_at_level"})
_RESOLUTION_CRITERIA = frozenset(
    {
        "first_order_diffraction_sampling",
        "measured_response",
        "optics_detector_motion_fwhm",
    }
)
# Circular-aperture intensity FWHM diameter approximation.  This is used only
# by the explicit optics+detector+motion criterion; the legacy first-order
# diffraction term retains its 1.22 Airy-diameter convention.
_DIFFRACTION_FWHM_FACTOR = 1.028
_SIGMA_TO_FWHM = 2.0 * math.sqrt(2.0 * math.log(2.0))
_EO_FOV_FIELDS = frozenset(
    {
        "kind",
        "half_angle_rad",
        "fov_half_angle_rad",
        "horizontal_half_angle_rad",
        "vertical_half_angle_rad",
        "cross_track_half_angle_rad",
        "along_track_half_angle_rad",
        "x_half_angle_rad",
        "y_half_angle_rad",
        "half_angle_deg",
        "fov_half_angle_deg",
        "horizontal_half_angle_deg",
        "vertical_half_angle_deg",
        "cross_track_half_angle_deg",
        "along_track_half_angle_deg",
        "x_half_angle_deg",
        "y_half_angle_deg",
    }
)
_EO_FOV_KINDS = frozenset({"rectangular_hard_fov", "pushbroom_hard_fov", "axisymmetric_hard_cone"})


class DetectorFootprintUnavailableError(ValueError):
    """A valid detector ray has no WGS84 footprint at this sample.

    This remains a ``ValueError`` for callers that use the low-level
    projection helper directly.  Native observation evaluation catches only
    this typed condition and records an unavailable-resolution sample; invalid
    payloads, rotations, pitches, and unrelated geometry errors still raise.
    """


def _finite(value: Any, field: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{field} must be a finite number.")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{field} must be a finite number.")
    return result


def _positive(value: Any, field: str) -> float:
    result = _finite(value, field)
    if result <= 0.0:
        raise ValueError(f"{field} must be positive.")
    return result


def _nonnegative(value: Any, field: str) -> float:
    result = _finite(value, field)
    if result < 0.0:
        raise ValueError(f"{field} must be nonnegative.")
    return result


def _text(value: Any, field: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field} must be a non-empty string.")
    return value.strip()


def _reject_unknown(raw: Mapping[str, Any], allowed: set[str], field: str) -> None:
    unknown = sorted(set(raw) - allowed)
    if unknown:
        raise ValueError(f"{field} contains unknown fields: {', '.join(unknown)}.")


def _optional_positive(raw: Mapping[str, Any], key: str, field: str) -> float | None:
    if raw.get(key) is None:
        return None
    return _positive(raw[key], f"{field}.{key}")


def _parse_fov_definition(raw: Mapping[str, Any]) -> tuple[str, float, float] | None:
    """Normalize the evaluator's hard-FOV aliases for direct EO use.

    The evaluator owns interval discovery, but the EO model also needs the
    normalized optics contract when it is called directly for a quality
    ledger.  Keeping this parser here lets a raw payload containing ``fov``
    pass through the strict payload constructor without silently discarding
    the scene-edge acceptance rule.
    """

    direct_keys = _EO_FOV_FIELDS - {"kind"}
    candidate: Any = raw.get("fov", raw.get("pattern"))
    if candidate is None and any(key in raw for key in direct_keys):
        candidate = {key: raw[key] for key in _EO_FOV_FIELDS if key in raw}
        if raw.get("kind") in _EO_FOV_KINDS:
            candidate["kind"] = raw["kind"]
    if candidate is None:
        return None
    if isinstance(candidate, (int, float)) and not isinstance(candidate, bool):
        candidate = {"half_angle_rad": candidate}
    if not isinstance(candidate, Mapping):
        raise ValueError("sensor.fov must be a mapping or a numeric half-angle.")
    value = dict(candidate)
    unknown = sorted(set(value) - _EO_FOV_FIELDS)
    if unknown:
        raise ValueError(f"sensor.fov contains unknown fields: {', '.join(unknown)}.")
    kind = str(value.get("kind", "rectangular_hard_fov")).strip().lower()
    if kind in {"rectangular", "rectangular_hard_fov"}:
        kind = "rectangular_hard_fov"
    elif kind in {"pushbroom", "pushbroom_hard_fov"}:
        kind = "pushbroom_hard_fov"
    elif kind in {"axisymmetric", "axisymmetric_hard_cone", "cone"}:
        kind = "axisymmetric_hard_cone"
    else:
        raise ValueError(f"Unsupported sensor.fov kind {kind!r}.")

    def first(keys: Sequence[str], *, degrees: bool = False) -> float | None:
        present = [key for key in keys if value.get(key) is not None]
        if len(present) > 1:
            raise ValueError(f"sensor.fov declares multiple aliases for one angle: {present}")
        if not present:
            return None
        result = _nonnegative(value[present[0]], f"sensor.fov.{present[0]}")
        return math.radians(result) if degrees else result

    common_rad = first(("half_angle_rad", "fov_half_angle_rad"))
    common_deg = first(("half_angle_deg", "fov_half_angle_deg"), degrees=True)
    if common_rad is not None and common_deg is not None:
        raise ValueError("sensor.fov declares both radian and degree half-angle fields.")
    common = common_rad if common_rad is not None else common_deg
    horizontal_rad = first(("horizontal_half_angle_rad", "cross_track_half_angle_rad", "x_half_angle_rad"))
    vertical_rad = first(("vertical_half_angle_rad", "along_track_half_angle_rad", "y_half_angle_rad"))
    horizontal_deg = first(
        ("horizontal_half_angle_deg", "cross_track_half_angle_deg", "x_half_angle_deg"),
        degrees=True,
    )
    vertical_deg = first(
        ("vertical_half_angle_deg", "along_track_half_angle_deg", "y_half_angle_deg"),
        degrees=True,
    )
    if horizontal_rad is not None and horizontal_deg is not None:
        raise ValueError("sensor.fov declares both radian and degree horizontal half-angle fields.")
    if vertical_rad is not None and vertical_deg is not None:
        raise ValueError("sensor.fov declares both radian and degree vertical half-angle fields.")
    horizontal = horizontal_rad if horizontal_rad is not None else horizontal_deg
    vertical = vertical_rad if vertical_rad is not None else vertical_deg
    if common is not None:
        if horizontal is not None or vertical is not None:
            raise ValueError("sensor.fov cannot combine a common half-angle with rectangular angles.")
        horizontal = vertical = common
    if horizontal is None or vertical is None:
        raise ValueError("sensor.fov requires a half-angle or both horizontal and vertical half-angles.")
    if not (0.0 < horizontal < 0.5 * math.pi and 0.0 < vertical < 0.5 * math.pi):
        raise ValueError("sensor.fov half-angles must lie strictly within (0, pi/2).")
    if kind == "axisymmetric_hard_cone" and abs(horizontal - vertical) > 1.0e-12:
        raise ValueError("sensor.fov axisymmetric cone requires equal half-angles.")
    return kind, float(horizontal), float(vertical)


def _profile_width(offsets_m: np.ndarray, values: np.ndarray, level: float) -> float:
    """Return the width of the central response at a normalized level."""

    if offsets_m.ndim != 1 or values.ndim != 1 or offsets_m.size != values.size:
        raise ValueError("Measured response offsets and values must have equal one-dimensional shape.")
    if offsets_m.size < 3 or np.any(np.diff(offsets_m) <= 0.0):
        raise ValueError("Measured response offsets must contain at least three strictly increasing samples.")
    if np.any(~np.isfinite(offsets_m)) or np.any(~np.isfinite(values)) or np.any(values < 0.0):
        raise ValueError("Measured response samples must be finite and nonnegative.")
    peak_index = int(np.argmax(values))
    peak = float(values[peak_index])
    if peak <= 0.0:
        raise ValueError("Measured response must contain a positive peak.")
    normalized = values / peak
    # A clipped profile cannot establish a width: the requested level must be
    # crossed on both sides of the peak, rather than merely remaining above the
    # level at a profile boundary.  Treating a boundary as a crossing would
    # turn an unknown response width into the arbitrary extent of the sample.
    # Walk from the peak to the first crossing on each side.  Taking the first
    # and last samples above the level across the entire profile would merge a
    # high sidelobe into the main lobe and report a non-physical width.
    left_index = peak_index
    while left_index > 0 and normalized[left_index - 1] >= level:
        left_index -= 1
    right_index = peak_index
    while right_index < values.size - 1 and normalized[right_index + 1] >= level:
        right_index += 1
    if left_index == 0 or right_index == values.size - 1:
        raise ValueError("Measured response does not cross the requested level on both sides of its peak.")

    x0, x1 = float(offsets_m[left_index - 1]), float(offsets_m[left_index])
    y0, y1 = float(normalized[left_index - 1]), float(normalized[left_index])
    left = x0 + (level - y0) * (x1 - x0) / (y1 - y0)
    x0, x1 = float(offsets_m[right_index]), float(offsets_m[right_index + 1])
    y0, y1 = float(normalized[right_index]), float(normalized[right_index + 1])
    right = x0 + (level - y0) * (x1 - x0) / (y1 - y0)
    width = right - left
    if not math.isfinite(width) or width <= 0.0:
        raise ValueError("Measured response width must be positive.")
    return float(width)


def _optics_detector_motion_fwhm(
    *,
    optical_fwhm_m: float,
    detector_ifov_m: float,
    motion_width_m: float,
) -> float:
    """Compose Gaussian optics, detector IFOV, and motion square LSFs.

    This is the production owner for the explicit ``optics_detector_motion_fwhm``
    criterion.  It intentionally uses detector IFOV/footprint, not detector
    sampling pitch or pushbroom line cadence.  A measured system response is a
    separate criterion and is not passed through this composition, preventing
    integration smear from being counted twice.
    """

    optical_fwhm = _positive(optical_fwhm_m, "optical_fwhm_m")
    detector_width = _positive(detector_ifov_m, "detector_ifov_m")
    motion_width = _nonnegative(motion_width_m, "motion_width_m")
    sigma = optical_fwhm / _SIGMA_TO_FWHM
    positive_components = [optical_fwhm, detector_width]
    if motion_width > 1.0e-12:
        positive_components.append(motion_width)
    # Keep the numerical convolution deterministic while resolving the
    # narrowest component.  The result is a criterion calculation, not a fit.
    spacing = min(0.1, min(positive_components) / 32.0)
    spacing = max(spacing, 0.005)
    extent = max(8.0 * sigma, 0.5 * (detector_width + motion_width) + 8.0 * sigma) + 2.0 * spacing
    count = max(16, int(round(2.0 * extent / spacing)))
    spacing = 2.0 * extent / count
    offsets = np.linspace(-extent, extent, count + 1, dtype=float)
    optical = np.exp(-0.5 * (offsets / sigma) ** 2)
    detector = np.where(np.abs(offsets) <= 0.5 * detector_width, 1.0, 0.0)

    def compose(
        first: np.ndarray, second: np.ndarray, first_start: float, second_start: float
    ) -> tuple[np.ndarray, float]:
        values = np.convolve(first, second) * spacing
        return values, first_start + second_start

    values, start = compose(optical, detector, float(offsets[0]), float(offsets[0]))
    if motion_width > 1.0e-12:
        motion = np.where(np.abs(offsets) <= 0.5 * motion_width, 1.0, 0.0)
        values, start = compose(values, motion, start, float(offsets[0]))
    response_offsets = start + spacing * np.arange(values.size, dtype=float)
    return _profile_width(response_offsets, values, 0.5)


@dataclass(frozen=True)
class MeasuredResponse:
    """Optional measured system response width for each image direction."""

    criterion: str = "fwhm"
    level: float = 0.5
    cross_track_width_m: float | None = None
    along_track_width_m: float | None = None
    cross_track_offsets_m: np.ndarray | None = None
    cross_track_values: np.ndarray | None = None
    along_track_offsets_m: np.ndarray | None = None
    along_track_values: np.ndarray | None = None
    source_id: str | None = None

    def __post_init__(self) -> None:
        criterion = str(self.criterion or "").strip().lower()
        if criterion not in _CRITERIA:
            raise ValueError(f"criterion must be one of {sorted(_CRITERIA)}.")
        level = _finite(self.level, "level")
        if not 0.0 < level < 1.0:
            raise ValueError("level must lie strictly between 0 and 1.")
        if criterion == "fwhm" and level != 0.5:
            raise ValueError("fwhm requires level 0.5. Use width_at_level for other levels.")
        object.__setattr__(self, "criterion", criterion)
        object.__setattr__(self, "level", level)
        for name in ("cross_track_width_m", "along_track_width_m"):
            value = getattr(self, name)
            if value is not None:
                object.__setattr__(self, name, _positive(value, name))
        if self.source_id is not None:
            object.__setattr__(self, "source_id", _text(self.source_id, "source_id"))
        for axis in ("cross_track", "along_track"):
            offsets = getattr(self, f"{axis}_offsets_m")
            values = getattr(self, f"{axis}_values")
            if (offsets is None) != (values is None):
                raise ValueError(f"{axis}_track_offsets_m and {axis}_track_values must be supplied together.")
            if offsets is not None:
                offsets_array = np.asarray(offsets, dtype=float).reshape(-1)
                values_array = np.asarray(values, dtype=float).reshape(-1)
                if offsets_array.size < 3 or values_array.shape != offsets_array.shape:
                    raise ValueError(f"{axis} track response samples must have equal length >= 3.")
                if not np.all(np.isfinite(offsets_array)) or not np.all(np.isfinite(values_array)):
                    raise ValueError(f"{axis} track response samples must be finite.")
                if np.any(np.diff(offsets_array) <= 0.0):
                    raise ValueError(f"{axis} track response offsets must be strictly increasing.")
                object.__setattr__(self, f"{axis}_offsets_m", offsets_array.copy())
                object.__setattr__(self, f"{axis}_values", values_array.copy())
        if (
            self.cross_track_width_m is None
            and self.cross_track_offsets_m is None
            and self.along_track_width_m is None
            and self.along_track_offsets_m is None
        ):
            raise ValueError("Measured response must supply a width or profile for at least one axis.")

    @classmethod
    def from_mapping(cls, data: Mapping[str, Any]) -> MeasuredResponse:
        raw = dict(data)
        _reject_unknown(
            raw,
            {
                "criterion",
                "level",
                "cross_track_width_m",
                "along_track_width_m",
                "cross_track_offsets_m",
                "cross_track_values",
                "along_track_offsets_m",
                "along_track_values",
                "source_id",
            },
            "measured_response",
        )
        return cls(**raw)

    def width(self, axis: str) -> float | None:
        normalized = str(axis).strip().lower()
        if normalized not in {"cross_track", "along_track"}:
            raise ValueError("axis must be cross_track or along_track.")
        direct = getattr(self, f"{normalized}_width_m")
        if direct is not None:
            return float(direct)
        offsets = getattr(self, f"{normalized}_offsets_m")
        values = getattr(self, f"{normalized}_values")
        if offsets is None or values is None:
            return None
        return _profile_width(np.asarray(offsets), np.asarray(values), self.level)

    def to_dict(self) -> dict[str, Any]:
        return {
            "criterion": self.criterion,
            "level": self.level,
            "cross_track_width_m": self.width("cross_track"),
            "along_track_width_m": self.width("along_track"),
            "source_id": self.source_id,
        }


@dataclass(frozen=True)
class EOPayload:
    """EO payload parameters in SI units."""

    sensor_id: str
    mode: str
    wavelength_m: float
    aperture_cross_m: float
    aperture_along_m: float
    focal_length_m: float
    detector_pitch_cross_m: float
    detector_pitch_along_m: float
    nominal_exposure_s: float | None = None
    line_period_s: float | None = None
    line_exposure_s: float | None = None
    line_count: int | None = None
    line_bin_count: int | None = None
    response: MeasuredResponse | None = None
    resolution_criterion: str | None = None
    fov_kind: str | None = None
    fov_horizontal_half_angle_rad: float | None = None
    fov_vertical_half_angle_rad: float | None = None
    # Optional fields are appended to preserve the established positional
    # constructor order for callers that instantiate EOPayload directly.
    detector_ifov_cross_rad: float | None = None
    detector_ifov_along_rad: float | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "sensor_id", _text(self.sensor_id, "sensor_id"))
        mode = str(self.mode or "").strip().lower()
        if mode not in _MODES:
            raise ValueError(f"mode must be one of {sorted(_MODES)}.")
        object.__setattr__(self, "mode", mode)
        for name in (
            "wavelength_m",
            "aperture_cross_m",
            "aperture_along_m",
            "focal_length_m",
            "detector_pitch_cross_m",
            "detector_pitch_along_m",
        ):
            object.__setattr__(self, name, _positive(getattr(self, name), name))
        for name in ("detector_ifov_cross_rad", "detector_ifov_along_rad"):
            value = getattr(self, name)
            if value is not None:
                object.__setattr__(self, name, _positive(value, name))
        if (self.detector_ifov_cross_rad is None) != (self.detector_ifov_along_rad is None):
            raise ValueError("Both directional detector IFOV angles must be supplied together.")
        if self.nominal_exposure_s is not None:
            object.__setattr__(self, "nominal_exposure_s", _positive(self.nominal_exposure_s, "nominal_exposure_s"))
        if self.line_period_s is not None:
            object.__setattr__(self, "line_period_s", _positive(self.line_period_s, "line_period_s"))
        if self.line_exposure_s is not None:
            object.__setattr__(self, "line_exposure_s", _positive(self.line_exposure_s, "line_exposure_s"))
        if self.line_count is not None:
            if isinstance(self.line_count, bool) or not isinstance(self.line_count, int) or self.line_count < 1:
                raise ValueError("line_count must be a positive integer.")
        if self.line_bin_count is not None:
            if (
                isinstance(self.line_bin_count, bool)
                or not isinstance(self.line_bin_count, int)
                or self.line_bin_count < 1
            ):
                raise ValueError("line_bin_count must be a positive integer.")
        if (
            self.line_period_s is not None
            and self.line_exposure_s is not None
            and self.line_exposure_s > self.line_period_s
        ):
            raise ValueError("line_exposure_s must not exceed line_period_s.")
        if self.mode == "pushbroom" and self.line_period_s is None:
            raise ValueError("pushbroom payloads require line_period_s.")
        criterion = None if self.resolution_criterion is None else str(self.resolution_criterion).strip().lower()
        if criterion is not None and criterion not in _RESOLUTION_CRITERIA:
            raise ValueError(f"resolution_criterion must be one of {sorted(_RESOLUTION_CRITERIA)}.")
        if criterion == "optics_detector_motion_fwhm" and (
            self.detector_ifov_cross_rad is None or self.detector_ifov_along_rad is None
        ):
            raise ValueError("optics_detector_motion_fwhm requires both directional detector IFOV angles.")
        if criterion == "measured_response" and self.response is None:
            raise ValueError("measured_response resolution criterion requires measured_response.")
        object.__setattr__(self, "resolution_criterion", criterion)
        fov_kind = None if self.fov_kind is None else str(self.fov_kind).strip().lower()
        if fov_kind is not None and fov_kind not in _EO_FOV_KINDS:
            raise ValueError(f"fov_kind must be one of {sorted(_EO_FOV_KINDS)}.")
        fov_horizontal = self.fov_horizontal_half_angle_rad
        fov_vertical = self.fov_vertical_half_angle_rad
        if (fov_horizontal is None) != (fov_vertical is None):
            raise ValueError("Both directional FOV half-angles must be supplied together.")
        if fov_horizontal is not None:
            fov_horizontal = _positive(fov_horizontal, "fov_horizontal_half_angle_rad")
            fov_vertical = _positive(fov_vertical, "fov_vertical_half_angle_rad")
            if fov_horizontal >= 0.5 * math.pi or fov_vertical >= 0.5 * math.pi:
                raise ValueError("FOV half-angles must be strictly below pi/2.")
            if fov_kind is None:
                fov_kind = "rectangular_hard_fov"
            if fov_kind == "axisymmetric_hard_cone" and abs(fov_horizontal - fov_vertical) > 1.0e-12:
                raise ValueError("Axisymmetric FOV requires equal half-angles.")
        elif fov_kind is not None:
            raise ValueError("FOV kind requires directional half-angles.")
        object.__setattr__(self, "fov_kind", fov_kind)
        object.__setattr__(self, "fov_horizontal_half_angle_rad", fov_horizontal)
        object.__setattr__(self, "fov_vertical_half_angle_rad", fov_vertical)

    @classmethod
    def from_mapping(cls, data: Mapping[str, Any]) -> EOPayload:
        raw = dict(data)
        _reject_unknown(
            raw,
            {
                "sensor_id",
                "kind",
                "mode",
                "wavelength_nm",
                "wavelength_m",
                "aperture_m",
                "aperture_cross_m",
                "aperture_along_m",
                "focal_length_m",
                "detector_pitch_um",
                "detector_pitch_cross_um",
                "detector_pitch_along_um",
                "detector_ifov_urad",
                "detector_ifov_cross_urad",
                "detector_ifov_along_urad",
                "detector_ifov_cross_rad",
                "detector_ifov_along_rad",
                "nominal_exposure_s",
                "line_period_s",
                "line_exposure_s",
                "line_count",
                "line_bin_count",
                "line_to_line_bin_count",
                "detector_line_bin_count",
                "measured_response",
                "resolution_criterion",
                "fov",
                "pattern",
                *_EO_FOV_FIELDS,
            },
            "sensor",
        )
        aperture = _optional_positive(raw, "aperture_m", "sensor")
        if aperture is None and (raw.get("aperture_cross_m") is None or raw.get("aperture_along_m") is None):
            raise ValueError("sensor requires aperture_m or both aperture_cross_m and aperture_along_m.")
        pitch = _optional_positive(raw, "detector_pitch_um", "sensor")
        if pitch is None and (raw.get("detector_pitch_cross_um") is None or raw.get("detector_pitch_along_um") is None):
            raise ValueError("sensor requires detector_pitch_um or both directional detector pitches.")
        mode = (
            str(raw.get("mode") or ("framing" if raw.get("kind") in {"eo", "optical", "electro_optical"} else ""))
            .strip()
            .lower()
        )
        if mode in {"eo", "optical", "electro_optical"}:
            mode = "framing"
        wavelength_m = raw.get("wavelength_m")
        if wavelength_m is None:
            wavelength_m = _positive(raw.get("wavelength_nm"), "sensor.wavelength_nm") * 1.0e-9
        else:
            wavelength_m = _positive(wavelength_m, "sensor.wavelength_m")
        fov = _parse_fov_definition(raw)
        line_bin_values = [
            (key, raw[key])
            for key in ("line_bin_count", "line_to_line_bin_count", "detector_line_bin_count")
            if raw.get(key) is not None
        ]
        if len(line_bin_values) > 1:
            raise ValueError("sensor declares multiple aliases for line_bin_count.")
        line_bin_count = None if not line_bin_values else line_bin_values[0][1]
        if raw.get("detector_ifov_urad") is not None and (
            raw.get("detector_ifov_cross_urad") is not None or raw.get("detector_ifov_along_urad") is not None
        ):
            raise ValueError("sensor cannot combine detector_ifov_urad with directional detector IFOV fields.")
        common_ifov = raw.get("detector_ifov_urad")
        cross_ifov = raw.get("detector_ifov_cross_urad", common_ifov)
        along_ifov = raw.get("detector_ifov_along_urad", common_ifov)
        cross_ifov_rad = raw.get("detector_ifov_cross_rad")
        along_ifov_rad = raw.get("detector_ifov_along_rad")
        if cross_ifov_rad is not None and cross_ifov is not None:
            raise ValueError("sensor cannot combine detector_ifov_cross_rad and detector_ifov_cross_urad.")
        if along_ifov_rad is not None and along_ifov is not None:
            raise ValueError("sensor cannot combine detector_ifov_along_rad and detector_ifov_along_urad.")
        if (cross_ifov_rad is None) != (along_ifov_rad is None):
            raise ValueError("Both directional detector IFOV radian fields must be supplied together.")
        if cross_ifov_rad is None and cross_ifov is not None:
            cross_ifov_rad = _positive(cross_ifov, "sensor.detector_ifov_cross_urad") * 1.0e-6
            along_ifov_rad = _positive(along_ifov, "sensor.detector_ifov_along_urad") * 1.0e-6
        return cls(
            sensor_id=_text(raw.get("sensor_id"), "sensor.sensor_id"),
            mode=_text(mode, "sensor.mode"),
            wavelength_m=wavelength_m,
            aperture_cross_m=aperture
            if aperture is not None
            else _positive(raw["aperture_cross_m"], "sensor.aperture_cross_m"),
            aperture_along_m=aperture
            if aperture is not None
            else _positive(raw["aperture_along_m"], "sensor.aperture_along_m"),
            focal_length_m=_positive(raw.get("focal_length_m"), "sensor.focal_length_m"),
            detector_pitch_cross_m=(
                pitch
                if pitch is not None
                else _positive(raw["detector_pitch_cross_um"], "sensor.detector_pitch_cross_um")
            )
            * 1.0e-6,
            detector_pitch_along_m=(
                pitch
                if pitch is not None
                else _positive(raw["detector_pitch_along_um"], "sensor.detector_pitch_along_um")
            )
            * 1.0e-6,
            detector_ifov_cross_rad=None
            if cross_ifov_rad is None
            else _positive(cross_ifov_rad, "sensor.detector_ifov_cross_rad"),
            detector_ifov_along_rad=None
            if along_ifov_rad is None
            else _positive(along_ifov_rad, "sensor.detector_ifov_along_rad"),
            nominal_exposure_s=None
            if raw.get("nominal_exposure_s") is None
            else _positive(raw["nominal_exposure_s"], "sensor.nominal_exposure_s"),
            line_period_s=None
            if raw.get("line_period_s") is None
            else _positive(raw["line_period_s"], "sensor.line_period_s"),
            line_exposure_s=None
            if raw.get("line_exposure_s") is None
            else _positive(raw["line_exposure_s"], "sensor.line_exposure_s"),
            line_count=None if raw.get("line_count") is None else raw["line_count"],
            line_bin_count=line_bin_count,
            response=None
            if raw.get("measured_response") is None
            else MeasuredResponse.from_mapping(raw["measured_response"]),
            resolution_criterion=raw.get("resolution_criterion"),
            fov_kind=None if fov is None else fov[0],
            fov_horizontal_half_angle_rad=None if fov is None else fov[1],
            fov_vertical_half_angle_rad=None if fov is None else fov[2],
        )

    def to_dict(self) -> dict[str, Any]:
        values = {
            "sensor_id": self.sensor_id,
            "mode": self.mode,
            "wavelength_m": self.wavelength_m,
            "aperture_cross_m": self.aperture_cross_m,
            "aperture_along_m": self.aperture_along_m,
            "focal_length_m": self.focal_length_m,
            "detector_pitch_cross_m": self.detector_pitch_cross_m,
            "detector_pitch_along_m": self.detector_pitch_along_m,
            "detector_ifov_cross_rad": self.detector_ifov_cross_rad,
            "detector_ifov_along_rad": self.detector_ifov_along_rad,
            "nominal_exposure_s": self.nominal_exposure_s,
            "line_period_s": self.line_period_s,
            "line_exposure_s": self.line_exposure_s,
            "line_count": self.line_count,
            "line_bin_count": self.line_bin_count,
            "measured_response": None if self.response is None else self.response.to_dict(),
            "resolution_criterion": self.resolution_criterion,
        }
        if self.detector_ifov_cross_rad is not None:
            values["detector_ifov_cross_urad"] = self.detector_ifov_cross_rad * 1.0e6
            values["detector_ifov_along_urad"] = self.detector_ifov_along_rad * 1.0e6
        if self.fov_kind is not None:
            values["fov"] = {
                "kind": self.fov_kind,
                "horizontal_half_angle_rad": self.fov_horizontal_half_angle_rad,
                "vertical_half_angle_rad": self.fov_vertical_half_angle_rad,
            }
        return values


def evaluate_eo_optics_acceptance(
    *,
    payload: EOPayload | Mapping[str, Any],
    visible: bool,
    sensor_horizontal_rad: float,
    sensor_vertical_rad: float,
    sensor_off_axis_rad: float,
) -> tuple[bool, str | None]:
    """Apply the payload's hard optical acceptance gate at a scene point.

    The trajectory evaluator can use this helper while discovering intervals,
    and direct quality callers can use it after evaluating the exact exposure
    epoch.  FOV is intentionally a payload property rather than an implicit
    detector-size estimate: a declared edge is either accepted or rejected,
    with no extrapolation of resolution outside the optical field.
    """

    parsed = payload if isinstance(payload, EOPayload) else EOPayload.from_mapping(payload)
    if not bool(visible):
        return False, "target_not_visible"
    horizontal = _finite(sensor_horizontal_rad, "sensor_horizontal_rad")
    vertical = _finite(sensor_vertical_rad, "sensor_vertical_rad")
    off_axis = _finite(sensor_off_axis_rad, "sensor_off_axis_rad")
    if parsed.fov_kind is None:
        return True, None
    if parsed.fov_kind == "axisymmetric_hard_cone":
        inside = off_axis <= float(parsed.fov_horizontal_half_angle_rad) + 1.0e-12
    else:
        inside = (
            abs(horizontal) <= float(parsed.fov_horizontal_half_angle_rad) + 1.0e-12
            and abs(vertical) <= float(parsed.fov_vertical_half_angle_rad) + 1.0e-12
        )
    return (True, None) if inside else (False, "outside_fov")


@dataclass(frozen=True)
class DetectorSurfaceProjection:
    """Surface Jacobian for one detector sample at one pointing epoch.

    The two detector axes are evaluated from neighboring rays separated by one
    detector angular pitch.  ``*_spacing_m`` is the line-to-line or sample-to-
    sample ground distance.  The vectors are expressed in the target-centered
    ENU tangent frame, with rows ordered east and north.  A rolled focal plane
    therefore produces a rotated Jacobian instead of an isotropic scalar
    secant correction.
    """

    central_ecef_km: np.ndarray
    cross_track_spacing_m: float
    along_track_spacing_m: float
    cross_track_vector_enu_m: np.ndarray
    along_track_vector_enu_m: np.ndarray
    jacobian_enu_m_per_rad: np.ndarray
    slant_range_km: float
    latitude_deg: float
    longitude_deg: float
    cross_track_angular_pitch_rad: float
    along_track_angular_pitch_rad: float

    def __post_init__(self) -> None:
        central = np.asarray(self.central_ecef_km, dtype=float).reshape(-1)
        cross = np.asarray(self.cross_track_vector_enu_m, dtype=float).reshape(-1)
        along = np.asarray(self.along_track_vector_enu_m, dtype=float).reshape(-1)
        jacobian = np.asarray(self.jacobian_enu_m_per_rad, dtype=float)
        if central.shape != (3,) or cross.shape != (3,) or along.shape != (3,):
            raise ValueError("Detector surface vectors must have shape (3,).")
        if jacobian.shape != (2, 2) or not np.all(np.isfinite(jacobian)):
            raise ValueError("jacobian_enu_m_per_rad must have shape (2, 2).")
        if not np.all(np.isfinite(central)) or not np.all(np.isfinite(cross)) or not np.all(np.isfinite(along)):
            raise ValueError("Detector surface vectors must be finite.")
        for name in (
            "cross_track_spacing_m",
            "along_track_spacing_m",
            "cross_track_angular_pitch_rad",
            "along_track_angular_pitch_rad",
            "slant_range_km",
        ):
            value = float(getattr(self, name))
            if not np.isfinite(value) or value <= 0.0:
                raise ValueError(f"{name} must be positive and finite.")
            object.__setattr__(self, name, value)
        object.__setattr__(self, "central_ecef_km", central.copy())
        object.__setattr__(self, "cross_track_vector_enu_m", cross.copy())
        object.__setattr__(self, "along_track_vector_enu_m", along.copy())
        object.__setattr__(self, "jacobian_enu_m_per_rad", jacobian.copy())
        object.__setattr__(self, "latitude_deg", float(self.latitude_deg))
        object.__setattr__(self, "longitude_deg", float(self.longitude_deg))

    @property
    def projection_cross_track(self) -> float:
        """Effective cross-track slant-to-ground scale from the Jacobian."""

        return self.cross_track_spacing_m / (self.cross_track_angular_pitch_rad * self.slant_range_km * 1000.0)

    @property
    def projection_along_track(self) -> float:
        """Effective along-track slant-to-ground scale from the Jacobian."""

        return self.along_track_spacing_m / (self.along_track_angular_pitch_rad * self.slant_range_km * 1000.0)

    def to_dict(self) -> dict[str, Any]:
        return {
            "central_ecef_km": self.central_ecef_km.tolist(),
            "latitude_deg": self.latitude_deg,
            "longitude_deg": self.longitude_deg,
            "cross_track_spacing_m": self.cross_track_spacing_m,
            "along_track_spacing_m": self.along_track_spacing_m,
            "cross_track_vector_enu_m": self.cross_track_vector_enu_m.tolist(),
            "along_track_vector_enu_m": self.along_track_vector_enu_m.tolist(),
            "jacobian_enu_m_per_rad": self.jacobian_enu_m_per_rad.tolist(),
            "slant_range_km": self.slant_range_km,
            "cross_track_angular_pitch_rad": self.cross_track_angular_pitch_rad,
            "along_track_angular_pitch_rad": self.along_track_angular_pitch_rad,
            "projection_cross_track": self.projection_cross_track,
            "projection_along_track": self.projection_along_track,
        }


def _unit_vector(value: Sequence[float], field: str) -> np.ndarray:
    vector = np.asarray(value, dtype=float).reshape(-1)
    if vector.shape != (3,) or not np.all(np.isfinite(vector)):
        raise ValueError(f"{field} must contain three finite values.")
    norm = float(np.linalg.norm(vector))
    if norm <= 0.0:
        raise ValueError(f"{field} must have positive norm.")
    return vector / norm


def _proper_rotation(value: Sequence[Sequence[float]], field: str) -> np.ndarray:
    matrix = np.asarray(value, dtype=float)
    if matrix.shape != (3, 3) or not np.all(np.isfinite(matrix)):
        raise ValueError(f"{field} must be a finite 3x3 matrix.")
    if not np.allclose(matrix @ matrix.T, np.eye(3), rtol=0.0, atol=1.0e-10) or float(np.linalg.det(matrix)) <= 0.0:
        raise ValueError(f"{field} must be a proper orthonormal rotation.")
    return matrix


def _detector_tangent_axes(central_direction_sensor: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Project sensor +X/+Y onto the tangent plane at a central ray."""

    boresight = central_direction_sensor
    sensor_x = np.array([1.0, 0.0, 0.0])
    sensor_y = np.array([0.0, 1.0, 0.0])
    tangent_x = sensor_x - float(sensor_x @ boresight) * boresight
    if float(np.linalg.norm(tangent_x)) <= 1.0e-12:
        tangent_x = sensor_y - float(sensor_y @ boresight) * boresight
    tangent_x /= float(np.linalg.norm(tangent_x))
    tangent_y = sensor_y - float(sensor_y @ boresight) * boresight
    tangent_y -= float(tangent_y @ tangent_x) * tangent_x
    if float(np.linalg.norm(tangent_y)) <= 1.0e-12:
        tangent_y = np.cross(boresight, tangent_x)
    tangent_y /= float(np.linalg.norm(tangent_y))
    if float(np.linalg.det(np.vstack((tangent_x, tangent_y, boresight)))) < 0.0:
        tangent_y *= -1.0
    return tangent_x, tangent_y


def detector_surface_projection(
    *,
    observer_ecef_km: Sequence[float],
    dcm_sensor_from_ecef: Sequence[Sequence[float]],
    central_direction_sensor: Sequence[float],
    cross_track_angular_pitch_rad: float,
    along_track_angular_pitch_rad: float,
    numeric_backend: str = DEFAULT_RUST,
) -> DetectorSurfaceProjection:
    """Project neighboring detector rays onto WGS84 and return a local Jacobian.

    The angular pitches are the full separation between adjacent detector
    samples.  The helper creates rays at plus/minus half a pitch around the
    requested central ray, intersects all five rays with WGS84, and projects
    the neighbor differences into the central target's ENU tangent plane.
    """

    observer = np.asarray(observer_ecef_km, dtype=float).reshape(-1)
    if observer.shape != (3,) or not np.all(np.isfinite(observer)):
        raise ValueError("observer_ecef_km must contain three finite values.")
    rotation = _proper_rotation(dcm_sensor_from_ecef, "dcm_sensor_from_ecef")
    central = _unit_vector(central_direction_sensor, "central_direction_sensor")
    cross_pitch = _positive(cross_track_angular_pitch_rad, "cross_track_angular_pitch_rad")
    along_pitch = _positive(along_track_angular_pitch_rad, "along_track_angular_pitch_rad")
    if cross_pitch >= math.pi or along_pitch >= math.pi:
        raise ValueError("Detector angular pitches must be smaller than pi.")
    tangent_x, tangent_y = _detector_tangent_axes(central)

    def offset(direction: np.ndarray, angle: float) -> np.ndarray:
        return math.cos(angle) * central + math.sin(angle) * direction

    rays_sensor = np.vstack(
        (
            central,
            offset(tangent_x, 0.5 * cross_pitch),
            offset(tangent_x, -0.5 * cross_pitch),
            offset(tangent_y, 0.5 * along_pitch),
            offset(tangent_y, -0.5 * along_pitch),
        )
    )
    rays_ecef = rays_sensor @ rotation
    # Use the authoritative rich-coverage kernel. The import is lazy so
    # direct payload-equation validation does not initialize the full analysis
    # package before a WGS84 geometry operation is actually requested.
    from sim.analysis.sensor_footprint_geometry import intersect_rays_wgs84

    intersections = intersect_rays_wgs84(observer, rays_ecef, numeric_backend=numeric_backend)
    if not np.all(intersections.hit):
        failed = np.flatnonzero(~intersections.hit).tolist()
        raise DetectorFootprintUnavailableError(f"Detector ray did not intersect WGS84 at indices {failed}.")
    points = np.asarray(intersections.point_ecef_km, dtype=float)
    latitude, longitude, _altitude = ecef_to_geodetic_deg_km(points[0])
    enu_from_ecef = ecef_to_enu_rotation(latitude, longitude)
    relative_enu_m = (points - points[0]) @ enu_from_ecef.T * 1000.0
    cross_vector = relative_enu_m[1] - relative_enu_m[2]
    along_vector = relative_enu_m[3] - relative_enu_m[4]
    cross_spacing = float(np.linalg.norm(cross_vector))
    along_spacing = float(np.linalg.norm(along_vector))
    if cross_spacing <= 0.0 or along_spacing <= 0.0:
        raise ValueError("Detector rays produce zero ground spacing.")
    jacobian = np.array(
        [
            [cross_vector[0] / cross_pitch, along_vector[0] / along_pitch],
            [cross_vector[1] / cross_pitch, along_vector[1] / along_pitch],
        ],
        dtype=float,
    )
    return DetectorSurfaceProjection(
        central_ecef_km=points[0],
        cross_track_spacing_m=cross_spacing,
        along_track_spacing_m=along_spacing,
        cross_track_vector_enu_m=cross_vector,
        along_track_vector_enu_m=along_vector,
        jacobian_enu_m_per_rad=jacobian,
        slant_range_km=float(np.linalg.norm(points[0] - observer)),
        latitude_deg=latitude,
        longitude_deg=longitude,
        cross_track_angular_pitch_rad=cross_pitch,
        along_track_angular_pitch_rad=along_pitch,
    )


@dataclass(frozen=True)
class EOAcquisitionTiming:
    mode: str
    start_s: float
    end_s: float
    exposure_s: float
    line_period_s: float | None
    line_count: int
    line_start_times_s: np.ndarray
    line_end_times_s: np.ndarray

    def __post_init__(self) -> None:
        mode = str(self.mode or "").strip().lower()
        if mode not in _MODES:
            raise ValueError(f"mode must be one of {sorted(_MODES)}.")
        object.__setattr__(self, "mode", mode)
        start = _finite(self.start_s, "start_s")
        end = _finite(self.end_s, "end_s")
        if end <= start:
            raise ValueError("end_s must be greater than start_s.")
        object.__setattr__(self, "start_s", start)
        object.__setattr__(self, "end_s", end)
        object.__setattr__(self, "exposure_s", _positive(self.exposure_s, "exposure_s"))
        if not isinstance(self.line_count, int) or isinstance(self.line_count, bool) or self.line_count < 1:
            raise ValueError("line_count must be a positive integer.")
        starts = np.asarray(self.line_start_times_s, dtype=float).reshape(-1)
        ends = np.asarray(self.line_end_times_s, dtype=float).reshape(-1)
        if starts.size != self.line_count or ends.shape != starts.shape:
            raise ValueError("Line timing arrays must match line_count.")
        if not np.all(np.isfinite(starts)) or not np.all(np.isfinite(ends)) or np.any(ends <= starts):
            raise ValueError("Line timing arrays must be finite with positive intervals.")
        object.__setattr__(self, "line_start_times_s", starts.copy())
        object.__setattr__(self, "line_end_times_s", ends.copy())
        if self.line_period_s is not None:
            object.__setattr__(self, "line_period_s", _positive(self.line_period_s, "line_period_s"))

    @property
    def duration_s(self) -> float:
        return self.end_s - self.start_s

    def to_dict(self) -> dict[str, Any]:
        return {
            "mode": self.mode,
            "start_s": self.start_s,
            "end_s": self.end_s,
            "duration_s": self.duration_s,
            "exposure_s": self.exposure_s,
            "line_period_s": self.line_period_s,
            "line_count": self.line_count,
            "line_start_times_s": self.line_start_times_s.tolist(),
            "line_end_times_s": self.line_end_times_s.tolist(),
        }


def framing_timing(*, start_s: float, exposure_s: float) -> EOAcquisitionTiming:
    """Create one framing-camera exposure interval."""

    start = _finite(start_s, "start_s")
    exposure = _positive(exposure_s, "exposure_s")
    return EOAcquisitionTiming(
        mode="framing",
        start_s=start,
        end_s=start + exposure,
        exposure_s=exposure,
        line_period_s=None,
        line_count=1,
        line_start_times_s=np.array([start]),
        line_end_times_s=np.array([start + exposure]),
    )


def pushbroom_timing(
    *, start_s: float, line_count: int, line_period_s: float, line_exposure_s: float | None = None
) -> EOAcquisitionTiming:
    """Create pushbroom line intervals with half-open collection support."""

    start = _finite(start_s, "start_s")
    if not isinstance(line_count, int) or isinstance(line_count, bool) or line_count < 1:
        raise ValueError("line_count must be a positive integer.")
    period = _positive(line_period_s, "line_period_s")
    exposure = period if line_exposure_s is None else _positive(line_exposure_s, "line_exposure_s")
    if exposure > period:
        raise ValueError("line_exposure_s must not exceed line_period_s.")
    starts = start + np.arange(line_count, dtype=float) * period
    ends = starts + exposure
    return EOAcquisitionTiming(
        mode="pushbroom",
        start_s=start,
        end_s=float(ends[-1]),
        exposure_s=exposure,
        line_period_s=period,
        line_count=line_count,
        line_start_times_s=starts,
        line_end_times_s=ends,
    )


@dataclass(frozen=True)
class EOResolutionMetrics:
    """Directional resolution and its component ledger, all linear units in m."""

    slant_range_m: float
    incidence_angle_rad: float
    projection_cross_track: float
    projection_along_track: float
    cross_track_gsd_m: float
    along_track_gsd_m: float
    cross_track_diffraction_m: float
    along_track_diffraction_m: float
    cross_track_optics_fwhm_m: float
    along_track_optics_fwhm_m: float
    cross_track_sampling_m: float
    along_track_sampling_m: float
    cross_track_detector_ifov_m: float | None
    along_track_detector_ifov_m: float | None
    cross_track_smear_m: float
    along_track_smear_m: float
    cross_track_jitter_m: float
    along_track_jitter_m: float
    cross_track_measured_m: float | None
    along_track_measured_m: float | None
    cross_track_resolution_m: float
    along_track_resolution_m: float
    coarser_axis_m: float
    limiting_cross_track: str
    limiting_along_track: str
    resolution_criterion: str
    smear_treatment: str
    model_version: str = EO_MODEL_VERSION

    def to_dict(self) -> dict[str, Any]:
        return {
            "slant_range_m": self.slant_range_m,
            "incidence_angle_rad": self.incidence_angle_rad,
            "incidence_angle_deg": math.degrees(self.incidence_angle_rad),
            "projection_cross_track": self.projection_cross_track,
            "projection_along_track": self.projection_along_track,
            "cross_track_gsd_m": self.cross_track_gsd_m,
            "along_track_gsd_m": self.along_track_gsd_m,
            "cross_track_diffraction_m": self.cross_track_diffraction_m,
            "along_track_diffraction_m": self.along_track_diffraction_m,
            "cross_track_optics_fwhm_m": self.cross_track_optics_fwhm_m,
            "along_track_optics_fwhm_m": self.along_track_optics_fwhm_m,
            "cross_track_sampling_m": self.cross_track_sampling_m,
            "along_track_sampling_m": self.along_track_sampling_m,
            "cross_track_detector_ifov_m": self.cross_track_detector_ifov_m,
            "along_track_detector_ifov_m": self.along_track_detector_ifov_m,
            "cross_track_smear_m": self.cross_track_smear_m,
            "along_track_smear_m": self.along_track_smear_m,
            "cross_track_jitter_m": self.cross_track_jitter_m,
            "along_track_jitter_m": self.along_track_jitter_m,
            "cross_track_measured_m": self.cross_track_measured_m,
            "along_track_measured_m": self.along_track_measured_m,
            "cross_track_resolution_m": self.cross_track_resolution_m,
            "along_track_resolution_m": self.along_track_resolution_m,
            "coarser_axis_m": self.coarser_axis_m,
            "limiting_cross_track": self.limiting_cross_track,
            "limiting_along_track": self.limiting_along_track,
            "resolution_criterion": self.resolution_criterion,
            "smear_treatment": self.smear_treatment,
            "model_version": self.model_version,
        }


@dataclass(frozen=True)
class EOQualityResult:
    """Point-specific EO quality result used by the imaging evaluator."""

    metrics: EOResolutionMetrics | None
    evaluation_time_s: float
    disposition: str = "qualifying"
    reason: str | None = None

    def to_dict(self) -> dict[str, Any]:
        values = {} if self.metrics is None else self.metrics.to_dict()
        if self.metrics is not None:
            values.update(
                {
                    "resolution_axis_1_m": self.metrics.cross_track_resolution_m,
                    "resolution_axis_2_m": self.metrics.along_track_resolution_m,
                    "gsd_axis_1_m": self.metrics.cross_track_gsd_m,
                    "gsd_axis_2_m": self.metrics.along_track_gsd_m,
                    "resolution_m": self.metrics.coarser_axis_m,
                }
            )
        values.update(
            {
                "evaluation_time_s": self.evaluation_time_s,
                "disposition": self.disposition,
                "reason": self.reason,
            }
        )
        return values


def _limiting_name(
    diffraction: float,
    sampling: float,
    measured: float | None,
    smear: float,
    jitter: float,
    *,
    criterion: str = "first_order_diffraction_sampling",
    detector_ifov: float | None = None,
) -> str:
    if criterion == "optics_detector_motion_fwhm":
        values = {
            "optics_fwhm": diffraction,
            "motion": smear,
            "jitter": _SIGMA_TO_FWHM * jitter,
        }
        if detector_ifov is not None:
            values["detector_ifov"] = detector_ifov
    elif criterion == "measured_response" and measured is not None:
        values = {"measured_response": measured, "jitter": jitter}
    else:
        values = {"diffraction": diffraction, "sampling": sampling, "smear": smear, "jitter": jitter}
    return max(values, key=values.get)


def evaluate_eo_resolution(
    *,
    slant_range_km: float,
    incidence_angle_rad: float,
    payload: EOPayload,
    timing: EOAcquisitionTiming | None = None,
    exposure_s: float | None = None,
    ground_velocity_cross_m_s: float = 0.0,
    ground_velocity_along_m_s: float = 0.0,
    jitter_cross_rad: float = 0.0,
    jitter_along_rad: float = 0.0,
    projection_cross_track: float | None = None,
    projection_along_track: float | None = None,
    detector_projection: DetectorSurfaceProjection | None = None,
    response: MeasuredResponse | None = None,
) -> EOResolutionMetrics:
    """Evaluate directional EO resolution at one surface point.

    ``projection_*`` are tangent-plane scale factors from slant-plane metres.
    Omitting them applies the same first-order secant incidence projection used
    by OEL's existing transparent optical collection model. Jitter values are
    one-sigma angular values. The first-order criterion combines diffraction
    or sampling with smear and jitter in quadrature. Measured system widths
    replace the baseline and smear only under the measured response criterion,
    which is the default when a response is supplied.
    """

    range_km = _positive(slant_range_km, "slant_range_km")
    if timing is not None and timing.mode != payload.mode:
        raise ValueError("timing.mode must match payload.mode.")
    if timing is not None and exposure_s is None:
        exposure_s = timing.exposure_s
    incidence = _finite(incidence_angle_rad, "incidence_angle_rad")
    if not 0.0 <= incidence < 0.5 * math.pi:
        raise ValueError("incidence_angle_rad must lie within [0, pi/2).")
    projection_default = 1.0 / max(math.cos(incidence), 1.0e-12)
    if detector_projection is not None:
        if projection_cross_track is not None or projection_along_track is not None:
            raise ValueError("detector_projection cannot be combined with explicit projection factors.")
        projection_cross_track = detector_projection.projection_cross_track
        projection_along_track = detector_projection.projection_along_track
    cross_projection = (
        projection_default
        if projection_cross_track is None
        else _positive(projection_cross_track, "projection_cross_track")
    )
    along_projection = (
        projection_default
        if projection_along_track is None
        else _positive(projection_along_track, "projection_along_track")
    )
    if exposure_s is None:
        # Match pushbroom_timing: an omitted line exposure integrates for
        # the full line period. The nominal exposure belongs to framing.
        exposure = (
            payload.line_exposure_s or payload.line_period_s
            if payload.mode == "pushbroom"
            else payload.nominal_exposure_s
        )
    else:
        exposure = _positive(exposure_s, "exposure_s")
    if exposure is None:
        exposure = 0.0
    velocity_cross = abs(_finite(ground_velocity_cross_m_s, "ground_velocity_cross_m_s"))
    velocity_along = abs(_finite(ground_velocity_along_m_s, "ground_velocity_along_m_s"))
    jitter_cross = _nonnegative(jitter_cross_rad, "jitter_cross_rad")
    jitter_along = _nonnegative(jitter_along_rad, "jitter_along_rad")
    slant_m = range_km * 1000.0
    cross_gsd = payload.detector_pitch_cross_m * slant_m / payload.focal_length_m * cross_projection
    along_gsd = payload.detector_pitch_along_m * slant_m / payload.focal_length_m * along_projection
    if detector_projection is not None:
        cross_gsd = detector_projection.cross_track_spacing_m
        along_gsd = detector_projection.along_track_spacing_m
    if payload.mode == "pushbroom":
        line_period = None
        if timing is not None:
            line_period = timing.line_period_s
        if line_period is None:
            line_period = payload.line_period_s
        if line_period is None:
            raise ValueError("pushbroom resolution requires a declared line period.")
        if velocity_along <= 0.0:
            raise ValueError("pushbroom resolution requires positive projected scene along-track speed.")
        # Pushbroom line spacing is set by scene motion between detector-line
        # integrations. Detector pitch describes the focal-plane sample, but
        # the along-track ground sample is platform/scene motion times the line
        # period. This remains true when neighboring detector rows are absent.
        along_gsd = velocity_along * line_period
    cross_diffraction = 1.22 * payload.wavelength_m * slant_m / payload.aperture_cross_m * cross_projection
    along_diffraction = 1.22 * payload.wavelength_m * slant_m / payload.aperture_along_m * along_projection
    cross_sampling = 2.0 * cross_gsd
    along_sampling = 2.0 * along_gsd
    cross_smear = velocity_cross * exposure
    along_smear = velocity_along * exposure
    cross_jitter = slant_m * jitter_cross * cross_projection
    along_jitter = slant_m * jitter_along * along_projection
    measured = payload.response if response is None else response
    criterion = payload.resolution_criterion
    if criterion is None:
        criterion = "measured_response" if measured is not None else "first_order_diffraction_sampling"
    if criterion == "measured_response" and measured is None:
        raise ValueError("measured_response resolution criterion requires measured response data.")
    if criterion == "optics_detector_motion_fwhm" and measured is not None:
        raise ValueError("optics_detector_motion_fwhm cannot be combined with a measured system response.")
    cross_measured = None if measured is None else measured.width("cross_track")
    along_measured = None if measured is None else measured.width("along_track")
    cross_optics_fwhm = (
        _DIFFRACTION_FWHM_FACTOR * payload.wavelength_m * slant_m / payload.aperture_cross_m * cross_projection
    )
    along_optics_fwhm = (
        _DIFFRACTION_FWHM_FACTOR * payload.wavelength_m * slant_m / payload.aperture_along_m * along_projection
    )
    cross_detector_ifov = None
    along_detector_ifov = None
    if criterion == "optics_detector_motion_fwhm":
        if payload.detector_ifov_cross_rad is None or payload.detector_ifov_along_rad is None:
            raise ValueError("optics_detector_motion_fwhm requires directional detector IFOV angles.")
        cross_detector_ifov = payload.detector_ifov_cross_rad * slant_m * cross_projection
        along_detector_ifov = payload.detector_ifov_along_rad * slant_m * along_projection
        # The optical surrogate is Gaussian. Convolve independent Gaussian
        # pointing jitter in the same units before the two box responses.
        cross_resolution = _optics_detector_motion_fwhm(
            optical_fwhm_m=math.hypot(cross_optics_fwhm, _SIGMA_TO_FWHM * cross_jitter),
            detector_ifov_m=cross_detector_ifov,
            motion_width_m=cross_smear,
        )
        along_resolution = _optics_detector_motion_fwhm(
            optical_fwhm_m=math.hypot(along_optics_fwhm, _SIGMA_TO_FWHM * along_jitter),
            detector_ifov_m=along_detector_ifov,
            motion_width_m=along_smear,
        )
        smear_treatment = "convolved_into_optics_detector_motion_fwhm"
    elif criterion == "measured_response":
        # A measured system response is already the complete response for the
        # declared observable.  In particular, do not add exposure motion to
        # a profile that already includes detector integration.
        cross_base = cross_measured if cross_measured is not None else max(cross_diffraction, cross_sampling)
        along_base = along_measured if along_measured is not None else max(along_diffraction, along_sampling)
        cross_motion = 0.0 if cross_measured is not None else cross_smear
        along_motion = 0.0 if along_measured is not None else along_smear
        cross_resolution = math.sqrt(cross_base**2 + cross_motion**2 + cross_jitter**2)
        along_resolution = math.sqrt(along_base**2 + along_motion**2 + along_jitter**2)
        smear_treatment = "excluded_on_measured_axes_system_response_includes_smear"
    else:
        cross_base = max(cross_diffraction, cross_sampling)
        along_base = max(along_diffraction, along_sampling)
        cross_resolution = math.sqrt(cross_base**2 + cross_smear**2 + cross_jitter**2)
        along_resolution = math.sqrt(along_base**2 + along_smear**2 + along_jitter**2)
        smear_treatment = "quadrature"
    return EOResolutionMetrics(
        slant_range_m=slant_m,
        incidence_angle_rad=incidence,
        projection_cross_track=cross_projection,
        projection_along_track=along_projection,
        cross_track_gsd_m=cross_gsd,
        along_track_gsd_m=along_gsd,
        cross_track_diffraction_m=cross_diffraction,
        along_track_diffraction_m=along_diffraction,
        cross_track_optics_fwhm_m=cross_optics_fwhm,
        along_track_optics_fwhm_m=along_optics_fwhm,
        cross_track_sampling_m=cross_sampling,
        along_track_sampling_m=along_sampling,
        cross_track_detector_ifov_m=cross_detector_ifov,
        along_track_detector_ifov_m=along_detector_ifov,
        cross_track_smear_m=cross_smear,
        along_track_smear_m=along_smear,
        cross_track_jitter_m=cross_jitter,
        along_track_jitter_m=along_jitter,
        cross_track_measured_m=cross_measured,
        along_track_measured_m=along_measured,
        cross_track_resolution_m=cross_resolution,
        along_track_resolution_m=along_resolution,
        coarser_axis_m=max(cross_resolution, along_resolution),
        limiting_cross_track=_limiting_name(
            cross_optics_fwhm if criterion == "optics_detector_motion_fwhm" else cross_diffraction,
            cross_sampling,
            cross_measured,
            cross_smear,
            cross_jitter,
            criterion=criterion,
            detector_ifov=cross_detector_ifov,
        ),
        limiting_along_track=_limiting_name(
            along_optics_fwhm if criterion == "optics_detector_motion_fwhm" else along_diffraction,
            along_sampling,
            along_measured,
            along_smear,
            along_jitter,
            criterion=criterion,
            detector_ifov=along_detector_ifov,
        ),
        resolution_criterion=criterion,
        smear_treatment=smear_treatment,
    )


def evaluate_eo_resolution_at_target(
    *,
    observer_ecef_km: Sequence[float],
    dcm_sensor_from_ecef: Sequence[Sequence[float]],
    target_ecef_km: Sequence[float],
    payload: EOPayload,
    incidence_angle_rad: float,
    exposure_s: float | None = None,
    ground_velocity_cross_m_s: float = 0.0,
    ground_velocity_along_m_s: float = 0.0,
    jitter_cross_rad: float = 0.0,
    jitter_along_rad: float = 0.0,
    response: MeasuredResponse | None = None,
    numeric_backend: str = DEFAULT_RUST,
) -> EOResolutionMetrics:
    """Evaluate quality using true WGS84 detector spacing at one target.

    The target direction is formed in ECEF and neighboring detector rays are
    evaluated at the same trajectory epoch.  A pushbroom caller should invoke
    this once for each line time, supplying the line's exposure and local
    ground velocity.  The returned GSD values therefore represent the actual
    surface Jacobian instead of a scalar incidence secant.
    """

    observer = np.asarray(observer_ecef_km, dtype=float).reshape(-1)
    target = np.asarray(target_ecef_km, dtype=float).reshape(-1)
    if (
        observer.shape != (3,)
        or target.shape != (3,)
        or not np.all(np.isfinite(observer))
        or not np.all(np.isfinite(target))
    ):
        raise ValueError("observer_ecef_km and target_ecef_km must contain three finite values.")
    line_of_sight_ecef = target - observer
    slant_range_km = float(np.linalg.norm(line_of_sight_ecef))
    if slant_range_km <= 0.0:
        raise ValueError("observer and target must be distinct.")
    rotation = _proper_rotation(dcm_sensor_from_ecef, "dcm_sensor_from_ecef")
    direction_sensor = rotation @ (line_of_sight_ecef / slant_range_km)
    detector_projection = detector_surface_projection(
        observer_ecef_km=observer,
        dcm_sensor_from_ecef=rotation,
        central_direction_sensor=direction_sensor,
        numeric_backend=numeric_backend,
        cross_track_angular_pitch_rad=payload.detector_pitch_cross_m / payload.focal_length_m,
        along_track_angular_pitch_rad=payload.detector_pitch_along_m / payload.focal_length_m,
    )
    return evaluate_eo_resolution(
        slant_range_km=slant_range_km,
        incidence_angle_rad=incidence_angle_rad,
        payload=payload,
        exposure_s=exposure_s,
        ground_velocity_cross_m_s=ground_velocity_cross_m_s,
        ground_velocity_along_m_s=ground_velocity_along_m_s,
        jitter_cross_rad=jitter_cross_rad,
        jitter_along_rad=jitter_along_rad,
        detector_projection=detector_projection,
        response=response,
    )


def validate_eo_payload(payload: Mapping[str, Any]) -> dict[str, Any]:
    """Validate an evaluator payload without reading trajectory evidence."""

    if not isinstance(payload, Mapping):
        raise ValueError("EO payload must be a mapping.")
    raw = dict(payload)
    if raw.get("kind") in {"eo", "optical", "electro_optical"} and raw.get("mode") is None:
        raw["mode"] = "framing"
    parsed = EOPayload.from_mapping(raw)
    return {
        "valid": True,
        "kind": "eo",
        "mode": parsed.mode,
        "accepted_fields": sorted(
            {
                "sensor_id",
                "kind",
                "mode",
                "wavelength_nm",
                "wavelength_m",
                "aperture_m",
                "aperture_cross_m",
                "aperture_along_m",
                "focal_length_m",
                "detector_pitch_um",
                "detector_pitch_cross_um",
                "detector_pitch_along_um",
                "detector_ifov_urad",
                "detector_ifov_cross_urad",
                "detector_ifov_along_urad",
                "detector_ifov_cross_rad",
                "detector_ifov_along_rad",
                "nominal_exposure_s",
                "line_period_s",
                "line_exposure_s",
                "line_count",
                "line_bin_count",
                "line_to_line_bin_count",
                "detector_line_bin_count",
                "measured_response",
                "resolution_criterion",
                "fov",
                "pattern",
                *_EO_FOV_FIELDS,
            }
        ),
    }


def _framing_scene_velocity(geometry: Any) -> tuple[float, float]:
    """Project relative speed into the detector axes in metres per second."""
    if (
        getattr(geometry.pointing, "mode", None) in {"target_track", "spotlight_center"}
        and geometry.sensor_off_axis_rad <= 1.0e-12
    ):
        # The tracked scene center stays on the same pixel throughout an
        # ideal exposure, even while the spacecraft moves in ECEF.
        return 0.0, 0.0
    velocity = geometry.pointing.sensor_from_ecef @ geometry.pointing.earth_relative_velocity_ecef_km_s
    return float(velocity[0]) * 1000.0, float(velocity[1]) * 1000.0


def evaluate_eo_quality(
    *,
    history: Any,
    frame_context: Any,
    point: Any,
    pointing: Any,
    start_s: float,
    end_s: float,
    payload: Mapping[str, Any] | EOPayload,
    limits: Mapping[str, Any] | None = None,
) -> EOQualityResult:
    """Evaluate one EO point using the trajectory state at the collection center.

    The collection interval is point-specific. A framing image is assessed at
    its exposure midpoint. A pushbroom image uses the corresponding line
    interval when ``line_period_s`` is declared and reports the midpoint line
    as the quality sample. The detector Jacobian is computed from WGS84 ray
    intersections at that exact evaluation epoch.
    """

    if end_s <= start_s:
        raise ValueError("EO collection end_s must be greater than start_s.")
    parsed = payload if isinstance(payload, EOPayload) else EOPayload.from_mapping(payload)
    limits_raw = {} if limits is None else dict(limits)
    allowed_limits = {
        "ground_velocity_cross_m_s",
        "ground_velocity_along_m_s",
        "jitter_cross_rad",
        "jitter_along_rad",
        "maximum_resolution_m",
        "exposure_s",
    }
    unknown = sorted(set(limits_raw) - allowed_limits)
    if unknown:
        raise ValueError(f"EO limits contain unknown fields: {', '.join(unknown)}.")
    midpoint = 0.5 * (float(start_s) + float(end_s))
    exposure = limits_raw.get("exposure_s")
    if parsed.mode == "pushbroom" and parsed.line_period_s is not None:
        period = parsed.line_period_s
        integration = (
            (parsed.line_exposure_s or period) if exposure is None else _positive(exposure, "exposure_s")
        )
        if integration > period:
            raise ValueError("line_exposure_s must not exceed line_period_s.")
        index = max(0, math.floor((midpoint - float(start_s)) / period))
        if parsed.line_count is not None:
            index = min(index, parsed.line_count - 1)
        line_start = float(start_s) + index * period
        if line_start + integration > float(end_s) + 1.e-12:
            if index == 0:
                return EOQualityResult(
                    metrics=None, evaluation_time_s=midpoint, disposition="line_not_supported",
                    reason="no complete pushbroom line lies inside the collection interval",
                )
            line_start -= period
        midpoint = line_start + 0.5 * integration
    from sim.imaging.geometry import evaluate_point_geometry

    geometry = evaluate_point_geometry(history, frame_context, point, midpoint, pointing)
    accepted, optics_reason = evaluate_eo_optics_acceptance(
        payload=parsed,
        visible=geometry.visible,
        sensor_horizontal_rad=geometry.sensor_horizontal_rad,
        sensor_vertical_rad=geometry.sensor_vertical_rad,
        sensor_off_axis_rad=geometry.sensor_off_axis_rad,
    )
    if not accepted:
        return EOQualityResult(
            metrics=None,
            evaluation_time_s=midpoint,
            disposition=str(optics_reason),
            reason=optics_reason,
        )
    if parsed.mode == "framing":
        cross_velocity, along_velocity = _framing_scene_velocity(geometry)
    else:
        if parsed.line_period_s is None:
            raise ValueError("pushbroom quality requires a declared line period.")
        span = min(parsed.line_period_s, float(end_s) - float(start_s))
        if span <= 0.0:
            raise ValueError("pushbroom quality requires a positive line support interval.")
        before_time = max(float(start_s), midpoint - 0.5 * span)
        after_time = min(float(end_s), midpoint + 0.5 * span)
        if after_time <= before_time:
            raise ValueError("pushbroom quality requires two line support epochs.")
        before_geometry = evaluate_point_geometry(history, frame_context, point, before_time, pointing)
        after_geometry = evaluate_point_geometry(history, frame_context, point, after_time, pointing)

        def _surface_boresight_point(item: Any) -> np.ndarray:
            from sim.analysis.sensor_footprint_geometry import intersect_rays_wgs84

            intersection = intersect_rays_wgs84(
                np.asarray(item.observer_ecef_km, dtype=float),
                np.asarray(item.pointing.boresight_ecef, dtype=float).reshape(1, 3),
            )
            if not bool(intersection.hit[0]):
                raise DetectorFootprintUnavailableError("Pushbroom boresight does not intersect WGS84 at a line epoch.")
            return np.asarray(intersection.point_ecef_km[0], dtype=float)

        try:
            before_surface = _surface_boresight_point(before_geometry)
            after_surface = _surface_boresight_point(after_geometry)
        except DetectorFootprintUnavailableError as exc:
            return EOQualityResult(
                metrics=None,
                evaluation_time_s=midpoint,
                disposition="resolution_unavailable",
                reason=f"detector_footprint_unavailable: {exc}",
            )
        displacement_m = (after_surface - before_surface) * 1000.0
        dt = after_time - before_time
        cross_axis = geometry.pointing.sensor_from_ecef.T @ np.array([1.0, 0.0, 0.0])
        along_axis = geometry.pointing.sensor_from_ecef.T @ np.array([0.0, 1.0, 0.0])
        along_velocity = abs(float(displacement_m @ along_axis)) / dt
        cross_velocity = abs(float(displacement_m @ cross_axis)) / dt
        if along_velocity <= 0.0:
            raise ValueError("Pushbroom boresight motion produced zero projected along-track line spacing.")
    try:
        result = evaluate_eo_resolution_at_target(
            observer_ecef_km=geometry.observer_ecef_km,
            dcm_sensor_from_ecef=geometry.pointing.sensor_from_ecef,
            target_ecef_km=geometry.target_ecef_km,
            payload=parsed,
            incidence_angle_rad=geometry.incidence_rad,
            exposure_s=exposure,
            ground_velocity_cross_m_s=float(limits_raw.get("ground_velocity_cross_m_s", cross_velocity)),
            ground_velocity_along_m_s=float(limits_raw.get("ground_velocity_along_m_s", along_velocity)),
            jitter_cross_rad=float(limits_raw.get("jitter_cross_rad", 0.0)),
            jitter_along_rad=float(limits_raw.get("jitter_along_rad", 0.0)),
        )
    except DetectorFootprintUnavailableError as exc:
        return EOQualityResult(
            metrics=None,
            evaluation_time_s=midpoint,
            disposition="resolution_unavailable",
            reason=f"detector_footprint_unavailable: {exc}",
        )
    disposition = "qualifying"
    reason = None
    maximum = limits_raw.get("maximum_resolution_m")
    if maximum is not None:
        threshold = _positive(maximum, "limits.maximum_resolution_m")
        if result.coarser_axis_m > threshold:
            disposition = "below_resolution_requirement"
            reason = "coarser_axis_exceeded"
    return EOQualityResult(metrics=result, evaluation_time_s=midpoint, disposition=disposition, reason=reason)


__all__ = [
    "EO_MODEL_VERSION",
    "DetectorFootprintUnavailableError",
    "EOAcquisitionTiming",
    "DetectorSurfaceProjection",
    "EOQualityResult",
    "EOResolutionMetrics",
    "EOPayload",
    "MeasuredResponse",
    "detector_surface_projection",
    "evaluate_eo_optics_acceptance",
    "evaluate_eo_resolution",
    "evaluate_eo_resolution_at_target",
    "evaluate_eo_quality",
    "validate_eo_payload",
    "framing_timing",
    "pushbroom_timing",
]
