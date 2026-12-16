"""Auditable media corrections for deep-space radio observations.

The routines in this module are measurement-model components.  They do not
propagate a spacecraft, choose a station frame, or infer a calibration from
an observation.  A caller supplies the signal event, station geometry,
weather, TEC, and solar-wind assumptions explicitly.  The returned path
delays use metres and seconds, while Doppler-rate helpers use hertz.

The models are deliberately named where a choice matters.  Troposphere uses
the Saastamoinen zenith model with the Chao mapping functions.  Ionosphere
uses the first-order 40.3 TEC/f² group delay with a spherical thin shell.
Solar plasma uses the explicit n(r) = n0 (AU/r)² radial-wind model.  CSP
calibration files are parsed as TRK-2-23 adjustment records and retain their
source, interval, scope, method, and units for a review receipt.
"""

from __future__ import annotations

import math
import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import numpy as np

from .covariance import validate_covariance

C_M_S = 299_792_458.0
C_KM_S = 299_792.458
AU_KM = 149_597_870.7
TECU = 1.0e16
S_BAND_HZ = 2_295_000_000.0

_EARTH_RADIUS_KM = 6378.137
_DSN_COMPLEX_BY_STATION = {
    # DSN Services Catalog, beam-waveguide antennas at the three sites.
    24: 10, 25: 10, 26: 10, 34: 40, 54: 60,
    **{station: 10 for station in range(10, 20)},
    **{station: 40 for station in range(40, 50)},
    50: 50,
    **{station: 60 for station in range(55, 70)},
}


def _finite(value: Any, name: str) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{name} must be finite") from exc
    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite")
    return result


def _positive(value: Any, name: str) -> float:
    result = _finite(value, name)
    if result <= 0.0:
        raise ValueError(f"{name} must be positive")
    return result


def _nonnegative(value: Any, name: str) -> float:
    result = _finite(value, name)
    if result < 0.0:
        raise ValueError(f"{name} must be non-negative")
    return result


def _integer(value: Any, name: str) -> int:
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{name} must be an integer")
    result = _finite(value, name)
    if result != math.trunc(result):
        raise ValueError(f"{name} must be an integer")
    return int(result)


def _utc(value: datetime, name: str = "epoch") -> datetime:
    if not isinstance(value, datetime):
        raise TypeError(f"{name} must be a datetime")
    if value.tzinfo is None or value.utcoffset() is None:
        raise ValueError(f"{name} must be timezone-aware")
    return value.astimezone(timezone.utc)


def _number(token: str) -> float:
    text = token.strip().replace("D", "E").replace("d", "e")
    if re.fullmatch(r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)[+-]\d+", text):
        text = re.sub(r"(?<=\d)([+-]\d+)$", r"e\1", text)
    return _finite(text, "CSP coefficient")


def _numbers(text: str) -> tuple[float, ...]:
    return tuple(_number(part) for part in text.split(",") if part.strip())


def dsn_complex(station_id: int) -> int:
    """Return the DSN complex for a station identifier."""

    station = _integer(station_id, "station_id")
    if station not in _DSN_COMPLEX_BY_STATION:
        raise ValueError(f"Unknown DSN station {station}")
    return _DSN_COMPLEX_BY_STATION[station]


@dataclass(frozen=True)
class CSPCalibration:
    """One parsed TRK-2-23 ``ADJUST`` record.

    Values are kept in the units declared by the CSP ``MODEL`` field.  The
    parser does not silently convert a calibration into a path delay.
    """

    source: str
    data_type: str
    medium: str
    method: str
    start: datetime
    stop: datetime
    scope: str
    spacecraft_id: int | None
    coefficients: tuple[float, ...]
    fit_sigma_m: float | None = None
    comment: str = ""

    def __post_init__(self) -> None:
        start = _utc(self.start, "CSP start")
        stop = _utc(self.stop, "CSP stop")
        if start >= stop:
            raise ValueError("CSP calibration interval must be increasing")
        method = str(self.method).strip().upper()
        if method not in {"CONST", "DCONST", "NRMPOW", "DNRMPOW", "TRIG", "DTRIG"}:
            raise ValueError(f"Unsupported CSP method {self.method!r}")
        if not self.coefficients:
            raise ValueError("CSP calibration requires at least one coefficient")
        coefficients = tuple(_finite(value, "CSP coefficient") for value in self.coefficients)
        if method in {"CONST", "DCONST"} and len(coefficients) != 1:
            raise ValueError("CSP constant requires exactly one coefficient")
        if method in {"TRIG", "DTRIG"} and (len(coefficients) < 2 or (len(coefficients) - 2) % 2):
            raise ValueError("CSP TRIG requires a period, constant, and complete harmonic pairs")
        fit_sigma = None if self.fit_sigma_m is None else _nonnegative(self.fit_sigma_m, "fit_sigma_m")
        spacecraft_id = None if self.spacecraft_id is None else _integer(self.spacecraft_id, "spacecraft_id")
        if spacecraft_id is not None and spacecraft_id <= 0:
            raise ValueError("spacecraft_id must be positive")
        scope = str(self.scope).strip().upper()
        if not scope:
            raise ValueError("CSP scope is required")
        if scope.startswith("C"):
            if not scope[1:].isdigit():
                raise ValueError(f"Unsupported CSP scope {self.scope!r}")
            complex_id = int(scope[1:])
            if complex_id <= 0:
                raise ValueError("CSP complex must be positive")
        elif scope.isdigit():
            station_id = int(scope)
            if station_id <= 0:
                raise ValueError("CSP station must be positive")
        else:
            raise ValueError(f"Unsupported CSP scope {self.scope!r}")
        medium = " ".join(str(self.medium).upper().split())
        data_type = " ".join(str(self.data_type).upper().split())
        if not medium:
            raise ValueError("CSP medium is required")
        if not data_type:
            raise ValueError("CSP data type is required")
        object.__setattr__(self, "start", start)
        object.__setattr__(self, "stop", stop)
        object.__setattr__(self, "data_type", data_type)
        object.__setattr__(self, "medium", medium)
        object.__setattr__(self, "method", method)
        object.__setattr__(self, "scope", scope)
        object.__setattr__(self, "spacecraft_id", spacecraft_id)
        object.__setattr__(self, "coefficients", coefficients)
        object.__setattr__(self, "fit_sigma_m", fit_sigma)

    def applies(self, epoch: datetime, station_id: int, spacecraft_id: int | None = None) -> bool:
        epoch = _utc(epoch)
        if not self.start <= epoch <= self.stop:
            return False
        station = _integer(station_id, "station_id")
        scope = self.scope
        if scope.startswith("C"):
            try:
                if int(scope[1:]) != dsn_complex(station):
                    return False
            except ValueError:
                return False
        elif int(scope) != station:
            return False
        if self.spacecraft_id is None:
            return True
        if spacecraft_id is None:
            return False
        return self.spacecraft_id == _integer(spacecraft_id, "spacecraft_id")

    def evaluate(self, epoch: datetime) -> float:
        """Evaluate the source calibration at an in-range UTC epoch."""

        epoch = _utc(epoch)
        if not self.start <= epoch <= self.stop:
            raise ValueError("CSP evaluation epoch is outside its calibration interval")
        if self.method in {"CONST", "DCONST"}:
            return self.coefficients[0]
        fraction = (epoch - self.start).total_seconds() / (self.stop - self.start).total_seconds()
        if self.method in {"NRMPOW", "DNRMPOW"}:
            x = 2.0 * fraction - 1.0
            result = 0.0
            for coefficient in reversed(self.coefficients):
                result = result * x + coefficient
            if not math.isfinite(result):
                raise ValueError("CSP evaluation is non-finite")
            return result
        period, *coefficients = self.coefficients
        if period <= 0.0:
            raise ValueError("CSP TRIG period must be positive")
        angle = 2.0 * math.pi * (epoch - self.start).total_seconds() / period
        if not math.isfinite(angle):
            raise ValueError("CSP TRIG angle is non-finite")
        result = coefficients[0]
        for harmonic, (a, b) in enumerate(zip(coefficients[1::2], coefficients[2::2], strict=False), 1):
            result += a * math.cos(harmonic * angle) + b * math.sin(harmonic * angle)
        if not math.isfinite(result):
            raise ValueError("CSP evaluation is non-finite")
        return result


def _parse_csp_time(value: str) -> datetime:
    text = value.strip().replace("/", "-")
    if "," in text:
        date, clock = text.split(",", 1)
    elif "T" in text:
        date, clock = text.split("T", 1)
    else:
        raise ValueError(f"Unsupported CSP timestamp {value!r}")
    date_parts = tuple(int(part) for part in date.split("-"))
    year = date_parts[0]
    if year < 100:
        year += 2000 if year < 69 else 1900
    if len(date_parts) == 2:
        date_value = datetime(year, 1, 1, tzinfo=timezone.utc) + timedelta(days=date_parts[1] - 1)
        return datetime.fromisoformat(f"{date_value:%Y-%m-%d}T{clock.strip()}").replace(tzinfo=timezone.utc)
    if len(date_parts) != 3:
        raise ValueError(f"Unsupported CSP date {date!r}")
    return datetime.fromisoformat(f"{year:04d}-{date_parts[1]:02d}-{date_parts[2]:02d}T{clock.strip()}").replace(
        tzinfo=timezone.utc
    )


def parse_csp(source: str | Path) -> tuple[CSPCalibration, ...]:
    """Parse TRK-2-23 CSP ``ADJUST`` commands from text or a file.

    The parser accepts a path or ASCII text and raises on unterminated or
    syntactically malformed adjustment commands.  It does not download files.
    """

    path = None
    if isinstance(source, Path):
        path = source
    elif isinstance(source, str) and "\n" not in source and "\r" not in source:
        # A one-line inline command is valid CSP text.  Path probing can raise
        # for an overlong or otherwise invalid filename, so such text must
        # remain data rather than leaking an OS-level exception.
        try:
            candidate = Path(source)
            if candidate.is_file():
                path = candidate
        except (OSError, ValueError):
            path = None
    if path is not None:
        text = path.read_text(encoding="ascii", errors="strict")
        source_name = str(path)
    else:
        text = str(source)
        source_name = "inline"
    result: list[CSPCalibration] = []
    pending: list[str] | None = None
    pending_comments: list[str] = []
    fit_sigma: float | None = None
    for line in text.splitlines():
        fit = re.search(r"FITSIG\s*=\s*([-+.0-9EeDd]+)", line, re.IGNORECASE)
        if fit:
            fit_sigma = _number(fit.group(1))
        code = line.split("#", 1)[0]
        if re.search(r"\bADJUST\s*\(", code, re.IGNORECASE):
            pending = [code]
            pending_comments = [line.split("#", 1)[1].strip()] if "#" in line else []
        elif pending is not None:
            pending.append(code)
            if "#" in line:
                pending_comments.append(line.split("#", 1)[1].strip())
        assembled = " ".join(pending) if pending is not None else ""
        if pending is None or not re.search(r"\)\s*\.\s*(?:#|$)", assembled):
            continue
        command = assembled
        data = re.search(r"ADJUST\s*\(([^)]+)\)", command, re.IGNORECASE)
        method = re.search(r"\bBY\s*(D?NRMPOW|D?CONST|D?TRIG)\s*\(([^)]*)\)", command, re.IGNORECASE)
        model = re.search(r"MODEL\s*\(([^)]+)\)", command, re.IGNORECASE)
        span = re.search(r"FROM\s*\(([^)]+)\)\s*TO\s*\(([^)]+)\)", command, re.IGNORECASE)
        scope = re.search(r"DSN\s*\(([^)]+)\)", command, re.IGNORECASE)
        scid_limiter = re.search(r"SCID\s*\(([^)]*)\)", command, re.IGNORECASE)
        if scid_limiter is not None and not re.fullmatch(r"\s*\d+\s*", scid_limiter.group(1)):
            raise ValueError(f"Malformed CSP spacecraft scope in {source_name}")
        if re.search(r"QUASAR\s*\(", command, re.IGNORECASE):
            raise ValueError(f"Unsupported CSP quasar scope in {source_name}")
        scid = None if scid_limiter is None else int(scid_limiter.group(1))
        if not all((data, method, model, span, scope)):
            raise ValueError(f"Malformed CSP adjustment in {source_name}")
        comment = " ".join(part for part in pending_comments if part)
        result.append(
            CSPCalibration(
                source=source_name,
                data_type=data.group(1).strip().upper(),
                medium=" ".join(model.group(1).upper().split()),
                method=method.group(1).upper(),
                start=_parse_csp_time(span.group(1)),
                stop=_parse_csp_time(span.group(2)),
                scope=scope.group(1).strip().upper(),
                spacecraft_id=scid,
                coefficients=_numbers(method.group(2)),
                fit_sigma_m=fit_sigma,
                comment=comment,
            )
        )
        pending = None
        pending_comments = []
        fit_sigma = None
    if pending is not None:
        raise ValueError(f"Unterminated CSP adjustment in {source_name}")
    return tuple(result)


def select_csp(
    records: Iterable[CSPCalibration], epoch: datetime, station_id: int, *, medium: str, spacecraft_id: int | None = 74
) -> CSPCalibration | None:
    """Select the narrowest applicable calibration interval."""

    station = _integer(station_id, "station_id")
    candidates = [
        record
        for record in records
        if record.medium == " ".join(medium.upper().split()) and record.applies(epoch, station, spacecraft_id)
    ]
    if not candidates:
        return None

    return min(candidates, key=lambda item: (item.stop - item.start, item.start))


@dataclass(frozen=True)
class WeatherSample:
    """Station weather required by the Saastamoinen model."""

    epoch: datetime
    pressure_hpa: float
    temperature_k: float
    relative_humidity_percent: float
    station_complex: int | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "epoch", _utc(self.epoch, "weather epoch"))
        pressure = _positive(self.pressure_hpa, "pressure_hpa")
        temperature = _positive(self.temperature_k, "temperature_k")
        humidity = _finite(self.relative_humidity_percent, "relative_humidity_percent")
        if not 150.0 <= temperature <= 350.0 or not 0.0 <= humidity <= 100.0 or not 200.0 <= pressure <= 1200.0:
            raise ValueError("weather values are outside the supported physical envelope")
        station_complex = None if self.station_complex is None else _integer(self.station_complex, "station_complex")
        if station_complex is not None and station_complex <= 0:
            raise ValueError("station_complex must be positive")
        object.__setattr__(self, "pressure_hpa", pressure)
        object.__setattr__(self, "temperature_k", temperature)
        object.__setattr__(self, "relative_humidity_percent", humidity)
        object.__setattr__(self, "station_complex", station_complex)


def interpolate_weather(
    records: Sequence[WeatherSample],
    epoch: datetime,
    *,
    station_complex: int | None = None,
    maximum_age_s: float = 3600.0,
) -> WeatherSample:
    """Linearly interpolate one complex's weather, with an explicit age bound."""

    if not records:
        raise ValueError("at least one weather record is required")
    epoch = _utc(epoch)
    maximum_age_s = _nonnegative(maximum_age_s, "maximum_age_s")
    requested_complex = None if station_complex is None else _integer(station_complex, "station_complex")
    complexes = {row.station_complex for row in records if row.station_complex is not None}
    if requested_complex is None and (
        len(complexes) > 1 or (complexes and any(row.station_complex is None for row in records))
    ):
        raise ValueError("station_complex is required when records cover multiple complexes")
    if requested_complex is not None:
        selected = [row for row in records if row.station_complex == requested_complex]
    else:
        selected = [row for row in records if row.station_complex is None or row.station_complex in complexes]
    if not selected:
        raise ValueError("no weather records match station_complex")
    selected = sorted(selected, key=lambda row: row.epoch)
    if any(left.epoch == right.epoch for left, right in zip(selected, selected[1:], strict=False)):
        raise ValueError("weather records must have distinct epochs")
    offsets = np.array([(row.epoch - epoch).total_seconds() for row in selected])
    if float(np.min(np.abs(offsets))) > maximum_age_s:
        raise ValueError("no weather record is within maximum_age_s")
    values = {
        name: float(np.interp(0.0, offsets, np.array([getattr(row, name) for row in selected])))
        for name in ("pressure_hpa", "temperature_k", "relative_humidity_percent")
    }
    result_complex = requested_complex if requested_complex is not None else next(iter(complexes), None)
    return WeatherSample(epoch, **values, station_complex=result_complex)


@dataclass(frozen=True)
class TroposphereDelay:
    zenith_hydrostatic_m: float
    zenith_wet_m: float
    hydrostatic_mapping: float
    wet_mapping: float
    slant_delay_m: float
    model: str = "saastamoinen_chao_1974"

    @property
    def delay_s(self) -> float:
        return self.slant_delay_m / C_M_S

    def to_dict(self) -> dict[str, float | str]:
        return {
            "zenith_hydrostatic_m": self.zenith_hydrostatic_m,
            "zenith_wet_m": self.zenith_wet_m,
            "hydrostatic_mapping": self.hydrostatic_mapping,
            "wet_mapping": self.wet_mapping,
            "slant_delay_m": self.slant_delay_m,
            "delay_s": self.delay_s,
            "model": self.model,
        }


def chao_mapping_factors(elevation_deg: float) -> tuple[float, float]:
    """Return Chao 1974 hydrostatic and wet mapping factors."""

    elevation = _finite(elevation_deg, "elevation_deg")
    if not 2.0 <= elevation <= 90.0:
        raise ValueError("radio troposphere requires elevation in [2, 90] degrees")
    sine = math.sin(math.radians(elevation))
    tangent = math.tan(math.radians(elevation))
    hydrostatic = 1.0 / (sine + 0.00143 / (tangent + 0.0445))
    wet = 1.0 / (sine + 0.00035 / (tangent + 0.017))
    return hydrostatic, wet


def saastamoinen_troposphere_delay(
    *,
    elevation_deg: float,
    latitude_deg: float,
    height_m: float,
    pressure_hpa: float,
    temperature_k: float,
    relative_humidity_percent: float,
) -> TroposphereDelay:
    """Calculate one-way radio delay with Saastamoinen plus Chao mapping."""

    latitude = _finite(latitude_deg, "latitude_deg")
    height = _finite(height_m, "height_m")
    if not -90.0 <= latitude <= 90.0 or not -500.0 <= height <= 10000.0:
        raise ValueError("station latitude or height is outside the supported envelope")
    weather = WeatherSample(datetime(2000, 1, 1, tzinfo=timezone.utc), pressure_hpa, temperature_k, relative_humidity_percent)
    temperature_c = weather.temperature_k - 273.15
    saturation_hpa = 6.1121 * math.exp((18.678 - temperature_c / 234.5) * (temperature_c / (257.14 + temperature_c)))
    vapor_hpa = weather.relative_humidity_percent / 100.0 * saturation_hpa
    latitude_rad = math.radians(latitude)
    height_km = height / 1000.0
    denominator = 1.0 - 0.00266 * math.cos(2.0 * latitude_rad) - 0.00028 * height_km
    zenith_hydrostatic = 0.0022768 * weather.pressure_hpa / denominator
    zenith_wet = 0.002277 * (1255.0 / weather.temperature_k + 0.05) * vapor_hpa
    hydrostatic_mapping, wet_mapping = chao_mapping_factors(elevation_deg)
    return TroposphereDelay(
        zenith_hydrostatic,
        zenith_wet,
        hydrostatic_mapping,
        wet_mapping,
        zenith_hydrostatic * hydrostatic_mapping + zenith_wet * wet_mapping,
    )


def thin_shell_mapping_factor(elevation_deg: float, *, shell_height_km: float = 350.0) -> float:
    """Map vertical TEC to slant TEC using a spherical thin ionosphere shell."""

    elevation = _finite(elevation_deg, "elevation_deg")
    shell_height = _positive(shell_height_km, "shell_height_km")
    if not 0.0 < elevation <= 90.0 or shell_height > 2000.0:
        raise ValueError("thin-shell elevation or height is outside the supported envelope")
    ratio = _EARTH_RADIUS_KM / (_EARTH_RADIUS_KM + shell_height)
    return 1.0 / math.sqrt(1.0 - (ratio * math.cos(math.radians(elevation))) ** 2)


def ionosphere_group_delay_m(tec_u: float, frequency_hz: float) -> float:
    """Return positive first-order ionospheric group delay in metres."""

    tec = _finite(tec_u, "tec_u")
    frequency = _positive(frequency_hz, "frequency_hz")
    if tec < 0.0:
        raise ValueError("tec_u must be non-negative")
    return 40.3 * tec * TECU / frequency**2


def ionosphere_delay_from_vertical_tec_m(
    vertical_tec_u: float, *, elevation_deg: float, frequency_hz: float, shell_height_km: float = 350.0
) -> float:
    """Return first-order group delay from vertical TEC and a thin shell."""

    return ionosphere_group_delay_m(
        _finite(vertical_tec_u, "vertical_tec_u")
        * thin_shell_mapping_factor(elevation_deg, shell_height_km=shell_height_km),
        frequency_hz,
    )


def solar_plasma_column_tec_u(
    sun_to_transmitter_km: Sequence[float],
    sun_to_receiver_km: Sequence[float],
    *,
    electron_density_at_1au_cm3: float = 5.0,
    minimum_impact_parameter_km: float = 1.0e6,
) -> float:
    """Integrate an explicit inverse-square solar-wind density along a leg.

    The endpoint vectors are heliocentric and expressed in the same frame.
    This spherical steady-wind model is suitable as a declared first-order
    correction.  It is not a substitute for a mission solar-plasma product.
    """

    first = np.asarray(sun_to_transmitter_km, dtype=float)
    second = np.asarray(sun_to_receiver_km, dtype=float)
    if first.shape != (3,) or second.shape != (3,) or not np.isfinite(first).all() or not np.isfinite(second).all():
        raise ValueError("solar plasma endpoints must be finite three-vectors")
    density = _positive(electron_density_at_1au_cm3, "electron_density_at_1au_cm3")
    minimum_impact = _positive(minimum_impact_parameter_km, "minimum_impact_parameter_km")
    line = second - first
    length = float(np.linalg.norm(line))
    if not math.isfinite(length) or length <= 0.0:
        raise ValueError("solar plasma endpoints must be distinct")
    unit = line / length
    along = float(np.dot(first, unit))
    if not math.isfinite(along):
        raise ValueError("solar plasma geometry is non-finite")
    # Computing ||first||² - along² loses all transverse information when a
    # deep-space endpoint is very large and the line of sight is nearly
    # radial.  Scale the endpoints before taking their cross product; this is
    # the same point-to-line distance without the catastrophic subtraction.
    scale = float(max(np.max(np.abs(first)), np.max(np.abs(second))))
    if not math.isfinite(scale) or scale <= 0.0:
        raise ValueError("solar plasma geometry is non-finite")
    scaled_first = first / scale
    scaled_second = second / scale
    scaled_length = float(np.linalg.norm(scaled_second - scaled_first))
    if not math.isfinite(scaled_length) or scaled_length <= 0.0:
        raise ValueError("solar plasma geometry is non-finite")
    impact = scale * float(np.linalg.norm(np.cross(scaled_first, scaled_second))) / scaled_length
    if not math.isfinite(impact) or impact < minimum_impact:
        raise ValueError("solar plasma line of sight passes inside minimum impact parameter")
    # Use the atan2 difference identity instead of subtracting two nearly
    # equal angles for a distant, high-impact-parameter leg.  Normalize the
    # arguments first so products of large heliocentric distances cannot
    # overflow.
    angle_scale = max(impact, abs(along), abs(along + length), length)
    if not math.isfinite(angle_scale) or angle_scale <= 0.0:
        raise ValueError("solar plasma geometry is non-finite")
    numerator = (impact / angle_scale) * (length / angle_scale)
    denominator = (impact / angle_scale) ** 2 + (along / angle_scale) * ((along + length) / angle_scale)
    angle = math.atan2(numerator, denominator)
    column_m2 = density * 1.0e6 * AU_KM**2 * 1000.0 * angle / impact
    return column_m2 / TECU


def solar_plasma_delay_m(
    sun_to_transmitter_km: Sequence[float],
    sun_to_receiver_km: Sequence[float],
    *,
    frequency_hz: float,
    electron_density_at_1au_cm3: float = 5.0,
    minimum_impact_parameter_km: float = 1.0e6,
) -> float:
    """Return first-order group delay from the inverse-square solar-wind model."""

    return ionosphere_group_delay_m(
        solar_plasma_column_tec_u(
            sun_to_transmitter_km,
            sun_to_receiver_km,
            electron_density_at_1au_cm3=electron_density_at_1au_cm3,
            minimum_impact_parameter_km=minimum_impact_parameter_km,
        ),
        frequency_hz,
    )


@dataclass(frozen=True)
class MediaCorrection:
    """One-leg correction values with explicit frequency and provenance."""

    frequency_hz: float
    troposphere_m: float = 0.0
    ionosphere_m: float = 0.0
    solar_plasma_m: float = 0.0
    hardware_delay_s: float = 0.0
    sources: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        frequency = _positive(self.frequency_hz, "frequency_hz")
        values = tuple(
            _finite(value, "media correction") for value in (self.troposphere_m, self.ionosphere_m, self.solar_plasma_m)
        )
        hardware = _finite(self.hardware_delay_s, "hardware_delay_s")
        if hardware < 0.0:
            raise ValueError("hardware_delay_s must be non-negative")
        object.__setattr__(self, "frequency_hz", frequency)
        object.__setattr__(self, "troposphere_m", values[0])
        object.__setattr__(self, "ionosphere_m", values[1])
        object.__setattr__(self, "solar_plasma_m", values[2])
        object.__setattr__(self, "hardware_delay_s", hardware)
        object.__setattr__(self, "sources", tuple(str(source) for source in self.sources if str(source).strip()))

    @property
    def propagation_delay_m(self) -> float:
        return self.troposphere_m + self.ionosphere_m + self.solar_plasma_m

    @property
    def propagation_delay_s(self) -> float:
        return self.propagation_delay_m / C_M_S

    @property
    def total_delay_s(self) -> float:
        return self.propagation_delay_s + self.hardware_delay_s

    @property
    def phase_delay_s(self) -> float:
        """Carrier phase delay with first-order dispersive advance."""
        return (self.troposphere_m - self.ionosphere_m - self.solar_plasma_m) / C_M_S + self.hardware_delay_s

    def to_dict(self) -> dict[str, Any]:
        return {
            "phase_delay_s": self.phase_delay_s,
            "frequency_hz": self.frequency_hz,
            "troposphere_m": self.troposphere_m,
            "ionosphere_m": self.ionosphere_m,
            "solar_plasma_m": self.solar_plasma_m,
            "hardware_delay_s": self.hardware_delay_s,
            "propagation_delay_m": self.propagation_delay_m,
            "total_delay_s": self.total_delay_s,
            "sources": list(self.sources),
        }


def sum_media_legs(legs: Sequence[MediaCorrection]) -> MediaCorrection:
    """Sum separate uplink/downlink corrections without changing frequency."""

    if not legs:
        raise ValueError("at least one media leg is required")
    frequencies = {_positive(leg.frequency_hz, "frequency_hz") for leg in legs}
    if len(frequencies) != 1:
        raise ValueError("media legs must use one declared frequency")
    return MediaCorrection(
        next(iter(frequencies)),
        sum(leg.troposphere_m for leg in legs),
        sum(leg.ionosphere_m for leg in legs),
        sum(leg.solar_plasma_m for leg in legs),
        sum(leg.hardware_delay_s for leg in legs),
        tuple(source for leg in legs for source in leg.sources),
    )


@dataclass(frozen=True)
class DopplerComponents:
    """Common fractional shift and first-channel dispersive fractional shift."""

    common: float
    dispersive_first: float
    jacobian_per_hz: np.ndarray
    covariance: np.ndarray


def separate_downlink_doppler(
    residuals_hz: Sequence[float],
    carriers_hz: Sequence[float],
    covariance_hz2: np.ndarray,
    *,
    uplinks_hz: Sequence[float] | None,
) -> DopplerComponents:
    """Separate simultaneous fractional residuals on two downlink bands.

    Supply observed minus model in Hz on matched counts with the same
    endpoints, time scale, integration interval and sign. Use the physical
    downlink carriers, not receiver beat frequencies. Set uplinks_hz to None
    for one-way links, or provide the same coherent uplink for both channels.
    A shared uplink contribution stays in the common component. Separate
    unknown uplink and downlink plasma rates need more than two channels.
    """
    frequencies = np.asarray(carriers_hz, dtype=float)
    residuals = np.asarray(residuals_hz, dtype=float)
    if frequencies.shape != (2,) or not np.all(np.isfinite(frequencies) & (frequencies > 0)):
        raise ValueError("Two positive finite downlink frequencies are required")
    if residuals.shape != (2,) or not np.all(np.isfinite(residuals)):
        raise ValueError("Two finite Doppler residuals are required")
    if uplinks_hz is not None:
        up = np.asarray(uplinks_hz, dtype=float)
        if up.shape != (2,) or not np.all(np.isfinite(up) & (up > 0)) or up[0] != up[1]:
            raise ValueError("Two coherent channels require one common uplink")
    noise = validate_covariance(covariance_hz2, 2, name="Doppler covariance")
    # Split y_i = common + dispersive_first * (f_1 / f_i)^2 with
    # y_i = residual_i / f_i. Scale first to avoid squaring large carriers.
    a, b = (frequencies / frequencies.max()) ** 2
    if abs(b - a) <= np.sqrt(np.finfo(float).eps):
        raise ValueError("Downlink frequencies are too close to separate dispersion")
    weights = np.array([[-a, b], [b, -b]]) / (b - a) / frequencies
    common, dispersive = weights @ residuals
    if not math.isfinite(common) or not math.isfinite(dispersive):
        raise ValueError("Nonfinite fractional Doppler components")
    projected = weights @ noise @ weights.T
    covariance = validate_covariance((projected + projected.T) * 0.5, 2, name="component covariance")
    weights.setflags(write=False)
    covariance.setflags(write=False)
    return DopplerComponents(float(common), float(dispersive), weights, covariance)


def media_doppler_rate_hz(
    start: MediaCorrection,
    stop: MediaCorrection,
    *,
    interval_s: float,
    two_way: bool = False,
    carrier_phase: bool = False,
) -> dict[str, float]:
    """Convert a finite-difference path-delay change to signed Doppler.

    Use ``carrier_phase=True`` for the first-order dispersive phase advance.
    The default uses group delay. The sign is ``-f d(delay)/dt``.  For a two-way observable, pass the sum of
    its uplink and downlink legs and leave ``two_way=False``.  Setting
    ``two_way=True`` doubles a one-way correction for a symmetric diagnostic.
    A production coherent observable should evaluate each solved leg at its
    own epoch and use :func:`sum_media_legs` instead.
    """

    interval = _positive(interval_s, "interval_s")
    if not math.isclose(start.frequency_hz, stop.frequency_hz, rel_tol=0.0, abs_tol=0.0):
        raise ValueError("start and stop media frequencies must match")
    factor = 2.0 if two_way else 1.0
    values = {}
    for name in ("troposphere_m", "ionosphere_m", "solar_plasma_m"):
        rate = (getattr(stop, name) - getattr(start, name)) / interval
        short_name = name.removesuffix("_m")
        values[f"{short_name}_rate_m_s"] = rate
        sign = -1.0 if carrier_phase and name != "troposphere_m" else 1.0
        values[f"{short_name}_hz"] = -factor * start.frequency_hz * sign * rate / C_M_S
    values["total_hz"] = sum(
        values[f"{name.removesuffix('_m')}_hz"] for name in ("troposphere_m", "ionosphere_m", "solar_plasma_m")
    )
    values["hardware_hz"] = -factor * start.frequency_hz * (stop.hardware_delay_s - start.hardware_delay_s) / interval
    values["total_hz"] += values["hardware_hz"]
    values["two_way_factor"] = factor
    return values


def hardware_delay_seconds(*, uplink_delay_ns: float = 0.0, downlink_delay_ns: float = 0.0) -> float:
    """Convert native ODF hardware delay fields without inventing station bias."""

    uplink = _finite(uplink_delay_ns, "uplink_delay_ns")
    downlink = _finite(downlink_delay_ns, "downlink_delay_ns")
    if uplink < 0.0 or downlink < 0.0:
        raise ValueError("ODF hardware delays must be non-negative")
    return (uplink + downlink) * 1.0e-9


def build_media_correction(
    epoch: datetime,
    *,
    station_id: int,
    frequency_hz: float,
    elevation_deg: float,
    latitude_deg: float | None = None,
    height_m: float | None = None,
    weather: WeatherSample | None = None,
    vertical_tec_u: float | None = None,
    solar_endpoints_km: tuple[Sequence[float], Sequence[float]] | None = None,
    ionosphere_csp: Sequence[CSPCalibration] = (),
    troposphere_csp: Sequence[CSPCalibration] = (),
    seasonal_troposphere_csp: Sequence[CSPCalibration] = (),
    spacecraft_id: int | None = 74,
    electron_density_at_1au_cm3: float = 5.0,
    minimum_solar_impact_parameter_km: float = 1.0e6,
    hardware_uplink_delay_ns: float = 0.0,
    hardware_downlink_delay_ns: float = 0.0,
) -> MediaCorrection:
    """Build one explicit station-to-spacecraft media leg.

    For DSN monthly NUPART adjustments, pass the separate baseline TRIG
    table as ``seasonal_troposphere_csp``. Both wet and dry records must
    cover the epoch in each supplied table. A single troposphere table
    retains its original interpretation as the complete correction.

    The caller must choose either a weather-derived or CSP-derived
    troposphere and either vertical TEC or a CSP ionosphere record.  Supplying
    both is rejected to prevent double application.  ``solar_endpoints_km``
    contains heliocentric transmitter and receiver vectors at the solved leg
    epochs.  Call this once per leg, then combine the results with
    :func:`sum_media_legs` for a two-way observable.
    """

    epoch = _utc(epoch)
    frequency = _positive(frequency_hz, "frequency_hz")
    station = _integer(station_id, "station_id")
    if station <= 0:
        raise ValueError("station_id must be positive")
    if weather is not None and (latitude_deg is None or height_m is None):
        raise ValueError("latitude_deg and height_m are required with weather")
    if weather is not None:
        if weather.epoch != epoch:
            raise ValueError("weather epoch must match correction epoch; interpolate weather first")
        if weather.station_complex is not None:
            try:
                expected_complex = dsn_complex(station)
            except ValueError as exc:
                raise ValueError("weather station_complex requires a known DSN station") from exc
            if weather.station_complex != expected_complex:
                raise ValueError("weather station_complex does not match station_id")
    if seasonal_troposphere_csp and not troposphere_csp:
        raise ValueError("seasonal_troposphere_csp requires a separate monthly troposphere_csp")
    if weather is not None and troposphere_csp:
        raise ValueError("weather and troposphere_csp cannot both be supplied")
    if vertical_tec_u is not None and ionosphere_csp:
        raise ValueError("vertical_tec_u and ionosphere_csp cannot both be supplied")
    troposphere_m = 0.0
    ionosphere_m = 0.0
    sources: list[str] = []
    if weather is not None:
        delay = saastamoinen_troposphere_delay(
            elevation_deg=elevation_deg,
            latitude_deg=float(latitude_deg),
            height_m=float(height_m),
            pressure_hpa=weather.pressure_hpa,
            temperature_k=weather.temperature_k,
            relative_humidity_percent=weather.relative_humidity_percent,
        )
        troposphere_m = delay.slant_delay_m
        sources.append("saastamoinen_chao_1974")
    elif troposphere_csp:
        hydrostatic_mapping, wet_mapping = chao_mapping_factors(elevation_deg)
        tables = [troposphere_csp]
        if seasonal_troposphere_csp:
            tables.append(seasonal_troposphere_csp)
        for index, table in enumerate(tables):
            wet = select_csp(table, epoch, station, medium="WET NUPART", spacecraft_id=None)
            dry = select_csp(table, epoch, station, medium="DRY NUPART", spacecraft_id=None)
            if wet is None or dry is None:
                raise ValueError("CSP troposphere requires both WET NUPART and DRY NUPART records")
            if seasonal_troposphere_csp and any(
                (record.method in {"TRIG", "DTRIG"}) != bool(index) for record in (dry, wet)
            ):
                raise ValueError("Only the separate seasonal troposphere table may supply TRIG terms")
            troposphere_m += dry.evaluate(epoch) * hydrostatic_mapping + wet.evaluate(epoch) * wet_mapping
            sources.extend((f"csp:{dry.source}", f"csp:{wet.source}"))
    if vertical_tec_u is not None:
        ionosphere_m = ionosphere_delay_from_vertical_tec_m(
            vertical_tec_u,
            elevation_deg=elevation_deg,
            frequency_hz=frequency,
        )
        sources.append("thin_shell_350km_tec")
    elif ionosphere_csp:
        ion = select_csp(ionosphere_csp, epoch, station, medium="CHPART", spacecraft_id=spacecraft_id)
        if ion is None:
            raise ValueError("no applicable CSP CHPART ionosphere record")
        ionosphere_m = ion.evaluate(epoch) * (S_BAND_HZ / frequency) ** 2
        if ionosphere_m < 0.0:
            raise ValueError("CSP ionosphere group delay must be non-negative")
        sources.append(f"csp:{ion.source}")
    solar_m = 0.0
    if solar_endpoints_km is not None:
        if len(solar_endpoints_km) != 2:
            raise ValueError("solar_endpoints_km must contain transmitter and receiver vectors")
        solar_m = solar_plasma_delay_m(
            solar_endpoints_km[0],
            solar_endpoints_km[1],
            frequency_hz=frequency,
            electron_density_at_1au_cm3=electron_density_at_1au_cm3,
            minimum_impact_parameter_km=minimum_solar_impact_parameter_km,
        )
        sources.append("solar_wind_inverse_square")
    hardware = hardware_delay_seconds(
        uplink_delay_ns=hardware_uplink_delay_ns,
        downlink_delay_ns=hardware_downlink_delay_ns,
    )
    if hardware:
        sources.append("odf_hardware_delay")
    return MediaCorrection(frequency, troposphere_m, ionosphere_m, solar_m, hardware, tuple(sources))


_LIMB_NODES, _LIMB_WEIGHTS = np.polynomial.legendre.leggauss(32)


@dataclass(frozen=True)
class NeutralAtmospherePath:
    """Finite straight-segment result for an exponential neutral atmosphere."""

    minimum_height_km: float
    excess_path_m: float

    @property
    def delay_s(self) -> float:
        """Positive nondispersive excess travel time for this leg."""
        return self.excess_path_m / C_M_S


def neutral_atmosphere_path(
    transmit_relative_km: Sequence[float],
    receive_relative_km: Sequence[float],
    *,
    equatorial_radius_km: float,
    polar_radius_km: float,
    scale_height_km: float,
    reference_refractivity: float,
    minimum_valid_height_km: float = 0.0,
) -> NeutralAtmospherePath:
    """Integrate n - 1 on one retarded radio leg, to first order in refractivity.

    Subtract the body's center at each endpoint's own epoch. Express both
    displacements in the *same* nonrotating basis with z along the pole.
    The center moves linearly over the leg. Equidensity shells are similar
    spheroids, with height measured by the difference in equatorial radii.
    The dimensionless refractivity at height h is (n0 - 1) exp(-h/H).

    The lower domain boundary is explicit because a reference spheroid can
    lie above local terrain. Test solid-body visibility separately. This
    weak-refraction calculation does not trace bent rays or model plasma.
    """
    radius = _positive(equatorial_radius_km, "equatorial_radius_km")
    pole = _positive(polar_radius_km, "polar_radius_km")
    scale = _positive(scale_height_km, "scale_height_km")
    base = _finite(reference_refractivity, "reference_refractivity")
    floor = _finite(minimum_valid_height_km, "minimum_valid_height_km")
    if base < 0 or floor <= -radius:
        raise ValueError("Invalid neutral refractivity or height domain")
    endpoints = np.asarray([transmit_relative_km, receive_relative_km], dtype=float)
    if endpoints.shape != (2, 3) or not np.all(np.isfinite(endpoints)):
        raise ValueError("Neutral atmosphere endpoints must be finite three-vectors")
    # Start near the body to limit cancellation on interplanetary baselines.
    a, b = endpoints
    if a @ a > b @ b:
        a, b = b, a
    length = float(np.linalg.norm(b - a))
    if not math.isfinite(length) or length == 0:
        raise ValueError("Neutral atmosphere leg requires distinct endpoints")
    stretch = np.array([1.0, 1.0, radius / pole])
    origin = a * stretch
    direction = (b - a) * stretch / length
    speed = float(np.linalg.norm(direction))
    direction /= speed
    # Distance along the stretched ray relative to the infinite-line tangent.
    start = float(origin @ direction)
    stop = start + length * speed
    impact = float(np.linalg.norm(origin - start * direction))
    nearest = max(start, -stop, 0.0)
    minimum = math.hypot(impact, nearest) - radius
    if not math.isfinite(minimum) or minimum < floor:
        raise ValueError("Signal leg below neutral atmosphere height domain")
    if base == 0 or minimum >= 50 * scale:
        return NeutralAtmospherePath(minimum, 0.0)
    if -minimum / scale > 700:
        raise ValueError("Neutral atmosphere profile overflows along this leg")
    # Restrict quadrature to the atmospheric shell even when one endpoint
    # is many astronomical units away. Split grazing rays at the tangent.
    outer = radius + minimum + 50 * scale
    limit = math.sqrt(max(0.0, (outer - impact) * (outer + impact)))
    lo, hi = max(-limit, start), min(limit, stop)
    integral = 0.0
    for left, right in ((lo, min(0.0, hi)), (max(0.0, lo), hi)):
        if right > left:
            half = (right - left) / 2
            t = left + half * (1 + _LIMB_NODES)
            h = np.hypot(impact, t) - radius
            integral += half * float(_LIMB_WEIGHTS @ np.exp(-h / scale))
    excess = 1000.0 * base * integral / speed
    if not math.isfinite(excess):
        raise ValueError("Non-finite neutral atmosphere delay")
    return NeutralAtmospherePath(minimum, excess)


__all__ = [
    "AU_KM",
    "C_M_S",
    "C_KM_S",
    "S_BAND_HZ",
    "CSPCalibration",
    "MediaCorrection",
    "NeutralAtmospherePath",
    "neutral_atmosphere_path",
    "TroposphereDelay",
    "WeatherSample",
    "dsn_complex",
    "parse_csp",
    "select_csp",
    "interpolate_weather",
    "chao_mapping_factors",
    "saastamoinen_troposphere_delay",
    "thin_shell_mapping_factor",
    "ionosphere_group_delay_m",
    "ionosphere_delay_from_vertical_tec_m",
    "solar_plasma_column_tec_u",
    "solar_plasma_delay_m",
    "build_media_correction",
    "sum_media_legs",
    "DopplerComponents",
    "separate_downlink_doppler",
    "media_doppler_rate_hz",
    "hardware_delay_seconds",
]
