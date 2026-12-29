"""Retrospective SAR image-quality ledgers for Earth observation.

This module evaluates a declared stripmap or spotlight collection at one
surface point.  It is deliberately a post-processing model.  Inputs include
the point-specific aperture and quality model, so it does not command a
spacecraft, schedule collections, or model a detection decision.

The model keeps three concerns separate:

* geometry and aperture support are supplied by the trajectory evaluator;
* resolution is derived from processed range bandwidth and coherent angular
  support; and
* sensitivity and scene ratios are evaluated from either a supplied NESZ
  curve, a transparent radar-equation ledger, or calibrated image powers.

All distances are metres, angles are radians, bandwidth is hertz, and dB
values use 10 log10 of power ratios.  A surface NESZ is sigma-zero at image
SNR = 0 dB.  A reference-scatterer ledger uses the same effective resolution
cell area for signal, clutter, and noise.
"""

from __future__ import annotations

import bisect
import math
from dataclasses import dataclass
from typing import Any, Literal, Mapping

from sim.numeric_backend import DEFAULT_RUST, normalize_numeric_backend

from .sar_ground_response import (
    _PROCESSING_WEIGHT_ALIASES,
    DIRECTIONAL_HALF_POWER_CONVENTION,
    RANGE_PROJECTION_CONVENTION,
    SUPPORTED_GROUND_RESOLUTION_CONVENTIONS,
    SARGroundResponse,
    _power_half_width_factor,
)

SAR_IMAGING_MODEL = "oel.retrospective-sar-imaging.v1"
_SPEED_OF_LIGHT_M_S = 299_792_458.0
_BOLTZMANN_J_K = 1.380_649e-23
_ANGLE_EPS = 1.0e-12

SARModeName = Literal["stripmap", "spotlight"]
LookSide = Literal["left", "right", "either"]
ObservedLookSide = Literal["left", "right", "nadir", "unknown"]
ResolutionCriterion = Literal["ideal", "three_db_width", "power_half_width", "custom"]
NESZCoordinate = Literal[
    "incidence_rad", "off_nadir_rad", "squint_rad", "aperture_angle_span_rad", "slant_range_m"
]

# The integrated, unit-peak power impulse response of a separable cosine
# window is a more useful thermal normalization than the display width of the
# main lobe.  Parseval gives this dimensionless one-dimensional factor without
# a sampled FFT:
#
#   F_w = integral |W(u)/W(0)|^2 du
#       = integral w(t)^2 dt / (integral w(t) dt)^2.
#
# The two-dimensional response-cell factor is F_w**2 because SARMode uses one
# processing weight for both processed directions.  Keep the values derived
# from the standard continuous windows here so the radiometric path does not
# accidentally use a -3 dB width as an area normalization.
_UNIT_PEAK_POWER_IRF_FACTORS = {
    "uniform": 1.0,
    "hamming": (0.54**2 + 0.46**2 / 2.0) / 0.54**2,
    "hann": (0.50**2 + 0.50**2 / 2.0) / 0.50**2,
}
def _unit_peak_power_irf_factor(processing_weight: str) -> float:
    """Return the one-dimensional integrated unit-peak power response.

    This is deliberately independent of the selected display criterion.  A
    ``three_db_width`` is a useful reported resolution convention, but it is
    not the integral of the impulse response and must not replace the thermal
    response-cell normalization.
    """

    weight = _PROCESSING_WEIGHT_ALIASES.get(
        str(processing_weight).strip().lower(), str(processing_weight).strip().lower()
    )
    try:
        return _UNIT_PEAK_POWER_IRF_FACTORS[weight]
    except KeyError as exc:
        raise ValueError(f"Unsupported standard processing weight {processing_weight!r}.") from exc


def _normalise_processing_weight(value: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError("processing_weight must be a non-empty string.")
    return value.strip().lower().replace("-", "_").replace(" ", "_")


def _finite(value: float, field: str) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{field} must be finite.")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{field} must be finite.")
    return result


def _positive(value: float, field: str) -> float:
    result = _finite(value, field)
    if result <= 0.0:
        raise ValueError(f"{field} must be positive.")
    return result


def _nonnegative(value: float, field: str) -> float:
    result = _finite(value, field)
    if result < 0.0:
        raise ValueError(f"{field} must be nonnegative.")
    return result


def _db_from_ratio(numerator: float, denominator: float, field: str) -> float:
    num = _nonnegative(numerator, f"{field}.numerator")
    den = _nonnegative(denominator, f"{field}.denominator")
    if num == 0.0 and den == 0.0:
        raise ValueError(f"{field} is undefined when both powers are zero.")
    if num == 0.0:
        return -math.inf
    if den == 0.0:
        return math.inf
    return 10.0 * math.log10(num / den)


def _linear_from_db(value_db: float, field: str) -> float:
    value = _finite(value_db, field)
    # Reject values that would overflow the exponential instead of silently
    # producing an invalid scene ledger.
    if value > 3080.0 or value < -3080.0:
        raise ValueError(f"{field} is outside the finite dB range.")
    return 10.0 ** (value / 10.0)


@dataclass(frozen=True)
class SARMode:
    """Declared stripmap or spotlight processing and steering constraints.

    ``resolution_criterion="ideal"`` with the default uniform weight retains
    OEL's legacy widths ``c/(2B)`` and ``lambda/(2*angle)`` exactly.  The
    ``three_db_width`` and ``power_half_width`` criteria use the full power
    half-width of the processed spectrum.  Uniform processing uses the
    analytic sine-cardinal multiplier 0.8858929414; standard centered Hamming
    and Hann cosine windows use their exact continuous spectral transforms,
    with multipliers 1.3029820808 and 1.4405825801 respectively.  ``custom``
    requires explicit directional calibration factors because no universal
    width convention exists for an arbitrary processor or measured impulse
    response.  Thermal response-cell area is modeled separately from those
    display widths: standard windows use the integral of their unit-peak
    power impulse response, while a custom width calibration requires an
    externally supplied response-cell area for radiometry.
    """

    mode: SARModeName
    wavelength_m: float
    range_bandwidth_hz: float
    minimum_aperture_duration_s: float = 0.0
    minimum_aperture_angle_rad: float = 0.0
    maximum_squint_rad: float = math.pi / 2.0
    minimum_off_nadir_rad: float = 0.0
    maximum_off_nadir_rad: float = math.pi / 2.0
    look_side: LookSide = "either"
    azimuth_beamwidth_rad: float | None = None
    antenna_azimuth_length_m: float | None = None
    resolution_criterion: ResolutionCriterion = "ideal"
    processing_weight: str = "uniform"
    # ``None`` means use the declared standard convention.  The legacy ideal
    # mode resolves it to 1.0, while standard non-ideal modes derive the
    # factor from their spectral width.  A supplied value is the full
    # directional calibration factor already included in the slant width (not
    # an extra multiplier at ground-response time). ``custom`` requires both
    # factors explicitly so a calibrated width is never mistaken for ideal.
    range_resolution_factor: float | None = None
    azimuth_resolution_factor: float | None = None
    polarization: str | None = None
    # ``range_projection`` preserves the historical ground-range secant and
    # slant-plane azimuth contract.  ``directional_half_power`` is opt-in and
    # requires the evaluator to provide retained ECEF aperture geometry.
    ground_resolution_convention: str = RANGE_PROJECTION_CONVENTION

    def __post_init__(self) -> None:
        if self.mode not in ("stripmap", "spotlight"):
            raise ValueError("mode must be stripmap or spotlight.")
        _positive(self.wavelength_m, "wavelength_m")
        _positive(self.range_bandwidth_hz, "range_bandwidth_hz")
        _nonnegative(self.minimum_aperture_duration_s, "minimum_aperture_duration_s")
        _nonnegative(self.minimum_aperture_angle_rad, "minimum_aperture_angle_rad")
        max_squint = _nonnegative(self.maximum_squint_rad, "maximum_squint_rad")
        min_off = _nonnegative(self.minimum_off_nadir_rad, "minimum_off_nadir_rad")
        max_off = _finite(self.maximum_off_nadir_rad, "maximum_off_nadir_rad")
        if not 0.0 < max_off <= math.pi / 2.0:
            raise ValueError("maximum_off_nadir_rad must be in (0, pi/2].")
        if min_off > max_off + _ANGLE_EPS:
            raise ValueError("minimum_off_nadir_rad must not exceed maximum_off_nadir_rad.")
        if max_squint > math.pi / 2.0:
            raise ValueError("maximum_squint_rad must be at most pi/2.")
        if self.look_side not in ("left", "right", "either"):
            raise ValueError("look_side must be left, right, or either.")
        if self.azimuth_beamwidth_rad is not None:
            beamwidth = _positive(self.azimuth_beamwidth_rad, "azimuth_beamwidth_rad")
            if beamwidth > math.pi:
                raise ValueError("azimuth_beamwidth_rad must not exceed pi.")
        if self.antenna_azimuth_length_m is not None:
            _positive(self.antenna_azimuth_length_m, "antenna_azimuth_length_m")
        criterion = str(self.resolution_criterion).strip().lower()
        if criterion not in ("ideal", "three_db_width", "power_half_width", "custom"):
            raise ValueError("resolution_criterion must be ideal, three_db_width, power_half_width, or custom.")
        processing_weight = _normalise_processing_weight(self.processing_weight)
        standard_weight = _PROCESSING_WEIGHT_ALIASES.get(processing_weight)
        if criterion == "custom":
            if self.range_resolution_factor is None or self.azimuth_resolution_factor is None:
                raise ValueError(
                    "custom resolution_criterion requires explicit range_resolution_factor "
                    "and azimuth_resolution_factor."
                )
        elif standard_weight is None:
            raise ValueError(
                "processing_weight must be uniform, hamming, or hann for a standard resolution criterion; "
                "use custom with explicit calibrated factors for another window."
            )
        elif criterion == "ideal" and standard_weight != "uniform":
            raise ValueError(
                "ideal resolution_criterion preserves the uniform legacy width; "
                "select three_db_width/power_half_width for Hamming or Hann processing."
            )
        range_factor = (
            1.0
            if self.range_resolution_factor is None and criterion == "ideal"
            else None
            if self.range_resolution_factor is None
            else _positive(self.range_resolution_factor, "range_resolution_factor")
        )
        azimuth_factor = (
            1.0
            if self.azimuth_resolution_factor is None and criterion == "ideal"
            else None
            if self.azimuth_resolution_factor is None
            else _positive(self.azimuth_resolution_factor, "azimuth_resolution_factor")
        )
        object.__setattr__(self, "resolution_criterion", criterion)
        object.__setattr__(self, "processing_weight", processing_weight)
        object.__setattr__(self, "range_resolution_factor", range_factor)
        object.__setattr__(self, "azimuth_resolution_factor", azimuth_factor)
        if self.polarization is not None:
            polarization = str(self.polarization).strip().upper()
            if not polarization:
                raise ValueError("polarization must be non-empty when supplied.")
            object.__setattr__(self, "polarization", polarization)
        convention = str(self.ground_resolution_convention).strip().lower()
        if convention not in SUPPORTED_GROUND_RESOLUTION_CONVENTIONS:
            raise ValueError(
                "ground_resolution_convention must be range_projection or directional_half_power."
            )
        object.__setattr__(self, "ground_resolution_convention", convention)

    @property
    def nominal_stripmap_beamwidth_rad(self) -> float | None:
        if self.azimuth_beamwidth_rad is not None:
            return self.azimuth_beamwidth_rad
        if self.antenna_azimuth_length_m is None:
            return None
        return self.wavelength_m / self.antenna_azimuth_length_m

    @property
    def slant_range_resolution_m(self) -> float:
        """Slant-range width from bandwidth and the declared spectral convention."""

        return (
            self.effective_range_resolution_factor
            * _SPEED_OF_LIGHT_M_S
            / (2.0 * self.range_bandwidth_hz)
        )

    @property
    def processing_width_factor(self) -> float:
        """Directional width multiplier from the selected resolution convention."""

        if self.resolution_criterion in {"ideal", "custom"}:
            return 1.0
        return _power_half_width_factor(self.processing_weight)

    @property
    def effective_range_resolution_factor(self) -> float:
        return (
            self.processing_width_factor
            if self.range_resolution_factor is None
            else self.range_resolution_factor
        )

    @property
    def effective_azimuth_resolution_factor(self) -> float:
        return (
            self.processing_width_factor
            if self.azimuth_resolution_factor is None
            else self.azimuth_resolution_factor
        )

    @property
    def response_cell_area_factor(self) -> float | None:
        """Return the modeled two-dimensional response-cell area factor.

        The factor is relative to the ideal geometric scales
        ``c/(2B) / sin(incidence)`` and ``lambda/(2*aperture_angle)``.  It is
        available only when the response shape is one of the declared
        continuous standard windows and no directional calibration factor has
        replaced that response.  In particular, the ideal and ``three_db``
        display criteria for a uniform collection both return one.

        A custom width calibration says where a reported width crosses a
        selected level; it does not specify the full impulse response.  It is
        therefore not silently promoted to a thermal cell area.
        """

        weight = _PROCESSING_WEIGHT_ALIASES.get(self.processing_weight)
        if self.resolution_criterion == "custom" or weight is None:
            return None
        # ``ideal`` normalizes the legacy uniform case to factors of one in
        # __post_init__.  Any other explicit factor is a directional
        # calibration and leaves the integrated response unknown.
        if self.resolution_criterion == "ideal":
            if weight != "uniform":
                return None
            if self.range_resolution_factor != 1.0 or self.azimuth_resolution_factor != 1.0:
                return None
        elif self.range_resolution_factor is not None or self.azimuth_resolution_factor is not None:
            return None
        factor = _unit_peak_power_irf_factor(weight)
        return factor * factor

    @property
    def coherent_weighting_loss_linear(self) -> float | None:
        """Return the separable standard-window coherent loss.

        The loss is the reciprocal of the integrated two-dimensional unit-peak
        power response.  It is applied once in the thermal radar-equation path
        for a known standard window, independently of whether the effective
        area is modeled or externally supplied.  Custom or empirical responses
        return ``None`` so the caller owns any residual processing gain/loss.
        """

        area_factor = self.response_cell_area_factor
        return None if area_factor is None else 1.0 / area_factor

    def azimuth_resolution_m(self, aperture_angle_rad: float) -> float:
        """Compute azimuth width from the point-specific coherent angle span."""

        aperture = _positive(aperture_angle_rad, "aperture_angle_rad")
        return (
            self.effective_azimuth_resolution_factor
            * self.wavelength_m
            / (2.0 * aperture)
        )


@dataclass(frozen=True)
class SARPointGeometry:
    """One point-specific collection support interval and geometry ledger."""

    slant_range_m: float
    incidence_angle_rad: float
    off_nadir_rad: float
    squint_rad: float
    aperture_start_s: float
    aperture_end_s: float
    aperture_angle_span_rad: float
    beam_supported: bool = True
    complete_aperture: bool = True
    look_side: ObservedLookSide = "unknown"
    resolution_cell_area_m2: float | None = None
    resolution_cell_area_provenance: str | None = None
    slant_range_history_m: tuple[float, ...] | None = None
    two_way_gain_history_linear: tuple[float, ...] | None = None
    aperture_sample_times_s: tuple[float, ...] | None = None
    integration_sample_policy: str = "uniform_samples"

    def __post_init__(self) -> None:
        for field in (
            "slant_range_m",
            "incidence_angle_rad",
            "off_nadir_rad",
            "squint_rad",
            "aperture_start_s",
            "aperture_end_s",
            "aperture_angle_span_rad",
        ):
            _finite(getattr(self, field), field)
        _positive(self.slant_range_m, "slant_range_m")
        if not 0.0 < self.incidence_angle_rad < math.pi / 2.0:
            raise ValueError("incidence_angle_rad must be in (0, pi/2).")
        if self.off_nadir_rad < 0.0 or self.off_nadir_rad > math.pi / 2.0:
            raise ValueError("off_nadir_rad must be in [0, pi/2].")
        if self.aperture_end_s <= self.aperture_start_s:
            raise ValueError("aperture_end_s must be greater than aperture_start_s.")
        if self.aperture_angle_span_rad <= 0.0:
            raise ValueError("aperture_angle_span_rad must be positive.")
        if not isinstance(self.beam_supported, bool) or not isinstance(self.complete_aperture, bool):
            raise ValueError("beam_supported and complete_aperture must be booleans.")
        if self.look_side not in ("left", "right", "nadir", "unknown"):
            raise ValueError("look_side must be left, right, nadir, or unknown.")
        if self.resolution_cell_area_m2 is not None:
            _positive(self.resolution_cell_area_m2, "resolution_cell_area_m2")
        if self.resolution_cell_area_provenance is not None and (
            not isinstance(self.resolution_cell_area_provenance, str)
            or not self.resolution_cell_area_provenance.strip()
        ):
            raise ValueError("resolution_cell_area_provenance must be non-empty when supplied.")
        ranges = None if self.slant_range_history_m is None else tuple(self.slant_range_history_m)
        gains = None if self.two_way_gain_history_linear is None else tuple(self.two_way_gain_history_linear)
        if ranges is not None:
            if not ranges:
                raise ValueError("slant_range_history_m must contain at least one sample.")
            for index, value in enumerate(ranges):
                _positive(value, f"slant_range_history_m[{index}]")
        if gains is not None:
            if not gains:
                raise ValueError("two_way_gain_history_linear must contain at least one sample.")
            for index, value in enumerate(gains):
                _positive(value, f"two_way_gain_history_linear[{index}]")
        if ranges is not None and gains is not None and len(ranges) != len(gains):
            raise ValueError("range and two-way gain histories must have equal sample counts.")
        if ranges is None and gains is not None:
            raise ValueError("two-way gain history requires slant range history.")
        sample_times = None if self.aperture_sample_times_s is None else tuple(self.aperture_sample_times_s)
        if sample_times is not None:
            if ranges is None or len(sample_times) != len(ranges):
                raise ValueError("aperture sample times must match range-history samples.")
            if len(sample_times) < 1:
                raise ValueError("aperture sample times must not be empty.")
            for index, value in enumerate(sample_times):
                _finite(value, f"aperture_sample_times_s[{index}]")
            if any(right <= left for left, right in zip(sample_times, sample_times[1:])):
                raise ValueError("aperture sample times must be strictly increasing.")
            if sample_times[0] < self.aperture_start_s - _ANGLE_EPS or sample_times[-1] > self.aperture_end_s + _ANGLE_EPS:
                raise ValueError("aperture sample times must lie within the aperture interval.")
        policy = str(self.integration_sample_policy).strip().lower()
        if policy not in {"uniform_samples", "uniform_trapezoid", "explicit_weights"}:
            raise ValueError("Unsupported integration_sample_policy.")
        if policy == "explicit_weights":
            raise ValueError("explicit_weights requires integration weights at evaluation time.")
        object.__setattr__(self, "aperture_sample_times_s", sample_times)
        object.__setattr__(self, "integration_sample_policy", policy)
        object.__setattr__(self, "slant_range_history_m", ranges)
        object.__setattr__(self, "two_way_gain_history_linear", gains)

    @property
    def aperture_duration_s(self) -> float:
        return self.aperture_end_s - self.aperture_start_s


@dataclass(frozen=True)
class TabulatedNESZ:
    """NESZ table sampled against one declared geometry coordinate.

    ``coordinate`` is ``incidence_rad``, ``off_nadir_rad``, ``squint_rad``, or
    ``aperture_angle_span_rad``.
    Values are linearly interpolated in dB only within the supplied domain.
    Extrapolation is intentionally rejected so a map can distinguish an
    unsupported sensitivity domain from a failed quality threshold.
    """

    coordinate: NESZCoordinate
    x_values: tuple[float, ...]
    nesz_db_values: tuple[float, ...]
    mode: SARModeName | None = None
    polarization: str | None = None
    processing_version: str | None = None
    table_id: str | None = None

    def __post_init__(self) -> None:
        if self.coordinate not in {"incidence_rad", "off_nadir_rad", "squint_rad", "aperture_angle_span_rad", "slant_range_m"}:
            raise ValueError("Unsupported NESZ table coordinate.")
        if len(self.x_values) < 2 or len(self.x_values) != len(self.nesz_db_values):
            raise ValueError("NESZ table requires at least two paired samples.")
        previous = None
        for index, value in enumerate(self.x_values):
            current = _finite(value, f"x_values[{index}]")
            if previous is not None and current <= previous:
                raise ValueError("NESZ table coordinates must be strictly increasing.")
            previous = current
        for index, value in enumerate(self.nesz_db_values):
            _finite(value, f"nesz_db_values[{index}]")
        if self.mode is not None and self.mode not in ("stripmap", "spotlight"):
            raise ValueError("NESZ table mode must be stripmap or spotlight.")
        if self.polarization is not None:
            polarization = str(self.polarization).strip().upper()
            if not polarization:
                raise ValueError("NESZ table polarization must be non-empty.")
            object.__setattr__(self, "polarization", polarization)
        for name in ("processing_version", "table_id"):
            value = getattr(self, name)
            if value is not None and (not isinstance(value, str) or not value.strip()):
                raise ValueError(f"NESZ table {name} must be non-empty when supplied.")

    def assert_compatible(self, mode: SARMode) -> None:
        """Reject a table whose calibration conditions do not match the look."""

        if self.mode is not None and self.mode != mode.mode:
            raise ValueError(f"NESZ table mode {self.mode!r} does not match {mode.mode!r}.")
        if self.polarization is not None and self.polarization != mode.polarization:
            raise ValueError(
                "NESZ table polarization does not match the requested SAR mode "
                f"({self.polarization!r} versus {mode.polarization!r})."
            )

    def evaluate(
        self,
        *,
        incidence_rad: float,
        off_nadir_rad: float,
        squint_rad: float,
        aperture_angle_span_rad: float,
        slant_range_m: float,
    ) -> float:
        coordinate = {
            "incidence_rad": incidence_rad,
            "off_nadir_rad": off_nadir_rad,
            "squint_rad": squint_rad,
            "aperture_angle_span_rad": aperture_angle_span_rad,
            "slant_range_m": slant_range_m,
        }[self.coordinate]
        x = _finite(coordinate, self.coordinate)
        if x < self.x_values[0] - _ANGLE_EPS or x > self.x_values[-1] + _ANGLE_EPS:
            raise ValueError(
                f"NESZ table does not cover {self.coordinate}={x:.9g} "
                f"outside [{self.x_values[0]:.9g}, {self.x_values[-1]:.9g}]."
            )
        if x <= self.x_values[0]:
            return float(self.nesz_db_values[0])
        if x >= self.x_values[-1]:
            return float(self.nesz_db_values[-1])
        upper = bisect.bisect_right(self.x_values, x)
        lower = upper - 1
        fraction = (x - self.x_values[lower]) / (self.x_values[upper] - self.x_values[lower])
        return float(self.nesz_db_values[lower] + fraction * (self.nesz_db_values[upper] - self.nesz_db_values[lower]))


@dataclass(frozen=True)
class PhysicsNESZ:
    """Transparent normalized radar-equation ledger for distributed surface.

    ``processing_gain_linear`` is dimensionless.  In legacy average-power mode
    ``noise_bandwidth_hz`` is the receiver noise bandwidth and the resulting
    screening equation is

    ``NESZ = (4*pi)^3 R^4 k*T*B*L /
    (Pt*Gtx*Grx*lambda^2*Ares*Gprocessing)``.

    This is algebraically equivalent to the monostatic form in the DLR EUSAR
    tutorial, ``(4*pi)^2 R^4 k*T*F*L /
    (Pavg*Gtx*Arx*Ares*tint)``, when ``Arx = Grx*lambda^2/(4*pi)`` and
    ``Gprocessing`` contains the dimensionless matched-filter integration
    factor.  ``processing_gain_linear`` is the residual gain supplied by the
    caller; it should not already include the standard-window loss that
    ``evaluate_sar_quality`` derives from ``SARMode``.  Sentinel-1 defines
    NESZ as the distributed sigma-zero producing image SNR = 0 dB.  Beam
    patterns, calibration, ambiguities, and measured
    processing losses remain outside this transparent ledger and must be
    supplied by a table or matched reference product.
    Waveform fields replace average power with pulse energy.  For a known-pulse
    matched filter the noise energy is ``k*T`` and coherent signal energy is
    ``pulse_energy_j*N``.  The receiver bandwidth is intentionally absent from
    that energy ratio.  ``coherent_pulses`` is a supported-pulse cap when a
    point-specific dwell is available.  The residual processing gain is
    applied exactly once, independently of that pulse count.
    """

    transmit_power_w: float
    tx_gain_linear: float
    rx_gain_linear: float
    wavelength_m: float
    slant_range_m: float
    system_noise_temperature_k: float
    noise_bandwidth_hz: float
    resolution_cell_area_m2: float
    loss_linear: float = 1.0
    processing_gain_linear: float = 1.0
    reference_aperture_angle_rad: float | None = None
    aperture_gain_exponent: float = 1.0
    pulse_energy_j: float | None = None
    pulse_repetition_frequency_hz: float | None = None
    coherent_pulses: float | None = None

    def __post_init__(self) -> None:
        for field in (
            "transmit_power_w",
            "tx_gain_linear",
            "rx_gain_linear",
            "wavelength_m",
            "slant_range_m",
            "system_noise_temperature_k",
            "noise_bandwidth_hz",
            "resolution_cell_area_m2",
            "loss_linear",
            "processing_gain_linear",
        ):
            _positive(getattr(self, field), field)
        if self.reference_aperture_angle_rad is not None:
            _positive(self.reference_aperture_angle_rad, "reference_aperture_angle_rad")
        _positive(self.aperture_gain_exponent, "aperture_gain_exponent")
        pulse_fields = (self.pulse_energy_j, self.pulse_repetition_frequency_hz)
        if any(value is not None for value in pulse_fields):
            if self.pulse_energy_j is None or self.pulse_repetition_frequency_hz is None:
                raise ValueError("pulse_energy_j and pulse_repetition_frequency_hz are required together.")
            _positive(self.pulse_energy_j, "pulse_energy_j")
            _positive(self.pulse_repetition_frequency_hz, "pulse_repetition_frequency_hz")
            pulse_average_power = self.pulse_energy_j * self.pulse_repetition_frequency_hz
            if not math.isclose(self.transmit_power_w, pulse_average_power, rel_tol=1.0e-9, abs_tol=1.0e-12):
                raise ValueError(
                    "transmit_power_w must equal pulse_energy_j times pulse_repetition_frequency_hz "
                    "when both waveform and average-power forms are supplied."
                )
        if self.coherent_pulses is not None:
            _positive(self.coherent_pulses, "coherent_pulses")

    @property
    def effective_transmit_power_w(self) -> float:
        """Average transmit power, derived from pulse energy when supplied."""

        if self.pulse_energy_j is None:
            return self.transmit_power_w
        return self.pulse_energy_j * self.pulse_repetition_frequency_hz

    @property
    def effective_processing_gain_linear(self) -> float:
        """One coherent integration factor, with no implicit second gain."""

        return self.processing_gain_linear * (1.0 if self.coherent_pulses is None else self.coherent_pulses)


@dataclass(frozen=True)
class SARBenchmarkDataset:
    """Identity and measurement convention for an external SAR benchmark.

    This record is metadata only.  It binds an independently measured product
    to a model comparison without making raw imagery part of an OEL scenario.
    ``product_type`` uses common complex/detected product labels so a measured
    impulse response is not accidentally compared with a different processing
    level.
    """

    dataset_id: str
    platform: str
    mode: SARModeName
    product_type: Literal["slc", "sicd", "cphd", "sidd", "grd", "gec"]
    acquisition_utc: str
    processing_version: str
    resolution_criterion: str
    checksum_sha256: str | None = None

    def __post_init__(self) -> None:
        for field in ("dataset_id", "platform", "acquisition_utc", "processing_version", "resolution_criterion"):
            value = getattr(self, field)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{field} must be a non-empty string.")
        if self.mode not in ("stripmap", "spotlight"):
            raise ValueError("mode must be stripmap or spotlight.")
        if self.product_type not in {"slc", "sicd", "cphd", "sidd", "grd", "gec"}:
            raise ValueError("Unsupported SAR benchmark product_type.")
        if self.checksum_sha256 is not None:
            checksum = self.checksum_sha256.lower()
            if len(checksum) != 64 or any(character not in "0123456789abcdef" for character in checksum):
                raise ValueError("checksum_sha256 must be a lowercase 64-character hexadecimal digest.")

    def to_dict(self) -> dict[str, str | None]:
        return {
            "dataset_id": self.dataset_id,
            "platform": self.platform,
            "mode": self.mode,
            "product_type": self.product_type,
            "acquisition_utc": self.acquisition_utc,
            "processing_version": self.processing_version,
            "resolution_criterion": self.resolution_criterion,
            "checksum_sha256": self.checksum_sha256,
        }


@dataclass(frozen=True)
class CalibratedSurface:
    """Distributed surface backscatter in calibrated sigma-zero dB."""

    sigma0_db: float
    clutter_sigma0_db: float | None = None

    def __post_init__(self) -> None:
        _finite(self.sigma0_db, "sigma0_db")
        if self.clutter_sigma0_db is not None:
            _finite(self.clutter_sigma0_db, "clutter_sigma0_db")


@dataclass(frozen=True)
class ReferenceScatterer:
    """Calibrated point-target return with a distributed clutter background."""

    rcs_m2: float
    background_sigma0_db: float | None = None
    resolution_cell_area_m2: float | None = None
    area_provenance: str | None = None

    def __post_init__(self) -> None:
        _positive(self.rcs_m2, "rcs_m2")
        if self.background_sigma0_db is not None:
            _finite(self.background_sigma0_db, "background_sigma0_db")
        if self.resolution_cell_area_m2 is not None:
            _positive(self.resolution_cell_area_m2, "resolution_cell_area_m2")
        if self.area_provenance is not None and (
            not isinstance(self.area_provenance, str) or not self.area_provenance.strip()
        ):
            raise ValueError("area_provenance must be non-empty when supplied.")


@dataclass(frozen=True)
class SARQualityResult:
    """Quality and disposition evidence for one point-specific SAR look.

    ``coherent_weighting_loss_linear`` records the standard-window taper term
    independently of ``resolution_cell_area_provenance``.  Its provenance says
    whether the PhysicsNESZ path applied the known mode term or left an
    empirical/custom response to caller-supplied processing gain.
    """

    disposition: str
    mode: SARModeName
    slant_range_resolution_m: float | None
    ground_range_resolution_m: float | None
    azimuth_resolution_m: float | None
    coarser_resolution_m: float | None
    effective_aperture_angle_rad: float | None
    aperture_duration_s: float
    nesz_db: float | None
    snr_db: float | None
    cnr_db: float | None
    scr_db: float | None
    resolution_criterion: str = "ideal"
    processing_weight: str = "uniform"
    resolution_disposition: str = "available"
    radiometry_disposition: str = "not_requested"
    reason: str | None = None
    coherent_pulse_count: float | None = None
    range_gain_integration: bool = False
    integration_sample_policy: str = "uniform_samples"
    integration_sample_count: int | None = None
    resolution_cell_area_m2: float | None = None
    resolution_cell_area_provenance: str = "modeled_from_response"
    resolution_cell_area_model: str = "unknown"
    coherent_weighting_loss_linear: float = 1.0
    coherent_weighting_loss_provenance: str = "not_applied"
    range_width_factor: float = 1.0
    azimuth_width_factor: float = 1.0
    # These fields are appended so existing positional construction remains
    # compatible.  They are populated only after geometry reaches the NESZ
    # calculation and only when a tabulated calibration supplies the identity.
    nesz_table_id: str | None = None
    nesz_processing_version: str | None = None
    # Physical ground-direction response is opt-in so legacy serialized
    # payloads retain their historical key set and axis meanings.
    ground_resolution_convention: str | None = None
    ground_resolution_disposition: str | None = None
    ground_resolution_reason: str | None = None
    ground_azimuth_resolution_m: float | None = None
    slant_azimuth_resolution_m: float | None = None
    range_projection_resolution_m: float | None = None
    ground_resolution_provenance: Mapping[str, Any] | None = None

    @property
    def qualifying(self) -> bool:
        return self.disposition == "qualifying"

    @property
    def metric_availability(self) -> Mapping[str, bool]:
        """Availability is reported per metric, independent of disposition."""

        return {
            # A computed metric remains available when it fails its requested
            # threshold. ``resolution_disposition`` describes the gate outcome
            # as well as the evidence state, so availability is based on the
            # value itself rather than requiring a passing disposition.
            "resolution": self.coarser_resolution_m is not None,
            "snr": self.snr_db is not None,
            "cnr": self.cnr_db is not None,
            "scr": self.scr_db is not None,
        }

    def to_dict(self) -> dict[str, Any]:
        values = {
            "disposition": self.disposition,
            "mode": self.mode,
            "slant_range_resolution_m": self.slant_range_resolution_m,
            "ground_range_resolution_m": self.ground_range_resolution_m,
            "azimuth_resolution_m": self.azimuth_resolution_m,
            "coarser_resolution_m": self.coarser_resolution_m,
            "effective_aperture_angle_rad": self.effective_aperture_angle_rad,
            "aperture_duration_s": self.aperture_duration_s,
            "nesz_db": self.nesz_db,
            "snr_db": self.snr_db,
            "cnr_db": self.cnr_db,
            "scr_db": self.scr_db,
            "resolution_criterion": self.resolution_criterion,
            "processing_weight": self.processing_weight,
            "resolution_disposition": self.resolution_disposition,
            "radiometry_disposition": self.radiometry_disposition,
            "coherent_pulse_count": self.coherent_pulse_count,
            "range_gain_integration": self.range_gain_integration,
            "integration_sample_policy": self.integration_sample_policy,
            "integration_sample_count": self.integration_sample_count,
            "resolution_cell_area_m2": self.resolution_cell_area_m2,
            "resolution_cell_area_provenance": self.resolution_cell_area_provenance,
            "resolution_cell_area_model": self.resolution_cell_area_model,
            "coherent_weighting_loss_linear": self.coherent_weighting_loss_linear,
            "coherent_weighting_loss_provenance": self.coherent_weighting_loss_provenance,
            "range_width_factor": self.range_width_factor,
            "azimuth_width_factor": self.azimuth_width_factor,
            "metric_availability": dict(self.metric_availability),
            "qualifying": self.qualifying,
            "reason": self.reason,
        }
        # Keep unrelated payloads byte/schema-compatible when they do not use
        # a named NESZ calibration.  A table identity is retained even when
        # interpolation fails its domain check, because that failure is still
        # evidence about the requested calibration.  Geometry failures return
        # before these fields are attached by evaluate_sar_quality.
        if self.nesz_table_id is not None:
            values["nesz_table_id"] = self.nesz_table_id
        if self.nesz_processing_version is not None:
            values["nesz_processing_version"] = self.nesz_processing_version
        if self.ground_resolution_convention is not None:
            values.update(
                {
                    "ground_resolution_convention": self.ground_resolution_convention,
                    "ground_resolution_disposition": self.ground_resolution_disposition,
                    "ground_resolution_reason": self.ground_resolution_reason,
                    "ground_azimuth_resolution_m": self.ground_azimuth_resolution_m,
                    "slant_azimuth_resolution_m": self.slant_azimuth_resolution_m,
                    "range_projection_resolution_m": self.range_projection_resolution_m,
                    "ground_resolution_provenance": (
                        None
                        if self.ground_resolution_provenance is None
                        else dict(self.ground_resolution_provenance)
                    ),
                }
            )
        return values


def nesz_db_from_physics(
    inputs: PhysicsNESZ,
    *,
    aperture_angle_span_rad: float | None = None,
    slant_range_m: float | None = None,
    resolution_cell_area_m2: float | None = None,
    coherent_pulses: float | None = None,
    coherent_weighting_loss_linear: float | None = None,
    slant_range_history_m: tuple[float, ...] | None = None,
    two_way_gain_history_linear: tuple[float, ...] | None = None,
    integration_sample_times_s: tuple[float, ...] | None = None,
    integration_sample_weights_s: tuple[float, ...] | None = None,
    numeric_backend: str = DEFAULT_RUST,
) -> float:
    """Compute distributed-surface NESZ from a transparent power ledger.

    The supplied processing gain is applied once to the sigma-zero signal
    coefficient.  ``resolution_cell_area_m2`` is part of the normalization,
    which makes the ledger explicit when comparing a calibrated surface with a
    point target.  Callers evaluating a trajectory point should supply the
    point's slant range, response-cell area, and effective aperture span with
    the keyword overrides.  This function is a requirement-screening model and
    does not claim a calibrated payload prediction.  When the response-cell
    area is the modeled integral of a standard tapered unit-peak power
    response, ``coherent_weighting_loss_linear`` may be supplied as the
    reciprocal coherent loss.  It is multiplied into the explicit processing
    gain exactly once, independently of whether the area was modeled or
    supplied by the caller.  An end-to-end calibrated NESZ table should not be
    passed through this PhysicsNESZ loss path.
    """

    backend = normalize_numeric_backend(numeric_backend)
    if backend == "rust":
        from importlib import import_module

        native = getattr(import_module("oel_rust_orbit"), "imaging_sar_nesz_from_physics", None)
        if native is None:
            raise RuntimeError(
                "Rust imaging kernel imaging_sar_nesz_from_physics is unavailable; "
                "install a wheel that includes imaging kernels"
            )
        value = float(
            native(
                float(inputs.effective_transmit_power_w),
                float(inputs.tx_gain_linear),
                float(inputs.rx_gain_linear),
                float(inputs.wavelength_m),
                float(inputs.slant_range_m),
                float(inputs.system_noise_temperature_k),
                float(inputs.noise_bandwidth_hz),
                float(inputs.resolution_cell_area_m2),
                float(inputs.loss_linear),
                float(inputs.processing_gain_linear),
                None
                if inputs.reference_aperture_angle_rad is None
                else float(inputs.reference_aperture_angle_rad),
                float(inputs.aperture_gain_exponent),
                None if inputs.pulse_energy_j is None else float(inputs.pulse_energy_j),
                None
                if inputs.pulse_repetition_frequency_hz is None
                else float(inputs.pulse_repetition_frequency_hz),
                None if inputs.coherent_pulses is None else float(inputs.coherent_pulses),
                None if aperture_angle_span_rad is None else float(aperture_angle_span_rad),
                None if slant_range_m is None else float(slant_range_m),
                None
                if resolution_cell_area_m2 is None
                else float(resolution_cell_area_m2),
                None if coherent_pulses is None else float(coherent_pulses),
                None
                if coherent_weighting_loss_linear is None
                else float(coherent_weighting_loss_linear),
                None if slant_range_history_m is None else [float(value) for value in slant_range_history_m],
                None
                if two_way_gain_history_linear is None
                else [float(value) for value in two_way_gain_history_linear],
                None
                if integration_sample_times_s is None
                else [float(value) for value in integration_sample_times_s],
                None
                if integration_sample_weights_s is None
                else [float(value) for value in integration_sample_weights_s],
            )
        )
        if not math.isfinite(value):
            raise RuntimeError("Rust SAR NESZ kernel returned a non-finite value")
        return value

    use_waveform_energy = inputs.pulse_energy_j is not None
    if use_waveform_energy and inputs.pulse_repetition_frequency_hz is None:
        raise ValueError("pulse_repetition_frequency_hz is required with pulse_energy_j.")
    if coherent_pulses is None:
        coherent_pulses = inputs.coherent_pulses if inputs.coherent_pulses is not None else 1.0
    coherent_pulses = _positive(coherent_pulses, "coherent_pulses")
    if use_waveform_energy:
        signal_scale = inputs.pulse_energy_j * coherent_pulses
        noise_scale = _BOLTZMANN_J_K * inputs.system_noise_temperature_k
    else:
        signal_scale = inputs.effective_transmit_power_w
        noise_scale = _BOLTZMANN_J_K * inputs.system_noise_temperature_k * inputs.noise_bandwidth_hz
    processing_gain = inputs.processing_gain_linear
    if not use_waveform_energy:
        # The point-specific argument is the effective dwell cap supplied by
        # the evaluator.  It must override the ledger default in the same way
        # as the pulse-energy path.  Using ``inputs.coherent_pulses`` here
        # silently ignored a shorter actual dwell when a PhysicsNESZ ledger
        # carried a larger cap.
        processing_gain *= coherent_pulses
    if coherent_weighting_loss_linear is not None:
        processing_gain *= _positive(
            coherent_weighting_loss_linear, "coherent_weighting_loss_linear"
        )
    if inputs.reference_aperture_angle_rad is not None:
        if aperture_angle_span_rad is None:
            raise ValueError("aperture_angle_span_rad is required for aperture-dependent NESZ.")
        span = _positive(aperture_angle_span_rad, "aperture_angle_span_rad")
        processing_gain *= (span / inputs.reference_aperture_angle_rad) ** inputs.aperture_gain_exponent
    actual_range = inputs.slant_range_m if slant_range_m is None else _positive(slant_range_m, "slant_range_m")
    actual_area = (
        inputs.resolution_cell_area_m2
        if resolution_cell_area_m2 is None
        else _positive(resolution_cell_area_m2, "resolution_cell_area_m2")
    )
    ranges = slant_range_history_m
    gains = two_way_gain_history_linear
    if ranges is None and gains is not None:
        raise ValueError("two-way gain history requires slant range history.")
    if ranges is None:
        propagation_factor = inputs.tx_gain_linear * inputs.rx_gain_linear / actual_range**4
    else:
        if not ranges:
            raise ValueError("slant_range_history_m must contain at least one sample.")
        if gains is not None and len(ranges) != len(gains):
            raise ValueError("range and two-way gain histories must have equal sample counts.")
        range_values = tuple(_positive(value, "slant_range_history_m") for value in ranges)
        gain_values = (tuple(_positive(value, "two_way_gain_history_linear") for value in gains)
                       if gains is not None else tuple(1.0 for _ in range(len(range_values))))
        if integration_sample_weights_s is not None:
            weights = tuple(_positive(value, "integration_sample_weights_s") for value in integration_sample_weights_s)
            if len(weights) != len(range_values):
                raise ValueError("integration weights must match range-history samples.")
        elif integration_sample_times_s is not None:
            times = tuple(_finite(value, "integration_sample_times_s") for value in integration_sample_times_s)
            if len(times) != len(range_values):
                raise ValueError("integration times must match range-history samples.")
            if any(right <= left for left, right in zip(times, times[1:])):
                raise ValueError("integration times must be strictly increasing.")
            if len(times) == 1:
                weights = (1.0,)
            else:
                weights_list = [0.5 * (times[1] - times[0])]
                weights_list.extend(0.5 * (times[index + 1] - times[index - 1]) for index in range(1, len(times) - 1))
                weights_list.append(0.5 * (times[-1] - times[-2]))
                weights = tuple(weights_list)
        else:
            weights = tuple(1.0 for _ in range(len(range_values)))
        weight_sum = sum(weights)
        if not math.isfinite(weight_sum) or weight_sum <= 0.0:
            raise ValueError("integration weights must sum to a positive finite value.")
        propagation_factor = sum(
            weight * gain / (value**4)
            for value, gain, weight in zip(range_values, gain_values, weights, strict=True)
        ) / weight_sum
        if gains is None:
            propagation_factor *= inputs.tx_gain_linear * inputs.rx_gain_linear
    denominator = (
        signal_scale * inputs.wavelength_m**2 * actual_area * processing_gain
        * propagation_factor
    )
    denominator /= (4.0 * math.pi) ** 3 * inputs.loss_linear
    if denominator <= 0.0 or not math.isfinite(denominator):
        raise ValueError("Radar-equation sigma-zero coefficient is not finite and positive.")
    return 10.0 * math.log10(noise_scale / denominator)


def sar_metrics_from_powers(
    *, signal_power_linear: float, clutter_power_linear: float, noise_power_linear: float,
    numeric_backend: str = DEFAULT_RUST,
) -> Mapping[str, float]:
    """Return calibrated image-power SNR, CNR, and SCR in dB.

    The three powers must use the same image normalization.  Zero power is
    represented as signed infinity where the corresponding ratio is defined.
    """

    backend = normalize_numeric_backend(numeric_backend)
    if backend == "rust":
        from importlib import import_module

        native = getattr(import_module("oel_rust_orbit"), "imaging_sar_metrics_from_powers", None)
        if native is None:
            raise RuntimeError(
                "Rust imaging kernel imaging_sar_metrics_from_powers is unavailable; "
                "install a wheel that includes imaging kernels"
            )
        values = tuple(
            float(value) for value in native(
                float(signal_power_linear), float(clutter_power_linear), float(noise_power_linear)
            )
        )
        if len(values) != 3:
            raise RuntimeError("Rust SAR metrics kernel returned an unexpected metric count")
        return {"snr_db": values[0], "cnr_db": values[1], "scr_db": values[2]}
    signal = _nonnegative(signal_power_linear, "signal_power_linear")
    clutter = _nonnegative(clutter_power_linear, "clutter_power_linear")
    noise = _nonnegative(noise_power_linear, "noise_power_linear")
    return {
        "snr_db": _db_from_ratio(signal, noise, "snr"),
        "cnr_db": _db_from_ratio(clutter, noise, "cnr"),
        "scr_db": _db_from_ratio(signal, clutter, "scr"),
    }


def _scene_metrics(
    *,
    nesz_db: float | None,
    scene: CalibratedSurface | ReferenceScatterer | None,
    effective_resolution_cell_area_m2: float | None = None,
    numeric_backend: str = DEFAULT_RUST,
) -> tuple[float | None, float | None, float | None]:
    if scene is None:
        return None, None, None
    if isinstance(scene, CalibratedSurface):
        if nesz_db is None:
            if scene.clutter_sigma0_db is None:
                return None, None, None
            return None, None, scene.sigma0_db - scene.clutter_sigma0_db
        snr_db = scene.sigma0_db - nesz_db
        if scene.clutter_sigma0_db is None:
            return snr_db, None, None
        cnr_db = scene.clutter_sigma0_db - nesz_db
        return snr_db, cnr_db, scene.sigma0_db - scene.clutter_sigma0_db
    area = scene.resolution_cell_area_m2 or effective_resolution_cell_area_m2
    if area is None:
        return None, None, None
    clutter_power = (
        None
        if scene.background_sigma0_db is None
        else _linear_from_db(scene.background_sigma0_db, "background_sigma0_db") * area
    )
    if nesz_db is None:
        scr = None if clutter_power is None else _db_from_ratio(scene.rcs_m2, clutter_power, "scr")
        return None, None, scr
    noise_equivalent_power = _linear_from_db(nesz_db, "nesz_db") * area
    snr_db = _db_from_ratio(scene.rcs_m2, noise_equivalent_power, "snr")
    if clutter_power is None:
        return snr_db, None, None
    metrics = sar_metrics_from_powers(
        signal_power_linear=scene.rcs_m2,
        clutter_power_linear=clutter_power,
        noise_power_linear=noise_equivalent_power,
        numeric_backend=numeric_backend,
    )
    return metrics["snr_db"], metrics["cnr_db"], metrics["scr_db"]


def _disposition(mode: SARMode, geometry: SARPointGeometry, aperture_angle: float) -> str | None:
    if not geometry.beam_supported:
        return "beam_unsupported"
    if not geometry.complete_aperture:
        return "incomplete_aperture"
    if geometry.off_nadir_rad < mode.minimum_off_nadir_rad - _ANGLE_EPS:
        return "nadir_cutoff"
    if geometry.off_nadir_rad > mode.maximum_off_nadir_rad + _ANGLE_EPS:
        return "off_nadir_exceeded"
    if abs(geometry.squint_rad) > mode.maximum_squint_rad + _ANGLE_EPS:
        return "squint_exceeded"
    # Look side is the cross-track sign.  Squint is the along-track angle and
    # may be positive or negative on either look side, so the two fields must
    # never be conflated.
    if mode.look_side in ("left", "right"):
        if geometry.look_side == "unknown":
            return "look_side_unavailable"
        if geometry.look_side != mode.look_side:
            return "look_side_exceeded"
    if geometry.aperture_duration_s + _ANGLE_EPS < mode.minimum_aperture_duration_s:
        return "aperture_duration_insufficient"
    if aperture_angle + _ANGLE_EPS < mode.minimum_aperture_angle_rad:
        return "aperture_angle_insufficient"
    return None


def evaluate_sar_quality(
    *,
    mode: SARMode,
    geometry: SARPointGeometry,
    sensitivity: TabulatedNESZ | PhysicsNESZ | float | None = None,
    scene: CalibratedSurface | ReferenceScatterer | None = None,
    minimum_snr_db: float | None = None,
    minimum_cnr_db: float | None = None,
    minimum_scr_db: float | None = None,
    maximum_resolution_m: float | None = None,
    ground_response: SARGroundResponse | None = None,
    numeric_backend: str = DEFAULT_RUST,
) -> SARQualityResult:
    """Evaluate one qualifying stripmap or spotlight observation.

    ``sensitivity`` may be an NESZ table, a physics ledger, or an explicit NESZ
    dB value.  Geometry failures return a structured result instead of
    inventing a quality value.  Scene metrics are optional so resolution and
    geometry can be queried when radiometric inputs are unavailable.
    """

    backend = normalize_numeric_backend(numeric_backend)
    beamwidth = mode.nominal_stripmap_beamwidth_rad if mode.mode == "stripmap" else None
    aperture_angle = geometry.aperture_angle_span_rad
    if beamwidth is not None:
        aperture_angle = min(aperture_angle, beamwidth)
    failure = _disposition(mode, geometry, aperture_angle)
    duration = geometry.aperture_duration_s
    common = {
        "mode": mode.mode,
        "resolution_criterion": mode.resolution_criterion,
        "processing_weight": mode.processing_weight,
        "aperture_duration_s": duration,
        "coherent_pulse_count": None,
        "range_gain_integration": bool(
            geometry.slant_range_history_m is not None
            or geometry.two_way_gain_history_linear is not None
        ),
        "integration_sample_policy": geometry.integration_sample_policy,
        "integration_sample_count": (
            None if geometry.slant_range_history_m is None else len(geometry.slant_range_history_m)
        ),
        "range_width_factor": mode.effective_range_resolution_factor,
        "azimuth_width_factor": mode.effective_azimuth_resolution_factor,
        "resolution_cell_area_m2": None,
        "resolution_cell_area_provenance": "unavailable",
        "resolution_cell_area_model": "unknown",
        "coherent_weighting_loss_linear": 1.0,
        "coherent_weighting_loss_provenance": "not_applied",
    }
    physical_ground = mode.ground_resolution_convention == DIRECTIONAL_HALF_POWER_CONVENTION
    if physical_ground:
        common.update(
            {
                "ground_resolution_convention": mode.ground_resolution_convention,
                "ground_resolution_disposition": (
                    "unavailable" if ground_response is None else ground_response.disposition
                ),
                "ground_resolution_reason": (
                    "retained ECEF aperture response was not evaluated"
                    if ground_response is None
                    else ground_response.reason
                ),
                "ground_azimuth_resolution_m": (
                    None
                    if ground_response is None
                    else ground_response.ground_azimuth_resolution_m
                ),
                "slant_azimuth_resolution_m": None,
                "range_projection_resolution_m": None,
                "ground_resolution_provenance": (
                    None if ground_response is None else dict(ground_response.provenance)
                ),
            }
        )
    if failure is not None:
        return SARQualityResult(
            disposition=failure,
            slant_range_resolution_m=None,
            ground_range_resolution_m=None,
            azimuth_resolution_m=None,
            coarser_resolution_m=None,
            effective_aperture_angle_rad=None,
            nesz_db=None,
            snr_db=None,
            cnr_db=None,
            scr_db=None,
            resolution_disposition="geometry_failed",
            radiometry_disposition="geometry_failed",
            reason=failure,
            **common,
        )

    # The request's calibration identity is meaningful once geometry has
    # reached the quality calculation.  Keep it in every subsequent result,
    # including out-of-domain table failures, while leaving geometry-only
    # failures free of a misleading NESZ identity.
    if isinstance(sensitivity, TabulatedNESZ):
        common["nesz_table_id"] = sensitivity.table_id
        common["nesz_processing_version"] = sensitivity.processing_version

    slant_resolution = mode.slant_range_resolution_m
    ground_resolution = slant_resolution / math.sin(geometry.incidence_angle_rad)
    if aperture_angle <= 0.0:
        raise ValueError("Effective aperture angle must be positive for SAR resolution.")
    azimuth_resolution = mode.azimuth_resolution_m(aperture_angle)
    coarser_resolution = max(ground_resolution, azimuth_resolution)
    if physical_ground:
        common["slant_azimuth_resolution_m"] = azimuth_resolution
        common["range_projection_resolution_m"] = ground_resolution
        if ground_response is None or not ground_response.available:
            # Keep slant widths in the quality ledger, but do not invent a
            # ground-direction width or ranking axis when the physical
            # response cannot be derived from retained trajectory evidence.
            ground_resolution = None
            coarser_resolution = None
        else:
            ground_resolution = ground_response.ground_range_resolution_m
            coarser_resolution = ground_response.coarser_resolution_m
            common["ground_azimuth_resolution_m"] = ground_response.ground_azimuth_resolution_m
            if ground_resolution is None or coarser_resolution is None:
                common["ground_resolution_disposition"] = "unavailable"
                common["ground_resolution_reason"] = "physical ground response returned no finite widths"
                ground_resolution = None
                coarser_resolution = None
    # Thermal normalization uses the integrated unit-peak power response, not
    # the reported main-lobe width.  The latter may intentionally change when
    # a caller asks for an ideal or -3 dB display criterion, while the physical
    # collection and its standard processing window remain the same.
    effective_cell_area: float | None
    area_provenance: str
    area_model: str
    # The coherent weighting term belongs to the declared processing mode,
    # not to the source of the effective cell area.  It is therefore present
    # for native, geometry-supplied, and reference-scatterer-calibrated areas
    # alike when the response is a known standard window.
    coherent_weighting_loss = mode.coherent_weighting_loss_linear or 1.0
    if geometry.resolution_cell_area_m2 is not None:
        effective_cell_area = geometry.resolution_cell_area_m2
        area_provenance = geometry.resolution_cell_area_provenance or "geometry_supplied"
        area_model = "external_calibration"
    else:
        response_area_factor = mode.response_cell_area_factor
        if response_area_factor is None:
            # A calibrated width criterion specifies a crossing level, not
            # the tails and integrated power of its impulse response.  Keep
            # directional resolution available, but fail closed for native
            # point-target/SAR radiometry until a response-cell area is
            # supplied by the geometry or scene calibration.
            effective_cell_area = None
            area_provenance = "custom_response_unknown"
            area_model = "unknown_response"
        else:
            ideal_ground_resolution = (
                _SPEED_OF_LIGHT_M_S
                / (2.0 * mode.range_bandwidth_hz)
                / math.sin(geometry.incidence_angle_rad)
            )
            ideal_azimuth_resolution = mode.wavelength_m / (2.0 * aperture_angle)
            effective_cell_area = (
                ideal_ground_resolution * ideal_azimuth_resolution * response_area_factor
            )
            # Retain the old provenance for the uniform legacy path, while
            # giving tapered standard windows an explicit audit label.
            area_provenance = (
                "modeled_from_response"
                if response_area_factor == 1.0
                else "modeled_from_unit_peak_power_irf"
            )
            area_model = "integrated_unit_peak_power_irf"
    if isinstance(scene, ReferenceScatterer) and scene.resolution_cell_area_m2 is not None:
        effective_cell_area = scene.resolution_cell_area_m2
        area_provenance = scene.area_provenance or "external_calibration"
        area_model = "external_calibration"
        # A known standard processing window has a separately modeled
        # coherent taper loss.  Supplying an explicit area changes only the
        # cell-area term; it does not imply that the caller's residual gain
        # already contains the taper loss.
        if mode.coherent_weighting_loss_linear is not None:
            coherent_weighting_loss = mode.coherent_weighting_loss_linear
    common["resolution_cell_area_m2"] = effective_cell_area
    common["resolution_cell_area_provenance"] = area_provenance
    common["resolution_cell_area_model"] = area_model
    common["coherent_weighting_loss_linear"] = coherent_weighting_loss

    nesz_db: float | None = None
    radiometry_disposition = "not_requested" if sensitivity is None and scene is None else "sensitivity_missing"
    radiometry_reason: str | None = None
    if mode.coherent_weighting_loss_linear is None:
        common["coherent_weighting_loss_provenance"] = "caller_supplied_processing_gain"
    elif isinstance(sensitivity, PhysicsNESZ):
        common["coherent_weighting_loss_provenance"] = "standard_window_model_applied"
    elif sensitivity is not None:
        common["coherent_weighting_loss_provenance"] = "external_sensitivity_normalization"
    if sensitivity is not None:
        try:
            if isinstance(sensitivity, TabulatedNESZ):
                sensitivity.assert_compatible(mode)
                nesz_db = sensitivity.evaluate(
                    incidence_rad=geometry.incidence_angle_rad,
                    off_nadir_rad=geometry.off_nadir_rad,
                    squint_rad=geometry.squint_rad,
                    aperture_angle_span_rad=aperture_angle,
                    slant_range_m=geometry.slant_range_m,
                )
            elif isinstance(sensitivity, PhysicsNESZ):
                actual_pulses = None
                if sensitivity.pulse_repetition_frequency_hz is not None:
                    actual_pulses = max(
                        1.0,
                        math.floor(
                            geometry.aperture_duration_s
                            * sensitivity.pulse_repetition_frequency_hz
                        ),
                    )
                    if sensitivity.coherent_pulses is not None:
                        actual_pulses = min(actual_pulses, sensitivity.coherent_pulses)
                    common["coherent_pulse_count"] = actual_pulses
                if effective_cell_area is None:
                    raise ValueError(
                        "response-cell area is unavailable for the custom/unknown SAR response; "
                        "supply geometry.resolution_cell_area_m2 or a calibrated scene area."
                    )
                integration_times = None
                if geometry.integration_sample_policy == "uniform_trapezoid":
                    integration_times = geometry.aperture_sample_times_s
                    if integration_times is None and geometry.slant_range_history_m is not None:
                        # Only the relative time weights enter this normalized mean.
                        integration_times = tuple(range(len(geometry.slant_range_history_m)))
                nesz_db = nesz_db_from_physics(
                    sensitivity,
                    aperture_angle_span_rad=aperture_angle,
                    slant_range_m=geometry.slant_range_m,
                    resolution_cell_area_m2=effective_cell_area,
                    coherent_pulses=actual_pulses,
                    coherent_weighting_loss_linear=(
                        coherent_weighting_loss
                        if mode.coherent_weighting_loss_linear is not None
                        else None
                    ),
                    slant_range_history_m=geometry.slant_range_history_m,
                    two_way_gain_history_linear=geometry.two_way_gain_history_linear,
                    integration_sample_times_s=integration_times,
                    numeric_backend=backend,
                )
            else:
                nesz_db = _finite(float(sensitivity), "nesz_db")
            radiometry_disposition = "available" if scene is not None else "scene_missing"
        except ValueError as exc:
            radiometry_disposition = (
                "response_cell_area_unavailable"
                if area_model == "unknown_response" and effective_cell_area is None
                else "out_of_domain"
            )
            radiometry_reason = str(exc)

    snr_db = cnr_db = scr_db = None
    if scene is not None:
        snr_db, cnr_db, scr_db = _scene_metrics(
            nesz_db=nesz_db,
            scene=scene,
            effective_resolution_cell_area_m2=effective_cell_area,
            numeric_backend=backend,
        )
    if (
        isinstance(scene, ReferenceScatterer)
        and effective_cell_area is None
        and radiometry_disposition in {"available", "sensitivity_missing"}
    ):
        radiometry_disposition = "response_cell_area_unavailable"
        radiometry_reason = (
            "custom or calibrated width response does not define an integrated response-cell area"
        )
    radiometry_threshold_requested = any(value is not None for value in (minimum_snr_db, minimum_cnr_db, minimum_scr_db))
    if radiometry_threshold_requested:
        unavailable_metrics = (
            (minimum_snr_db is not None and snr_db is None),
            (minimum_cnr_db is not None and cnr_db is None),
            (minimum_scr_db is not None and scr_db is None),
        )
        if any(unavailable_metrics):
            return SARQualityResult(
                disposition="quality_threshold_unavailable",
                slant_range_resolution_m=slant_resolution,
                ground_range_resolution_m=ground_resolution,
                azimuth_resolution_m=azimuth_resolution,
                coarser_resolution_m=coarser_resolution,
                effective_aperture_angle_rad=aperture_angle,
                nesz_db=nesz_db,
                snr_db=snr_db,
                cnr_db=cnr_db,
                scr_db=scr_db,
                resolution_disposition=(
                    "ground_response_unavailable" if physical_ground and coarser_resolution is None else "available"
                ),
                radiometry_disposition="threshold_unavailable",
                reason=radiometry_reason or "required radiometric metric is unavailable",
                **common,
            )
        threshold_failure = (
            minimum_snr_db is not None and snr_db < _finite(minimum_snr_db, "minimum_snr_db") - _ANGLE_EPS
        ) or (
            minimum_cnr_db is not None and cnr_db < _finite(minimum_cnr_db, "minimum_cnr_db") - _ANGLE_EPS
        ) or (
            minimum_scr_db is not None and scr_db < _finite(minimum_scr_db, "minimum_scr_db") - _ANGLE_EPS
        )
        if threshold_failure:
            return SARQualityResult(
                disposition="quality_threshold_failed",
                slant_range_resolution_m=slant_resolution,
                ground_range_resolution_m=ground_resolution,
                azimuth_resolution_m=azimuth_resolution,
                coarser_resolution_m=coarser_resolution,
                effective_aperture_angle_rad=aperture_angle,
                nesz_db=nesz_db,
                snr_db=snr_db,
                cnr_db=cnr_db,
                scr_db=scr_db,
                resolution_disposition=(
                    "ground_response_unavailable" if physical_ground and coarser_resolution is None else "available"
                ),
                radiometry_disposition="threshold_failed",
                reason="one or more radiometric thresholds failed",
                **common,
            )
    if maximum_resolution_m is not None and physical_ground and coarser_resolution is None:
        return SARQualityResult(
            disposition="quality_threshold_unavailable",
            slant_range_resolution_m=slant_resolution,
            ground_range_resolution_m=ground_resolution,
            azimuth_resolution_m=azimuth_resolution,
            coarser_resolution_m=coarser_resolution,
            effective_aperture_angle_rad=aperture_angle,
            nesz_db=nesz_db,
            snr_db=snr_db,
            cnr_db=cnr_db,
            scr_db=scr_db,
            resolution_disposition="ground_response_unavailable",
            radiometry_disposition=radiometry_disposition,
            reason=common.get("ground_resolution_reason") or "ground response is unavailable",
            **common,
        )
    if maximum_resolution_m is not None and coarser_resolution is not None and coarser_resolution > _finite(maximum_resolution_m, "maximum_resolution_m") + _ANGLE_EPS:
        return SARQualityResult(
            disposition="resolution_threshold_failed",
            slant_range_resolution_m=slant_resolution,
            ground_range_resolution_m=ground_resolution,
            azimuth_resolution_m=azimuth_resolution,
            coarser_resolution_m=coarser_resolution,
            effective_aperture_angle_rad=aperture_angle,
            nesz_db=nesz_db,
            snr_db=snr_db,
            cnr_db=cnr_db,
            scr_db=scr_db,
            resolution_disposition="threshold_failed",
            radiometry_disposition=radiometry_disposition,
            reason="coarser resolution exceeded maximum_resolution_m",
            **common,
        )
    return SARQualityResult(
        disposition="qualifying",
        slant_range_resolution_m=slant_resolution,
        ground_range_resolution_m=ground_resolution,
        azimuth_resolution_m=azimuth_resolution,
        coarser_resolution_m=coarser_resolution,
        effective_aperture_angle_rad=aperture_angle,
        nesz_db=nesz_db,
        snr_db=snr_db,
        cnr_db=cnr_db,
        scr_db=scr_db,
        resolution_disposition=(
            "ground_response_unavailable" if physical_ground and coarser_resolution is None else "available"
        ),
        radiometry_disposition=radiometry_disposition,
        reason=radiometry_reason,
        **common,
    )


__all__ = [
    "SAR_IMAGING_MODEL",
    "CalibratedSurface",
    "PhysicsNESZ",
    "NESZCoordinate",
    "ReferenceScatterer",
    "SARBenchmarkDataset",
    "SARMode",
    "SARPointGeometry",
    "SARQualityResult",
    "TabulatedNESZ",
    "evaluate_sar_quality",
    "nesz_db_from_physics",
    "sar_metrics_from_powers",
]
