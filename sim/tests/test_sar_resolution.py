"""Resolution-only SAR processing-window and width-convention regressions."""

from __future__ import annotations

import math

import numpy as np
import pytest

from sim.imaging.evaluator import validate_model_request
from sim.imaging.sar import PhysicsNESZ, SARMode, SARPointGeometry, evaluate_sar_quality

_C = 299_792_458.0


def _mode(**overrides) -> SARMode:
    values = {
        "mode": "spotlight",
        "wavelength_m": 0.031,
        "range_bandwidth_hz": 100.0e6,
        "minimum_aperture_duration_s": 1.0,
        "minimum_aperture_angle_rad": 1.0e-4,
        "minimum_off_nadir_rad": 0.1,
        "maximum_off_nadir_rad": 1.2,
    }
    values.update(overrides)
    return SARMode(**values)


def _geometry(angle_rad: float = math.radians(2.0), **overrides) -> SARPointGeometry:
    values = dict(
        slant_range_m=700_000.0,
        incidence_angle_rad=math.radians(40.0),
        off_nadir_rad=math.radians(35.0),
        squint_rad=0.0,
        aperture_start_s=100.0,
        aperture_end_s=110.0,
        aperture_angle_span_rad=angle_rad,
    )
    values.update(overrides)
    return SARPointGeometry(**values)


def _numerical_power_half_width(processing_weight: str) -> float:
    """Independent normalized-window integration used only by this test."""

    samples = np.linspace(-0.5, 0.5, 100_001)
    if processing_weight == "uniform":
        window = np.ones_like(samples)
    elif processing_weight == "hamming":
        window = 0.54 + 0.46 * np.cos(2.0 * np.pi * samples)
    elif processing_weight == "hann":
        window = 0.50 + 0.50 * np.cos(2.0 * np.pi * samples)
    else:  # pragma: no cover - test fixture guard
        raise AssertionError(processing_weight)
    normalization = float(np.trapezoid(window, samples))

    def response(x: float) -> float:
        return float(np.trapezoid(window * np.cos(2.0 * np.pi * x * samples), samples) / normalization)

    low, high = 0.0, 1.0
    for _ in range(50):
        middle = 0.5 * (low + high)
        if response(middle) ** 2 > 0.5:
            low = middle
        else:
            high = middle
    return low + high


def test_legacy_ideal_uniform_widths_are_unchanged() -> None:
    mode = _mode()
    assert mode.processing_width_factor == pytest.approx(1.0)
    assert mode.slant_range_resolution_m == pytest.approx(_C / (2.0 * 100.0e6))
    result = evaluate_sar_quality(mode=mode, geometry=_geometry())
    assert result.range_width_factor == pytest.approx(1.0)
    assert result.azimuth_width_factor == pytest.approx(1.0)
    assert result.slant_range_resolution_m == pytest.approx(_C / (2.0 * 100.0e6))
    assert result.azimuth_resolution_m == pytest.approx(0.031 / (2.0 * math.radians(2.0)))


@pytest.mark.parametrize(
    ("weight", "expected_one_dimensional"),
    [
        ("uniform", 1.0),
        ("hamming", (0.54**2 + 0.46**2 / 2.0) / 0.54**2),
        ("hann", (0.50**2 + 0.50**2 / 2.0) / 0.50**2),
    ],
)
def test_standard_response_cell_factor_matches_independent_power_integration(
    weight: str, expected_one_dimensional: float
) -> None:
    """The area factor is the integral of the unit-peak power IRF.

    This is an independent numerical integration of the declared aperture
    windows, rather than a reuse of the production spectral-width helper.
    """

    samples = np.linspace(-0.5, 0.5, 100_001)
    if weight == "uniform":
        window = np.ones_like(samples)
    elif weight == "hamming":
        window = 0.54 + 0.46 * np.cos(2.0 * np.pi * samples)
    else:
        window = 0.50 + 0.50 * np.cos(2.0 * np.pi * samples)
    numerical = float(np.trapezoid(window * window, samples)) / float(np.trapezoid(window, samples)) ** 2
    mode = _mode(
        resolution_criterion="three_db_width" if weight != "uniform" else "ideal",
        processing_weight=weight,
    )
    assert numerical == pytest.approx(expected_one_dimensional, rel=1.0e-10)
    assert mode.response_cell_area_factor == pytest.approx(numerical**2, rel=1.0e-10)
    assert mode.coherent_weighting_loss_linear == pytest.approx(1.0 / numerical**2, rel=1.0e-10)


@pytest.mark.parametrize("weight", ["uniform", "hamming", "hann"])
def test_standard_response_cell_factor_matches_direct_transform_integration(weight: str) -> None:
    """Guard the Parseval normalization with an independent direct transform."""

    aperture = np.linspace(-0.5, 0.5, 1_025)
    frequencies = np.linspace(-100.0, 100.0, 40_001)
    if weight == "uniform":
        window = np.ones_like(aperture)
    elif weight == "hamming":
        window = 0.54 + 0.46 * np.cos(2.0 * np.pi * aperture)
    else:
        window = 0.50 + 0.50 * np.cos(2.0 * np.pi * aperture)
    normalization = float(np.trapezoid(window, aperture))
    transformed: list[float] = []
    for chunk in np.array_split(frequencies, 100):
        transformed.extend(
            np.trapezoid(
                window[None, :] * np.cos(2.0 * np.pi * chunk[:, None] * aperture),
                aperture,
                axis=1,
            )
            / normalization
        )
    integrated = float(np.trapezoid(np.asarray(transformed) ** 2, frequencies))
    mode = _mode(
        resolution_criterion="three_db_width" if weight != "uniform" else "ideal",
        processing_weight=weight,
    )
    assert integrated == pytest.approx(mode.response_cell_area_factor**0.5, rel=2.0e-3)


def test_uniform_ideal_and_three_db_display_criteria_share_thermal_area_and_nesz() -> None:
    inputs = PhysicsNESZ(
        transmit_power_w=1_000.0,
        tx_gain_linear=100.0,
        rx_gain_linear=100.0,
        wavelength_m=0.031,
        slant_range_m=700_000.0,
        system_noise_temperature_k=400.0,
        noise_bandwidth_hz=1.0e6,
        resolution_cell_area_m2=100.0,
    )
    ideal = evaluate_sar_quality(
        mode=_mode(resolution_criterion="ideal"), geometry=_geometry(), sensitivity=inputs
    )
    display = evaluate_sar_quality(
        mode=_mode(resolution_criterion="three_db_width", processing_weight="uniform"),
        geometry=_geometry(),
        sensitivity=inputs,
    )
    assert ideal.slant_range_resolution_m != pytest.approx(display.slant_range_resolution_m)
    assert ideal.azimuth_resolution_m != pytest.approx(display.azimuth_resolution_m)
    assert ideal.resolution_cell_area_m2 == pytest.approx(display.resolution_cell_area_m2)
    assert ideal.nesz_db == pytest.approx(display.nesz_db, abs=1.0e-12)


def test_standard_taper_area_and_coherent_loss_do_not_double_count_nesz() -> None:
    inputs = PhysicsNESZ(
        transmit_power_w=1_000.0,
        tx_gain_linear=100.0,
        rx_gain_linear=100.0,
        wavelength_m=0.031,
        slant_range_m=700_000.0,
        system_noise_temperature_k=400.0,
        noise_bandwidth_hz=1.0e6,
        resolution_cell_area_m2=100.0,
    )
    uniform = evaluate_sar_quality(
        mode=_mode(), geometry=_geometry(), sensitivity=inputs
    )
    hamming_mode = _mode(resolution_criterion="three_db_width", processing_weight="hamming")
    hamming = evaluate_sar_quality(mode=hamming_mode, geometry=_geometry(), sensitivity=inputs)
    ideal_area = (
        _C / (2.0 * 100.0e6) / math.sin(math.radians(40.0))
        * 0.031 / (2.0 * math.radians(2.0))
    )
    one_dimensional = (0.54**2 + 0.46**2 / 2.0) / 0.54**2
    assert hamming.resolution_cell_area_m2 == pytest.approx(ideal_area * one_dimensional**2)
    assert hamming.coherent_weighting_loss_linear == pytest.approx(1.0 / one_dimensional**2)
    # The integrated response area and its reciprocal coherent loss are one
    # normalization, not two independent gains.
    assert hamming.nesz_db == pytest.approx(uniform.nesz_db, abs=1.0e-12)


def test_custom_response_requires_external_area_for_native_radiometry() -> None:
    mode = _mode(
        resolution_criterion="custom",
        processing_weight="measured_ipf_v3",
        range_resolution_factor=1.25,
        azimuth_resolution_factor=0.8,
    )
    result = evaluate_sar_quality(
        mode=mode,
        geometry=_geometry(),
        sensitivity=-20.0,
    )
    assert result.resolution_disposition == "available"
    assert result.resolution_cell_area_m2 is None
    assert result.resolution_cell_area_provenance == "custom_response_unknown"
    assert result.resolution_cell_area_model == "unknown_response"

    # A physics ledger cannot fall back to its design-time area when the
    # point's custom response has no integrated area.
    physics = PhysicsNESZ(
        transmit_power_w=1_000.0,
        tx_gain_linear=100.0,
        rx_gain_linear=100.0,
        wavelength_m=0.031,
        slant_range_m=700_000.0,
        system_noise_temperature_k=400.0,
        noise_bandwidth_hz=1.0e6,
        resolution_cell_area_m2=100.0,
    )
    unavailable = evaluate_sar_quality(mode=mode, geometry=_geometry(), sensitivity=physics)
    assert unavailable.nesz_db is None
    assert unavailable.radiometry_disposition == "response_cell_area_unavailable"


def test_external_response_cell_area_keeps_external_normalization() -> None:
    mode = _mode(resolution_criterion="three_db_width", processing_weight="hamming")
    result = evaluate_sar_quality(
        mode=mode,
        geometry=_geometry(resolution_cell_area_m2=100.0),
        sensitivity=-20.0,
    )
    assert result.resolution_cell_area_m2 == pytest.approx(100.0)
    assert result.resolution_cell_area_provenance == "geometry_supplied"
    assert result.resolution_cell_area_model == "external_calibration"
    assert result.coherent_weighting_loss_linear == pytest.approx(mode.coherent_weighting_loss_linear)


@pytest.mark.parametrize("weight", ["hamming", "hann"])
def test_native_and_equal_calibrated_area_have_identical_physics_nesz(weight: str) -> None:
    """Area provenance must not decide whether a known taper is applied."""

    mode = _mode(resolution_criterion="three_db_width", processing_weight=weight)
    inputs = PhysicsNESZ(
        transmit_power_w=1_000.0,
        tx_gain_linear=100.0,
        rx_gain_linear=100.0,
        wavelength_m=0.031,
        slant_range_m=700_000.0,
        system_noise_temperature_k=400.0,
        noise_bandwidth_hz=1.0e6,
        # This design-time value must be overridden by the actual point area.
        resolution_cell_area_m2=1.0,
    )
    native = evaluate_sar_quality(mode=mode, geometry=_geometry(), sensitivity=inputs)
    assert native.resolution_cell_area_m2 is not None
    calibrated = evaluate_sar_quality(
        mode=mode,
        geometry=_geometry(
            resolution_cell_area_m2=native.resolution_cell_area_m2,
            resolution_cell_area_provenance="calibrated_native_irf_area",
        ),
        sensitivity=inputs,
    )
    assert calibrated.resolution_cell_area_m2 == pytest.approx(native.resolution_cell_area_m2)
    assert calibrated.nesz_db == pytest.approx(native.nesz_db, abs=1.0e-12)
    assert calibrated.coherent_weighting_loss_linear == pytest.approx(
        native.coherent_weighting_loss_linear
    )
    assert calibrated.coherent_weighting_loss_provenance == "standard_window_model_applied"


def test_external_width_product_can_be_marked_as_transparent_approximation() -> None:
    result = evaluate_sar_quality(
        mode=_mode(resolution_criterion="custom", processing_weight="measured_ipf_v3",
                   range_resolution_factor=1.25, azimuth_resolution_factor=0.8),
        geometry=_geometry(
            resolution_cell_area_m2=100.0,
            resolution_cell_area_provenance="transparent_width_product_approximation",
        ),
        sensitivity=-20.0,
    )
    assert result.resolution_cell_area_m2 == pytest.approx(100.0)
    assert result.resolution_cell_area_provenance == "transparent_width_product_approximation"
    assert result.coherent_weighting_loss_linear == pytest.approx(1.0)
    assert result.coherent_weighting_loss_provenance == "caller_supplied_processing_gain"


def test_custom_external_area_uses_caller_owned_physics_gain_route() -> None:
    mode = _mode(
        resolution_criterion="custom",
        processing_weight="measured_ipf_v3",
        range_resolution_factor=1.25,
        azimuth_resolution_factor=0.8,
    )
    physics = PhysicsNESZ(
        transmit_power_w=1_000.0,
        tx_gain_linear=100.0,
        rx_gain_linear=100.0,
        wavelength_m=0.031,
        slant_range_m=700_000.0,
        system_noise_temperature_k=400.0,
        noise_bandwidth_hz=1.0e6,
        resolution_cell_area_m2=1.0,
        processing_gain_linear=0.75,
    )
    result = evaluate_sar_quality(
        mode=mode,
        geometry=_geometry(
            resolution_cell_area_m2=100.0,
            resolution_cell_area_provenance="measured_ipf_v3_response_cell",
        ),
        sensitivity=physics,
    )
    assert result.nesz_db is not None
    assert result.coherent_weighting_loss_linear == pytest.approx(1.0)
    assert result.coherent_weighting_loss_provenance == "caller_supplied_processing_gain"


@pytest.mark.parametrize(
    ("weight", "expected"),
    [("uniform", 0.8858929413789047), ("hamming", 1.3029820808162347), ("hann", 1.4405825801202674)],
)
def test_standard_power_half_widths_match_independent_window_integration(weight: str, expected: float) -> None:
    mode = _mode(resolution_criterion="three_db_width", processing_weight=weight)
    numerical = _numerical_power_half_width(weight)
    assert mode.processing_width_factor == pytest.approx(expected, rel=1.0e-11)
    assert mode.processing_width_factor == pytest.approx(numerical, rel=2.0e-5)


def test_hamming_width_changes_both_directional_metrics_and_preserves_angle_span() -> None:
    mode = _mode(resolution_criterion="power_half_width", processing_weight="hamming")
    geometry = _geometry(math.radians(2.0))
    result = evaluate_sar_quality(mode=mode, geometry=geometry)
    factor = 1.3029820808162347
    assert result.effective_aperture_angle_rad == pytest.approx(geometry.aperture_angle_span_rad)
    assert result.slant_range_resolution_m == pytest.approx(factor * _C / (2.0 * 100.0e6))
    assert result.azimuth_resolution_m == pytest.approx(factor * 0.031 / (2.0 * math.radians(2.0)))

    doubled_angle = evaluate_sar_quality(mode=mode, geometry=_geometry(math.radians(4.0)))
    assert doubled_angle.azimuth_resolution_m == pytest.approx(result.azimuth_resolution_m / 2.0)


def test_custom_resolution_requires_explicit_directional_calibration() -> None:
    with pytest.raises(ValueError, match="custom resolution_criterion requires explicit"):
        _mode(resolution_criterion="custom")
    mode = _mode(
        resolution_criterion="custom",
        processing_weight="measured_ipf_v3",
        range_resolution_factor=1.25,
        azimuth_resolution_factor=0.8,
    )
    assert mode.processing_width_factor == pytest.approx(1.0)
    result = evaluate_sar_quality(mode=mode, geometry=_geometry())
    assert result.range_width_factor == pytest.approx(1.25)
    assert result.azimuth_width_factor == pytest.approx(0.8)


def test_explicit_standard_factors_are_full_directional_calibrations() -> None:
    mode = _mode(
        resolution_criterion="three_db_width",
        processing_weight="hamming",
        range_resolution_factor=1.2,
        azimuth_resolution_factor=0.7,
    )
    result = evaluate_sar_quality(mode=mode, geometry=_geometry())
    assert result.range_width_factor == pytest.approx(1.2)
    assert result.azimuth_width_factor == pytest.approx(0.7)
    assert result.slant_range_resolution_m == pytest.approx(1.2 * _C / (2.0 * 100.0e6))
    assert result.azimuth_resolution_m == pytest.approx(0.7 * 0.031 / (2.0 * math.radians(2.0)))


def test_request_parser_passes_standard_window_convention_to_sar_mode() -> None:
    validated = validate_model_request({
        "payload": {
            "mode": "stripmap",
            "wavelength_m": 0.031,
            "range_bandwidth_hz": 100.0e6,
            "resolution_criterion": "three_db_width",
            "processing_weight": "Hann",
            "minimum_off_nadir_rad": 0.1,
            "maximum_off_nadir_rad": 1.0,
        },
    })
    assert validated["valid"] is True
