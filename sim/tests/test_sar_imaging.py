"""Deterministic tests for the retrospective SAR quality ledger."""

from __future__ import annotations

import math

import pytest

from sim.imaging.sar import (
    CalibratedSurface,
    PhysicsNESZ,
    ReferenceScatterer,
    SARMode,
    SARPointGeometry,
    TabulatedNESZ,
    evaluate_sar_quality,
    nesz_db_from_physics,
    sar_metrics_from_powers,
)


def _geometry(**overrides: float | bool) -> SARPointGeometry:
    values: dict[str, float | bool] = {
        "slant_range_m": 700_000.0,
        "incidence_angle_rad": math.radians(40.0),
        "off_nadir_rad": math.radians(35.0),
        "squint_rad": 0.0,
        "aperture_start_s": 100.0,
        "aperture_end_s": 110.0,
        "aperture_angle_span_rad": math.radians(2.0),
    }
    values.update(overrides)
    return SARPointGeometry(**values)


def _stripmap(**overrides: float | str) -> SARMode:
    values: dict[str, float | str] = {
        "mode": "stripmap",
        "wavelength_m": 0.031,
        "range_bandwidth_hz": 100_000_000.0,
        "minimum_aperture_duration_s": 5.0,
        "minimum_aperture_angle_rad": math.radians(0.5),
        "maximum_squint_rad": math.radians(10.0),
        "minimum_off_nadir_rad": math.radians(20.0),
        "maximum_off_nadir_rad": math.radians(50.0),
        "look_side": "either",
        "azimuth_beamwidth_rad": math.radians(1.0),
    }
    values.update(overrides)
    return SARMode(**values)


def test_stripmap_resolution_uses_range_projection_and_matched_beam_aperture() -> None:
    result = evaluate_sar_quality(mode=_stripmap(), geometry=_geometry())
    assert result.qualifying
    assert result.slant_range_resolution_m == pytest.approx(1.49896229, rel=1e-8)
    assert result.ground_range_resolution_m == pytest.approx(
        result.slant_range_resolution_m / math.sin(math.radians(40.0)), rel=1e-12
    )
    assert result.effective_aperture_angle_rad == pytest.approx(math.radians(1.0))
    assert result.azimuth_resolution_m == pytest.approx(0.031 / (2.0 * math.radians(1.0)), rel=1e-12)
    assert result.coarser_resolution_m == pytest.approx(result.ground_range_resolution_m)


def test_spotlight_uses_full_usable_coherent_angle_span() -> None:
    mode = SARMode(
        mode="spotlight",
        wavelength_m=0.031,
        range_bandwidth_hz=100_000_000.0,
        minimum_aperture_duration_s=2.0,
        minimum_aperture_angle_rad=math.radians(1.0),
        maximum_squint_rad=math.radians(20.0),
        minimum_off_nadir_rad=math.radians(20.0),
        maximum_off_nadir_rad=math.radians(60.0),
    )
    result = evaluate_sar_quality(
        mode=mode,
        geometry=_geometry(aperture_end_s=105.0, aperture_angle_span_rad=math.radians(4.0)),
    )
    assert result.qualifying
    assert result.effective_aperture_angle_rad == pytest.approx(math.radians(4.0))
    assert result.azimuth_resolution_m == pytest.approx(0.031 / (2.0 * math.radians(4.0)), rel=1e-12)


def test_stripmap_minimum_aperture_uses_the_beam_limited_span() -> None:
    # The trajectory spans two degrees, but only one lies within the beam.
    result = evaluate_sar_quality(
        mode=_stripmap(minimum_aperture_angle_rad=math.radians(1.5)), geometry=_geometry(),
    )
    assert result.disposition == "aperture_angle_insufficient"


def test_missing_ground_response_survives_a_failed_radiometric_gate() -> None:
    result = evaluate_sar_quality(
        mode=_stripmap(ground_resolution_convention="directional_half_power"),
        geometry=_geometry(), sensitivity=-10.0, scene=CalibratedSurface(-20.0), minimum_snr_db=0.0,
    )
    assert result.disposition == "quality_threshold_failed"
    assert result.coarser_resolution_m is None
    assert result.resolution_disposition == "ground_response_unavailable"


@pytest.mark.parametrize(
    ("geometry", "expected"),
    [
        ({"off_nadir_rad": math.radians(10.0)}, "nadir_cutoff"),
        ({"off_nadir_rad": math.radians(60.0)}, "off_nadir_exceeded"),
        ({"squint_rad": math.radians(15.0)}, "squint_exceeded"),
        ({"aperture_end_s": 104.0}, "aperture_duration_insufficient"),
        ({"aperture_angle_span_rad": math.radians(0.25)}, "aperture_angle_insufficient"),
        ({"beam_supported": False}, "beam_unsupported"),
        ({"complete_aperture": False}, "incomplete_aperture"),
    ],
)
def test_geometry_failures_are_structured(geometry: dict[str, float | bool], expected: str) -> None:
    result = evaluate_sar_quality(mode=_stripmap(), geometry=_geometry(**geometry))
    assert result.disposition == expected
    assert not result.qualifying
    assert result.slant_range_resolution_m is None


def test_look_side_rejects_opposite_signed_squint() -> None:
    mode = _stripmap(look_side="left")
    result = evaluate_sar_quality(
        mode=mode,
        geometry=_geometry(squint_rad=math.radians(-2.0), look_side="right"),
    )
    assert result.disposition == "look_side_exceeded"


def test_look_side_is_independent_of_signed_squint() -> None:
    mode = _stripmap(look_side="left")
    result = evaluate_sar_quality(
        mode=mode,
        geometry=_geometry(squint_rad=math.radians(2.0), look_side="left"),
    )
    assert result.qualifying

    missing = evaluate_sar_quality(mode=mode, geometry=_geometry(squint_rad=math.radians(-2.0)))
    assert missing.disposition == "look_side_unavailable"


def test_tabulated_nesz_interpolates_in_db_and_rejects_extrapolation() -> None:
    table = TabulatedNESZ(
        coordinate="incidence_rad",
        x_values=(math.radians(20.0), math.radians(40.0), math.radians(60.0)),
        nesz_db_values=(-23.0, -20.0, -17.0),
    )
    result = evaluate_sar_quality(
        mode=_stripmap(),
        geometry=_geometry(incidence_angle_rad=math.radians(30.0)),
        sensitivity=table,
        scene=CalibratedSurface(sigma0_db=-10.0, clutter_sigma0_db=-15.0),
    )
    assert result.qualifying
    assert result.nesz_db == pytest.approx(-21.5)
    assert result.snr_db == pytest.approx(11.5)
    assert result.cnr_db == pytest.approx(6.5)
    assert result.scr_db == pytest.approx(5.0)
    outside = evaluate_sar_quality(
        mode=_stripmap(), geometry=_geometry(incidence_angle_rad=math.radians(10.0)), sensitivity=table
    )
    assert outside.disposition == "qualifying"
    assert outside.resolution_disposition == "available"
    assert outside.radiometry_disposition == "out_of_domain"
    assert outside.nesz_db is None


def test_tabulated_nesz_identity_is_retained_after_quality_evaluation() -> None:
    table = TabulatedNESZ(
        coordinate="incidence_rad",
        x_values=(math.radians(20.0), math.radians(60.0)),
        nesz_db_values=(-22.0, -22.0),
        table_id="synthetic-table-v1",
        processing_version="calibration-v1",
    )
    qualifying = evaluate_sar_quality(
        mode=_stripmap(),
        geometry=_geometry(incidence_angle_rad=math.radians(30.0)),
        sensitivity=table,
        scene=CalibratedSurface(sigma0_db=-10.0),
    )
    payload = qualifying.to_dict()
    assert payload["nesz_table_id"] == "synthetic-table-v1"
    assert payload["nesz_processing_version"] == "calibration-v1"

    out_of_domain = evaluate_sar_quality(
        mode=_stripmap(),
        geometry=_geometry(incidence_angle_rad=math.radians(10.0)),
        sensitivity=table,
    )
    assert out_of_domain.radiometry_disposition == "out_of_domain"
    out_of_domain_payload = out_of_domain.to_dict()
    assert out_of_domain_payload["nesz_table_id"] == "synthetic-table-v1"
    assert out_of_domain_payload["nesz_processing_version"] == "calibration-v1"

    geometry_failure = evaluate_sar_quality(
        mode=_stripmap(),
        geometry=_geometry(off_nadir_rad=math.radians(10.0)),
        sensitivity=table,
    )
    assert geometry_failure.disposition == "nadir_cutoff"
    assert "nesz_table_id" not in geometry_failure.to_dict()
    assert "nesz_processing_version" not in geometry_failure.to_dict()

    scalar_sensitivity = evaluate_sar_quality(
        mode=_stripmap(), geometry=_geometry(), sensitivity=-22.0
    )
    assert "nesz_table_id" not in scalar_sensitivity.to_dict()
    assert "nesz_processing_version" not in scalar_sensitivity.to_dict()


def test_lower_nesz_is_better_and_increases_surface_snr() -> None:
    geometry = _geometry()
    weak = evaluate_sar_quality(
        mode=_stripmap(), geometry=geometry, sensitivity=-18.0, scene=CalibratedSurface(sigma0_db=-10.0)
    )
    strong = evaluate_sar_quality(
        mode=_stripmap(), geometry=geometry, sensitivity=-21.0, scene=CalibratedSurface(sigma0_db=-10.0)
    )
    assert weak.snr_db == pytest.approx(8.0)
    assert strong.snr_db == pytest.approx(11.0)
    assert strong.snr_db > weak.snr_db


def test_distributed_surface_and_equivalent_point_target_have_same_ratios() -> None:
    sigma0_db = -10.0
    clutter_db = -15.0
    nesz_db = -20.0
    area_m2 = 4.0
    distributed = evaluate_sar_quality(
        mode=_stripmap(),
        geometry=_geometry(),
        sensitivity=nesz_db,
        scene=CalibratedSurface(sigma0_db=sigma0_db, clutter_sigma0_db=clutter_db),
    )
    point = evaluate_sar_quality(
        mode=_stripmap(),
        geometry=_geometry(),
        sensitivity=nesz_db,
        scene=ReferenceScatterer(
            rcs_m2=10.0 ** (sigma0_db / 10.0) * area_m2,
            background_sigma0_db=clutter_db,
            resolution_cell_area_m2=area_m2,
        ),
    )
    assert point.snr_db == pytest.approx(distributed.snr_db, abs=1e-12)
    assert point.cnr_db == pytest.approx(distributed.cnr_db, abs=1e-12)
    assert point.scr_db == pytest.approx(distributed.scr_db, abs=1e-12)


def test_physics_nesz_is_monotonic_with_power_and_range() -> None:
    base = PhysicsNESZ(
        transmit_power_w=1000.0,
        tx_gain_linear=1000.0,
        rx_gain_linear=1000.0,
        wavelength_m=0.031,
        slant_range_m=700_000.0,
        system_noise_temperature_k=500.0,
        noise_bandwidth_hz=100_000_000.0,
        resolution_cell_area_m2=4.0,
        processing_gain_linear=10.0,
    )
    base_db = nesz_db_from_physics(base)
    double_power = nesz_db_from_physics(
        PhysicsNESZ(**{**base.__dict__, "transmit_power_w": 2000.0})
    )
    double_range = nesz_db_from_physics(
        PhysicsNESZ(**{**base.__dict__, "slant_range_m": 1_400_000.0})
    )
    assert double_power == pytest.approx(base_db - 10.0 * math.log10(2.0), abs=1e-12)
    assert double_range == pytest.approx(base_db + 10.0 * math.log10(16.0), abs=1e-12)


def test_aperture_dependent_physics_nesz_is_evaluated_per_point_history() -> None:
    inputs = PhysicsNESZ(
        transmit_power_w=1000.0,
        tx_gain_linear=1000.0,
        rx_gain_linear=1000.0,
        wavelength_m=0.031,
        slant_range_m=700_000.0,
        system_noise_temperature_k=500.0,
        noise_bandwidth_hz=100_000_000.0,
        resolution_cell_area_m2=4.0,
        processing_gain_linear=1.0,
        reference_aperture_angle_rad=math.radians(1.0),
    )
    mode = SARMode(
        mode="spotlight",
        wavelength_m=0.031,
        range_bandwidth_hz=100_000_000.0,
        minimum_aperture_duration_s=1.0,
        minimum_aperture_angle_rad=math.radians(0.5),
        maximum_squint_rad=math.radians(20.0),
        minimum_off_nadir_rad=math.radians(20.0),
        maximum_off_nadir_rad=math.radians(60.0),
    )
    narrow = evaluate_sar_quality(
        mode=mode,
        geometry=_geometry(aperture_angle_span_rad=math.radians(1.0), resolution_cell_area_m2=4.0),
        sensitivity=inputs,
    )
    wide = evaluate_sar_quality(
        mode=mode,
        geometry=_geometry(aperture_angle_span_rad=math.radians(2.0), resolution_cell_area_m2=4.0),
        sensitivity=inputs,
    )
    assert narrow.nesz_db is not None and wide.nesz_db is not None
    assert wide.nesz_db == pytest.approx(narrow.nesz_db - 10.0 * math.log10(2.0), abs=1e-12)


def test_scr_is_available_without_nesz_when_feature_and_background_are_calibrated() -> None:
    result = evaluate_sar_quality(
        mode=_stripmap(),
        geometry=_geometry(),
        scene=ReferenceScatterer(
            rcs_m2=100.0,
            background_sigma0_db=-10.0,
            resolution_cell_area_m2=4.0,
        ),
        minimum_scr_db=20.0,
    )
    assert result.qualifying
    assert result.snr_db is None
    assert result.cnr_db is None
    assert result.scr_db == pytest.approx(10.0 * math.log10(100.0 / 0.4), abs=1e-12)
    assert result.radiometry_disposition == "sensitivity_missing"
    assert result.metric_availability == {"resolution": True, "snr": False, "cnr": False, "scr": True}


def test_physics_nesz_binds_actual_point_range_and_response_cell() -> None:
    inputs = PhysicsNESZ(
        transmit_power_w=1000.0,
        tx_gain_linear=1000.0,
        rx_gain_linear=1000.0,
        wavelength_m=0.031,
        slant_range_m=700_000.0,
        system_noise_temperature_k=500.0,
        noise_bandwidth_hz=100_000_000.0,
        resolution_cell_area_m2=4.0,
    )
    near = evaluate_sar_quality(mode=_stripmap(), geometry=_geometry(slant_range_m=600_000.0), sensitivity=inputs)
    far = evaluate_sar_quality(mode=_stripmap(), geometry=_geometry(slant_range_m=800_000.0), sensitivity=inputs)
    assert near.nesz_db is not None and far.nesz_db is not None
    assert far.nesz_db > near.nesz_db


def test_reference_scatterer_uses_common_resolution_cell_normalization() -> None:
    result = evaluate_sar_quality(
        mode=_stripmap(),
        geometry=_geometry(),
        sensitivity=-20.0,
        scene=ReferenceScatterer(
            rcs_m2=100.0,
            background_sigma0_db=-10.0,
            resolution_cell_area_m2=4.0,
        ),
    )
    assert result.qualifying
    assert result.snr_db == pytest.approx(10.0 * math.log10(100.0 / (0.01 * 4.0)), abs=1e-12)
    # The three ratios use the same resolution-cell normalization.  This
    # fixture intentionally keeps the calibrated scatterer and background
    # powers on that common scale, so SCR = SNR - CNR.
    assert result.cnr_db == pytest.approx(10.0, abs=1e-12)
    assert result.scr_db == pytest.approx(10.0 * math.log10(100.0 / 0.4), abs=1e-12)
    assert result.scr_db == pytest.approx(result.snr_db - result.cnr_db, abs=1e-12)
    assert result.metric_availability == {"resolution": True, "snr": True, "cnr": True, "scr": True}


def test_sar_metrics_from_powers_preserves_power_ratio_identity() -> None:
    values = sar_metrics_from_powers(signal_power_linear=100.0, clutter_power_linear=10.0, noise_power_linear=1.0)
    assert values["snr_db"] == pytest.approx(20.0)
    assert values["cnr_db"] == pytest.approx(10.0)
    assert values["scr_db"] == pytest.approx(values["snr_db"] - values["cnr_db"])


def test_zero_over_zero_power_ratios_are_unavailable() -> None:
    with pytest.raises(ValueError, match="undefined"):
        sar_metrics_from_powers(signal_power_linear=0.0, clutter_power_linear=0.0, noise_power_linear=0.0)


def test_resolution_threshold_failure_keeps_resolution_metric_available() -> None:
    result = evaluate_sar_quality(
        mode=_stripmap(),
        geometry=_geometry(),
        maximum_resolution_m=0.1,
    )
    assert result.disposition == "resolution_threshold_failed"
    assert result.coarser_resolution_m is not None
    assert result.metric_availability["resolution"] is True


def test_quality_thresholds_keep_geometry_and_radiometry_separate() -> None:
    result = evaluate_sar_quality(
        mode=_stripmap(),
        geometry=_geometry(),
        sensitivity=-20.0,
        scene=CalibratedSurface(sigma0_db=-15.0),
        minimum_snr_db=10.0,
        maximum_resolution_m=3.0,
    )
    assert result.disposition == "quality_threshold_failed"
    assert result.snr_db == pytest.approx(5.0)
    assert result.coarser_resolution_m is not None and result.coarser_resolution_m < 3.0


def test_missing_radiometry_does_not_hide_resolution() -> None:
    result = evaluate_sar_quality(
        mode=_stripmap(),
        geometry=_geometry(),
        maximum_resolution_m=10.0,
    )
    assert result.qualifying
    assert result.resolution_disposition == "available"
    assert result.radiometry_disposition == "not_requested"
    assert result.snr_db is None


def test_radiometric_threshold_without_sensitivity_is_unavailable_per_metric() -> None:
    result = evaluate_sar_quality(
        mode=_stripmap(),
        geometry=_geometry(),
        scene=CalibratedSurface(sigma0_db=-10.0),
        minimum_snr_db=5.0,
    )
    assert result.disposition == "quality_threshold_unavailable"
    assert result.resolution_disposition == "available"
    assert result.radiometry_disposition == "threshold_unavailable"


def test_benchmark_dataset_requires_explicit_product_and_resolution_convention() -> None:
    from sim.imaging.sar import SARBenchmarkDataset

    dataset = SARBenchmarkDataset(
        dataset_id="rosamond-umbra-01",
        platform="umbra",
        mode="spotlight",
        product_type="sicd",
        acquisition_utc="2024-08-18T00:00:00Z",
        processing_version="assessment-v1",
        resolution_criterion="three_db_width",
    )
    assert dataset.to_dict()["product_type"] == "sicd"
    with pytest.raises(ValueError, match="checksum"):
        SARBenchmarkDataset(
            dataset_id="bad",
            platform="umbra",
            mode="spotlight",
            product_type="sicd",
            acquisition_utc="2024-08-18T00:00:00Z",
            processing_version="assessment-v1",
            resolution_criterion="three_db_width",
            checksum_sha256="not-a-digest",
        )
