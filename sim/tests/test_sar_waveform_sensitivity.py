"""Waveform and condition-bound SAR sensitivity regressions."""

from __future__ import annotations

import math

import pytest

from sim.imaging.evaluator import _sensitivity, validate_model_request
from sim.imaging.sar import (
    PhysicsNESZ,
    ReferenceScatterer,
    SARMode,
    SARPointGeometry,
    TabulatedNESZ,
    evaluate_sar_quality,
    nesz_db_from_physics,
)


def _inputs(**overrides):
    values = dict(
        transmit_power_w=1_000.0,
        tx_gain_linear=100.0,
        rx_gain_linear=100.0,
        wavelength_m=0.031,
        slant_range_m=700_000.0,
        system_noise_temperature_k=400.0,
        noise_bandwidth_hz=1.0e6,
        resolution_cell_area_m2=100.0,
        loss_linear=2.0,
        processing_gain_linear=10.0,
    )
    values.update(overrides)
    return PhysicsNESZ(**values)


def _mode(**overrides):
    values = dict(
        mode="stripmap", wavelength_m=0.031, range_bandwidth_hz=100e6,
        minimum_aperture_duration_s=1.0, minimum_aperture_angle_rad=0.01,
        minimum_off_nadir_rad=0.1, maximum_off_nadir_rad=1.0,
        azimuth_beamwidth_rad=0.1,
    )
    values.update(overrides)
    return SARMode(**values)


def _geometry(**overrides):
    values = dict(
        slant_range_m=700_000.0, incidence_angle_rad=math.radians(40.0),
        off_nadir_rad=math.radians(35.0), squint_rad=0.0,
        aperture_start_s=0.0, aperture_end_s=5.0,
        aperture_angle_span_rad=math.radians(2.0),
    )
    values.update(overrides)
    return SARPointGeometry(**values)


def test_pulse_energy_and_prf_reproduce_average_power_without_double_gain():
    baseline = nesz_db_from_physics(_inputs(noise_bandwidth_hz=1_000.0))
    waveform = nesz_db_from_physics(
        _inputs(
            pulse_energy_j=1.0,
            pulse_repetition_frequency_hz=1_000.0,
            coherent_pulses=1.0,
        )
    )
    # At a noise bandwidth equal to PRF, the legacy average-power form and a
    # one-pulse energy form describe the same single-pulse normalization.
    assert waveform == pytest.approx(baseline)


def test_waveform_energy_is_independent_of_receiver_bandwidth():
    first = nesz_db_from_physics(
        _inputs(pulse_energy_j=1.0, pulse_repetition_frequency_hz=1_000.0,
                coherent_pulses=8.0, noise_bandwidth_hz=1.0e5)
    )
    second = nesz_db_from_physics(
        _inputs(pulse_energy_j=1.0, pulse_repetition_frequency_hz=1_000.0,
                coherent_pulses=8.0, noise_bandwidth_hz=1.0e8)
    )
    assert second == pytest.approx(first)


def test_range_and_two_way_gain_histories_are_integrated_over_the_aperture():
    inputs = _inputs(transmit_power_w=10.0, pulse_energy_j=1.0, pulse_repetition_frequency_hz=10.0)
    scalar = nesz_db_from_physics(inputs, coherent_pulses=2.0)
    ranged = nesz_db_from_physics(
        inputs,
        coherent_pulses=2.0,
        slant_range_history_m=(700_000.0, 800_000.0),
        two_way_gain_history_linear=(10_000.0, 40_000.0),
    )
    # The second sample has four times the two-way gain, which outweighs the
    # fourth-power range loss at 800 km. The integrated coefficient is therefore
    # stronger than the scalar 700 km, unit-gain reference.
    assert ranged < scalar


def test_gain_history_requires_paired_range_history():
    with pytest.raises(ValueError, match="requires slant range history"):
        nesz_db_from_physics(
            _inputs(),
            two_way_gain_history_linear=(1.0, 2.0),
        )


def test_irregular_range_samples_use_time_weighted_quadrature():
    inputs = _inputs()
    irregular = nesz_db_from_physics(
        inputs,
        slant_range_history_m=(700_000.0, 710_000.0, 800_000.0),
        two_way_gain_history_linear=(700_000.0**4, 1.2 * 710_000.0**4, 3.0 * 800_000.0**4),
        integration_sample_times_s=(0.0, 1.0, 10.0),
    )
    equivalent = nesz_db_from_physics(
        inputs,
        slant_range_history_m=(700_000.0, 800_000.0),
        two_way_gain_history_linear=(700_000.0**4, 3.0 * 800_000.0**4),
        integration_sample_times_s=(0.0, 10.0),
    )
    # Gain-over-range-to-the-fourth is a linear function of time here. The
    # irregular samples therefore agree with the endpoint-only quadrature only
    # when time weights, rather than sample-count weights, are used.
    assert irregular == pytest.approx(equivalent)


def test_reference_scatterer_can_report_snr_without_clutter_or_external_area():
    result = evaluate_sar_quality(
        mode=_mode(),
        geometry=_geometry(resolution_cell_area_m2=None),
        sensitivity=-20.0,
        scene=ReferenceScatterer(rcs_m2=100.0),
    )
    assert result.snr_db is not None
    assert result.cnr_db is None
    assert result.scr_db is None
    assert result.resolution_cell_area_m2 is not None
    assert result.resolution_cell_area_provenance == "modeled_from_response"


def test_quality_honors_declared_sample_weighting():
    trace = dict(slant_range_history_m=(700000.0,) * 3,
                 two_way_gain_history_linear=(10000.0, 40000.0, 10000.0))
    def quality(**kwargs):
        return evaluate_sar_quality(mode=_mode(), geometry=_geometry(**trace, **kwargs), sensitivity=_inputs())

    equal = quality(aperture_sample_times_s=(0.0, 1.0, 5.0))
    trapezoid = quality(integration_sample_policy="uniform_trapezoid", aperture_sample_times_s=(0.0, 1.0, 5.0))
    assert equal.nesz_db == pytest.approx(quality().nesz_db)
    # Equal samples average to 2x the reference gain. Trapezoidal weights
    # put half the total weight on the central peak, giving 2.5x.
    assert equal.nesz_db - trapezoid.nesz_db == pytest.approx(10.0 * math.log10(2.5 / 2))
    assert quality(integration_sample_policy="uniform_trapezoid").nesz_db == pytest.approx(trapezoid.nesz_db)


def test_reference_scatterer_external_area_is_preserved_as_provenance():
    result = evaluate_sar_quality(
        mode=_mode(),
        geometry=_geometry(),
        sensitivity=-20.0,
        scene=ReferenceScatterer(
            rcs_m2=100.0,
            resolution_cell_area_m2=250.0,
            area_provenance="calibrated_corner_reflector_response_cell",
        ),
    )
    assert result.resolution_cell_area_m2 == pytest.approx(250.0)
    assert result.resolution_cell_area_provenance == "calibrated_corner_reflector_response_cell"


def test_point_quality_uses_continuous_dwell_pulses_with_external_cap():
    inputs = _inputs(
        transmit_power_w=10.0,
        pulse_energy_j=1.0,
        pulse_repetition_frequency_hz=10.0,
    )
    short = evaluate_sar_quality(
        mode=_mode(),
        geometry=_geometry(aperture_start_s=0.0, aperture_end_s=2.0),
        sensitivity=inputs,
    )
    long = evaluate_sar_quality(
        mode=_mode(),
        geometry=_geometry(aperture_start_s=0.0, aperture_end_s=5.0),
        sensitivity=inputs,
    )
    assert short.nesz_db is not None and long.nesz_db is not None
    assert short.coherent_pulse_count == pytest.approx(20.0)
    assert long.coherent_pulse_count == pytest.approx(50.0)
    assert short.nesz_db - long.nesz_db == pytest.approx(10.0 * math.log10(5.0 / 2.0))

    capped = _inputs(
        transmit_power_w=10.0,
        pulse_energy_j=1.0,
        pulse_repetition_frequency_hz=10.0,
        coherent_pulses=20.0,
    )
    capped_long = evaluate_sar_quality(
        mode=_mode(),
        geometry=_geometry(aperture_start_s=0.0, aperture_end_s=5.0),
        sensitivity=capped,
    )
    assert capped_long.nesz_db == pytest.approx(short.nesz_db)
    assert capped_long.coherent_pulse_count == pytest.approx(20.0)


def test_coherent_pulses_improve_nesz_by_power_ratio_once():
    baseline = nesz_db_from_physics(_inputs())
    integrated = nesz_db_from_physics(_inputs(coherent_pulses=16.0))
    assert baseline - integrated == pytest.approx(10.0 * math.log10(16.0))


def test_point_specific_coherent_pulse_override_applies_to_average_power_ledgers():
    ledger = _inputs(coherent_pulses=16.0)
    capped = nesz_db_from_physics(ledger, coherent_pulses=4.0)
    uncapped = nesz_db_from_physics(ledger)
    assert capped - uncapped == pytest.approx(10.0 * math.log10(4.0))


def test_waveform_rejects_incomplete_pulse_definition():
    with pytest.raises(ValueError, match="required together"):
        _inputs(pulse_energy_j=1.0)
    with pytest.raises(ValueError, match="must equal"):
        _inputs(pulse_energy_j=1.0, pulse_repetition_frequency_hz=2_000.0)


def test_range_conditioned_table_and_calibration_identity_are_checked():
    table = TabulatedNESZ(
        coordinate="slant_range_m", x_values=(600e3, 800e3),
        nesz_db_values=(-20.0, -16.0), mode="stripmap", polarization="VV",
        processing_version="ipf-3.4", table_id="fixture-range-v1",
    )
    mode = _mode(polarization="VV")
    result = evaluate_sar_quality(
        mode=mode, geometry=_geometry(), sensitivity=table,
    )
    assert result.nesz_db == pytest.approx(-18.0)
    mismatch = evaluate_sar_quality(
        mode=_mode(mode="spotlight", polarization="VV"), geometry=_geometry(), sensitivity=table,
    )
    assert mismatch.radiometry_disposition == "out_of_domain"
    assert mismatch.nesz_db is None


def test_request_parser_accepts_waveform_and_conditioned_table():
    request = {
        "view_kind": "collection_opportunities",
        "payload": {
            "mode": "stripmap", "polarization": "VV", "wavelength_m": 0.031,
            "range_bandwidth_hz": 1e8, "minimum_off_nadir_rad": 0.1,
            "maximum_off_nadir_rad": 1.0, "fov": {"kind": "axisymmetric_hard_cone", "half_angle_rad": 0.3},
        },
        "sensitivity": {
            "kind": "physics", "tx_gain_linear": 100.0, "rx_gain_linear": 100.0,
            "wavelength_m": 0.031, "slant_range_m": 700e3,
            "system_noise_temperature_k": 400.0, "noise_bandwidth_hz": 1e6,
            "resolution_cell_area_m2": 100.0, "pulse_energy_j": 1.0,
            "pulse_repetition_frequency_hz": 1000.0, "coherent_pulses": 8.0,
        },
    }
    validated = validate_model_request(request)
    assert validated["valid"] is True
    sensitivity = _sensitivity(request["sensitivity"])
    assert sensitivity.effective_transmit_power_w == pytest.approx(1_000.0)
    assert sensitivity.effective_processing_gain_linear == pytest.approx(8.0)


@pytest.mark.parametrize("backend", ["python", "rust"])
def test_singleton_sar_integration_still_requires_a_finite_epoch(backend):
    args = dict(slant_range_history_m=(700_000.,), numeric_backend=backend)
    assert nesz_db_from_physics(_inputs(), integration_sample_times_s=(0.,), **args) == pytest.approx(
        nesz_db_from_physics(_inputs(), numeric_backend=backend)
    )
    with pytest.raises(ValueError, match="finite"):
        nesz_db_from_physics(_inputs(), integration_sample_times_s=(math.nan,), **args)
