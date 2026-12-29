"""NASA-CR-186821, Communications Link Analysis, PDF pp. 162–164, equations (1)–(11)."""

from math import pi

import numpy as np
import pytest

from sim.pro_communications.contracts import (
    AntennaPatternProfile,
    AtmosphericProfile,
    LinkBudgetProfile,
    ReceiverProfile,
    SourceProvenance,
    TransmitterProfile,
    WaveformProfile,
)
from sim.pro_communications.link_budget import ProLinkEnvironmentEvidence, evaluate_pro_link_budget


@pytest.mark.parametrize("backend", ["python", "rust"])
def test_nasa_worked_link_and_added_noise_controls(backend: str) -> None:
    # The report's worked example has fixed atmospheric and other losses.
    # Do not predict an additional atmospheric loss from a weather model.
    source = SourceProvenance(
        source_id="NASA-CR-186821",
        source_version="1990",
        reference="https://ntrs.nasa.gov/citations/19900017120",
        applicability="Worked example on PDF page 164, first sample only.",
    )
    antenna = AntennaPatternProfile("constant", "constant", peak_gain_dbi=3.0)
    profile = LinkBudgetProfile(
        profile_id="nasa-example",
        carrier_frequency_hz=2e9,
        transmitter=TransmitterProfile("tx", power_w=5.0, line_loss_db=0.0, antenna=antenna),
        receiver=ReceiverProfile("rx", line_loss_db=0.0, antenna=antenna, system_noise_temperature_k=200.0),
        waveform=WaveformProfile("data", data_rate_bps=30e3, required_eb_n0_db=10.0, required_eb_n0_provenance=source),
        atmosphere=AtmosphericProfile("fixed-loss-only"),
        legacy_misc_loss_db=0.3 + 1.0,
    )
    # The two synthetic controls double and quadruple total noise at fixed received power.
    result = evaluate_pro_link_budget(
        profile,
        times_s=np.arange(3.0),
        range_km=np.full(3, 1000.0),
        elevation_rad=np.full(3, pi / 2),
        environment_evidence=ProLinkEnvironmentEvidence(
            source_id="added-noise", interference_temperature_k=np.array([0.0, 200.0, 600.0])
        ),
        numeric_backend=backend,
    )
    samples = result.samples
    # The source rounded path loss to the nearest dB and the final margin
    # to tenths. Retain the historical fixture's 0.55 dB margin tolerance.
    assert samples.free_space_path_loss_db[0] == pytest.approx(158.0, abs=0.5)
    assert samples.margin_db[0] == pytest.approx(4.5, abs=0.55)

    # Independently evaluate power flux times effective aperture in linear
    # units with SI constants. Only floating-point roundoff is allowed here.
    gain = 10.0**0.3
    flux_w_m2 = 5.0 * gain / (4 * pi * 1e6**2)
    aperture_m2 = gain * (299_792_458 / 2e9) ** 2 / (4 * pi)
    carrier_w = flux_w_m2 * aperture_m2 / 10.0**0.13
    density_w_hz = 1.380649e-23 * np.array([200.0, 400.0, 800.0])
    margin = 10.0 * np.log10(carrier_w / (density_w_hz * 30e3 * 10.0))
    np.testing.assert_allclose(samples.received_power_dbw, 10 * np.log10(carrier_w), rtol=0.0, atol=2e-12)
    np.testing.assert_allclose(samples.margin_db, margin, rtol=0.0, atol=2e-12)
    np.testing.assert_array_equal(samples.available, [True, True, False])
    np.testing.assert_array_equal(samples.selected_data_rate_bps, [30e3, 30e3, 0.0])
    assert samples.primary_reason[-1] == "negative_margin"
