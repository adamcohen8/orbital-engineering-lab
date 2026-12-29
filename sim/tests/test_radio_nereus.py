"""Independent X-band design budgets from NASA/TM–2009-215825, pp. 25–27."""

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
from sim.pro_communications.link_budget import evaluate_pro_rf_closure

_NEREUS = SourceProvenance(
    source_id="NASA/TM-2009-215825",
    source_version="2009",
    reference="https://ntrs.nasa.gov/api/citations/20090037083/downloads/20090037083.pdf",
    sha256="fde4f9a5e434e8cbbedd14012272be3da9035507f5f436721ba5c17d6e0552bd",
    applicability="Table 5.3 and Figures 5.2–5.6, Nereus design calculations only.",
)


@pytest.mark.parametrize("backend", ["rust", "python"])
@pytest.mark.parametrize("use_gt", [False, True], ids=["temperature", "gain-over-temperature"])
@pytest.mark.parametrize(
    "range_km,power_w,rx_gain,gt,payload_bps,eirp,incident_dbw,cn0,eb_n0,margin",
    [
        (349_576_320, 200, 71.62, 44.09, 5_900, 55.19, -229.01, 43.68, 5.00, 3.00),
        (58_262_720, 200, 71.62, 44.09, 212_000, 55.19, -213.45, 59.24, 5.01, 3.01),
        (58_262_720, 200, 65.35, 37.82, 48_000, 55.19, -213.45, 52.97, 5.19, 3.19),
        (58_262_720, 85, 71.62, 44.09, 90_000, 51.47, -217.16, 55.53, 5.02, 3.02),
        (58_262_720, 85, 65.35, 37.82, 21_000, 51.47, -217.16, 49.25, 5.06, 3.06),
    ],
    ids=["worst", "case-1", "case-2", "case-3", "case-4"],
)
def test_nereus_link_budget(
    backend, use_gt, range_km, power_w, rx_gain, gt, payload_bps, eirp, incident_dbw, cn0, eb_n0, margin
):
    # NASA's G/T already includes the 1 dB loss after the antenna. Reference
    # the gain to that same plane or account for the loss separately with T.
    feed_loss = 1.0
    receiver = ReceiverProfile(
        "earth",
        line_loss_db=0.0 if use_gt else feed_loss,
        antenna=AntennaPatternProfile("rx", "constant", rx_gain - feed_loss if use_gt else rx_gain),
        g_over_t_db_per_k=gt if use_gt else None,
        system_noise_temperature_k=None if use_gt else 450.0,
    )
    profile = LinkBudgetProfile(
        profile_id="nereus",
        carrier_frequency_hz=7.75e9,
        transmitter=TransmitterProfile("tx", power_w, 0.0, AntennaPatternProfile("tx", "constant", 32.18)),
        receiver=receiver,
        # Payload occupies 80% of the information frame. The figures label
        # FEC rate as reference only, so do not divide by the coding rate.
        waveform=WaveformProfile("frame", payload_bps / 0.8, 2.0, _NEREUS),
        atmosphere=AtmosphericProfile("fixed"),
        legacy_misc_loss_db=1.1 + 2.0,  # Additional path and polarization losses.
    )
    ledger = evaluate_pro_rf_closure(
        profile, range_km=np.array([range_km]), elevation_rad=np.array([np.pi / 2]), numeric_backend=backend
    )
    assert ledger.eirp_dbw[0] == pytest.approx(eirp, abs=0.005)
    assert ledger.noise_density_dbw_hz[0] == pytest.approx(-202.07, abs=0.005)
    # The figures report received power before the receive antenna and feed.
    # Allow two hundredths for cumulative rounding of displayed dB terms
    # (path, gain, noise and the final result, each to a hundredth).
    assert ledger.received_power_dbw[0] == pytest.approx(incident_dbw + rx_gain - feed_loss, abs=0.02)
    assert ledger.cn0_db_hz[0] == pytest.approx(cn0, abs=0.02)
    assert ledger.eb_n0_db[0] == pytest.approx(eb_n0, abs=0.02)
    assert ledger.margin_db[0] == pytest.approx(margin, abs=0.02)
    assert ledger.available[0]
