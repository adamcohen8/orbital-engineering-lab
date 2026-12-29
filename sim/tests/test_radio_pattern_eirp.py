"""An EIRP limit applies in every direction of a tabulated transmit pattern."""

from dataclasses import replace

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


@pytest.mark.parametrize("backend", ["rust", "python"])
def test_maximum_eirp_includes_off_axis_lobes(backend: str) -> None:
    # ITU Radio Regulations 1.160-1.161 use gain in the given direction.
    # 10 W with 1 dB feed loss gives 9 dBW at the antenna input.
    antenna = AntennaPatternProfile(
        "off-axis",
        "tabulated_axisymmetric",
        peak_gain_dbi=6.0,
        off_axis_deg=(0.0, 10.0, 20.0, 30.0),
        gain_dbi=(6.0, 4.0, 9.0, 2.0),
    )
    transmitter = TransmitterProfile("tx", 10.0, 1.0, antenna)
    source = SourceProvenance("test", "1", "Synthetic receiver threshold", "EIRP arithmetic only")
    # The largest gain is at an interior knot. Equality with the cap is valid.
    profile = LinkBudgetProfile(
        "pattern",
        2e9,
        replace(transmitter, maximum_eirp_dbw=18.0),
        ReceiverProfile("rx", 0.0, AntennaPatternProfile("rx", "constant", 0.0), system_noise_temperature_k=290.0),
        WaveformProfile("wave", 1e6, 3.0, source),
        AtmosphericProfile("fixed"),
    )
    ledger = evaluate_pro_rf_closure(
        profile,
        range_km=500.0,
        elevation_rad=1.0,
        tx_off_axis_rad=np.deg2rad([0.0, 10.0, 15.0, 20.0, 30.0]),
        numeric_backend=backend,
    )
    np.testing.assert_allclose(ledger.eirp_dbw, [15.0, 13.0, 15.5, 18.0, 11.0], rtol=0, atol=1e-12)
    # The boresight and last knot both pass 16 dBW. The full pattern does not.
    with pytest.raises(ValueError, match="exceeds maximum_eirp_dbw"):
        replace(profile, transmitter=replace(transmitter, maximum_eirp_dbw=16.0))
