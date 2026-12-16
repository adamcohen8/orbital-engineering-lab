"""Physical Earth--Mars transfer and insertion controls."""

import numpy as np

from sim.estimation.earth_mars_physical_transfer import (
    SCHEMA,
    PhysicalTransferSpec,
    run_physical_transfer,
)


def test_physical_transfer_joins_earth_escape_to_moving_mars_and_inserts() -> None:
    result = run_physical_transfer()
    assert result["schema"] == SCHEMA
    assert result["validation"]["earth_escape_native"]
    assert result["validation"]["sun_transfer_native"]
    assert result["validation"]["mars_insertion_native"]
    assert result["validation"]["arrival_position_error_km"] < 1.0
    assert result["validation"]["bound_mars_orbit"]
    assert result["validation"]["post_insertion_radius_km"] > 3_000.0
    assert [event["type"] for event in result["events"]] == [
        "earth_escape_boundary",
        "sun_transfer_target",
        "finite_mars_insertion",
    ]


def test_physical_transfer_is_deterministic_and_preserves_declared_limits() -> None:
    first = run_physical_transfer()
    second = run_physical_transfer()
    np.testing.assert_allclose(
        first["states"]["mars_science_end"], second["states"]["mars_science_end"], atol=1.0e-10, rtol=0.0
    )
    assert first["spec"] == PhysicalTransferSpec().to_dict()
    assert "No radio, optical, GNSS" in first["validation"]["limits"][-1]
