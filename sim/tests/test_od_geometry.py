from dataclasses import replace

import numpy as np
import pytest

from sim.estimation.od_geometry import SignalEndpoint, integrated_doppler, predict_signal


def endpoint(name, r, v, **kwargs):
    return SignalEndpoint(
        name,
        "SSB/J2000/TDB",
        (-5000.0, 6000.0),
        lambda t: np.array([r + v * t, 0.0, 0.0, v, 0.0, 0.0]),
        "NONE",
        **kwargs,
    )


def test_long_moving_three_way_link_and_implicit_partials():
    a = endpoint("uplink", 0.0, 10.0)
    b = endpoint("probe", 2e8, -20.0, partials_at=lambda t: np.array([[1.0], [0.0], [0.0]]))
    c = endpoint("downlink", 100.0, -5.0)
    result = predict_signal([a, b, c], 2000.0, turnaround_s=0.4, available_s=2100.0, parameters=("offset",))
    light = 299792.458
    t2 = (light * 2000.0 - 2e8 + 100.0 - 5 * 2000.0) / (light - 20.0)
    t1 = ((light + 20.0) * (t2 - 0.4) - 2e8) / (light - 10.0)
    assert result.legs[1].transmit_s == pytest.approx(t2, abs=1e-10)
    assert result.legs[0].transmit_s == pytest.approx(t1, abs=1e-10)
    assert result.available_s == 2100.0
    for h in (1.0, 0.1):

        def length(dr):
            return predict_signal([a, endpoint("probe", 2e8 + dr, -20.0), c], 2000.0, turnaround_s=0.4).geometric_km

        assert result.partials_km["offset"] == pytest.approx((length(h) - length(-h)) / (2 * h), abs=1e-6)
    with pytest.raises(ValueError, match="coverage"):
        predict_signal([replace(a, coverage_s=(1000.0, 5000.0)), b, c], 2000.0)
    with pytest.raises(ValueError, match="converge"):
        predict_signal([a, b], 2000.0, max_iterations=1)
    with pytest.raises(ValueError, match="partial"):
        predict_signal([a, b], 2000.0, parameters=("x", "y"))
    with pytest.raises(ValueError, match="NONE"):
        replace(a, corrections="LT")


def test_count_interval_and_occultation():
    a, b = endpoint("tx", 0, 0), endpoint("rx", 299792.458, 0)
    frequency = [(-5.0, 5.0, 1000.0), (5.0, 20.0, 1200.0)]
    hz, start, end = integrated_doppler([a, b], 0.0, 10.0, frequency_segments=frequency, ratio=2.0)
    assert hz == pytest.approx(-40.0)
    assert start.legs[0].transmit_s == -1 and end.legs[0].transmit_s == 9
    with pytest.raises(ValueError, match="Occulted"):
        predict_signal([a, b], 1.0, occultors=[(endpoint("body", 500.0, 0), 20.0)])
    with pytest.raises(ValueError, match="coverage"):
        integrated_doppler([a, b], 0.0, 10.0, frequency_segments=[(0.0, 10.0, 1000.0)])
    with pytest.raises(ValueError, match="frames"):
        predict_signal([a, replace(b, frame="ideal-EM/inertial/model-s")], 1.0)


def test_common_inertial_translation_preserves_observables():
    def measure(offset):
        a = endpoint("tx", offset, 3)
        b = endpoint("rx", offset + 450000.0, -1.0)
        return integrated_doppler([a, b, a], 30.0, 90.0, frequency_segments=[(0.0, 100.0, 8e9)])

    hz, first, _ = measure(0.0)
    translated, second, _ = measure(1.4e8)
    assert hz == pytest.approx(translated, abs=2e-5)
    assert first.geometric_km == pytest.approx(second.geometric_km, abs=1e-7)
    np.testing.assert_allclose(first.legs[0].sightline, second.legs[0].sightline)


def test_circular_endpoint_frame_change_and_estimate_revision():
    from sim.estimation import CartesianEstimate, CircularEarthMoon
    from sim.estimation.od_geometry import circular_endpoint, doppler_partials

    model = CircularEarthMoon(120.0, phase_rad=0.27)
    row = CartesianEstimate(model.frame(0), np.array([325000.0, 0.0, 30000.0, 0.0, 0.2, 0.0]), np.eye(6))
    alt = model.convert(row, model.frame(0, origin="p2", axes="inertial"))
    a = SignalEndpoint(
        "observer",
        "ideal-EM/inertial/model-s",
        (0.0, 120.0),
        lambda t: np.array([70000.0, 0.0, 0.0, 0.0, 0.0, 0.0]),
        "NONE",
    )

    def measure(initial):
        b = circular_endpoint("probe", model, initial)
        return integrated_doppler(
            [a, b, a], 20.0, 110.0, frequency_segments=[(0.0, 120.0, 1e7)], parameters=("x", "y", "z", "vx", "vy", "vz")
        )

    hz, first, last = measure(row)
    hz2, other, _ = measure(alt)
    assert hz == pytest.approx(hz2, abs=1e-8)
    assert first.geometric_km == pytest.approx(other.geometric_km, abs=1e-8)
    np.testing.assert_allclose(first.legs[0].sightline, other.legs[0].sightline, atol=1e-12)
    h = 1e-4

    def perturbed(d):
        return measure(replace(row, state=row.state + np.array([0.0, 0.0, 0.0, d, 0.0, 0.0])))[0]

    numeric = (perturbed(h) - perturbed(-h)) / (2 * h)
    assert doppler_partials(first, last, 1e7, 1e7)["vx"] == pytest.approx(numeric, abs=2e-6)


def test_compensated_leg_preserves_sub_ulp_motion():
    from decimal import Decimal

    from sim.estimation.od_geometry import compensated_leg_delay_s

    tx = [1e8, 0, 0, 1, 0, 0]
    rx = [2e8, 0, 0, 2, 0, 0]
    start = compensated_leg_delay_s(tx, rx)
    stop = compensated_leg_delay_s(tx, rx, transmit_offset_s=-1e-10, receive_offset_s=1e-10)
    assert float(start) == float(stop)
    assert float((stop - start) * Decimal("299792.458")) == pytest.approx(3e-10, abs=1e-25)
    with pytest.raises(ValueError, match="rounding"):
        compensated_leg_delay_s(tx, rx, transmit_offset_s=0.01)
    with pytest.raises(ValueError, match="Undefined"):
        compensated_leg_delay_s(tx, tx)
