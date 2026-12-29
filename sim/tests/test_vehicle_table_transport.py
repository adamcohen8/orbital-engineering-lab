"""Packed transport must preserve all native aerodynamic loads and checks."""

from unittest.mock import Mock

import numpy as np
import pytest

from sim import rust_vehicle_backend as vehicle


def _arguments():
    return dict(
        relative_velocity_eci_km_s=[7.3, 0.1, -0.2],
        attitude_quat_bn=[1, 0, 0, 0],
        density_kg_m3=1e-5,
        speed_m_s=np.linalg.norm([7300, 100, -200]),
        sound_speed_m_s=350.0,
        pressure_pa=270.0,
        area_m2=2.0,
        lengths=[1, 2, 1],
        reference_body_m=[0, 0.2, 0],
        control=[0.1] * 9,
        damping=[0, 0, 0.2],
        surface_rad=[0, 0.1, 0],
        angular_rate_body_rad_s=[0.1, 0, 0],
        center_body_m=[0.1, 0, 0],
        alpha_axis=[-15, 0, 15],
        beta_axis=[-5, 5],
        mach_axis=[0, 50],
        kn_axis=[-12, 1],
    )


def test_table_transport_matches_legacy_rust_bits(monkeypatch):
    native = vehicle._extension()
    assert native.ROCKET_TABLE_F64_LE
    # Deliberately use a strided, big-endian view to test shape/order conversion.
    coefficients = np.arange(288, dtype=">f8").reshape(3, 2, 2, 2, 12)[..., ::2]
    args = _arguments()
    reference = native.rocket_table_aero_loads(**args, coefficients=coefficients.ravel().tolist())
    binding = Mock(wraps=native.rocket_table_aero_loads)
    monkeypatch.setattr(native, "rocket_table_aero_loads", binding)
    for packed in (True, False):
        if not packed:
            monkeypatch.delattr(native, "ROCKET_TABLE_F64_LE")
        result = vehicle.rocket_table_aero_loads(**args, coefficients=coefficients)
        assert binding.call_args.kwargs == ({"packed_f64_le": True} if packed else {})
        expected = coefficients.astype("<f8").tobytes() if packed else coefficients.ravel().tolist()
        assert binding.call_args.args[-1] == expected
        assert np.concatenate([np.ravel(x) for x in result]).tobytes() == np.asarray(reference).tobytes()


def test_table_bytes_are_explicit_and_checked():
    evaluate = vehicle._extension().rocket_table_aero_loads
    args = _arguments()
    # Old callers may pass bytes as a sequence of integer-valued coefficients.
    assert evaluate(**args, coefficients=bytes(range(144))) == evaluate(**args, coefficients=list(range(144)))
    for data, reason in [
        (b"short", "complete float64"),
        (bytes(144), "invalid size"),
        (np.full(144, np.nan, dtype="<f8").tobytes(), "finite"),
    ]:
        with pytest.raises(ValueError, match=reason):
            evaluate(**args, coefficients=data, packed_f64_le=True)
    with pytest.raises(TypeError):
        evaluate(**args, coefficients=bytearray(144 * 8), packed_f64_le=True)


@pytest.mark.parametrize("axis", [[1], [0, 0], [1, 0], [0, np.nan], [0, np.inf]])
def test_table_transport_rejects_bad_axis(axis):
    with pytest.raises(ValueError, match="beta_axis must be a finite increasing axis"):
        vehicle.rocket_table_aero_loads(**dict(_arguments(), beta_axis=axis), coefficients=np.ones(144))
