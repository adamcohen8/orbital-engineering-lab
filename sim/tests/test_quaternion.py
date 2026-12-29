from __future__ import annotations

import numpy as np
import pytest

from sim.utils.quaternion import (
    _sign_continuous_quaternion_history,
    dcm_to_quaternion_bn,
    normalize_quaternion,
    quaternion_to_dcm_bn,
    quaternion_to_dcm_bn_batch,
)


def _reference_quaternion_to_dcm_bn(q_bn: np.ndarray) -> np.ndarray:
    q0, q1, q2, q3 = normalize_quaternion(q_bn)
    return np.array(
        [
            [1.0 - 2.0 * (q2**2 + q3**2), 2.0 * (q1 * q2 + q0 * q3), 2.0 * (q1 * q3 - q0 * q2)],
            [2.0 * (q1 * q2 - q0 * q3), 1.0 - 2.0 * (q1**2 + q3**2), 2.0 * (q2 * q3 + q0 * q1)],
            [2.0 * (q1 * q3 + q0 * q2), 2.0 * (q2 * q3 - q0 * q1), 1.0 - 2.0 * (q1**2 + q2**2)],
        ]
    )


@pytest.mark.parametrize(
    "quaternion",
    (
        np.array([1.0, 0.0, 0.0, 0.0]),
        np.array([0.9961947018177665, 0.0, 0.08715570015903389, 0.0]),
        np.array([2.0, -3.0, 4.0, -5.0]),
        np.zeros(4),
        np.array([np.nan, 0.0, 0.0, 0.0]),
        np.array([1.0, 2.0, 3.0]),
    ),
)
def test_quaternion_to_dcm_preserves_reference_output_bits(quaternion: np.ndarray) -> None:
    expected = _reference_quaternion_to_dcm_bn(quaternion)
    actual = quaternion_to_dcm_bn(quaternion)

    np.testing.assert_array_equal(actual.view(np.uint64), expected.view(np.uint64))


def test_dcm_to_quaternion_accepts_matrix_like_input_and_round_trips() -> None:
    quaternion = normalize_quaternion(np.array([0.1, -0.2, 0.3, -0.4]))
    matrix = quaternion_to_dcm_bn(quaternion)

    recovered = dcm_to_quaternion_bn(matrix.tolist())

    np.testing.assert_allclose(abs(float(np.dot(recovered, quaternion))), 1.0, rtol=0.0, atol=2.0e-15)


def test_dcm_to_quaternion_accepts_float32_rotation_matrix() -> None:
    quaternion = normalize_quaternion(np.array([0.1, -0.2, 0.3, -0.4]))

    recovered = dcm_to_quaternion_bn(quaternion_to_dcm_bn(quaternion).astype(np.float32))

    np.testing.assert_allclose(abs(float(np.dot(recovered, quaternion))), 1.0, rtol=0.0, atol=2.0e-7)


@pytest.mark.parametrize(
    "matrix",
    (
        np.zeros((3, 3)),
        np.diag([1.0, 1.0, -1.0]),
        np.full((3, 3), np.nan),
        np.eye(3) + 1.0j,
    ),
)
def test_dcm_to_quaternion_rejects_degenerate_or_improper_rotation(matrix: np.ndarray) -> None:
    with pytest.raises(ValueError, match="proper orthonormal|finite"):
        dcm_to_quaternion_bn(matrix)


@pytest.mark.parametrize("bad", [np.inf, -np.inf, np.nan])
@pytest.mark.parametrize("component", range(4))
def test_strided_invalid_quaternion_returns_identity(bad: float, component: int) -> None:
    data = np.arange(8, dtype=np.float64)
    q = data[::-2]
    q[component] = bad
    q.setflags(write=False)
    np.testing.assert_array_equal(normalize_quaternion(q), [1.0, 0.0, 0.0, 0.0])
    np.testing.assert_array_equal(quaternion_to_dcm_bn(q), np.eye(3))


def test_normalization_preserves_signed_zero_and_division_bits() -> None:
    q = np.array([-0.0, 0.125, -0.75, 0.0])
    expected = q / float(np.sqrt(float(np.dot(q, q))))
    actual = normalize_quaternion(q.reshape(2, 2))
    np.testing.assert_array_equal(actual.view(np.uint64), expected.view(np.uint64))
    assert not np.shares_memory(q, actual)


def test_native_quaternion_history_sign_continuity_matches_reference_and_copy_contract() -> None:
    native = pytest.importorskip("oel_rust_orbit")
    if not hasattr(native, "attitude_quaternion_history_sign_continuous_bytes"):
        pytest.skip("quaternion history kernel unavailable")
    history = np.array(
        [
            [1.0, 0.0, 0.0, 0.0],
            [-0.99, 0.1, 0.0, 0.0],
            [0.98, -0.2, 0.0, 0.0],
            [-0.97, 0.25, 0.0, 0.0],
        ],
        dtype=float,
    )
    expected = _sign_continuous_quaternion_history(history, numeric_backend="python")
    actual = _sign_continuous_quaternion_history(history, numeric_backend="rust")
    np.testing.assert_array_equal(actual.view(np.uint64), expected.view(np.uint64))

    mutable = history.copy()
    returned = _sign_continuous_quaternion_history(mutable, copy=False, numeric_backend="rust")
    assert returned is mutable
    np.testing.assert_array_equal(returned.view(np.uint64), expected.view(np.uint64))


def test_native_quaternion_dcm_batch_matches_reference_and_rejects_invalid_rows() -> None:
    native = pytest.importorskip("oel_rust_orbit")
    if not hasattr(native, "attitude_quaternion_to_dcm_bn_batch_bytes"):
        pytest.skip("quaternion DCM history kernel unavailable")
    history = np.array(
        [[1.0, 0.0, 0.0, 0.0], [2.0, -3.0, 4.0, -5.0], [0.1, 0.2, -0.3, 0.4]],
        dtype=float,
    )
    expected = quaternion_to_dcm_bn_batch(history, numeric_backend="python")
    actual = quaternion_to_dcm_bn_batch(history, numeric_backend="rust")
    np.testing.assert_allclose(actual, expected, rtol=0.0, atol=2.0e-15)
    assert actual.shape == (3, 3, 3)

    for bad in (np.zeros((1, 4)), np.array([[np.nan, 0.0, 0.0, 0.0]]), np.zeros((1, 3))):
        with pytest.raises(ValueError, match="finite|nonzero|shape"):
            quaternion_to_dcm_bn_batch(bad, numeric_backend="rust")


def test_native_quaternion_wire_format_and_strided_input() -> None:
    import oel_rust_orbit as native

    for kernel in (native.attitude_quaternion_history_sign_continuous_bytes,
                   native.attitude_quaternion_to_dcm_bn_batch_bytes):
        assert kernel(b"") == b""
        with pytest.raises(ValueError, match="complete float64"):
            kernel(b"x")
        with pytest.raises(ValueError, match="multiple of four"):
            kernel(bytes(24))

    rows = np.arange(32, dtype=">f8").reshape(4, 8)[:, ::2]
    actual = quaternion_to_dcm_bn_batch(rows)
    assert actual.flags.writeable
    np.testing.assert_allclose(
        actual, quaternion_to_dcm_bn_batch(rows, numeric_backend="python"), rtol=0, atol=2e-15
    )


def test_quaternion_sequence_and_buffer_exports_share_the_same_kernel() -> None:
    import oel_rust_orbit as native

    rows = np.array([1., 0., 0., 0., -1., 0., 0., 0.], dtype="<f8")
    for name in ("attitude_quaternion_history_sign_continuous", "attitude_quaternion_to_dcm_bn_batch"):
        sequence = getattr(native, name)(rows.tolist())
        packed = getattr(native, name + "_bytes")(rows.tobytes())
        assert isinstance(sequence, list)
        assert np.asarray(sequence, dtype="<f8").tobytes() == packed
