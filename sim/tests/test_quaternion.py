from __future__ import annotations

import numpy as np
import pytest

from sim.utils.quaternion import dcm_to_quaternion_bn, normalize_quaternion, quaternion_to_dcm_bn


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
