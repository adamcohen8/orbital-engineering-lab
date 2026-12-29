"""Compare scalar-first attitude transforms with independent SciPy rotations."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from sim.acceleration.kernels.attitude import normalize_quaternion_kernel
from sim.utils.quaternion import (
    _sign_continuous_quaternion_history,
    dcm_to_quaternion_bn,
    normalize_quaternion,
    quaternion_multiply,
    quaternion_to_dcm_bn,
    quaternion_to_dcm_bn_batch,
)


def test_body_from_inertial_convention_matches_scipy() -> None:
    # SciPy's active rotation carries the body axes into inertial coordinates.
    # C_bn instead expresses inertial vectors in the body basis. Include the
    # three half-turn extraction branches and a non-principal rotation.
    rotations = Rotation.from_rotvec(
        [[0.0, 0.0, np.pi / 2], [0.3, -0.6, 0.8], *(np.pi * np.eye(3))]
    )
    quaternions = rotations.as_quat(scalar_first=True)
    matrices = rotations.inv().as_matrix()
    np.testing.assert_allclose(matrices[0, :, 0], [0, -1, 0], rtol=0, atol=2e-15)
    for q, matrix in zip(quaternions, matrices, strict=True):
        np.testing.assert_allclose(quaternion_to_dcm_bn(q), matrix, rtol=0, atol=2e-15)
        recovered = dcm_to_quaternion_bn(matrix)
        if recovered @ q < 0:
            recovered = -recovered
        np.testing.assert_allclose(recovered, q, rtol=0, atol=2e-15)

    for selection in ({}, {"numeric_backend": "rust"}, {"numeric_backend": "python"}):
        actual = quaternion_to_dcm_bn_batch(-quaternions, **selection)
        np.testing.assert_allclose(actual, matrices, rtol=0, atol=2e-15)


def test_noncommuting_product_maps_inertial_vectors_in_reverse_matrix_order() -> None:
    first, second = Rotation.from_rotvec([[0.2, -0.5, 0.4], [0.75, 0.1, -0.2]])
    product = quaternion_multiply(first.as_quat(scalar_first=True), second.as_quat(scalar_first=True))
    inertial = np.array([0.3, -0.4, 0.5])
    expected = second.inv().apply(first.inv().apply(inertial))
    np.testing.assert_allclose(quaternion_to_dcm_bn(product) @ inertial, expected, rtol=0, atol=2e-15)


@pytest.mark.parametrize("scale", [1e-162, 1e-200, np.finfo(float).smallest_subnormal])
@pytest.mark.parametrize("backend", ["python", "rust"])
def test_tiny_quaternion_preserves_rotation(scale: float, backend: str) -> None:
    # Use the equivalent, unscaled input in the reference so squaring the
    # components cannot underflow on both sides of the comparison.
    q = np.array([1.0, 2.0, 3.0, 4.0])
    reference = Rotation.from_quat(q, scalar_first=True)
    expected = reference.inv().as_matrix()
    tiny = q * scale
    for normalize in (normalize_quaternion, normalize_quaternion_kernel):
        np.testing.assert_allclose(normalize(tiny), reference.as_quat(scalar_first=True), rtol=0, atol=2e-15)
    np.testing.assert_allclose(quaternion_to_dcm_bn(tiny), expected, rtol=0, atol=2e-15)
    rows = np.array([tiny, -tiny, q])
    matrices = quaternion_to_dcm_bn_batch(rows, numeric_backend=backend)
    np.testing.assert_allclose(matrices, np.broadcast_to(expected, matrices.shape), rtol=0, atol=2e-15)
    continuous = _sign_continuous_quaternion_history(rows, numeric_backend=backend)
    np.testing.assert_array_equal(continuous, [tiny, tiny, q])


@pytest.mark.parametrize("scale", [1e-23, 1e-24])
def test_single_precision_products_do_not_underflow_before_accumulation(scale: float) -> None:
    q = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32) * np.float32(scale)
    expected = Rotation.from_quat(q.astype(float), scalar_first=True).as_quat(scalar_first=True)
    np.testing.assert_allclose(normalize_quaternion_kernel(q), expected, rtol=0, atol=2e-15)


@pytest.mark.parametrize("transform", [quaternion_to_dcm_bn_batch, _sign_continuous_quaternion_history])
def test_unknown_backend_does_not_silently_select_a_reference(transform) -> None:
    with pytest.raises(ValueError, match="numeric_backend"):
        transform(np.array([[1.0, 0.0, 0.0, 0.0]]), numeric_backend="unknown")
