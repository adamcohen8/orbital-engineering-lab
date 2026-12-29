from __future__ import annotations

from math import isfinite as _isfinite

import numpy as np

# Match the Rust attitude kernel. The exact factor lifts even the smallest
# nonzero float to 2**-474 so its square is a normal double.
_TINY_RESCALE = 2.0**600
_MIN_NORMAL = float(np.finfo(float).tiny)


def _rescale_tiny_rows(values: np.ndarray) -> np.ndarray:
    tiny = np.all(np.abs(values) < np.sqrt(_MIN_NORMAL), axis=1)
    if not np.any(tiny):
        return values
    scaled = values.copy()
    scaled[tiny] *= _TINY_RESCALE
    return scaled


def _finite_quaternion(x: np.ndarray) -> bool:
    # For four doubles, scalar checks avoid a NumPy mask and reduction.
    return x.size == 4 and all(map(_isfinite, x.tolist()))


def normalize_quaternion(q: np.ndarray) -> np.ndarray:
    x = np.asarray(q, dtype=float).reshape(-1)
    if not _finite_quaternion(x):
        return np.array([1.0, 0.0, 0.0, 0.0], dtype=float)
    n2 = float(np.dot(x, x))
    if n2 < _MIN_NORMAL:
        x = x * _TINY_RESCALE
        n2 = float(np.dot(x, x))
    if n2 <= 0.0 or not _isfinite(n2):
        return np.array([1.0, 0.0, 0.0, 0.0], dtype=float)
    n = float(np.sqrt(n2))
    if n <= 0.0 or not _isfinite(n):
        return np.array([1.0, 0.0, 0.0, 0.0], dtype=float)
    return x / n


def _sign_continuous_quaternion_history(
    attitudes: np.ndarray,
    *,
    copy: bool = True,
    numeric_backend: str = "rust",
) -> np.ndarray:
    """Choose quaternion signs for continuity between adjacent samples.

    Quaternions ``q`` and ``-q`` encode the same attitude, but a sign flip in
    a retained history is still observable to interpolation and finite
    differences.  Normalize the representative of each sample against the
    preceding sample so a passive attitude history follows the short arc and
    remains continuous at exact sample epochs.
    """

    backend = str(numeric_backend).strip().lower()
    if backend not in {"python", "rust"}:
        raise ValueError("numeric_backend must be python or rust")
    if backend == "rust":
        from sim.rust_attitude_backend import quaternion_history_sign_continuous

        return quaternion_history_sign_continuous(attitudes, copy=copy)

    values = np.array(attitudes, dtype=float, copy=copy)
    if values.ndim != 2 or values.shape[1] != 4:
        raise ValueError("attitude history must have shape (samples, 4).")
    if values.shape[0] > 1:
        directions = _rescale_tiny_rows(values)
        adjacent_dots = np.sum(directions[:-1] * directions[1:], axis=1)
        signs = np.concatenate(([1.0], np.cumprod(np.where(adjacent_dots < 0.0, -1.0, 1.0))))
        values *= signs[:, None]
    return values


def omega_matrix(w_body_rad_s: np.ndarray) -> np.ndarray:
    wx, wy, wz = w_body_rad_s
    return np.array(
        [
            [0.0, -wx, -wy, -wz],
            [wx, 0.0, wz, -wy],
            [wy, -wz, 0.0, wx],
            [wz, wy, -wx, 0.0],
        ]
    )


def quaternion_multiply(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    a0, a1, a2, a3 = normalize_quaternion(q1)
    b0, b1, b2, b3 = normalize_quaternion(q2)
    return np.array(
        [
            a0 * b0 - a1 * b1 - a2 * b2 - a3 * b3,
            a0 * b1 + a1 * b0 + a2 * b3 - a3 * b2,
            a0 * b2 - a1 * b3 + a2 * b0 + a3 * b1,
            a0 * b3 + a1 * b2 - a2 * b1 + a3 * b0,
        ],
        dtype=float,
    )


def quaternion_delta_from_body_rate(omega_body_rad_s: np.ndarray, dt_s: float) -> np.ndarray:
    w = np.asarray(omega_body_rad_s, dtype=float).reshape(3)
    if not np.all(np.isfinite(w)) or not np.isfinite(float(dt_s)):
        return np.array([1.0, 0.0, 0.0, 0.0], dtype=float)
    w_norm = float(np.linalg.norm(w))
    if w_norm <= 1e-15 or dt_s == 0.0:
        return np.array([1.0, 0.0, 0.0, 0.0], dtype=float)
    half_theta = float(0.5 * w_norm * dt_s)
    if not np.isfinite(half_theta):
        return np.array([1.0, 0.0, 0.0, 0.0], dtype=float)
    # Keep trig arguments bounded to avoid invalid/overflow warnings for huge rates.
    half_theta = float(np.remainder(half_theta, 2.0 * np.pi))
    axis = w / w_norm
    s = float(np.sin(half_theta))
    c = float(np.cos(half_theta))
    return normalize_quaternion(np.array([c, axis[0] * s, axis[1] * s, axis[2] * s], dtype=float))


def quaternion_to_dcm_bn(q_bn: np.ndarray) -> np.ndarray:
    x = np.asarray(q_bn, dtype=float).reshape(-1)
    if not _finite_quaternion(x):
        q0, q1, q2, q3 = 1.0, 0.0, 0.0, 0.0
    else:
        n2 = float(np.dot(x, x))
        if n2 < _MIN_NORMAL:
            q0, q1, q2, q3 = normalize_quaternion(x)
        elif not _isfinite(n2):
            q0, q1, q2, q3 = 1.0, 0.0, 0.0, 0.0
        elif n2 == 1.0:
            q0, q1, q2, q3 = x
        else:
            n = float(np.sqrt(n2))
            if n <= 0.0 or not _isfinite(n):
                q0, q1, q2, q3 = 1.0, 0.0, 0.0, 0.0
            else:
                q0, q1, q2, q3 = x / n
    return np.array(
        [
            [1.0 - 2.0 * (q2**2 + q3**2), 2.0 * (q1 * q2 + q0 * q3), 2.0 * (q1 * q3 - q0 * q2)],
            [2.0 * (q1 * q2 - q0 * q3), 1.0 - 2.0 * (q1**2 + q3**2), 2.0 * (q2 * q3 + q0 * q1)],
            [2.0 * (q1 * q3 + q0 * q2), 2.0 * (q2 * q3 - q0 * q1), 1.0 - 2.0 * (q1**2 + q2**2)],
        ]
    )


def quaternion_to_dcm_bn_batch(q_bn: np.ndarray, *, numeric_backend: str = "rust") -> np.ndarray:
    """Convert a finite quaternion history to body-from-navigation DCMs.

    The formula and scalar-first convention match :func:`quaternion_to_dcm_bn`.
    Batch normalization is performed once across the history so callers that
    retain many attitude samples avoid a Python call per sample.
    """
    backend = str(numeric_backend).strip().lower()
    if backend not in {"python", "rust"}:
        raise ValueError("numeric_backend must be python or rust")
    if backend == "rust":
        from sim.rust_attitude_backend import quaternion_to_dcm_bn_batch as native_batch

        return native_batch(q_bn)

    values = np.asarray(q_bn, dtype=float)
    if values.ndim != 2 or values.shape[1] != 4 or not np.all(np.isfinite(values)):
        raise ValueError("q_bn must be a finite array with shape (samples, 4).")
    values = _rescale_tiny_rows(values)
    norms = np.linalg.norm(values, axis=1)
    if np.any(~np.isfinite(norms)) or np.any(norms <= 0.0):
        raise ValueError("q_bn must contain finite, nonzero quaternion norms.")
    q0, q1, q2, q3 = (values / norms[:, None]).T
    result = np.empty((values.shape[0], 3, 3), dtype=float)
    result[:, 0, 0] = 1.0 - 2.0 * (q2**2 + q3**2)
    result[:, 0, 1] = 2.0 * (q1 * q2 + q0 * q3)
    result[:, 0, 2] = 2.0 * (q1 * q3 - q0 * q2)
    result[:, 1, 0] = 2.0 * (q1 * q2 - q0 * q3)
    result[:, 1, 1] = 1.0 - 2.0 * (q1**2 + q3**2)
    result[:, 1, 2] = 2.0 * (q2 * q3 + q0 * q1)
    result[:, 2, 0] = 2.0 * (q1 * q3 + q0 * q2)
    result[:, 2, 1] = 2.0 * (q2 * q3 - q0 * q1)
    result[:, 2, 2] = 1.0 - 2.0 * (q1**2 + q2**2)
    return result


def dcm_to_quaternion_bn(c_bn: np.ndarray) -> np.ndarray:
    try:
        raw_matrix = np.asarray(c_bn)
        if np.iscomplexobj(raw_matrix):
            raise ValueError("Complex values cannot represent a real rotation.")
        matrix = np.asarray(raw_matrix, dtype=float)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("c_bn must be a finite 3x3 matrix.") from exc
    if matrix.shape != (3, 3):
        raise ValueError("c_bn must be a 3x3 matrix.")
    if not np.all(np.isfinite(matrix)):
        raise ValueError("c_bn must contain finite values.")
    # Preserve the published 1e-10 double-precision contract while accepting
    # the ~1e-7 orthogonality round-off inherent in a float32 DCM.
    dtype_tolerance = (
        8.0 * float(np.finfo(raw_matrix.dtype).eps)
        if np.issubdtype(raw_matrix.dtype, np.floating)
        else 0.0
    )
    rotation_tolerance = max(1.0e-10, dtype_tolerance)
    if not np.allclose(matrix @ matrix.T, np.eye(3), rtol=0.0, atol=rotation_tolerance) or not np.isclose(
        np.linalg.det(matrix), 1.0, rtol=0.0, atol=rotation_tolerance
    ):
        raise ValueError("c_bn must be a proper orthonormal rotation.")

    # The closed-form extraction below expects the transpose convention relative
    # to quaternion_to_dcm_bn, so solve on C_nb and return q_bn.
    m = matrix.T
    tr = float(np.trace(m))
    if tr > 0.0:
        s = np.sqrt(tr + 1.0) * 2.0
        q0 = 0.25 * s
        q1 = (m[2, 1] - m[1, 2]) / s
        q2 = (m[0, 2] - m[2, 0]) / s
        q3 = (m[1, 0] - m[0, 1]) / s
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = np.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2]) * 2.0
        q0 = (m[2, 1] - m[1, 2]) / s
        q1 = 0.25 * s
        q2 = (m[0, 1] + m[1, 0]) / s
        q3 = (m[0, 2] + m[2, 0]) / s
    elif m[1, 1] > m[2, 2]:
        s = np.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2]) * 2.0
        q0 = (m[0, 2] - m[2, 0]) / s
        q1 = (m[0, 1] + m[1, 0]) / s
        q2 = 0.25 * s
        q3 = (m[1, 2] + m[2, 1]) / s
    else:
        s = np.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1]) * 2.0
        q0 = (m[1, 0] - m[0, 1]) / s
        q1 = (m[0, 2] + m[2, 0]) / s
        q2 = (m[1, 2] + m[2, 1]) / s
        q3 = 0.25 * s

    return normalize_quaternion(np.array([q0, q1, q2, q3], dtype=float))
