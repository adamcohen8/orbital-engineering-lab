"""Fixed-size scalar reductions shared by Python numeric reference owners."""

from __future__ import annotations

import math

import numpy as np


def dot3(left, right) -> float:
    """Use the native three-vector operation order, independent of BLAS/FMA."""
    a, b, c = map(float, left)
    x, y, z = map(float, right)
    return a * x + b * y + c * z


def norm3(value) -> float:
    return math.sqrt(dot3(value, value))


def cross3(a, b) -> np.ndarray:
    """Return the cross product of two three-vectors without generic axis setup."""
    out = np.empty(3, dtype=float)
    out[0] = a[1] * b[2] - a[2] * b[1]
    out[1] = a[2] * b[0] - a[0] * b[2]
    out[2] = a[0] * b[1] - a[1] * b[0]
    return out
